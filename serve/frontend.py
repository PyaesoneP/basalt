"""Text-only layer between API clients and the engine (no model, no GPU).

  * Normalizes OpenAI and Anthropic requests into the chat template's message form.
  * Renders the model's Jinja chat template as Hugging Face does.
  * The events and tool calls a model's output parser (serve/models/<dialect>.py) returns, and the tool schemas'
    value kinds it decodes parameters by.
"""
from __future__ import annotations

import json
import math
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.api.documents import expand_documents, has_document


# ------------------------------------------------------------------------------------------------ template
class TemplateRequestError(jinja2.exceptions.TemplateError, ValueError):
    """The template refused the messages; a ValueError so the client gets a 400 with its message."""


class _Generation(Extension):
    """transformers' `{% generation %}` block (it marks the assistant's tokens for training masks): its body renders as
    it is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return nodes.CallBlock(self.call_method("_body"), [], [], body).set_lineno(lineno)

    def _body(self, caller):
        return caller()


class ChatTemplate:
    """The model's chat template, rendered with the Jinja settings of transformers' apply_chat_template."""

    @classmethod
    def from_file(cls, path: str | Path) -> "ChatTemplate":
        return cls(Path(path).read_text(encoding="utf-8"))

    def __init__(self, source: str):
        def raise_exception(message):
            raise TemplateRequestError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                            extensions=["jinja2.ext.loopcontrols", _Generation])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.source = source
        self.template = env.from_string(self.source)

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)


# ------------------------------------------------------------------------------------------------ requests
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        content = [content]
    elif not isinstance(content, list):
        raise ValueError("content must be a string, list, or object")
    out = []
    for part in content:
        if isinstance(part, dict) and part.get("type") in ("text", "input_text", None):
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ValueError("content text must be a string")
            out.append(text or "")
    return "".join(out)


IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")
VIDEO_OPTIONS = ("fps", "max_frames")         # a video part's own sampling, as vLLM takes them

# client spellings of a thinking level -> minimal, low, medium, high, max or none; a dialect says what its template takes
# for each (minimal is thinking off for a template with no such level: Service.thinking_kwargs)
EFFORT = {"none": None, "off": None, "minimal": "minimal", "disabled": None, "false": None, "no_think": None,
          "low": "low", "medium": "medium", "high": "high", "xhigh": "max", "max": "max", "maximum": "max"}


def effort_kwargs(value) -> dict:
    """A client's reasoning effort as template kwargs; unknown values are a 400."""
    if value is None or value == "":
        return {}
    if value is False:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key.isdigit() and 1 <= int(key) <= 100:   # the dialect takes a number or refuses it
        return {"reasoning_effort": int(key)}
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use none, low, medium, high or max")
    level = EFFORT[key]
    return {"enable_thinking": False} if level is None else {"reasoning_effort": level}


def budget_effort(tokens) -> dict:
    """A thinking budget in tokens (Anthropic's budget_tokens, llama.cpp's reasoning_budget) -> a level: up to 2048
    low, up to 8192 medium, else high."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n <= 2048 else "medium" if n <= 8192 else "high"}


def llama_budget(value) -> dict:
    """llama.cpp's reasoning_budget as template kwargs: 0 is thinking off, -1 (any negative) is unbounded, which
    asks for the model's highest effort, N > 0 is a token budget, and names a level as Anthropic's budget does.
    The token cap itself is the service's (Service.reasoning_budget)."""
    if value is None:
        return {}
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"reasoning_budget: expected a whole number (0 = off, -1 = unbounded), not {value!r}")
    if value == 0:
        return {"enable_thinking": False}
    return {"reasoning_effort": "max"} if value < 0 else budget_effort(value)


def preserve_kwargs(value) -> dict:
    """llama.cpp's chat_template_kwargs.preserve_reasoning: keep earlier turns' thinking in the prompt."""
    if value is None:
        return {}
    if not isinstance(value, bool):
        raise ValueError(f"preserve_reasoning: expected true or false, not {value!r}")
    return {"preserve_reasoning": value}


def _has_image(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + VIDEO_PARTS
                                             for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as a data: URL, http(s) URL or local path (OpenAI, Responses and Anthropic shapes)."""
    if part.get("type") == "image":
        src = part.get("source") if isinstance(part.get("source"), dict) else {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _video_source(part: dict) -> str:
    """A video part's source as a data: URL, http(s) URL or local path: OpenAI's video_url (a string or {"url"}),
    llama.cpp's input_video ({"url"} or {"data", "format"}), the Responses API's input_video with a video_url string,
    and the Anthropic-style video block (a "source" of type base64 or url, as an image block's)."""
    if part.get("type") == "video" and part.get("source") is not None:
        src = part.get("source")
        if isinstance(src, str):
            return src
        src = src if isinstance(src, dict) else {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("video_url")
    if url is None and isinstance(part.get("input_video"), dict):
        iv = part["input_video"]
        if iv.get("data"):
            return f"data:video/{iv.get('format') or 'mp4'};base64,{iv['data']}"
        url = iv.get("url")
    if isinstance(url, dict):
        url = url.get("url")
    return url if isinstance(url, str) else ""


def _video_item(part: dict) -> dict:
    """The template's video item: its source and the sampling the part asks for (on the part or in video_url)."""
    item = {"type": "video", "source": _video_source(part)}
    holders = [part] + [part[k] for k in ("video_url", "input_video") if isinstance(part.get(k), dict)]
    for key in VIDEO_OPTIONS:
        for h in holders:
            if h.get(key) is not None:
                item[key] = h[key]
                break
    return item


def _parts_of(content):
    """The one form of message and tool result content in every API: a string without images or videos, else its list
    of text, image and video items. Documents become their text and page images first."""
    if isinstance(content, dict):
        content = [content]
    elif content is not None and not isinstance(content, (str, list)):
        raise ValueError("content must be a string, list, or object")
    if has_document(content):
        content = expand_documents(content)
    if not _has_image(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in VIDEO_PARTS:
            items.append(_video_item(part))
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            text = part.get("text")
            if text is not None and not isinstance(text, str):
                raise ValueError("content text must be a string")
            items.append({"type": "text", "text": text or ""})
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the conversation in prompt order."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def media_of(messages) -> list[dict]:
    """The image and video items of the conversation in prompt order, each with the role of its message."""
    return [dict(item, role=m.get("role")) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") in ("image", "video")]


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """Turn system messages after the first into user messages in place; the template allows system only first,
    and merging would change the prompt start and lose the cache."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


def _object_list(value, name: str) -> list[dict]:
    """A list of objects from `value` (a double-encoded JSON string is decoded); None is empty, anything else a
    ValueError naming `name`."""
    if value is None:
        return []
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ValueError(f"{name} must be a list of objects (a string was sent that is not JSON)") from None
    if not isinstance(value, list) or not all(isinstance(m, dict) for m in value):
        raise ValueError(f"{name} must be a list of objects")
    return value


_TOOL_ORDERS: "OrderedDict[tuple, None]" = OrderedDict()   # orders of tool names seen, least recently used first
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict], name_of) -> list[dict]:
    """Put `tools` in the order their names were first seen, so a client that lists the same tools in another order
    keeps the prompt prefix (the template renders tools before the system prompt, so one swap re-reads the whole
    conversation). The closest remembered order that shares at least half the names decides: its tools keep its
    order and tools it lacks follow in the order sent, which moves the prefix back the least. A tool set with no such
    relative, a single tool, or duplicate names is left as sent. Based on Strata 1a62f6d."""
    if len(tools) < 2:
        return tools
    names = [name_of(t) for t in tools]
    have = set(names)
    if len(have) != len(names):
        return tools
    with _TOOL_ORDERS_LOCK:
        best, shared = None, 0
        for order in reversed(_TOOL_ORDERS):         # most recent first, so ties go to the newest
            n = len(have.intersection(order))
            if n > shared:
                best, shared = order, n
        if best is None or shared * 2 < len(names):
            result = tuple(names)
        else:
            known = set(best)
            result = tuple([n for n in best if n in have] + [n for n in names if n not in known])
        _TOOL_ORDERS.pop(result, None)
        _TOOL_ORDERS[result] = None
        while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
            _TOOL_ORDERS.popitem(last=False)
    if list(result) == names:
        return tools
    pos = {n: k for k, n in enumerate(result)}
    return sorted(tools, key=lambda t: pos[name_of(t)])


def _tool_list(value, wrapper: str | None) -> list[dict]:
    """A request's tools as named objects, in the OpenAI shape (`wrapper` "function") or Anthropic's (None);
    anything else is a ValueError, no value is no tools. A tool's schema ("parameters" / "input_schema") is an object
    when it is there: a string or a list would otherwise fail on the model's first call of that tool."""
    if not value:
        return []
    shape = ('{"type": "function", "function": {"name": ..., "parameters": {...}}}' if wrapper else
             '{"name": ..., "input_schema": {...}}')
    try:
        tools = _object_list(value, "tools")
    except ValueError:
        raise ValueError(f"tools must be a list of tool objects, each {shape}") from None
    key = "parameters" if wrapper else "input_schema"
    for i, t in enumerate(tools):
        fn = t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str) or not fn["name"]:
            raise ValueError(f"tools[{i}] has no name: each tool must be {shape}")
        schema = fn.get(key)
        if schema is not None and not isinstance(schema, dict):
            raise ValueError(f'tools[{i}] ({fn["name"]}): "{key}" must be an object (the JSON schema of its '
                             f"parameters), not {type(schema).__name__}")
    return stable_tool_order(tools, lambda t: (t.get(wrapper, t) if wrapper and t.get("type") == wrapper else t)["name"])


def _order_chat_tool_results(messages: list[dict]) -> None:
    """Restore a complete, unambiguous run of tool results to its assistant's call order."""
    i = 0
    while i < len(messages):
        if messages[i]["role"] != "tool":
            i += 1
            continue
        j = i + 1
        while j < len(messages) and messages[j]["role"] == "tool":
            j += 1
        prev = messages[i - 1] if i else {}
        calls = [c.get("_call_id") for c in prev.get("tool_calls") or []] if prev.get("role") == "assistant" else []
        results = [m.get("_call_id") for m in messages[i:j]]
        if len(calls) == len(results) and all(isinstance(cid, str) and cid for cid in calls + results):
            if len(set(calls)) == len(calls) and len(set(results)) == len(results) and set(calls) == set(results):
                rank = {cid: n for n, cid in enumerate(calls)}
                messages[i:j] = sorted(messages[i:j], key=lambda m: rank[m["_call_id"]])
        i = j
    for message in messages:
        message.pop("_call_id", None)
        for call in message.get("tool_calls") or []:
            call.pop("_call_id", None)


def _checked_tool_call(call: dict, label: str = "each tool call") -> dict:
    """Validate a tool call's function name and normalize non-dict arguments for Jinja templates."""
    fn = call["function"]
    name = fn.get("name")
    if not isinstance(name, str) or not name:
        raise ValueError(f"{label} must have a string name")
    args = fn.get("arguments")
    if args is None:
        args = {}
    elif not isinstance(args, dict):
        args = {"arguments": args}
    return {**call, "function": {"name": name, "arguments": args}}


def openai_to_messages(req: dict) -> tuple[list[dict], list[dict] | None, dict]:
    """OpenAI Chat Completions -> (template messages, template tools, template kwargs)."""
    messages = []
    for m in _object_list(req.get("messages"), "messages"):
        role = m.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("each message must have a string role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content"))}
        if role == "tool":
            out["_call_id"] = m.get("tool_call_id")
        rc = m.get("reasoning_content")
        if rc is not None:
            if not isinstance(rc, str):
                raise ValueError("reasoning_content must be a string")
            if rc:
                out["reasoning_content"] = rc
        if m.get("tool_calls"):
            calls = []
            for c in _object_list(m["tool_calls"], "tool_calls"):
                fn = c.get("function", c)
                if not isinstance(fn, dict):
                    raise ValueError("tool_calls must be a list of objects (each with a \"function\" object)")
                args = fn.get("arguments")
                if isinstance(args, str):               # the template needs a mapping
                    args = json.loads(args) if args.strip() else {}
                calls.append(_checked_tool_call(
                    {"function": {"name": fn.get("name"), "arguments": args}, "_call_id": c.get("id")},
                    "each tool call"))
            out["tool_calls"] = calls
        messages.append(out)
    _order_chat_tool_results(messages)
    tools = [t.get("function", t) if t.get("type") == "function" else t
             for t in _tool_list(req.get("tools"), "function")] or None
    # Thinking, strongest first: off from any field (enable_thinking false, an effort of none, reasoning_budget 0,
    # a "reasoning": {"enabled": false}), then chat_template_kwargs.reasoning_effort, "reasoning_effort" or
    # Responses-style "reasoning": {"effort": ...}, and last the level a reasoning_budget implies
    # (-1: the highest, N: as Anthropic's budget_tokens)
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    template_kw = req.get("chat_template_kwargs")
    if template_kw is None:
        template_kw = {}
    elif not isinstance(template_kw, dict):
        raise ValueError("chat_template_kwargs must be an object")
    kwargs = {**llama_budget(req.get("reasoning_budget")),
              **effort_kwargs(req.get("reasoning_effort") or reasoning.get("effort"))}
    if reasoning.get("enabled") is False:                 # the generic off switch; true is the route's default
        kwargs["enable_thinking"] = False
    if req.get("enable_thinking") is False:               # the top-level switch (vLLM, DashScope); true is the default
        kwargs["enable_thinking"] = False
    if "reasoning_effort" in template_kw:
        kwargs.update(effort_kwargs(template_kw["reasoning_effort"]))
    if "enable_thinking" in template_kw and not template_kw["enable_thinking"]:
        kwargs["enable_thinking"] = False
    if kwargs.get("enable_thinking") is False:
        kwargs = {"enable_thinking": False}
    kwargs.update(preserve_kwargs(template_kw.get("preserve_reasoning")))
    return _late_system_to_user(messages), tools, kwargs


BILLING_HEADER = "x-anthropic-billing-header:"


def pin_billing_stamp(system: str) -> str:
    """Pin Claude Code's per-request billing stamp to f's. The header at the start of its system prompt carries a
    `cch=` value that changes on every request and a `cc_version` 4th part that changes on every session; left alone
    they change the prompt ahead of the cached prefix. Only a header at the very start of the system text is
    touched, and only inside its first 160 characters."""
    if not system.startswith(BILLING_HEADER):
        return system
    s = list(system)
    cch = system.find("cch=", len(BILLING_HEADER))
    if 0 <= cch <= 160:
        v, end = cch + 4, system.find(";", cch + 4)
        if end > v and end - v <= 16:
            s[v:end] = "f" * (end - v)
    cv = system.find("cc_version=")
    if 0 <= cv <= 160:
        v, end = cv + len("cc_version="), system.find(";", cv)
        if v < end and end - v <= 64:
            parts = system[v:end].split(".")
            if len(parts) > 3:
                tail = v + len(".".join(parts[:3])) + 1
                s[tail:end] = "f" * (end - tail)
    return "".join(s)


def anthropic_to_messages(req: dict, think_unasked: bool = True) -> tuple[list[dict], list[dict] | None, dict]:
    """Anthropic Messages -> (template messages, tools, kwargs). `think_unasked`: a request that asks nothing about
    thinking gets the template default; False renders it without thinking."""
    messages = []
    system = req.get("system")
    if system:
        system = _parts_of(system)
        messages.append({"role": "system", "content": pin_billing_stamp(system) if isinstance(system, str) else system})
    for m in _object_list(req.get("messages"), "messages"):
        role = m.get("role")
        if not isinstance(role, str) or not role:
            raise ValueError("each message must have a string role")
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": role, "content": content})
            continue
        if content is None:
            content = []
        elif isinstance(content, dict):
            content = [content]
        elif not isinstance(content, list):
            raise ValueError("message content must be a string, list, or object")
        parts, reasoning, calls = [], [], []
        for block in content:
            if not isinstance(block, dict):
                raise ValueError("message content blocks must be objects")
            kind = block.get("type")
            if kind in ("text", "input_text", None) or kind in IMAGE_PARTS or kind in VIDEO_PARTS or kind == "document":
                parts.append(block)
            elif kind == "thinking":
                thought = block.get("thinking")
                if thought is not None and not isinstance(thought, str):
                    raise ValueError("thinking block must have a string thinking field")
                reasoning.append(thought or "")
            elif kind == "tool_use":
                calls.append({"function": {"name": block.get("name"), "arguments": block.get("input") or {}},
                              "_call_id": block.get("id")})
            elif kind == "tool_result":
                messages.append({"role": "tool", "content": _parts_of(block.get("content")),
                                 "_call_id": block.get("tool_use_id")})
        if parts or calls or reasoning:
            out = {"role": role, "content": _parts_of(parts)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = [_checked_tool_call(c, "tool_use block") for c in calls]
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description") or "", "parameters": t.get("input_schema") or {}}
             for t in _tool_list(req.get("tools"), None)] or None
    kwargs = {}
    # "thinking": {"type": "disabled" | "enabled", "budget_tokens"} and "output_config": {"effort"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs.update(effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    elif thinking is None and not (req.get("reasoning_budget_tokens") or req.get("thinking_budget_tokens")) and not think_unasked:
        # opt-in thinking: short helper calls that ask for none would otherwise spend their tokens thinking
        kwargs["enable_thinking"] = False
    _order_chat_tool_results(messages)
    return _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None


def tool_choice_of(tool_choice) -> tuple[str, str | None]:
    """A client's `tool_choice` in any API's shape -> ("auto" | "none" | "required" | "named", name).
    OpenAI: "auto" / "none" / "required", {"type": "function", "function": {"name": N}} or the flat
    {"type": "function", "name": N} (Responses, with an optional "namespace"); Anthropic: {"type": "auto" | "any" |
    "none"} and {"type": "tool", "name": N}.  A value it does not know is a ValueError."""
    if tool_choice is None:
        return "auto", None
    if isinstance(tool_choice, str):
        if tool_choice in ("auto", "none", "required"):
            return tool_choice, None
    elif isinstance(tool_choice, dict):
        kind = tool_choice.get("type")
        if kind in ("auto", "none"):
            return kind, None
        if kind in ("any", "required"):
            return "required", None
        if kind in ("function", "tool", "custom"):
            fn = tool_choice.get("function")
            name = (fn.get("name") if isinstance(fn, dict) else None) or tool_choice.get("name")
            if isinstance(name, str) and name:
                space = tool_choice.get("namespace")
                return "named", f"{space}.{name}" if isinstance(space, str) and space else name
            raise ValueError("tool_choice: a named choice needs the tool's name")
    raise ValueError(f"tool_choice: unsupported value {json.dumps(tool_choice)[:120]}; use auto, none, required "
                     "(Anthropic: any) or a named tool")


def forced_call(tool_choice, tools: list[dict] | None, opening) -> tuple[list[dict] | None, str | None]:
    """`tool_choice` -> (the tools to offer, the text that opens the call the reply must make or None).
    "none" offers no tools.  There is no grammar: the server writes the opening itself, so the model can only go on
    with a call.  "required" / Anthropic "any": any tool (the only one is named); a named tool: that one.  A forced
    choice with no tools, or naming a tool the request lacks, is a ValueError. `opening(name)` is the dialect's
    forced_opening."""
    kind, name = tool_choice_of(tool_choice)
    if kind == "none":
        return None, None
    if kind in ("auto", "none"):
        return tools, None
    names = [t.get("name") for t in tools or []]
    if kind == "required":
        if not names:
            raise ValueError("tool_choice: required needs at least one tool in the request")
        if len(names) == 1:
            name = names[0]
    elif name not in names:
        raise ValueError(f"tool_choice: the request has no tool named {name!r}")
    return tools, opening(name)


def _text_kinds(schema) -> tuple[bool, bool]:
    """(text, null) for a parameter schema: whether the grammar lets the model write it as raw text (an all-string
    enum, type "string", a type list naming "string", or an anyOf/oneOf/one-branch allOf of plain strings and null),
    and whether null is one of its types."""
    if not isinstance(schema, dict):
        return False, False
    enum = schema.get("enum")
    if isinstance(enum, list) and enum:
        return all(isinstance(v, str) for v in enum), False
    t = schema.get("type")
    if isinstance(t, str):
        return t == "string", t == "null"
    if isinstance(t, list):
        return "string" in t, "null" in t
    if t is not None or any(k in schema for k in ("enum", "const", "properties", "items")):
        return False, False
    union = [schema[k] for k in ("anyOf", "oneOf", "allOf") if isinstance(schema.get(k), list)]
    if len(union) != 1 or not union[0] or ("allOf" in schema and len(union[0]) != 1):
        return False, False
    text = null = False
    for b in union[0]:
        bt = b.get("type") if isinstance(b, dict) else None
        types = bt if isinstance(bt, list) else [bt]
        if (not types or any(x not in ("string", "null") for x in types)
                or any(k in b for k in ("enum", "const", "anyOf", "oneOf", "allOf", "properties", "items", "$ref"))):
            return False, False
        text = text or "string" in types
        null = null or "null" in types
    return text, null


def _finite(number: str) -> float:
    value = float(number)
    if not math.isfinite(value):
        raise ValueError(f"{number} is no JSON number")
    return value


# JSON as RFC 8259 has it: NaN, Infinity and a number past a double's range are errors
_STRICT_JSON = json.JSONDecoder(parse_float=_finite, parse_constant=_finite)


def _decode_param(value: str, schema) -> object:
    """A parameter's raw text as its declared value: kept as text when the schema allows a string (`null` is None only
    where null is a type), else JSON-decoded when it parses (text when it does not, or holds a number JSON cannot)."""
    text, null = _text_kinds(schema)
    if text:
        return None if null and value.strip() == "null" else value
    try:
        return _STRICT_JSON.decode(value)
    except ValueError:
        return value


def _deref(root: dict, schema):
    """Follows local $ref links ("#/a/b") to the schema they name; None if one does not resolve."""
    for _ in range(32):
        ref = schema.get("$ref") if isinstance(schema, dict) else None
        if not isinstance(ref, str):
            return schema
        if not ref.startswith("#/"):
            return None
        cur = root
        for part in ref[2:].split("/"):
            if isinstance(cur, dict):
                cur = cur.get(part)
            elif isinstance(cur, list) and part.isdigit() and int(part) < len(cur):
                cur = cur[int(part)]
            else:
                return None
        schema = cur
    return schema


def _union_variants(root: dict, schema, out: list, depth: int = 0) -> None:
    """The object variants of a oneOf/anyOf union, nested unions flattened."""
    schema = _deref(root, schema)
    if not isinstance(schema, dict) or depth > 8:
        return
    unions = [schema[k] for k in ("oneOf", "anyOf") if isinstance(schema.get(k), list)]
    for alts in unions:
        for alt in alts:
            _union_variants(root, alt, out, depth + 1)
    if not unions and isinstance(schema.get("properties"), dict):
        out.append(schema)


def _tool_properties(tool: dict | None) -> dict:
    """A tool's parameter schemas by name. Parameters sent as a union ({"properties": {}, "oneOf": [...]}) take the
    properties of every variant, string enums united, as the tool-call grammar does."""
    params = (tool or {}).get("parameters") or {}
    props = params.get("properties") if isinstance(params, dict) else None
    if props or not isinstance(params, dict):
        return props or {}
    variants = []
    for k in ("oneOf", "anyOf"):
        for alt in params.get(k) if isinstance(params.get(k), list) else []:
            _union_variants(params, alt, variants)
    merged = {}
    for v in variants:
        for name, prop in v["properties"].items():
            value = _deref(params, prop)
            value = value if value is not None else {}
            cur = merged.get(name)
            if cur is None:
                merged[name] = value
            elif cur == value:
                continue
            elif all(isinstance(s, dict) and isinstance(s.get("enum"), list)
                     and all(isinstance(e, str) for e in s["enum"]) for s in (cur, value)):
                merged[name] = dict(cur, enum=cur["enum"] + [e for e in value["enum"] if e not in cur["enum"]])
            elif isinstance(cur, dict) and list(cur) == ["anyOf"]:
                merged[name] = {"anyOf": cur["anyOf"] + ([value] if value not in cur["anyOf"] else [])}
            else:
                merged[name] = {"anyOf": [cur, value]}
    return merged
