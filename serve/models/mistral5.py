"""The Mistral 5 dialect: prompts as the release's v15 instruct tokenizer writes them (mistral_common has no Jinja
template), `[THINK]` reasoning the model opens itself, and calls written `[TOOL_CALLS]NAME[ARGS]{json}`.

A conversation renders as

    <s>[SYSTEM_PROMPT]S[/SYSTEM_PROMPT][AVAILABLE_TOOLS][tools json][/AVAILABLE_TOOLS]
    [MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]user[/INST][THINK]T[/THINK]answer</s>
    [INST]user[/INST][TOOL_CALLS]f[ARGS]{"a": 1}</s>[TOOL_RESULTS]result[/TOOL_RESULTS]

the tools and the settings ahead of the first user turn (the settings name a JSON response format's schema too).
Consecutive user or assistant messages are one turn, their texts joined by a blank line, as the instruct request
normalizer joins them. Control-token text inside a message is text: the template hands back its spans. A picture in a
user turn or a tool result is one `[IMG]` the server expands to the engine's rows (the engine hands back the whole
block, its breaks and its end included); a user turn's single picture after its text goes first, as the instruct
tokenizer puts it. The release takes no picture in an assistant turn.
"""
from __future__ import annotations

import json

from serve import frontend
from serve.frontend import Event, ToolCall
from serve.models import Dialect

BOS, EOS = "<s>", "</s>"
INST, INST_END = "[INST]", "[/INST]"
SYSTEM, SYSTEM_END = "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"
TOOLS, TOOLS_END = "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]"
RESULTS, RESULTS_END = "[TOOL_RESULTS]", "[/TOOL_RESULTS]"
SETTINGS, SETTINGS_END = "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]"
THINK, THINK_END = "[THINK]", "[/THINK]"
CALL, ARGS = "[TOOL_CALLS]", "[ARGS]"
IMAGE = "[IMG]"
EFFORTS = ("low", "high", "max")      # the settings' reasoning_effort values; `high` is the release's default
HOLD = (THINK, THINK_END, CALL, ARGS, EOS)


def _hold_back(text: str, tags: tuple) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of one of `tags`: what a streaming parser holds
    back until it knows whether a tag follows."""
    best = 0
    for t in tags:
        for n in range(min(len(t) - 1, len(text)), best, -1):
            if text.endswith(t[:n]):
                best = n
                break
    return best


def _text(content) -> list:
    """A message's content as its pieces: text strings and None for each picture."""
    if content is None:
        return []
    if isinstance(content, str):
        return [str(content)] if content else []
    out: list = []
    for part in content:
        if part.get("type") == "image":
            out.append(None)
        elif part.get("text"):
            if out and isinstance(out[-1], str):
                out[-1] += part["text"]           # text parts join, as the instruct tokenizer reads them
            else:
                out.append(part["text"])
    return out


def _join(contents: list) -> list:
    """Consecutive messages' pieces as one turn's: texts within a message joined as they are, a message's first text
    after the last one's joined by a blank line; a picture (None) or a thought (a tuple) keeps its place and starts the
    next text afresh."""
    out: list = []
    cur: list[str] = []
    for pieces in contents:
        new_message = bool(cur)
        for p in pieces:
            if isinstance(p, str):
                if not p:
                    continue
                cur.append(("\n\n" if cur and new_message else "") + p)
                new_message = False
            else:
                if cur:
                    out.append("".join(cur))
                    cur = []
                out.append(p)
    if cur:
        out.append("".join(cur))
    return out


def _tool(t: dict) -> dict:
    return {"type": "function", "function": {"name": t.get("name", ""), "description": t.get("description", ""),
                                             "parameters": t.get("parameters", {})}}


def _arguments(a):
    if isinstance(a, str):
        try:
            return json.loads(a)
        except ValueError:
            return a
    return a


class Mistral5Template:
    """Renders messages as the v15 instruct tokenizer encodes them. `reasoning_effort` is low, high or max; thinking
    off renders as low, the least the release knows (it has no switch)."""

    source = "mistral5 encoder (serve/models/mistral5.py)"

    def render(self, messages, tools=None, **kwargs):
        return self.render_spans(messages, tools, **kwargs)[0]

    def render_spans(self, messages, tools=None, add_generation_prompt=True, enable_thinking=None, reasoning_effort=None,
                     preserve_thinking=True, json_schema=None, **_) -> tuple[str, list, list]:
        effort = "low" if enable_thinking is False else (reasoning_effort or "high")
        if effort not in EFFORTS:
            raise frontend.TemplateRequestError(f"reasoning_effort {effort!r}: use one of {', '.join(EFFORTS)}")
        settings = {"reasoning_effort": effort} if json_schema is None else {"json_schema": json_schema,
                                                                             "reasoning_effort": effort}
        segs: list[tuple[str, bool]] = [(BOS, True)]       # (text, special): special text is the template's own

        def ctl(t):
            segs.append((t, True))

        def data(t):
            if t:
                segs.append((t, False))
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        last_user = users[-1] if users else -1
        head_done = False
        i = 0
        while i < len(messages):
            role = messages[i].get("role")
            j = i + 1
            if role in ("user", "assistant"):
                while j < len(messages) and messages[j].get("role") == role:
                    j += 1
            run = messages[i:j]
            if role == "system":
                ctl(SYSTEM)
                for p in _text(run[0].get("content")):
                    data(p or "")
                ctl(SYSTEM_END)
            elif role == "user":
                if not head_done:
                    if tools:
                        ctl(TOOLS)
                        data(json.dumps([_tool(t) for t in tools], ensure_ascii=False))
                        ctl(TOOLS_END)
                    ctl(SETTINGS)
                    data(json.dumps(settings, ensure_ascii=False))
                    ctl(SETTINGS_END)
                    head_done = True
                pieces = _join([_text(m.get("content")) for m in run])
                if len(pieces) >= 2 and pieces[-1] is None and all(isinstance(p, str) for p in pieces[:-1]):
                    pieces = [None, *pieces[:-1]]
                ctl(INST)
                for p in pieces:
                    if p is None:
                        ctl(IMAGE)
                    else:
                        data(p)
                ctl(INST_END)
            elif role == "assistant":
                contents = []
                for n, m in enumerate(run, start=i):
                    parts = _text(m.get("content"))
                    if None in parts:
                        raise frontend.TemplateRequestError("Mistral 5 reads pictures in user turns and tool results, "
                                                            "not in assistant turns")
                    rc = m.get("reasoning_content")
                    contents.append(([("think", rc)] if rc and (preserve_thinking is not False or n > last_user) else [])
                                    + parts)
                pieces = _join(contents)
                if len(pieces) == 1 and isinstance(pieces[0], str):
                    pieces = [pieces[0].rstrip(" ")]      # a plain-text reply loses its trailing spaces
                for p in pieces:
                    if isinstance(p, tuple):
                        ctl(THINK)
                        data(p[1])
                        ctl(THINK_END)
                    else:
                        data(p)
                for m in run:
                    for c in m.get("tool_calls") or []:
                        f = c.get("function", c)
                        ctl(CALL)
                        data(f.get("name", ""))
                        ctl(ARGS)
                        data(json.dumps(_arguments(f.get("arguments", {})), ensure_ascii=False))
                ctl(EOS)
            elif role == "tool":
                ctl(RESULTS)
                for p in _text(run[0].get("content")):
                    if p is None:
                        ctl(IMAGE)
                    else:
                        data(p)
                ctl(RESULTS_END)
            else:
                raise frontend.TemplateRequestError(f"unknown role {role!r}")
            i = j
        texts, plain, cuts, at = [], [], [], 0
        for text, special in segs:
            if not special:
                plain.append((at, at + len(text)))
            texts.append(text)
            at += len(text)
            cuts.append(at)
        return "".join(texts), plain, cuts[:-1]


class Mistral5Parser:
    """Incremental parser of the model's text. `state` is "reasoning", "content" or "call". The model opens its thinking
    with [THINK] and closes it with [/THINK]; a call is [TOOL_CALLS]NAME[ARGS] then its arguments as one JSON object.
    Text that may still grow into a marker is held back.

    A call's arguments are read as JSON as they come: a marker inside a string is the arguments' text, and the call
    ends where its object closes. A call is reported (tool_start, then its arguments in tool_args pieces) only once its
    arguments open with `{`, and its tool_call follows only when they parse. Arguments that do not open an object are
    text; a reported call whose arguments do not parse, or never close, ends without a tool_call, as a cut-off one
    does, and without streaming it is text."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = True):
        self.state = "content"
        self.buf = ""
        self.stream_tools = stream_tools
        self.lead = True                  # nothing of the answer written yet: leading newlines are format
        self._new_call()

    def _new_call(self) -> None:
        self.call: ToolCall | None = None
        self.name_done = False
        self.after = False                # a call just ended: the blank between it and what follows is format
        self._args: list[str] = []
        self._open = False                # the arguments' `{` came (the call is reported when streaming)
        self._depth = 0
        self._in_str = self._esc = False

    def _emit(self, out: list, kind: str, text: str) -> None:
        if not text:
            return
        if kind == "content" and self.lead:
            text = text.lstrip("\n")
            if not text:
                return
            self.lead = False
        out.append(Event(kind, text))

    def _as_text(self, out: list, rest: str = "") -> None:
        """The call so far is text: as content unless it was reported, which then ends without a tool_call."""
        if not (self._open and self.stream_tools):
            self._emit(out, "content", CALL + self.call.name + ARGS + "".join(self._args) + rest)
        self._new_call()
        self.state = "content"

    def _close(self, out: list) -> None:
        raw = "".join(self._args)
        try:
            args = json.loads(raw)
        except ValueError:
            args = None
        if not isinstance(args, dict):
            self._as_text(out)
            self.after = True
            return
        out.append(Event("tool_call", call=ToolCall(name=self.call.name, arguments=args, id=self.call.id)))
        self._new_call()
        self.state, self.after = "content", True

    def _scan_args(self, out: list, final: bool) -> bool:
        """Advance the arguments through self.buf; True when the call ended."""
        buf, i, n = self.buf, 0, len(self.buf)
        if not self._open:
            while i < n and buf[i].isspace():
                i += 1
            if i == n:
                if final:
                    self.buf = ""
                    self._as_text(out, buf)
                    return True
                return False
            if buf[i] != "{":
                self.buf = ""
                self._as_text(out, buf)
                return True
            self._open = True
            buf, i, n = buf[i:], 0, n - i
            if self.stream_tools:
                out.append(Event("tool_start", call=self.call))
        end, broke = -1, False
        while i < n:
            c = buf[i]
            if self._in_str:
                if self._esc:
                    self._esc = False
                elif c == "\\":
                    self._esc = True
                elif c == '"':
                    self._in_str = False
            elif c == "[" and CALL.startswith(buf[i:i + len(CALL)]):
                if buf.startswith(CALL, i):
                    broke = True          # the next call before this one's object closed
                    break
                if not final:
                    break                 # a marker may be arriving: wait
            elif c == '"':
                self._in_str = True
            elif c in "{[":
                self._depth += 1
            elif c in "}]":
                self._depth -= 1
                if self._depth <= 0:
                    end = i + 1
                    break
            i += 1
        piece = buf[:end if end >= 0 else i]
        if piece:
            self._args.append(piece)
            if self.stream_tools:
                out.append(Event("tool_args", piece, call=self.call))
        self.buf = buf[len(piece):]
        if end >= 0:
            self._close(out)
            return True
        if broke or final:
            self._as_text(out)
            return True
        return False

    def _step(self, out: list, final: bool = False) -> bool:
        buf = self.buf
        if not buf:
            return False
        if self.state == "reasoning":
            end = buf.find(THINK_END)
            if end >= 0:
                self._emit(out, "reasoning", buf[:end])
                self.buf, self.state = buf[end + len(THINK_END):], "content"
                return True
            keep = 0 if final else _hold_back(buf, HOLD)
            self._emit(out, "reasoning", buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        if self.state == "content":
            if self.after:                # the blank after a call, unless text follows it
                rest = buf.lstrip()
                if not rest:
                    if final:
                        self.buf = ""
                    return False
                self.after = False
                if not rest.startswith(CALL) and not (CALL.startswith(rest) and not final):
                    rest = buf
                self.buf = buf = rest
            think, call = buf.find(THINK), buf.find(CALL)
            if think >= 0 and (call < 0 or think < call):
                self._emit(out, "content", buf[:think])
                self.buf, self.state = buf[think + len(THINK):], "reasoning"
                return True
            if call >= 0:
                self._emit(out, "content", buf[:call].rstrip("\n") if self.lead else buf[:call])
                self.buf, self.state = buf[call + len(CALL):], "call"
                return True
            keep = 0 if final else _hold_back(buf, HOLD)
            self._emit(out, "content", buf[:len(buf) - keep])
            self.buf = buf[len(buf) - keep:]
            return False
        # a call: its name up to [ARGS], then its arguments' object
        if not self.name_done:
            at = buf.find(ARGS)
            if at < 0:
                if final:
                    self._emit(out, "content", CALL + buf)
                    self.buf, self.state = "", "content"
                return False
            self.call = ToolCall(buf[:at].strip(), {})
            self.name_done = True
            self.buf = buf[at + len(ARGS):]
            return True
        return self._scan_args(out, final)

    def feed(self, delta: str) -> list:
        self.buf += delta
        out: list = []
        while self._step(out):
            pass
        return out

    def finish(self) -> list:
        out: list = []
        while self._step(out, final=True):
            pass
        if self.state == "call" and self.name_done:
            self._scan_args(out, True)    # no arguments came at all
        elif self.state == "call":
            self._emit(out, "content", CALL + self.buf)
        self.buf, self.state = "", "content"
        return out


class Mistral5(Dialect):
    name = "mistral5"
    uses_template_source = False
    stop_texts = (EOS,)
    reasoning_close = THINK_END
    reasoning_ban = THINK
    call_newlines = 0
    image_pad = IMAGE
    image_start = ""                  # every [IMG] the template writes is a picture: the server expands it to its rows
    in_engine_vision = True
    none_effort = True                # thinking off renders as the lowest level, and the model still opens its block
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def effort_level(self, level):
        """The frontend's level as the settings name it: low, high (also medium, the release's default) and max."""
        if isinstance(level, int):
            raise ValueError(f"unknown reasoning effort {level!r}: use none, low, medium, high or max")
        return {"minimal": "low", "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max"}.get(level, level)

    def format_kwargs(self, response_format):
        """The settings' json_schema: a json_schema format's schema as given, json_object as any object (the release's
        settings builder also allows an array, but the grammar holds json_object to an object, and the prompt names
        what it holds); plain text names none."""
        kind = (response_format or {}).get("type")
        if kind == "json_object":
            return {"json_schema": {"type": "object"}}
        if kind == "json_schema":
            return {"json_schema": response_format["json_schema"]["schema"]}
        return {}

    def template(self, source):
        return Mistral5Template()

    def parser(self, thinking, tools, stream_tools=True):
        return Mistral5Parser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    # the template hands back the spans of message text itself (render_spans): nothing to mark
    def literal_tags(self, controls):
        return {}

    def mark_literals(self, messages, tools, tags):
        return messages, tools, False

    def unmark_literals(self, prompt, tags):
        return prompt, []

    def forced_opening(self, name):
        return CALL + (f"{name}{ARGS}" if name else "")
