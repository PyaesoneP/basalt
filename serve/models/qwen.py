"""The Qwen dialect, every Qwen model's (Flash-Next and Qwen4-35B-A3B): the model's Jinja chat template, the literal
tags kept as text inside messages, and the output's `<think>` reasoning and `<tool_call><function=NAME><parameter=P>...`
calls, parsed as they stream without ever emitting a partial tag."""
from __future__ import annotations

import functools
import json
import re

from serve.frontend import ChatTemplate, Event, ToolCall, _decode_param, _text_kinds, _tool_properties
from serve.models import Dialect
from serve.util.text import IM_END


# ------------------------------------------------------------------------------------------------ literal tags

# Literal think and vision tags in message text must stay plain text, but the tokenizer would turn them into
# special tokens. Before rendering they are swapped for these private-use marks and encoded as ordinary text.
THINK_TAGS = {"<think>": "\U000F0E01", "</think>": "\U000F0E02"}
# vision markers are special only where the template writes them for an image item
VISION_TAGS = {"<|vision_start|>": "\U000F0E03", "<|image_pad|>": "\U000F0E04", "<|vision_end|>": "\U000F0E05",
               "<|video_pad|>": "\U000F0E06"}
# The tool-call tags are special tokens the tokenizer matches in any text; a quoted one would hand the model the real
# marker. An assistant message keeps its own, since a client replaying raw call text sends the tokens the model wrote.
TOOL_LITERAL_TAGS = {"</tool_call>": "\U000F0E07", "<tool_call>": "\U000F0E08", "<tool_response>": "\U000F0E09",
                     "</tool_response>": "\U000F0E0A"}
LITERAL_TAGS = {**THINK_TAGS, **VISION_TAGS, **TOOL_LITERAL_TAGS}
CONTROL_MARK0 = 0xF0E10      # control-token marks start here


def literal_tags(controls) -> dict[str, str]:
    """LITERAL_TAGS plus a mark for each control token's text in `controls`, longest first like the tokenizer."""
    tags = {**LITERAL_TAGS, **{c: chr(CONTROL_MARK0 + k) for k, c in enumerate(c for c in controls
                                                                                if c not in LITERAL_TAGS)}}
    return dict(sorted(tags.items(), key=lambda t: -len(t[0])))


def _common_prefix(words: list[str]) -> str:
    prefix = words[0]
    for w in words[1:]:
        while prefix and not w.startswith(prefix):
            prefix = prefix[:-1]
        if not prefix:
            break
    return prefix


def _trie_regex(words: list[str]) -> re.Pattern[str]:
    """Compile a prefix-factored regex matching any non-empty literal in `words`."""
    trie: dict = {}
    for w in words:
        cur = trie
        for ch in w:
            cur = cur.setdefault(ch, {})
        cur[""] = None

    def emit(node: dict) -> str:
        if "" in node and len(node) == 1:
            return ""
        alts = []
        for ch, sub in node.items():
            if ch == "":
                continue
            s = ch
            while len(sub) == 1 and "" not in sub:
                c2, sub = next(iter(sub.items()))
                s += c2
            alts.append(re.escape(s) + emit(sub))
        if "" in node:
            return "(?:" + "|".join(alts) + ")?"
        return alts[0] if len(alts) == 1 else "(?:" + "|".join(alts) + ")"

    return re.compile(emit(trie))


def _can_single_pass(items: tuple[tuple[str, str], ...]) -> bool:
    """True when single-pass regex substitution is guaranteed identical to sequential str.replace for `items`."""
    tags = [t for t, _ in items]
    marks = [m for _, m in items]
    if any(not t for t in tags) or any(not m for m in marks):
        return False
    tag_chars = set("".join(tags))
    if any(ch in tag_chars for m in marks for ch in m):
        return False
    # Check whether any tag is a proper substring of another tag.
    tag_set = set(tags)
    lens = sorted({len(t) for t in tags})
    for t in tags:
        lt = len(t)
        for l in lens:
            if l >= lt:
                break
            for p in range(lt - l + 1):
                if t[p:p + l] in tag_set:
                    return False
    # Check whether a non-empty proper suffix of one tag equals a proper prefix of a different tag.
    prefixes: dict[str, int] = {}
    for idx, t in enumerate(tags):
        for k in range(1, len(t)):
            p = t[:k]
            prefixes[p] = idx if p not in prefixes else -1
    for idx, t in enumerate(tags):
        lt = len(t)
        for k in range(1, lt):
            owner = prefixes.get(t[k:])
            if owner is not None and owner != idx:
                return False
    return True


def _chars_regex(chars: list[str]) -> re.Pattern[str]:
    """Build a compact character-class regex with contiguous codepoint ranges for single-char marks."""
    ords = sorted(ord(c) for c in chars)
    parts: list[str] = []
    i = 0
    n = len(ords)
    while i < n:
        lo = hi = ords[i]
        while i + 1 < n and ords[i + 1] == hi + 1:
            i += 1
            hi = ords[i]
        if hi >= lo + 2:
            parts.append(f"{re.escape(chr(lo))}-{re.escape(chr(hi))}")
        elif hi == lo + 1:
            parts.append(re.escape(chr(lo)) + re.escape(chr(hi)))
        else:
            parts.append(re.escape(chr(lo)))
        i += 1
    return re.compile("[" + "".join(parts) + "]")


@functools.lru_cache(maxsize=64)
def _tag_matcher(items: tuple[tuple[str, str], ...]):
    if not items:
        return None, "", True
    tags = [t for t, _ in items]
    if any(not t for t in tags):
        return re.compile("|".join(re.escape(t) for t in tags)), "", False
    return _trie_regex(tags), _common_prefix(tags), _can_single_pass(items)


@functools.lru_cache(maxsize=64)
def _unmark_matcher(items: tuple[tuple[str, str], ...]):
    marks = {v: k for k, v in items}
    if not marks:
        return marks, None, False
    keys = list(marks)
    if all(len(m) == 1 for m in keys):
        return marks, _chars_regex(keys), all(ord(m) > 127 for m in keys)
    return marks, re.compile("|".join(map(re.escape, keys))), all(not m.isascii() for m in keys)


_LITERAL_MATCHER = _tag_matcher(tuple(LITERAL_TAGS.items()))
_LITERAL_UNMARK = _unmark_matcher(tuple(LITERAL_TAGS.items()))


def _matcher_for(tags: dict[str, str]):
    return _LITERAL_MATCHER if tags is LITERAL_TAGS else _tag_matcher(tuple(tags.items()))


def _mark_with(text: str, tags: dict[str, str], pat, prefix: str, single_pass: bool) -> str:
    if pat is None or (prefix and prefix not in text):
        return text
    if single_pass:
        return pat.sub(lambda m: tags[m.group(0)], text)
    if pat.search(text) is None:
        return text
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark(text: str, tags: dict[str, str] = LITERAL_TAGS) -> str:
    pat, prefix, single_pass = _matcher_for(tags)
    return _mark_with(text, tags, pat, prefix, single_pass)


def _mark_deep_with(v, tags: dict[str, str], pat, prefix: str, single_pass: bool):
    if isinstance(v, str):
        return _mark_with(v, tags, pat, prefix, single_pass)
    if isinstance(v, dict):
        return {k: x if _is_source(v, k) else _mark_deep_with(x, tags, pat, prefix, single_pass) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep_with(x, tags, pat, prefix, single_pass) for x in v]
    return v


def _is_source(item: dict, key: str) -> bool:
    """An image or video item's source (a path, URL or base64 data URL) never reaches the prompt as text, so it is
    neither scanned nor marked."""
    return key == "source" and item.get("type") in ("image", "video")


def _has_tag_with(v, pat, prefix: str) -> bool:
    if isinstance(v, str):
        return (not prefix or prefix in v) and pat.search(v) is not None
    if isinstance(v, dict):
        return any(_has_tag_with(x, pat, prefix) for k, x in v.items() if not _is_source(v, k))
    if isinstance(v, list):
        return any(_has_tag_with(x, pat, prefix) for x in v)
    return False


_TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE = "<tool_response>", "</tool_response>"


def _keep_tool_result_wrap(content, tags: dict[str, str], matcher=None):
    """A user message whose whole text is <tool_response>...</tool_response> (a client that formats a tool result the way
    the template does) keeps that outer pair as the markers, since the template tells such a turn from a question by
    exactly that pair; only the text inside is marked. None: not such a message."""
    o, c = _TOOL_RESULT_OPEN, _TOOL_RESULT_CLOSE
    pat, prefix, single_pass = matcher if matcher is not None else _matcher_for(tags)

    def wrapped(text: str) -> bool:
        body = text.strip()
        return len(body) >= len(o) + len(c) and body.startswith(o) and body.endswith(c)

    def wrap(text: str, first: bool, last: bool) -> str:
        i = text.index(o) + len(o) if first else 0
        j = text.rindex(c) if last else len(text)
        head = _mark_with(text[:i - len(o)], tags, pat, prefix, single_pass) + o if first else ""
        tail = c + _mark_with(text[j + len(c):], tags, pat, prefix, single_pass) if last else ""
        return head + _mark_with(text[i:j], tags, pat, prefix, single_pass) + tail

    if isinstance(content, str):
        return wrap(content, True, True) if wrapped(content) else None
    if not (isinstance(content, list) and content and all(
            isinstance(x, dict) and (isinstance(x.get("text"), str) or x.get("type") == "image") for x in content)):
        return None
    texts = [x.get("text", "") for x in content]
    if not wrapped("".join(texts)) or not (texts[0].lstrip().startswith(o) and texts[-1].rstrip().endswith(c)):
        return None          # the pair is split inside a part: mark it all
    if len(content) == 1:
        return [{**content[0], "text": wrap(texts[0], True, True)}]
    return ([{**content[0], "text": wrap(texts[0], True, False)}] +
            [_mark_deep_with(x, tags, pat, prefix, single_pass) for x in content[1:-1]] +
            [{**content[-1], "text": wrap(texts[-1], False, True)}])


def mark_think_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str] = LITERAL_TAGS):
    """(messages, tools, changed) with literal tags in their text swapped for `tags`' marks; unchanged objects come
    back when there are none. An assistant message opening with a whole <think>...</think> block keeps it."""
    tags_m = _matcher_for(tags)
    pat, prefix, single_pass = tags_m
    if pat is None or (not _has_tag_with(messages, pat, prefix) and not _has_tag_with(tools, pat, prefix)):
        return messages, tools, False
    out = []
    own = {t: v for t, v in tags.items() if t not in TOOL_LITERAL_TAGS}     # what an assistant message keeps as written
    own_m = None
    for m in messages:
        m = dict(m)
        content = m.get("content")
        if m.get("role") == "assistant":
            if own_m is None:
                own_m = _matcher_for(own)
            mine, m_pat, m_pref, m_sp = own, *own_m
        else:
            mine, m_pat, m_pref, m_sp = tags, pat, prefix, single_pass
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep_with(v, mine, m_pat, m_pref, m_sp)
        if m.get("role") == "user":
            kept = _keep_tool_result_wrap(content, tags, tags_m)
            if kept is not None:
                m["content"] = kept
        if m.get("role") == "assistant" and isinstance(content, str) and content.lstrip().startswith("<think>") \
                and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = (content[:i] + _mark_with(content[i:j], own, m_pat, m_pref, m_sp) + "</think>" +
                            _mark_with(content[j + len("</think>"):], own, m_pat, m_pref, m_sp))
        out.append(m)
    return out, _mark_deep_with(tools, tags, pat, prefix, single_pass), True


def unmark_think_literals(prompt: str, tags: dict[str, str] = LITERAL_TAGS) -> tuple[str, list[tuple[int, int]]]:
    """The prompt with marks restored to tag text, and those tags' (start, end) spans to encode as plain text."""
    marks, mark_re, all_non_ascii = _LITERAL_UNMARK if tags is LITERAL_TAGS else _unmark_matcher(tuple(tags.items()))
    if mark_re is None or (all_non_ascii and prompt.isascii()):
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in mark_re.finditer(prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans


THINK_END = "</think>"
# How far back the quote of an escaped mention ("`\n</think>\n\n`") can sit from the tag.
THINK_QUOTE_WINDOW = 4
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"


PARAM_END = "</parameter>"
FUNC_END = "</function>"
PARAM_START = "<parameter="
FUNC_START = "<function="
_QUOTED_OPEN = re.compile(r"<function=[^<>\s]+>\s*(?:<parameter=|</function>)")


def _full_close_end(text: str, at: int) -> int:
    """For the `</parameter>` at `at`: the index just past the `</function>` and `</tool_call>` that follow it
    (whitespace between), or -1 when the three are not all there."""
    s = text[at + len(PARAM_END):].lstrip()
    if not s.startswith(FUNC_END):
        return -1
    s = s[len(FUNC_END):].lstrip()
    return len(text) - len(s) + len(CALL_END) if s.startswith(CALL_END) else -1


def _closes_again(rest: str, final: bool) -> bool | None:
    """The output after a whole `</parameter></function></tool_call>`: True when it reaches another whole close
    before any `<tool_call>` opens. The first close was then text inside the value: a string that holds the three
    tags on their own lines, whose real end comes later. False for a real end (output that ends, prose that never
    closes, a next call that opens first); None while the output so far cannot tell."""
    if not rest.strip():
        return False if final else None
    opener = rest.find(CALL_START)
    at = rest.find(PARAM_END)
    while at >= 0 and (opener < 0 or at < opener):
        if _full_close_end(rest, at) >= 0:
            return True
        at = rest.find(PARAM_END, at + 1)
    return False if final or opener >= 0 else None


def _param_end_info(text: str, final: bool = False, name: str | None = None) -> tuple[int, bool]:
    """Like param_end, also returning whether a -2 result can only resolve on a future tag (<tool_call>,
    </tool_call>, or </parameter>) or final=True."""
    at = text.find(PARAM_END)
    fallback = -1
    while at >= 0:
        after = text[at + len(PARAM_END):].lstrip()
        candidate = -1
        wait_tags = False
        if after.startswith(PARAM_START):
            gt = after.find(">")
            if gt < 0:
                candidate = at if final else -2
            elif name is None or after[len(PARAM_START):gt].strip() != name:
                candidate = at
        elif after.startswith(FUNC_END):
            end = _full_close_end(text, at)
            if end >= 0:
                again = _closes_again(text[end:], final)
                if again is None:
                    candidate = -2
                    wait_tags = True
                else:
                    candidate = -1 if again else at
            else:
                tail = after[len(FUNC_END):].lstrip()
                # the </tool_call> may still be arriving: what follows it decides
                candidate = -2 if not final and (not tail or CALL_END.startswith(tail)) else at
        elif not after or PARAM_START.startswith(after) or FUNC_END.startswith(after):
            candidate = at if final else -2
        if candidate != -1:
            if len(_QUOTED_OPEN.findall(text, 0, at)) <= text.count(FUNC_END, 0, at):
                return candidate, wait_tags
            if fallback < 0:
                fallback = at
        at = text.find(PARAM_END, at + 1)
    # An unclosed quoted function must not hide the enclosing call at end of output.
    if final:
        return fallback, False
    return (-2, True) if fallback >= 0 else (-1, False)


def param_end(text: str, final: bool = False, name: str | None = None) -> int:
    """Find a structural parameter close, keeping quoted calls, a reopened parameter and a quoted whole call close
    inside its value. -1: none yet; -2: candidate awaiting more output. `final` falls back to the plain structural
    close."""
    return _param_end_info(text, final=final, name=name)[0]


def call_end(text: str, final: bool = False) -> int:
    """Where a call body ends: the `</tool_call>` after its own `</function>` (found via param_end); -1: incomplete.
    A body not in the call format ends at the first `</tool_call>`."""
    s = text.lstrip()
    pos = len(text) - len(s)
    if not s.startswith("<function="):
        return text.find(CALL_END) if not "<function=".startswith(s) else -1
    gt = text.find(">", pos)
    if gt < 0:
        return -1
    pos = gt + 1
    while True:
        rest = text[pos:]
        s = rest.lstrip()
        pos += len(rest) - len(s)
        if s.startswith("<parameter="):
            gt = text.find(">", pos)
            if gt < 0:
                return -1
            end = param_end(text[gt + 1:], final=final, name=text[pos:gt].split("=", 1)[1].strip())
            if end < 0:
                return -1
            pos = gt + 1 + end + len(PARAM_END)
        elif s.startswith(FUNC_END):
            rest = text[pos + len(FUNC_END):]
            s = rest.lstrip()
            if s.startswith(CALL_END):
                return pos + len(FUNC_END) + len(rest) - len(s)
            return -1 if CALL_END.startswith(s) else text.find(CALL_END, pos)
        elif not s or "<parameter=".startswith(s) or FUNC_END.startswith(s):
            return -1
        else:
            return text.find(CALL_END, pos)


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """`<function=NAME>...</function>` -> ToolCall. Values are JSON-decoded when the schema says non-string
    (without a schema: when they parse as JSON objects, arrays, numbers or booleans)."""
    body = body.strip()
    if not body.startswith("<function=") or ">" not in body:
        raise ValueError("malformed tool call: " + body[:80])
    name = body[len("<function="):body.index(">")]
    rest = body[body.index(">") + 1:]
    props = _tool_properties(schema)
    args = {}
    while "<parameter=" in rest:
        rest = rest[rest.index("<parameter=") + len("<parameter="):]
        pname = rest[:rest.index(">")]
        rest = rest[rest.index(">") + 1:]
        prop = props.get(pname)
        keep_reopen = prop is None or _text_kinds(prop)[0]
        # the body stops before its </tool_call>: put it back, so a quoted whole close inside a value is told from
        # the real one the same way as in the output; non-string schema types cannot contain a reopened tag, so a
        # repeated <parameter=X> ends the first one instead of merging them into a string (#523)
        end = param_end(rest + "\n" + CALL_END, final=True, name=pname.strip() if keep_reopen else None)
        end = end if end < len(rest) else -1
        value = rest[:end] if end >= 0 else rest
        rest = rest[end + len(PARAM_END):] if end >= 0 else ""
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        args[pname] = _decode_param(value, props.get(pname))
    return ToolCall(name=name, arguments=args)


@functools.lru_cache(maxsize=64)
def _hold_prefixes(tags: tuple[str, ...]) -> dict[str, tuple[str, ...]]:
    """Proper non-empty prefixes of `tags`, grouped by their last character and ordered longest first."""
    buckets: dict[str, set[str]] = {}
    for tag in tags:
        for n in range(1, len(tag)):
            p = tag[:n]
            buckets.setdefault(p[-1], set()).add(p)
    return {ch: tuple(sorted(ps, key=len, reverse=True)) for ch, ps in buckets.items()}


def hold_back(text: str, tags: tuple[str, ...]) -> int:
    """Length of the longest suffix of `text` that is a proper prefix of one of `tags`: what a streaming parser holds
    back until it knows whether a tag follows."""
    if not text or not tags:
        return 0
    if not isinstance(tags, tuple):
        tags = tuple(tags)
    prefixes = _hold_prefixes(tags).get(text[-1])
    if prefixes is None:
        return 0
    for p in prefixes:
        if text.endswith(p):
            return len(p)
    return 0


class CodeTracker:
    """What the answer text that has gone out leaves open: a code fence, the current line, the backtick runs of the
    current paragraph, and whether the current line is inside an indented code block. A tag opening inside code is a
    quoted example, text."""

    fence, line, par_runs, par_open = "", "", 0, False
    _prev_blank, _indented = False, False

    def _reset_track(self) -> None:
        self.fence, self.line, self.par_runs, self.par_open = "", "", 0, False
        self._prev_blank, self._indented = False, False

    def _snap(self) -> tuple:
        return (self.fence, self.line, self.par_runs, self.par_open, self._prev_blank, self._indented)

    def _restore(self, snap: tuple) -> None:
        self.fence, self.line, self.par_runs, self.par_open, self._prev_blank, self._indented = snap

    def _track(self, text: str) -> str:
        """Follow the answer text that has gone out: the open code fence (``` or ~~~), the current line, the runs of
        backticks the current paragraph holds, and whether the run that opened the last one ended its line.
        Returns the text."""
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line, self.line = self.line + part, ""
                s = line.lstrip()
                was_fenced = bool(self.fence)
                if self.fence:
                    # CommonMark: a fence closes only against a line of at least as many of the same character as
                    # opened it, with no trailing non-whitespace text (so ``` inside ```` or ```python cannot close it).
                    run = len(s) - len(s.lstrip(self.fence[0]))
                    if run >= len(self.fence) and not s[run:].strip():
                        self.fence = ""
                elif s[:3] in ("```", "~~~"):
                    run = len(s) - len(s.lstrip(s[0]))
                    if (s[0] * 3) not in s[run:]:
                        self.fence = s[0] * run
                elif not s:
                    self.par_runs, self.par_open = 0, False   # a paragraph ends here
                else:
                    # The runs of backticks pair up across the paragraph, and a span stays open only while the run that
                    # opened it ENDED its line ("wrapped `example"). A run with text after it is a stray character:
                    # counting every backtick of the paragraph read each later line as inline code and hid a real call.
                    runs = self._backtick_runs(line)
                    self.par_runs += runs
                    if runs:                                  # a line without backticks does not move the last run
                        self.par_open = line.endswith("`")
                # An indented (four spaces or a tab) code block starts after a blank line and runs until a line that is
                # not indented; a call written in one is an example, not a call.
                if was_fenced or self.fence:
                    self._prev_blank = self._indented = False
                elif not s:
                    self._prev_blank = True
                elif line.startswith(("    ", "\t")):
                    self._indented = self._prev_blank or self._indented
                    self._prev_blank = False
                else:
                    self._prev_blank = self._indented = False
            else:
                self.line += part
        return text

    @staticmethod
    def _backtick_runs(line: str) -> int:
        """How many runs of backticks the line holds: "a `b` c" has two, "``x``" has two, "``x" has one."""
        runs, in_run = 0, False
        for ch in line:
            if ch == "`":
                if not in_run:
                    runs += 1
                    in_run = True
            else:
                in_run = False
        return runs

    def _in_indented_block(self) -> bool:
        """The current line is part of an indented code block: four spaces or a tab, after a blank line or another such line."""
        return (self._prev_blank or self._indented) and self.line.startswith(("    ", "\t"))

    def _in_code(self) -> bool:
        """The text so far leaves the next character inside a code fence, an indented code block, or inline code."""
        if self.fence or self._in_indented_block():
            return True
        line_runs = self._backtick_runs(self.line)
        if self.par_runs % 2 == 1 and self.par_open:
            return line_runs % 2 == 0
        return line_runs % 2 == 1


class OutputParser(CodeTracker):
    """Incremental parser of model text: feed deltas, get events; a split tag is held until complete."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.buf = ""
        self.lead = False
        self.rtail = ""              # the last reasoning characters sent (the mention check's context)
        self.schemas = {t.get("name"): t for t in tools or []}
        # stream_tools: also report a call while it is written ("tool_start", "tool_args" pieces) before "tool_call"
        self.stream_tools = stream_tools
        self._reset_track()          # code fence, current line, backtick runs and indented-block state
        self._reset_scan()

    _call_parts: list[str] | None = None
    _call_has_end: bool = False
    _call_check: bool = False
    _call_tail: str = ""
    _call_open_tail: str = ""
    _scan_tail: str | None = None
    _param_has_end: bool = False
    _param_wait_tags: bool = False
    _param_tail: str = ""

    def _reset_scan(self):
        self.sp = 0                  # consumed part of self.buf (the call body)
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.spname = ""
        self.svstart = 0
        self._call_parts = []
        self._call_has_end = False
        self._call_check = False
        self._call_tail = ""
        self._call_open_tail = ""
        self._scan_tail = None
        self._param_has_end = False
        self._param_wait_tags = False
        self._param_tail = ""

    @property
    def buf(self) -> str:
        if self._call_parts:
            self._buf += "".join(self._call_parts)
            self._call_parts.clear()
        return self._buf

    @buf.setter
    def buf(self, value: str) -> None:
        self._buf = value
        if self._call_parts:
            self._call_parts.clear()
        if self.state == "call":
            self._call_has_end = CALL_END in value
            self._call_check = self._call_has_end
            self._call_tail = value[-(len(CALL_END) - 1):]
            self._call_open_tail = value[-(len(CALL_START) - 1):]
            self._scan_tail = None
            rem = value[self.sp:]
            self._param_has_end = PARAM_END in rem
            self._param_wait_tags = False
            self._param_tail = rem[-(len(PARAM_END) - 1):]

    def _scan(self, final: bool = False) -> list[Event]:
        """Advance the streaming view of the call body."""
        if not final and self._param_wait_tags:
            return []
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            if self.ss == "done":
                return out
            if self.ss == "name":
                rest = self._scan_tail if self._scan_tail is not None else self.buf[self.sp:]
                a = rest.find("<function=")
                b = rest.find(">", a + 10) if a >= 0 else -1
                if b < 0:
                    return out
                name = rest[a + 10:b]
                self.scall = ToolCall(name=name, arguments={})
                self.sdeclared = _tool_properties(self.schemas.get(name))
                out.append(Event("tool_start", call=self.scall))
                args("{")
                self.sp += b + 1
                self.ss = "between"
                if self._scan_tail is not None:
                    self._scan_tail = rest[b + 1:]
            elif self.ss == "between":
                rest = self._scan_tail if self._scan_tail is not None else self.buf[self.sp:]
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                if self._scan_tail is not None:
                    self._scan_tail = stripped
                if stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b]
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    self.spname = pname
                    after_hdr = stripped[b + 1:]
                    text, null = _text_kinds(self.sdeclared.get(pname))
                    if text and not null:
                        args('"')
                        self.ss, self.sval_started = "str", False
                        self._param_has_end = False
                        self._param_wait_tags = False
                        self._scan_tail = after_hdr
                    else:
                        self.ss = "raw"
                        self._scan_tail = None
                        self._param_has_end = PARAM_END in after_hdr
                        self._param_wait_tags = False
                        self._param_tail = after_hdr[-(len(PARAM_END) - 1):]
                elif stripped.startswith("</function>"):
                    args("}")
                    self.sp += len("</function>")
                    self.ss = "done"
                    self._scan_tail = None
                    self._param_has_end = False
                    self._param_wait_tags = False
                    self._param_tail = ""
                else:
                    return out          # a tag still arriving: wait
            elif self.ss == "str":
                if not final and self._scan_tail is not None and not self._param_has_end:
                    rest = self._scan_tail
                    if not self.sval_started:
                        if not rest:
                            return out
                        if rest[0] == "\n":          # the leading newline is not part of the value
                            self.sp += 1
                            rest = rest[1:]
                        self.sval_started = True
                        self.svstart = self.sp
                    if PARAM_END not in rest:
                        safe = len(rest) - self._hold(rest, (PARAM_END,))
                        if safe > 0 and rest[safe - 1] == "\n":   # maybe the newline before </parameter>
                            safe -= 1
                        if safe > 0:
                            args(json.dumps(rest[:safe])[1:-1])
                            self.sp += safe
                            rest = rest[safe:]
                        self._scan_tail = rest
                        return out
                buf = self.buf
                rest = buf[self.sp:]
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the leading newline is not part of the value
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                    self.svstart = self.sp
                end, wait_tags = (_param_end_info(buf[self.svstart:], final=final, name=self.spname)
                                  if PARAM_END in rest else (-1, False))
                end = end - (self.sp - self.svstart) if end >= 0 else end
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n"):
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(PARAM_END)
                    self.ss = "between"
                    self._param_has_end = False
                    self._param_wait_tags = False
                    self._scan_tail = buf[self.sp:]
                    continue
                # an undecided </parameter> is held from its start
                safe = rest.find(PARAM_END) if end == -2 else len(rest) - self._hold(rest, (PARAM_END,))
                if safe > 0 and rest[safe - 1] == "\n":   # maybe the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                rem = buf[self.sp:]
                self._param_has_end = PARAM_END in rem
                self._param_wait_tags = bool(not final and end == -2 and wait_tags)
                self._param_tail = rem[-(len(PARAM_END) - 1):]
                self._scan_tail = None if self._param_has_end else rem
                return out
            elif self.ss == "raw":
                if not final and not self._param_has_end:
                    return out
                buf = self.buf
                rest = buf[self.sp:]
                prop = self.sdeclared.get(self.spname)
                keep_reopen = prop is None or _text_kinds(prop)[0]
                end, wait_tags = (_param_end_info(rest, final=final, name=self.spname if keep_reopen else None)
                                  if PARAM_END in rest else (-1, False))
                if end < 0:
                    if not final:
                        if end == -1:
                            self._param_has_end = False
                            self._param_wait_tags = False
                            self._param_tail = rest[-(len(PARAM_END) - 1):]
                        elif wait_tags:
                            self._param_wait_tags = True
                            self._param_tail = rest[-(len(PARAM_END) - 1):]
                    return out
                value = rest[:end]
                if value.startswith("\n"):
                    value = value[1:]
                if value.endswith("\n"):
                    value = value[:-1]
                args(json.dumps(_decode_param(value, self.sdeclared.get(self.spname)), ensure_ascii=False))
                self.sp += end + len(PARAM_END)
                self.ss = "between"
                self._param_has_end = False
                self._param_wait_tags = False
                self._scan_tail = buf[self.sp:]
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """Close the JSON of a streamed call that ended without a clean </function>."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str":
            tail += '"'
        elif self.ss == "raw":
            tail += json.dumps(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _reasoning(self, text: str) -> Event:
        """A reasoning event for text going out; remembers its last characters for the mention check."""
        self.rtail = (self.rtail + text)[-THINK_QUOTE_WINDOW:] if text else self.rtail
        return Event("reasoning", text)

    def _quoted_think_end(self, i: int) -> bool | None:
        """Whether the `</think>` at self.buf[i] is the model mentioning the tag while it thinks: inside a pair of
        quotes, right after a quote that opens a quotation, or after a typed `\\n` with a quote just before it, where
        the model writes about the tag and the real end is elsewhere. A quote that closes a sentence precedes the
        real end. None while the character after it has not arrived."""
        context = self.buf[:i] if i >= 2 else self.rtail + self.buf[:i]
        before = context[-1:]
        if before not in ('"', "'", "`"):
            # a real end is followed by a line break, never by a typed escape
            if context[-2:] == "\\n" and any(c in ('"', "'", "`")
                                             for c in context[-THINK_QUOTE_WINDOW:]):
                after = self.buf[i + len(THINK_END):]
                if not after:
                    return None
                return after[0] not in "\r\n"
            return False
        after = self.buf[i + len(THINK_END):]
        if not after:
            return None
        if after[0] == before:                    # the tag inside a pair of quotes
            return True
        # only a quote that opens a quotation quotes the tag; one that closes a sentence precedes the real end
        opens = context[-2:-1] in ("", " ", "\t", "\n", "(", "[", "{", ":")
        return opens and after[0] not in "\r\n"

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        return hold_back(text, tags)

    def feed(self, delta: str, *, final: bool = False) -> list[Event]:
        if self.state == "call":
            if delta:
                chunk_end = self._call_tail + delta
                got_call_end = CALL_END in chunk_end
                if got_call_end:
                    self._call_has_end = True
                    self._call_check = True
                self._call_tail = chunk_end[-(len(CALL_END) - 1):]
                chunk_open = self._call_open_tail + delta
                got_call_start = CALL_START in chunk_open
                if self._call_has_end and got_call_start:
                    self._call_check = True
                self._call_open_tail = chunk_open[-(len(CALL_START) - 1):]
                self._call_parts.append(delta)
                if self.stream_tools:
                    if self._param_wait_tags:
                        pchunk = self._param_tail + delta
                        got_param_end = PARAM_END in pchunk
                        self._param_tail = pchunk[-(len(PARAM_END) - 1):]
                        if got_param_end or got_call_end or got_call_start:
                            self._param_wait_tags = False
                    elif self.ss == "raw":
                        if not self._param_has_end:
                            pchunk = self._param_tail + delta
                            if PARAM_END in pchunk:
                                self._param_has_end = True
                            self._param_tail = pchunk[-(len(PARAM_END) - 1):]
                    elif self._scan_tail is not None:
                        self._scan_tail += delta
                if not self.stream_tools and not final and not self._call_check:
                    return []
            elif not self.stream_tools and not final and not self._call_check:
                return []
        else:
            if self._call_parts:
                self._buf += "".join(self._call_parts)
                self._call_parts.clear()
            self._buf += delta
        out: list[Event] = []
        while True:
            if self.state == "reasoning":
                i = self.buf.find(THINK_END)
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(self._reasoning(self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                quoted = self._quoted_think_end(i)
                if quoted is None:                   # held like a partial tag until the character after it is here
                    if i:
                        out.append(self._reasoning(self.buf[:i]))
                        self.buf = self.buf[i:]
                    return out
                if quoted:                           # a quoted tag is reasoning text
                    out.append(self._reasoning(self.buf[:i + len(THINK_END)]))
                    self.buf = self.buf[i + len(THINK_END):]
                    continue
                if i:
                    out.append(self._reasoning(self.buf[:i]))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead = "content", True
                self._reset_track()                               # the answer's own text starts here
            elif self.state == "content":
                if self.lead:                                   # newlines after </think> or a call
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                i = self.buf.find(CALL_START)
                if i < 0:
                    # hold a partial tag and the newlines before it: a following tool call drops them
                    j = len(self.buf) - self._hold(self.buf, (CALL_START,))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # an opener inside a code fence or inline code is a quoted example: text, decided by the text before it
                snap = self._snap()
                self._track(self.buf[:i])
                in_code = self._in_code()
                self._restore(snap)
                if in_code:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if i and self.buf[:i].strip():
                    out.append(Event("content", self._track(self.buf[:i].rstrip("\n"))))
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
                self._call_has_end = CALL_END in self._buf
                self._call_check = self._call_has_end
                self._call_tail = self._buf[-(len(CALL_END) - 1):]
                self._call_open_tail = self._buf[-(len(CALL_START) - 1):]
                self._scan_tail = self._buf
            else:
                i = call_end(self.buf, final=final) if self._call_has_end and (final or self._call_check) else -1
                if i < 0 and not final:
                    self._call_check = False
                if self.stream_tools:
                    if i >= 0:
                        # scan only the call, closed: its </tool_call> tells a quoted close inside a value
                        whole = self.buf
                        self._buf = whole[:i + len(CALL_END)]
                        self._scan_tail = None
                        self._param_has_end = True
                        self._param_wait_tags = False
                        out += self._scan(final=True)
                        out += self._close_scan()
                        self._buf = whole
                    else:
                        out += self._scan(final=final)
                if i < 0:
                    return out
                body = self.buf[:i]
                self._buf = self._buf[i + len(CALL_END):]
                name = body.strip()[len("<function="):].split(">", 1)[0]
                try:
                    call = parse_tool_call(body, self.schemas.get(name))
                except ValueError:
                    out.append(Event("content", CALL_START + body + CALL_END))
                    self._reset_scan()
                    self.state, self.lead = "content", True
                    continue
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call))
                self._reset_scan()
                self.state, self.lead = "content", True

    def finish(self) -> list[Event]:
        """End of generation: flush what is held (an unterminated call becomes content; an announced one is left
        unfinished with no "tool_call")."""
        out = self.feed("", final=True)
        if self.state == "call" and self.stream_tools and self.scall is not None:
            if self.ss == "done":               # only </tool_call> is missing
                try:
                    call = parse_tool_call(self.buf, self.schemas.get(self.scall.name))
                    call.id = self.scall.id
                except ValueError:
                    call = self.scall
                out.append(Event("tool_call", call=call))
            self.buf = ""
            self._reset_scan()
            return out
        if self.state == "reasoning" and self.buf == THINK_END:     # the output ends on a held tag: the thinking's end
            self.buf, self.state = "", "content"
        if self.buf:
            kind = {"reasoning": "reasoning", "content": "content"}.get(self.state, "content")
            text = self.buf if self.state != "call" else CALL_START + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out


# ------------------------------------------------------------------------------------------------ dialect

class Qwen(Dialect):
    name = "qwen"
    stop_texts = (IM_END, "<|endoftext|>")
    reasoning_close = "\n</think>\n\n"
    reasoning_wrap_up = "\n\nI have thought about this long enough; time to give my answer.\n</think>\n\n"
    effort_turn = "<|im_start|>system\n{}<|im_end|>\n"
    video_pad = "<|video_pad|>"
    video_marker = "<|vision_start|><|video_pad|><|vision_end|>"
    # chat_template.jinja: tools and several calls per turn, the efforts xhigh/medium/low, a leading system turn,
    # and `preserve_thinking`
    caps = {"supports_tool_calls": True, "supports_parallel_tool_calls": True, "supports_reasoning_effort": True,
            "supports_system_role": True, "supports_preserve_reasoning": True}

    def template(self, source):
        return ChatTemplate(source)

    def parser(self, thinking, tools, stream_tools=True):
        return OutputParser(thinking=thinking, tools=tools, stream_tools=stream_tools)

    def literal_tags(self, controls):
        return literal_tags(controls)

    def mark_literals(self, messages, tools, tags):
        return mark_think_literals(messages, tools, tags)

    def unmark_literals(self, prompt, tags):
        return unmark_think_literals(prompt, tags)

    def video_text(self, times, rows):
        # Qwen3-VL's processor at the model's release replaces the whole marker: per group "<t seconds>", then the
        # group's pads between its own start and end
        return "".join(f"<{t:.1f} seconds><|vision_start|>{self.video_pad * rows}<|vision_end|>" for t in times)

    def forced_opening(self, name):
        return CALL_START + (f"\n<function={name}>\n" if name else "\n<function=")
