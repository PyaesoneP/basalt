"""Anthropic messages events and their non-streaming collection."""
from __future__ import annotations

import json
import uuid

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, logprobs_part
from serve.frontend import Event
from serve.prompt import tokens_known
from serve.service import Service


def empty_message(mid: str = "", model: str = "", input_tokens: int = 0) -> dict:
    return {"id": mid, "type": "message", "role": "assistant", "model": model, "content": [], "stop_reason": None,
            "stop_sequence": None, "usage": {"input_tokens": input_tokens, "output_tokens": 0}}


class MessageEvents:
    """A message's events, from what the service says of the reply: one block at a time, opened by the first event of its kind."""

    KINDS = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}

    def __init__(self, want_lp: bool):
        self.index, self.open_kind = -1, None
        self.used_tool = False
        self.streamed: set[str] = set()     # calls sent piece by piece
        self.finished: set[str] = set()     # ... those whose final tool_call came
        # Basalt's logprobs (the Messages API has none): each delta carries the entries of its tokens, the thinking's,
        # the text's or its call's; what is left rides message_delta
        self.want_lp = want_lp
        self.lps: dict = {"content": [], "reasoning": [], "tool": {}}
        self.calls = -1                     # the tool_use block being written

    def logprobs(self, channel: str, entry: dict, call: int | None) -> None:
        (self.lps["tool"].setdefault(call, []) if channel == "tool" else self.lps[channel]).append(entry)

    def _delta(self, d: dict, channel: str) -> tuple[str, dict]:
        e = {"type": "content_block_delta", "index": self.index, "delta": d}
        if self.want_lp and channel == "tool":
            e["logprobs"] = self.lps["tool"].pop(self.calls, [])
        elif self.want_lp:
            e["logprobs"], self.lps[channel] = self.lps[channel], []
        return "content_block_delta", e

    def _close(self) -> list:
        return [("content_block_stop", {"type": "content_block_stop", "index": self.index})] if self.open_kind is not None else []

    def _open(self, kind: str, call) -> list:
        """The block an event of this kind goes to; every call has its own."""
        if self.open_kind == kind and kind != "tool_use":
            return []
        closed = self._close()
        self.index, self.open_kind = self.index + 1, kind
        self.calls += kind == "tool_use"
        block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""}, "text": {"type": "text", "text": ""}}.get(kind) or \
            {"type": "tool_use", "id": call.id, "name": call.name, "input": {}}
        return [*closed, ("content_block_start", {"type": "content_block_start", "index": self.index, "content_block": block})]

    def event(self, ev: Event) -> list:
        if ev.kind == "tool_args":
            return [self._delta({"type": "input_json_delta", "partial_json": ev.text}, "tool")]
        if ev.kind == "tool_call" and ev.call.id in self.streamed:
            self.finished.add(ev.call.id)
            return []
        if ev.kind in ("reasoning", "content"):
            if not ev.text:
                return []
            field = "thinking" if ev.kind == "reasoning" else "text"
            return self._open(self.KINDS[ev.kind], None) + [self._delta({"type": f"{field}_delta", field: ev.text}, ev.kind)]
        self.used_tool = True
        opened = self._open("tool_use", ev.call)
        if ev.kind == "tool_start":                 # its input follows as tool_args pieces
            self.streamed.add(ev.call.id)
            return opened
        return opened + [self._delta({"type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}, "tool")]

    def done(self, x: dict, prompt_tokens: int) -> list:
        stop = "stop_sequence" if x.get("stop_sequence") is not None else \
            "tool_use" if self.used_tool and self.streamed <= self.finished and x["finish"] == "stop" else \
            {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
        # input_tokens excludes the cached part, which is cache_read_input_tokens
        reused = min(x.get("reused") or 0, prompt_tokens)
        last = {"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": x.get("stop_sequence")},
                "usage": {"input_tokens": prompt_tokens - reused, "cache_read_input_tokens": reused,
                          "output_tokens": x["completion_tokens"]}}
        if x.get("timings"):
            last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
        if self.want_lp:                            # entries no delta took (a call's closing markup)
            last["logprobs"] = logprobs_part(self.lps["content"], self.lps["reasoning"], self.lps["tool"])
        return [*self._close(), ("message_delta", last), ("message_stop", {"type": "message_stop"})]


def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, session=None,
                     live=None):
    """The events as they come, and None as a heartbeat."""
    mid = live.id if live else "msg_" + uuid.uuid4().hex[:24]
    events, started = MessageEvents(req.get(LOGPROBS_KEY) is not None), False

    def start() -> list:
        """The start carries the prompt's token count: when the engine tokenizes, it opens once the engine has counted."""
        nonlocal started
        if started:
            return []
        started = True
        return [("message_start", {"type": "message_start", "message": empty_message(mid, svc.model, len(ids))})]

    if tokens_known(ids):
        yield from start()
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, session=session, live=live,
                           stream_tools=bool(req.get("stream"))):
        if kind != "ping" or tokens_known(ids):
            yield from start()
        if kind == "ping":
            yield None
        elif kind == "logprobs":
            events.logprobs(*x)
        else:
            yield from events.event(x) if kind == "event" else events.done(x, len(ids))


class CollectedLogprobs:
    """The logprobs that a message's events carry, when the request asked for them."""

    def __init__(self):
        self.content, self.reasoning, self.tools, self.call = None, [], {}, -1

    def event(self, name: str, e: dict) -> None:
        if name == "content_block_start" and e["content_block"]["type"] == "tool_use":
            self.call += 1
        if "logprobs" not in e:
            return
        self.content = self.content or []
        if name == "message_delta":
            part = e["logprobs"]
            self.content += part["content"]
            self.reasoning += part.get("reasoning_content") or []
            for t in part.get("tool_calls") or []:
                self.tools.setdefault(t["index"], []).extend(t["content"])
        elif e["delta"]["type"] == "input_json_delta":
            self.tools.setdefault(self.call, []).extend(e["logprobs"])
        else:
            (self.content if e["delta"]["type"] == "text_delta" else self.reasoning).extend(e["logprobs"])


def _add_delta(block: dict, d: dict) -> None:
    if d["type"] == "input_json_delta":            # pieces: parsed when complete
        block["_json"] = block.get("_json", "") + d["partial_json"]
    else:
        field = "text" if d["type"] == "text_delta" else "thinking"
        block[field] += d[field]


def _close_block(blocks: list[dict]) -> None:
    """A call's input is whole now; one that the output ended inside has no input to give and goes."""
    if not blocks or "_json" not in blocks[-1]:
        return
    try:
        blocks[-1]["input"] = json.loads(blocks[-1].pop("_json") or "{}")
    except ValueError:
        blocks.pop()


def anthropic_collect(events) -> dict:
    """The whole message of a request that does not stream."""
    msg, blocks, lps = empty_message(), [], CollectedLogprobs()
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        lps.event(name, e)
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            _add_delta(blocks[-1], e["delta"])
        elif name == "content_block_stop":
            _close_block(blocks)
        elif name == "message_delta":
            msg.update(stop_reason=e["delta"]["stop_reason"], stop_sequence=e["delta"].get("stop_sequence"))
            msg["usage"].update(e["usage"])
            if e.get("timings"):
                msg["timings"] = e["timings"]
    if blocks and "_json" in blocks[-1]:
        blocks.pop()
    msg["stop_reason"] = msg["stop_reason"] or "end_turn"
    msg["content"] = blocks
    if lps.content is not None:
        msg["logprobs"] = logprobs_part(lps.content, lps.reasoning, lps.tools)
    return msg
