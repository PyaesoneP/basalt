"""OpenAI chat completion chunks, and their non-streaming collection."""
from __future__ import annotations

import json
import time
import uuid

from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, logprobs_part
from serve.frontend import Event
from serve.service import Service


def checked_return_progress(req: dict) -> bool:
    """llama.cpp's `return_progress`: true sends `prompt_progress` with the chunks of the prompt read; ValueError
    (a 400 before streaming) for anything but a boolean."""
    value = req.get("return_progress")
    if value is not None and not isinstance(value, bool):
        raise ValueError(f"return_progress: expected a boolean, not {value!r}")
    return bool(value) and bool(req.get("stream"))


class ChatChunks:
    """A chat reply's chunks, from what the service says of it."""

    def __init__(self, cid: str, created: int, model: str, want_lp: bool):
        self.head = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model}
        self.want_lp = want_lp
        # tokens' logprobs not yet sent with a chunk: the answer's (OpenAI's `content`), and Basalt's own
        # `reasoning_content` and `tool_calls` (per call index), each riding the next chunk
        self.lps: tuple[list, list, dict] = ([], [], {})
        self.calls = 0
        self.streamed: dict[str, int] = {}      # tool call id -> index, for calls sent piece by piece
        self.finished: set[str] = set()         # ... and the ones whose final tool_call came
        self.progress = None                    # the last prompt_progress sent

    def chunk(self, delta: dict, finish: str | None = None) -> dict:
        choice = {"index": 0, "delta": delta, "finish_reason": finish}
        if self.want_lp and (any(self.lps) or delta.get("content") or finish):
            choice["logprobs"] = logprobs_part(*self.lps)
            self.lps = ([], [], {})
        return {**self.head, "choices": [choice]}

    def progressed(self, p: dict | None, final: bool = False) -> list[dict]:
        """llama.cpp's way: a chunk with an empty assistant delta that carries `prompt_progress`; none when it says
        nothing new.  `final`: the read is over, so processed is the whole prompt."""
        if p is not None and final:
            p = {**p, "processed": p["total"]}
        if p is None or p == self.progress:
            return []
        self.progress = p
        return [{**self.chunk({"role": "assistant", "content": None}), "prompt_progress": p}]

    def logprobs(self, channel: str, entry: dict, index: int | None) -> None:
        content, reasoning, tools = self.lps
        (content if channel == "content" else reasoning if channel == "reasoning" else tools.setdefault(index, [])).append(entry)

    def _call(self, index: int, function: dict, call_id: str | None = None) -> dict:
        named = {"id": call_id, "type": "function"} if call_id else {}
        return self.chunk({"tool_calls": [{"index": index, **named, "function": function}]})

    def event(self, ev: Event) -> list[dict]:
        if ev.kind in ("reasoning", "content"):
            return [self.chunk({"reasoning_content" if ev.kind == "reasoning" else "content": ev.text})] if ev.text else []
        if ev.kind == "tool_args":
            return [self._call(self.streamed[ev.call.id], {"arguments": ev.text})]
        if ev.kind == "tool_call" and ev.call.id in self.streamed:
            self.finished.add(ev.call.id)
            return []
        index, self.calls = self.calls, self.calls + 1
        if ev.kind == "tool_start":
            self.streamed[ev.call.id] = index
            return [self._call(index, {"name": ev.call.name, "arguments": ""}, ev.call.id)]
        return [self._call(index, {"name": ev.call.name, "arguments": json.dumps(ev.call.arguments, ensure_ascii=False)}, ev.call.id)]

    def done(self, x: dict, prompt_tokens: int) -> list[dict]:
        rest = [self.chunk({})] if any(self.lps) else []   # tokens whose text a stop string or the end held back
        # a call whose final tool_call never came was cut off: not "tool_calls"
        whole = self.calls and self.streamed.keys() <= self.finished
        finish = "tool_calls" if whole and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
        last = self.chunk({}, finish)
        last["usage"] = {"prompt_tokens": prompt_tokens, "completion_tokens": x["completion_tokens"],
                         "total_tokens": prompt_tokens + x["completion_tokens"],
                         # prompt tokens served from the conversation cache
                         "prompt_tokens_details": {"cached_tokens": min(x.get("reused") or 0, prompt_tokens)}}
        if x.get("timings"):
            last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
        return [*rest, last]


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, force=None, session=None, live=None):
    """The chunks as they come, and None as a heartbeat."""
    chunks = ChatChunks(live.id if live else "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time()), svc.model,
                        req.get(LOGPROBS_KEY) is not None)
    reading = checked_return_progress(req)         # the prompt is still being read, and the client asked how far

    def progress(final=False):
        return chunks.progressed(svc.prompt_progress(None if ids is None else len(ids)), final) if reading else []

    yield chunks.chunk({"role": "assistant", "content": ""})
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel, force=force, session=session, live=live,
                           stream_tools=bool(req.get("stream"))):
        if kind == "ping":
            yield from progress()
            yield None
            continue
        yield from progress(final=True)            # the first answer: the read is over
        reading = False
        if kind == "logprobs":
            chunks.logprobs(*x)
        else:
            yield from chunks.event(x) if kind == "event" else chunks.done(x, len(ids))


def _is_json(text: str) -> bool:
    try:
        json.loads(text)
        return True
    except ValueError:
        return False


def openai_collect(chunks) -> dict:
    content, reasoning, by_index, last = [], [], {}, None
    lps = None                                     # the tokens' logprobs, when the request asked
    lps_reasoning, lps_tools = [], {}
    for c in chunks:
        if c is None:                              # a heartbeat
            continue
        if "logprobs" in c["choices"][0]:
            part = c["choices"][0]["logprobs"]
            if lps is None:
                lps = []
            lps.extend(part["content"])
            lps_reasoning.extend(part.get("reasoning_content") or [])
            for t in part.get("tool_calls") or []:
                lps_tools.setdefault(t["index"], []).extend(t["content"])
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    finish = last["choices"][0].get("finish_reason") if last is not None else "stop"
    if finish != "tool_calls":
        calls = [c for c in calls if _is_json(c["function"]["arguments"])]   # a call the output ended inside
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    if last is None:
        return {"id": "", "object": "chat.completion", "created": 0, "model": "",
                "choices": [{"index": 0, "message": msg, "finish_reason": "stop",
                             **({"logprobs": logprobs_part(lps, lps_reasoning, lps_tools)} if lps is not None else {})}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}}
    usage = last["usage"] if "usage" in last else {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": finish or "stop",
                        **({"logprobs": logprobs_part(lps, lps_reasoning, lps_tools)} if lps is not None else {})}],
           "usage": usage}
    if last.get("timings"):
        out["timings"] = last["timings"]
    return out
