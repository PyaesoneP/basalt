"""A request's turn on the engine: it waits for it, runs the passes of its reply (serve/reply.py), and writes the status and
the history under the service's lock.

One Turn serves one request, on the thread that reads its items: ("ping", None) as heartbeat, the reply's own, then
("done", {...}).
"""
from __future__ import annotations

import collections
import contextlib
import inspect
import threading
import time
from pathlib import Path
from typing import Iterator

from serve.engine.errors import EngineDied, EngineError, EngineSilent
from serve.prompt import PromptText
from serve.reply import Reply
from serve.turn_events import (cancelled_result, done_line, history_entry, prompt_tokens_seen, request_figures, request_timings,
                               settled_last)

QUEUE_BEAT_S = 10.0         # a request waiting for the single turn sends a keep-alive this often
KEEPALIVE_S = 10.0          # a stream quiet this long (a held-back tool argument) gets a keep-alive
RATE_SAMPLES = 1024         # (time, generated) samples kept per request: the window at up to ~500 tok/s, one per token

ENDED = {"error": "the grammar allowed no token to continue the reply; the engine log has the state",
         "room": "the KV pool had no room for this conversation to grow while every running request waited for room; the "
                 "conversation is kept, so asking again continues it"}


class Turn:
    def __init__(self, svc, reply: Reply, ids, cancel, session, live, api: str, path: str | None, model: str):
        self.svc, self.reply, self.ids, self.cancel, self.session, self.live = svc, reply, ids, cancel, session, live
        self.api, self.path, self.model = api, path, model
        self.embeddings = getattr(svc.embeddings, "path", None)
        # parallel requests keep their own status and rate window
        self.parallel = bool(getattr(svc.engine, "batch", 0))
        self.st = {} if self.parallel else svc.status
        self.rate = collections.deque(maxlen=RATE_SAMPLES) if self.parallel else svc.rate
        self.arrived = getattr(svc.request_ctx, "arrived", None) or time.time()
        self.timings = None
        # only a DONE line replaces the engine's `last`: the one before this request says nothing of it, and a pass is
        # counted once
        self.first = self.counted = self.before = self._last()
        self.reused = self.prompt_ms = None     # of the first pass: the later ones extend the reply

    def run(self) -> Iterator[tuple[str, object]]:
        svc, reply = self.svc, self.reply
        try:
            with contextlib.ExitStack() as turn:
                if not (yield from self._wait(turn)):
                    yield "done", {**cancelled_result(), "prompt_tokens": len(self.ids)}
                    return
                try:
                    self._begin()
                    yield from self._passes()
                    if self.cancel.is_set():
                        reply.finish_reason = "cancel"
                    elif reply.finish_reason == "length" and reply.n < reply.max_new and svc.stopping.is_set():
                        reply.finish_reason = "error"       # the engine's QUIT ended the reply short of its cap
                        raise EngineDied("the server is stopping")
                except GeneratorExit:                       # the client went away
                    reply.finish_reason = "disconnect"
                    raise
                finally:
                    self._settle()      # before the next request sets its own
        finally:
            if self.embeddings:
                Path(self.embeddings).unlink(missing_ok=True)
        yield from reply.finish()
        yield "done", reply.result(self.timings)

    # ---- before it

    def _wait(self, turn: contextlib.ExitStack):
        """A queued resize goes first; then the single turn, which batch slots do not need. A keep-alive now and then keeps a
        client with an idle timeout from aborting a healthy queued request; one that left gives its place up."""
        svc, ready = self.svc, False
        with svc.status_lock:
            svc.status["queued"] += 1
            if not self.parallel:
                svc.waiting[id(self)] = {"api": self.api, "model": self.model, "prompt_tokens": len(self.ids), "started": time.time()}
        try:
            if not (yield from svc._vram_gate(self.cancel)):
                return False
            while not self.parallel:
                if svc.fifo.acquire(timeout=QUEUE_BEAT_S):
                    turn.callback(svc.fifo.release)
                    break
                if self.cancel.is_set():
                    return False
                yield "ping", None
            ready = True
            return True
        finally:
            if not ready:                       # cancelled, or closed by its consumer
                with svc.status_lock:
                    self._leave_queue()

    def _leave_queue(self) -> None:
        self.svc.status["queued"] -= 1
        self.svc.waiting.pop(id(self), None)

    def _begin(self) -> None:
        svc, st = self.svc, self.st
        with svc.status_lock:
            self._leave_queue()
            st.update(busy=True, phase="reading the prompt", prompt_tokens=len(self.ids), generated=0, started=time.time(),
                      first_token=None, tool=None, tail="", path=self.path, prompt_ms=None, decode_ms=None, decoded=None,
                      passes=None, windows=None, window_tokens=None, max_tokens=self.reply.max_new, slot=None, reused=None,
                      thread=threading.get_ident(), api=self.api, model=self.model)
            if self.parallel:
                svc.live_reqs[id(st)] = (st, self.rate)
                svc.status.update(st)
            svc.last_request_at = time.time()
            self.rate.clear()                   # drop the previous request's samples
        try:                                    # a dead or unloaded engine starts; parallel requests take turns at that
            with (svc.fifo if self.parallel else contextlib.nullcontext()):
                svc.ensure_loaded()
            self.reply.loaded(self.ids, svc.engine.max_context, "stop_soon" in inspect.signature(svc.engine.generate).parameters)
            self.ids = self.reply.ids
        except BaseException:
            with svc.status_lock:
                st["busy"] = False
            raise
        self._note_prompt(started=time.time())
        self.before = self._last()
        if self.live is not None:
            self.live.state = "prompt"

    # ---- its passes

    def _passes(self):
        reply = self.reply
        yield from reply.opening()
        while True:
            drained = yield from self._pass()
            self._count_pass()
            extra = reply.next_pass(drained, self.cancel.is_set())
            if extra is None:
                return
            if reply.note:
                print(f"[server] {reply.note}", flush=True)
            for t in extra:
                items = reply.write(t)
                self.svc._note(reply.n, reply.events, self.st, self.rate)
                yield from items
            if self.live is not None:
                self.live.state = reply.state()
            if not reply.go_on():
                return

    def _pass(self):
        """One run of the engine; whether it came to its own end."""
        reply, svc = self.reply, self.svc
        soft = threading.Event() if reply.can_soften else None
        more = {**({"stop_soon": soft} if soft is not None else {}), **({"embeddings": self.embeddings} if self.embeddings else {})}
        gen = svc.engine.generate(reply.prompt, reply.begin_pass(), reply.sampling, self.cancel, session=self.session, **more)
        leaving = False
        try:
            return (yield from self._tokens(gen, soft))
        except EngineDied as e:
            reply.finish_reason = "error"
            svc._say_died(e)
            raise
        except ValueError as e:                 # the engine's ERR line
            reply.finish_reason = "error"
            print(f"[server] error: engine reported {e}", flush=True)
            raise
        except GeneratorExit:
            leaving = True                      # an unacknowledged STOP below must not replace this
            raise
        finally:
            try:
                gen.close()                     # STOP, and what is left up to this request's DONE
            except EngineSilent as e:           # the STOP was never acknowledged
                reply.finish_reason = "error"
                svc._say_died(e)
                if not leaving and not self.cancel.is_set():
                    raise

    def _tokens(self, gen, soft: threading.Event | None):
        reply, svc, live = self.reply, self.svc, self.live
        last_print, last_out = time.time(), time.monotonic()
        for t in gen:
            reply.settle(svc.engine.max_context or getattr(svc.engine, "known_ctx", 0))
            if t is None:
                if isinstance(self.ids, PromptText) and self.ids.n is not None and self.st.get("prompt_tokens") != self.ids.n:
                    self._note_prompt()         # the engine has counted it
                last_print, last_out = svc._progress(last_print, st=self.st), time.monotonic()
                yield "ping", None
                continue
            items = reply.take(t)
            if items is None:
                return False
            svc._note(reply.n, reply.events, self.st, self.rate)
            self._note_reused()
            last_print = svc._progress(last_print, st=self.st)
            yield from items
            # a held-back tool argument can leave the stream silent for long
            if items or time.monotonic() - last_out >= KEEPALIVE_S:
                last_out = time.monotonic()
                if not items:
                    yield "ping", None
            if live is not None:
                live.state = reply.state()
            if reply.decide(live is not None and live.answer_now.is_set()):
                return False                    # the caller's close stops the engine
            if reply.soften:
                soft.set()
        return True

    # ---- what the status and the log say

    def _last(self) -> dict | None:
        last = getattr(self.svc.engine, "last", None)
        return last if isinstance(last, dict) else None

    def _done(self) -> dict | None:
        """The DONE figures of this request's last pass so far."""
        last = self._last()
        return None if last is self.first else last

    def _note_prompt(self, **more) -> None:
        said = {"prompt_tokens": len(self.ids), "max_tokens": self.reply.max_new, **more}
        svc = self.svc
        with svc.status_lock:
            self.st.update(said)
            if self.parallel and svc.live_reqs and list(svc.live_reqs.values())[-1][0] is self.st:
                svc.status.update(said)
            svc.last_request_at = time.time()

    def _note_reused(self) -> None:
        """The prefix the engine held, once it reports it."""
        if self.st.get("reused") is None:
            last = self._done()
            if last is not None and last.get("reused") is not None:
                with self.svc.status_lock:
                    self.st["reused"] = min(int(last["reused"]), len(self.ids))

    def _count_pass(self) -> None:
        """A request of several passes (a thinking budget closed, answer now) counts the windows and the time of them all."""
        st, last, reply = self.st, self._done(), self.reply
        with self.svc.status_lock:
            st["run_windows"] = st["run_tokens"] = 0
            if last is None or last is self.counted:
                return
            self.counted = last
            for key, add in (("windows", last.get("windows")), ("window_tokens", last.get("windows") and reply.n - reply.n0),
                             ("decode_ms", last.get("decode_ms")), ("decoded", last.get("decode_ms") and int(last.get("generated") or 0)),
                             ("passes", 1 if last.get("decode_ms") else None)):
                if add:
                    st[key] = (st.get(key) or 0) + add
            if self.reused is None and last.get("reused") is not None:
                self.reused, self.prompt_ms = min(int(last["reused"]), len(self.ids)), last.get("prompt_ms")
                if self.prompt_ms is not None:
                    st["prompt_ms"] = self.prompt_ms
        if last.get("finish") in ENDED:         # the engine ended the request itself
            reply.finish_reason = "error"
            print(f"[server] error: engine reported {ENDED[last['finish']]}", flush=True)
            raise EngineError(ENDED[last["finish"]])

    def _settle(self) -> None:
        svc, st = self.svc, self.st
        with svc.status_lock:
            if st.get("busy"):
                self._record()
            st["busy"] = False
            gone = [st]
            if self.parallel:
                svc.live_reqs.pop(id(st), None)
                if svc.live_reqs:               # the newest request still running
                    svc.status.update(list(svc.live_reqs.values())[-1][0])
                else:
                    svc.status.update(busy=False)
                    gone.append(svc.status)
            for status in gone:
                status.pop("tail", None)
                status.pop("tool", None)

    def _record(self) -> None:
        """The request into the totals, the history and the log. With the status lock."""
        svc, st, reply = self.svc, self.st, self.reply
        now, started, first_token, last = time.time(), st.get("started", time.time()), st.get("first_token"), self._last()
        done = settled_last(self._done() or {}, st, self.reused, self.prompt_ms)
        fig, seen, finish = request_figures(done, st), prompt_tokens_seen(len(self.ids), done), reply.finish_reason
        svc.count_request({"prompt": seen, "reused": done.get("reused") or 0, "written": reply.n,
                           "prompt_ms": done.get("prompt_ms") or 0.0, "decode_ms": done.get("decode_ms") or 0.0})
        slot = svc._slot_of(st)
        if slot is not None:
            svc.slot_last[slot] = {"ctx": seen + reply.n, "offered": done.get("drafts_offered"),
                                   "accepted": done.get("drafts_accepted"), "at": now}
        svc.prom.record(finish=finish, ttft_s=(first_token - self.arrived) if first_token else None, duration_s=now - self.arrived,
                        decode_ms=done.get("decode_ms"), output_tokens=reply.n, drafts_offered=done.get("drafts_offered"),
                        drafts_accepted=done.get("drafts_accepted"))
        svc.history.append(history_entry(f"r_{svc.requests_done:04d}", self.path, slot, started, now, finish, seen, reply.n, done, fig))
        svc._note_best(svc.history[-1])
        if last is not None and last is not self.before:    # a DONE line arrived for this request
            self.timings = request_timings(seen, reply.n, done)
            svc.last_timings = dict(self.timings, at=int(now)) if self.timings else None
        svc.last_request_at = now
        rate = reply.n / max(1e-6, now - first_token) if first_token else 0.0
        print(done_line(slot, seen, reply.n, finish, self.cancel.is_set(), self.timings, fig["ttft"], rate, fig["draft_len"],
                        fig["hit_rate"], fig["pcie_share"], fig["ssd_share"]), flush=True)
        if finish == "length" and reply.in_thinking():
            print("[server] warning: max tokens reached while thinking, no answer (set reasoning_budget_tokens, or start with "
                  "--reasoning-budget-tokens)", flush=True)
        svc.debug_raw(reply.raw_ids)
