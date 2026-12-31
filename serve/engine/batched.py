"""One request on an engine with batch slots.

Alone it runs on the solo path (GEN, or SGEN on a slot's state); when others arrive it goes on in a slot of the batch (BGEN),
and back when it is left alone. Prompt reads and admissions take the engine's control lines one at a time; a long read may give
way to a much shorter waiting one (BYIELD) and waits in its slot.

The request is a chain of phases: each does its part, yields the tokens (None: a heartbeat), and returns the phase that
follows (None: it is done). `run` leaves the engine and the server in step however it ends.
"""
from __future__ import annotations

import queue
import time

from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine.errors import EngineDied
from serve.engine.protocol import prompt_ref, run_keys, sampling_keys, still_met
from serve.engine.slots import resumes
from serve.prompt import room_error

SLOT_MARGIN = 8         # tokens the engine keeps free in a slot's context beyond prompt and answer


class BatchedRequest:
    def __init__(self, engine, ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon):
        self.e, self.ids, self.held, self.n, self.max_new = engine, ids, held, n, int(max_new)
        self.keys, self.cancel, self.embeddings, self.session = sampling_keys(sampling or {}), cancel, embeddings, session
        self.stop_soon = stop_soon
        self.out: list[int] = []            # generated so far
        self.pending: list[int] = []        # read from the control lines, not yet passed on
        self.extra: list[int] = []          # what earlier runs of this request generated: the held prompt, then these
        self.left = self.max_new
        self.meet, self.epoch = [], []      # per slot: the tokens of the prompt it covers, and its epoch when it said so
        self.holding, self.born = False, engine.gen     # the control lines, and the engine process they are of
        self.slot = self.slot_gen = None    # the slot it runs in or was given
        self.solo_slot = None               # the slot whose state a solo run uses
        self.reserved = self.reserved_gen = None        # a slot kept for a solo run: that one, or where its read will wait
        self.reading = None                 # what the engine still owes: "solo" its DONE, "admit" its BADM, "slot" its BDONE
        self.run_from, self.run_size = 0, 0     # the solo run's first token in `out`, its prompt
        self.slot_from = None               # the slot's first token in `out`
        self.stop_sent = False
        self.place = self.ticket = None     # in the lines for KV room and for a slot
        self.yields = self.solo_again = 0
        self.carry = [0, 0, 0]              # draft counts (accepted, offered) and windows of the runs before the current one
        self.first, self.last0 = [], None   # the first run's reused prefix; `last` before this request's first DONE

    def run(self):
        if not (yield from self._take_lines()):
            return
        self.place, self.last0 = self.e.admission.arrive(), self.e.last
        self.e.read_ms = 0.0                # the prompt-read time of every run this request makes
        try:
            self._attach()
            phase = self._begin
            while phase is not None:
                phase = yield from phase()
        finally:
            self._leave()

    # ---- the prompt on the engine, and what its slots cover of it

    def _size(self) -> int:
        return self.n + len(self.extra)

    def _meets(self) -> list[int]:
        return still_met(self.meet, self.epoch, self.e.slot_epoch)

    def _attach(self, match: bool = True) -> None:
        """With the control lines: the prompt held again after a restart, and its match with the idle slots."""
        e = self.e
        if self.held["gen"] != e.gen:
            handle, _ = e._hold_prompt(self.ids, self.embeddings)
            self.held.update(handle=handle, gen=e.gen)
            self.meet, self.epoch = [], []
        if match and (not self.meet or self.epoch != e.slot_epoch):
            epoch = list(e.slot_epoch)
            self.meet, self.epoch = e._meet(self.held["handle"], e.gen), epoch

    def _note(self, slot: int) -> None:
        """The slot now holds a start of the prompt: this request's own tokens."""
        self.meet[slot], self.epoch[slot] = self.e.slot_held[slot], self.e.slot_epoch[slot]

    def _command(self, name: str, slot: int | None, more: str = "") -> str:
        words = [name + ("I" if self.embeddings else ""), *([] if slot is None else [str(slot)])]
        keys = run_keys(self.keys, self.n, bool(self.out)) + more
        return f"{' '.join(words)} {self.left}{keys}" + (f" {self.embeddings}" if self.embeddings else "") + \
            f" {prompt_ref(self.held['handle'], self.extra)}"

    # ---- the locks

    def _take_lines(self, after_epoch: int | None = None):
        if not (yield from self.e._take_control(self.cancel, self._size(), after_epoch=after_epoch)):
            return False
        self.holding, self.born = True, self.e.gen
        return True

    def _give_lines(self) -> None:
        self.e.ctl.release()
        self.holding = False

    def _claim(self, slot: int) -> int:
        """With slot_cv: the slot is this request's; the engine process it is of."""
        self.e.slot_busy[slot] = True
        self.e.claim_slot(slot, self.session)
        return self.e.gen

    def _free(self, slot: int) -> None:
        with self.e.slot_cv:
            self.e.slot_busy[slot] = False
            self.e.slot_cv.notify_all()

    def _leave_queues(self) -> None:
        with self.e.slot_cv:
            self._leave_slot_line()
            self.e.admission.room_leave(self.place)
            self.e.slot_cv.notify_all()

    def _leave_slot_line(self) -> None:
        if self.ticket is not None:
            self.e.admission.leave(self.ticket)
            self.ticket = None

    def _lost_slot(self) -> bool:
        """The engine restarted while this request waited: it picks a slot of the new one."""
        self._attach(match=self.slot_gen != self.born)
        if self.slot_gen == self.born:
            return False
        self.slot = self.slot_gen = self.e._yielded = None
        return True

    # ---- the tokens

    def _pass_on(self):
        while self.pending:
            t = self.pending.pop(0)
            self.out.append(t)
            yield t

    def _soft(self) -> bool:
        return self.stop_soon is not None and self.stop_soon.is_set()

    def _expect(self, mode: str) -> None:
        """What the control lines bring next."""
        e = self.e
        self.reading = mode
        e._ctl_mode, e._ctl_result, e._yielded, e._ctl_erred = "solo" if mode == "solo" else "batch", None, None, False

    def _carry(self, final: bool) -> None:
        self.e._carry_run(self.carry, self.first, self.last0, final)

    # ---- the phases

    def _begin(self):
        """Solo when nobody else is there. With slot 0 as the solo session, a solo run on another slot's state is only possible
        when the engine runs it there (solo_any_slot); else every conversation stays in its own slot (a solo run would copy
        its conversation into slot 0 over the one that slot holds) and a lone request is a batch of one."""
        e = self.e
        if not self.holding:
            if not (yield from self._take_lines()):
                return None
            self._attach()
        self.solo_slot = None
        with e.slot_cv:
            any_slot = bool(e.info.get("solo_any_slot"))
            alone = not any(e.slot_busy) and e.waiting == 0 and (any_slot or not e.info.get("slot0_solo")) and self.left > 1
            if alone and any_slot:          # the slot holding the longest start, else a free one
                self.solo_slot = e.pick_slot(self._meets(), self._size(), self.session)
                if self.solo_slot is not None:
                    self.reserved, self.reserved_gen = self.solo_slot, self._claim(self.solo_slot)
                alone = self.solo_slot is not None
        return self._solo if alone else self._choose

    def _solo(self):
        e = self.e
        e._send(self._command("GEN" if self.solo_slot is None else "SGEN", self.solo_slot))
        self.run_from, self.run_size, asked = len(self.out), self._size(), False
        if self.solo_slot is not None:
            e._hold(self.solo_slot, 0)      # the run overwrites what the slot held
        self._expect("solo")

        def others():                       # a request waiting moves this one into a slot, if one can ever hold it
            with e.slot_cv:
                return e.waiting > 0
        for x in e._control(self.cancel, self.pending.append, stop_when=others, stop_soon=self.stop_soon):
            yield from self._pass_on()
            if x is None:
                asked = asked or self._give_way()
                yield None
        self.reading = None                 # DONE was read
        e._note_first_reused(self.first, self.last0)
        yield from self._pass_on()
        return self._after_solo()

    def _give_way(self) -> bool:
        """The solo read, before its first token, asked to wait in a slot for a much shorter prompt."""
        e = self.e
        if self.out or self.embeddings or self.yields >= e.YIELDS_MAX or \
                not e._shorter_waiting(self._size(), 2 if self.solo_slot is None else 1):
            return False
        if self.solo_slot is None:
            with e.slot_cv:
                self.reserved = e.pick_slot(self._meets(), self._size(), self.session)
                if self.reserved is not None:
                    self.reserved_gen = self._claim(self.reserved)
        if self.reserved is None:
            return False
        e._send(f"BYIELD {self.reserved}")  # (a solo run in a slot parks its read in that slot)
        return True

    def _after_solo(self):
        e = self.e
        if e._yielded is not None and self.reserved is not None and e._yielded[0] == self.reserved:
            self.slot, self.slot_gen, self.reserved, self.reserved_gen = self.reserved, self.reserved_gen, None, None
            return self._choose
        self._release_reserved()
        finish = e.last.get("finish") if isinstance(e.last, dict) else None
        self.left = self.max_new - len(self.out)
        over = self.cancel.is_set() or self._soft() or self.left <= 0 or finish in ("stop", "length", "error") or \
            (self.out and self.out[-1] in e.eos_ids())
        self._carry(bool(over))
        if over:
            return None
        self.extra = list(self.out)         # goes on in a batch slot
        return self._choose

    def _release_reserved(self, note: bool = True) -> None:
        if self.reserved is not None and self.e.gen == self.reserved_gen:
            if self.reserved == self.solo_slot:
                self.e._solo_kept(self.solo_slot, self.run_size, self.out[self.run_from:])
                if note:
                    self._note(self.solo_slot)
            self._free(self.reserved)
        self.reserved = self.reserved_gen = None

    def _choose(self):
        """A slot: the one holding this prompt's start, else the longest unused. It never waits for one with the control lines
        in hand: a read that gave way waits in its slot for them, and only its end frees that slot."""
        e, beat = self.e, time.monotonic()
        while self.slot is None:
            with e.slot_cv:
                stale = any(not e.slot_busy[b] and e.slot_held[b] > 0 and (b >= len(self.epoch) or self.epoch[b] != e.slot_epoch[b])
                            for b in e.slot_order)
                if not stale and not self._pick():
                    if self.holding:
                        self._give_lines()
                        e.slot_cv.notify_all()
                    e.slot_cv.wait(timeout=1.0)
                    if self.cancel.is_set():
                        return None
            if time.monotonic() - beat >= 10.0:
                beat = time.monotonic()
                yield None
            if stale:                       # what it covers of the prompt is asked again
                if not self.holding and not (yield from self._take_lines()):
                    return None
                self._attach()
        return self._ready

    def _pick(self) -> bool:
        """With slot_cv: takes a free slot when it is this request's turn."""
        e, meets = self.e, self._meets()
        # a request not yet entitled to ask for room holds no place in the slot line
        if not e.admission.room_may_ask(self.place, e.slot_ends, not any(e.slot_busy)):
            self._leave_slot_line()
        elif self.ticket is None:
            self.ticket = e.admission.join()
        slot = e.pick_slot(meets, self._size(), self.session)
        if self.ticket is None or slot is None or not e.admission.may_go(self.ticket, resumes(slot, meets, self._size())):
            return False
        self.slot, self.slot_gen = slot, self._claim(slot)
        self._leave_slot_line()
        e.slot_cv.notify_all()
        return True

    def _ready(self):
        """The control lines again, after waiting requests when its read gave way."""
        e = self.e
        if not self.holding:
            if not (yield from self._take_lines()):
                return None
            if self._lost_slot():
                return self._choose
        if e._yielded is not None:
            e._hold(self.slot, e._yielded[1])
            self._note(self.slot)
            e._yielded = None
            self.yields += 1
            self._give_lines()
            with e.slot_cv:
                epoch = e.ctl_epoch
            if not (yield from self._take_lines(after_epoch=epoch)):
                return None
            if self._lost_slot():
                return self._choose
        return self._admit

    def _admit(self):
        e, slot = self.e, self.slot
        context = int((e.info or {}).get("slot_context") or 0) or e.max_context
        room = context - self._size() - SLOT_MARGIN
        if self.left < 1 or room < 1:
            if self.out or self.left < 1:
                self._carry(True)
                return None
            raise room_error(self._size(), context)
        self.left = min(self.left, room)
        while not e.slot_q[slot].empty():
            e.slot_q[slot].get_nowait()
        with e.slot_cv:                     # another request waits to be admitted: the engine waits for it before its next round
            more = " more=1" if e.waiting > 0 else ""
        e._send(self._command("BGEN", slot, more))
        e._hold(slot, 0)                    # admission overwrites the slot
        self._expect("admit")
        asked = False

        def ask_yield():                    # a shorter request waits: the read gives way at its next chunk boundary
            nonlocal asked
            if not asked and not self.embeddings and self.yields < e.YIELDS_MAX and e._shorter_waiting(self._size()):
                e._send(f"BYIELD {slot}")
                asked = True
        for x in e._control(self.cancel, self.pending.append, idle=ask_yield):
            yield from self._pass_on()
            if x is None:
                ask_yield()
                yield None
        return (yield from self._admitted())

    def _admitted(self):
        e, said = self.e, self.e._ctl_result
        if said and said[0] == "wait":
            self.reading = None
            return self._wait_for_room
        e._note_first_reused(self.first, self.last0)
        goes_on = bool(said and said[1])
        self.reading = "slot" if goes_on else None
        yield from self._pass_on()
        if not goes_on and e._yielded is not None and e._yielded[0] == self.slot and not self.cancel.is_set():
            return self._ready              # gave way: again after the shorter request
        self._leave_queues()
        self._give_lines()
        if not goes_on:
            return None
        silent = len(said) > 2 and bool(said[2])
        self.slot_from = len(self.out) - (0 if silent else 1)   # the admission's token, if any; the slot feeds it first
        return self._in_slot

    def _wait_for_room(self):
        """No KV room for it now: the slot goes back and the request asks again once a slot ends."""
        e = self.e
        with e.slot_cv:
            e.admission.room_refused(self.place, e.slot_ends)
        self._free(self.slot)
        self.slot = self.slot_gen = None
        self._give_lines()
        beat = time.monotonic()
        while True:
            if self.cancel.is_set():
                return None
            with e.slot_cv:
                if e.admission.room_may_ask(self.place, e.slot_ends, not any(e.slot_busy)):
                    break
                e.slot_cv.wait(timeout=1.0)
            if time.monotonic() - beat >= 10.0:
                beat = time.monotonic()
                yield None
        if self.held["gen"] == e.gen:
            # the engine holds a bounded number of prompts and newer requests' may have pushed this one out while it waited: it
            # is held again before the request asks again
            e._send(f"PFREE {self.held['handle']}")
            self.held["handle"], _ = e._hold_prompt(self.ids, self.embeddings)
        return self._choose

    def _in_slot(self):
        """The slot's windows until its BDONE."""
        e, slot, lps, going_solo = self.e, self.slot, [], False
        while True:
            if not going_solo and self._soft():
                self._stop_slot()           # the windows under way still come, then BDONE
            try:
                line = e.slot_q[slot].get(timeout=10.0)
            except queue.Empty:
                if self.cancel.is_set():
                    self._stop_slot()
                yield None
                continue
            if line is None:
                self.reading = None
                raise e._died()
            word, _, rest = line.partition(" ")
            if word == "BP":                # a kept pick's logprobs, ahead of its BT line
                lps.append(logprob_line(rest.split()[1:]))
            elif word == "BT":
                picks = [int(x) for x in rest.split()[1:]]
                e._count_window(len(picks))
                for t, lp in zip(picks, lps + [None] * len(picks)):     # a window's tokens for this slot, in order
                    t = logprob_token(t, lp)
                    self.out.append(t)
                    if self.cancel.is_set():
                        self._stop_slot()
                    else:
                        yield t
                lps = []
                if not self.stop_sent and not self.cancel.is_set() and \
                        e._may_go_solo(self.max_new - len(self.out), self.solo_again, self.embeddings):
                    going_solo = self._stop_slot()      # alone now
            elif word == "BDONE":
                return self._slot_done(line.split(), going_solo)

    def _stop_slot(self) -> bool:
        if not self.stop_sent:
            self.e._send(f"BSTOP {self.slot}")
            self.stop_sent = True
        return True

    def _slot_done(self, f: list[str], going_solo: bool):
        e, slot, made = self.e, self.slot, len(self.out) - self.slot_from
        self.reading = None
        e._note_bdone(slot, f)
        e._bdone_last(f)
        e._hold(slot, self._size() + made - 1 if made > 0 else 0)   # the prompt and every token fed: all but the last
        self._note(slot)
        again = going_solo and f[3:4] == ["cancel"] and not self.cancel.is_set() and len(self.out) < self.max_new and \
            not (self.out and self.out[-1] in e.eos_ids()) and not self._soft()
        self._carry(not again)
        if not again:
            return None
        if e.gen == self.slot_gen:
            e.slot_used[slot] = time.time()
            self._free(slot)
        self.slot = self.slot_gen = self.slot_from = None
        self.stop_sent = False
        self.extra, self.left = list(self.out), self.max_new - len(self.out)
        self.solo_again += 1
        return self._begin

    # ---- the end

    def _leave(self) -> None:
        """Also after a consumer that left early, or an error: what the engine still owes is read, and what the request holds is
        given back."""
        e = self.e
        self._leave_queues()
        try:
            self._drain()
        except EngineDied:
            pass
        if self.holding:
            self._give_lines()
        self._release_reserved(note=False)
        if self.slot is None or e.gen != self.slot_gen:
            return
        e.slot_used[self.slot] = time.time()
        if self.reading != "slot":
            return self._free(self.slot)
        e._hold(self.slot, 0)
        made = len(self.out) - self.slot_from if self.slot_from is not None else 0
        f = e._release_slot_when_done(self.slot, self._size() + made if made > 0 else None, wait_s=e.BDONE_WAIT_S, cancel=self.cancel)
        if f is not None:
            e._bdone_last(f)
            self._carry(True)
        elif isinstance(e.last, dict):      # the BDONE is still to come: the DONE before it counted another request's
            for k in ("drafts_accepted", "drafts_offered", "windows"):
                e.last.pop(k, None)
            self.carry[:] = [0, 0, 0]

    def _drain(self) -> None:
        """What the control lines still owe."""
        e, owed = self.e, self.reading
        if owed not in ("solo", "admit"):
            return
        self.reading = None
        if e.gen != self.born or not e.alive() or e._ctl_erred:     # nothing comes any more, or it ended on the engine's ERR
            return
        e._send("STOP")
        line = e._drain_control(*(["DONE"] if owed == "solo" else ["BADM", "BWAIT"]), born=self.born)
        if line and line.startswith("BADM ") and line.split()[2:3] in (["1"], ["2"]):
            self.reading = "slot"           # it was read to its end before the STOP
            return
        self._carry(True)                   # a request that ran in earlier runs too
