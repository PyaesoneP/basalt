"""A reply while its tokens arrive, the calculations: what a token adds to the stream, when a pass of the engine is over,
and what the next pass goes on with.

serve/turn.py is the action: it runs the engine's passes, holds the turn and writes the status. A reply here has no engine,
no lock and no clock. Its passes: `begin_pass` gives the tokens one may write; `take` a token's items for the client,
`decide` whether the pass ends with it; `next_pass` the tokens the reply goes on with, which `write` shows; `go_on` makes the
next prompt; `finish` the last items.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, Channels, entry as logprob_entry
from serve.frontend import Event
from serve.prompt import CTX_SLACK, REPLY_KEY, PromptText, overflow_error
from serve.turn_events import cut_at_stops, done_result, live_state
from serve.util.text import Detokenizer, StopMatcher, stop_strings

WRAP_SOFT_MAX = 32          # tokens a budget wrap that stops the engine softly may keep past the budget


def stop_matcher(sampling: dict | None) -> StopMatcher | None:
    stops = stop_strings(sampling)
    return StopMatcher(stops) if stops else None


class Reply:
    """A raw completion: every decoded piece goes out as ("piece", text)."""

    def __init__(self, tok, stop_ids, sampling: dict | None, max_new: int, marks=None):
        self.tok, self.stop_ids, self.sampling, self.max_new = tok, stop_ids, sampling, max_new
        self.detok, self.stops = Detokenizer(tok, marks), stop_matcher(sampling)
        self.ids = self.prompt = None       # the request's prompt; the next pass's, which goes on from it
        self.n, self.n0 = 0, 0              # tokens written, before this pass
        self.finish_reason = "length"
        self.raw_ids: list[int] = []        # every generated id
        self.events: list[Event] = []       # the last token's, as the status notes them
        self.soften = False                 # the engine should end the pass at its own pace
        self.can_soften = False             # it can
        self.note: str | None = None        # what the console is told

    def loaded(self, ids, context: int, can_soften: bool) -> None:
        """The engine that writes it is up."""
        self.ids = self.prompt = ids
        self.can_soften = can_soften

    def opening(self) -> list[tuple]:
        return []

    def begin_pass(self) -> int:
        """The tokens the pass may write."""
        self.n0, self.soften = self.n, False
        self.settle(0)
        return self.max_new - self.n

    def settle(self, context: int) -> None:
        """The engine has counted a text prompt and cut the reply to the context's room."""
        if isinstance(self.ids, PromptText) and self.ids.max_new:
            self.max_new = self.ids.max_new

    def take(self, t: int) -> list[tuple] | None:
        """What the token adds to the stream; None: it ends the reply."""
        if t in self.stop_ids:                      # not part of the reply
            self.finish_reason = "stop"
            return None
        self.n += 1
        self.raw_ids.append(t)
        piece = self.detok.push(t)
        if self.stops is not None:
            piece = self.stops.push(piece)
        self.events = [Event("content", piece)] if piece else []
        return [("piece", piece)] if piece else []

    def decide(self, answer_now: bool) -> bool:
        """Whether the pass ends with the token just taken."""
        if self.stops is not None and self.stops.hit is not None:
            self.finish_reason = "stop"
            return True
        return False

    def state(self) -> str:
        return "answering"

    def in_thinking(self) -> bool:
        return False

    def next_pass(self, drained: bool, cancelled: bool) -> list[int] | None:
        """The tokens the reply goes on with after the pass, whose stream ran to its end if `drained`; None: it is over."""
        return None

    def finish(self) -> list[tuple]:
        """The items after the last token."""
        if self.stops is not None and self.stops.hit is None and self.stops.held:
            return [("piece", self.stops.flush())]  # the held tail was no stop string
        return []

    def result(self, timings: dict | None) -> dict:
        # the prompt's tokens as the engine counted them: before it read a text prompt their number is an estimate
        return done_result(self.finish_reason, self.n, timings, 0, len(self.ids), self.stops.hit if self.stops is not None else None)


@dataclass(frozen=True)
class Thinking:
    """How the thinking of a request is held."""
    on: bool
    budget: int | None = None                                   # tokens, as the request or the server's default says
    loop_tokens: int = 0                                        # the same token so often in a row ends it (0: never)
    answer_budget: Callable[[int, int | None], int | None] = lambda max_new, budget: budget   # with room left to answer
    close: str = ""                                             # what ends it
    wrap_up: str = ""                                           # and says that its budget is spent


class ChatReply(Reply):
    """A chat reply. A pass ends early, with `why`, where the thinking has to be closed or a forced call opened; the next one
    then goes on from what was written: "budget" (spent), "loop" (one token repeated), "asked" (the client's answer now),
    "ended" (the turn ended inside the thinking), "opens" (the thinking is over, the forced call follows), "resume" (the
    engine stopped where nothing can be put in)."""

    def __init__(self, tok, stop_ids, sampling, max_new, parser, thinking: Thinking, force: str | None = None, marks=None):
        super().__init__(tok, stop_ids, sampling, max_new, marks)
        self.parser, self.thinking = parser, thinking
        self.channels = Channels(thinking.on) if (sampling or {}).get(LOGPROBS_KEY) is not None else None
        self.has_grammar = isinstance((sampling or {}).get(GRAMMAR_KEY), dict)
        self.budget, self.budget_ready = thinking.budget if thinking.on else None, False
        self.thought = 0                    # tokens of the thinking since it opened, as the budget counts them
        self.thinking_n = 0                 # all of them
        self.answered = False               # some of the answer or a call is out
        self.run_id, self.run_n = None, 0   # the token the thinking repeats, and how often in a row
        self.closed_early = False
        self.tail = ""                      # the last characters written
        self.reply_at = self.grammar_at = None   # where in the prompt the reply begins, and what the grammar holds
        self.why, self.seg = None, []       # this pass: why it ended early, its tokens
        self.may_think = False              # it began inside the thinking
        self.cap, self.capped, self.over = 0, False, False   # its most tokens; the budget sets them; the budget is spent
        self.settled = False                # the engine's count was applied
        # without thinking the prompt ends with the forced opening: the parser reads it as if the model had written it
        self.opened = force if force and not thinking.on else ""
        self.force = None if self.opened else force
        self.first = parser.feed("".join(map(self.detok.push, tok.encode(self.opened, parse_special=True)))) if self.opened else []

    # ---- a pass

    def loaded(self, ids, context: int, can_soften: bool) -> None:
        if self.opened and self.has_grammar and not (isinstance(ids, PromptText) and not ids.tail):
            opened = len(self.tok.encode(ids.tail if isinstance(ids, PromptText) else self.opened, parse_special=True))
            if isinstance(ids, PromptText):
                ids, self.max_new = ids.resolve(self.max_new, context)
            self._hold_from(len(ids) - opened, len(ids))
        super().loaded(ids, context, can_soften)

    def opening(self) -> list[tuple]:
        return [("event", ev) for ev in self.first]

    def begin_pass(self) -> int:
        """A thinking budget caps the pass itself, so the engine stops on the budget's token and holds exactly what was kept:
        the next pass extends its live state instead of reading the overshoot again through the prompt path (which rounds
        differently from decoding). A text prompt the engine may clip learns its cap, and so its budget, from the engine's
        count (`settle`)."""
        self.n0, self.why, self.seg, self.over, self.soften = self.n, None, [], False, False
        if not (isinstance(self.ids, PromptText) and self.ids.clip):
            self._set_budget()
        self.cap = self.max_new - self.n
        self.may_think = self.parser.state == "reasoning"
        self.capped = bool(self.budget) and self.may_think and self.budget - self.thought < self.cap
        if self.capped:
            self.cap = max(1, self.budget - self.thought)
        return self.cap

    def settle(self, context: int) -> None:
        """The engine answers with the cap of this pass: only a number below what the pass asked for is a clip (the context's
        room), and it lowers the total. A pass capped by the thinking budget comes back as the budget and must not replace
        the client's cap."""
        ids = self.ids
        text = isinstance(ids, PromptText)
        if text and ids.n is None:
            return
        if text and not self.settled:
            self.settled = True
            if not ids.clip and context > 0 and ids.n + CTX_SLACK + self.max_new > context:
                raise overflow_error(ids.n, self.max_new, context)     # the whole cap must fit, as an id prompt's does
            if ids.max_new and ids.max_new < self.cap:
                self.max_new = min(self.max_new, self.n0 + ids.max_new)
                self.cap = ids.max_new
                if self.budget_ready:                                   # a budget set from the cap the engine cut
                    self.budget, self.budget_ready = self.thinking.budget, False
            if ids.clip and context - CTX_SLACK - ids.n >= 1:           # a later pass must not overflow the context
                self.max_new = min(self.max_new, self.n0 + context - CTX_SLACK - ids.n)
        if self._set_budget():
            # the pass the engine settled ends on the budget only if the budget is past its cap; a block dialect is still
            # "between" before its thinking block opens (the rule of begin_pass)
            self.capped = bool(self.budget) and self.may_think and self.budget - self.thought >= self.cap

    def take(self, t: int) -> list[tuple] | None:
        parser = self.parser
        if t in self.stop_ids:
            if parser.state == "reasoning" and not self.closed_early and self._clean():
                self.why = "ended"                  # the end token is not part of the reply
            else:
                self.n, self.finish_reason = self.n + 1, "stop"
                self.raw_ids.append(t)
            return None
        self.seg.append(t)
        same = parser.state == "reasoning" and t == self.run_id
        self.run_n = self.run_n + 1 if same else int(parser.state == "reasoning")
        if parser.state == "reasoning":
            self.run_id = t
        return self._show(t, logprob_entry(self.tok, t) if self.channels is not None and getattr(t, "lp", None) is not None else None)

    def decide(self, answer_now: bool) -> bool:
        if super().decide(answer_now):
            return True
        thinking, clean = self.parser.state == "reasoning", self._clean()
        if self.thinking.loop_tokens and self.run_n >= self.thinking.loop_tokens and thinking and clean:
            self.why = "loop"
        elif self.budget and thinking:
            self.thought += 1
            self._spend(clean)
        if self.why is None and answer_now and thinking:
            if self.can_soften:
                self.soften = True                  # the close follows the engine's last token
            elif clean:
                self.why = "asked"
        if self.why is None and self.force:
            if any(ev.kind in ("tool_start", "tool_call") for ev in self.events):
                self.force = None                   # the model writes a call of its own
            elif self.parser.state == "content" and clean:
                self.why = "opens"                  # at a clean point right after the thinking
        return self.why is not None

    def state(self) -> str:
        return live_state(self.parser.state, self.thinking.on, self.answered)

    def in_thinking(self) -> bool:
        return self.parser.state == "reasoning"

    # ---- between passes

    def next_pass(self, drained: bool, cancelled: bool) -> list[int] | None:
        if drained and self.n < self.max_new and not cancelled:
            closes = self.parser.state == "reasoning" and self._clean()     # else a split tag or character, or it ended
            if self.capped and self.n - self.n0 >= self.cap:
                self.why = "budget" if closes and self.thought >= self.budget else "resume"
            if self.soften:
                self.why = ("budget" if self.over else "asked") if closes else "resume"
        if self.why is None or cancelled:
            return None
        self.forced_here = bool(self.force) and self.why not in ("opens", "resume")
        extra = {"ended": self._after_end, "opens": self._open_call, "resume": list}.get(self.why, self._wrap)()
        if self.why != "resume" and self.max_new - self.n - len(extra) < 1:     # no room to answer
            self.finish_reason = "stop" if self.why == "ended" else "length"
            return None
        self.note = {"ended": "the model ended while thinking, closing it for an answer",
                     "asked": f"answer now: closing the thinking after {self.thinking_n} tokens",
                     "loop": f"thinking repeated one token {self.run_n} times, ending it",
                     "budget": f"thinking budget reached ({self.thought} tokens), wrapping up"}.get(self.why)
        self.seg_written, self.extra = list(self.seg), extra
        return extra

    def write(self, t: int) -> list[tuple]:
        """A token the server wrote itself: it has no log probability of its own."""
        return self._show(t, None)

    def go_on(self) -> bool:
        """The next prompt extends this one, so the engine keeps its prefix; False when a stop string has ended the reply."""
        if self.stops is not None and self.stops.hit is not None:
            self.finish_reason = "stop"
            return False
        base = len(self.prompt.ids()) if isinstance(self.prompt, PromptText) else len(self.prompt)
        self.prompt = self.prompt + self.seg_written + self.extra
        # the engine takes no turn checkpoint inside the reply this prompt now carries
        self.reply_at = base if self.reply_at is None else self.reply_at
        self.sampling = {**(self.sampling or {}), REPLY_KEY: self.reply_at}
        if self.has_grammar:
            at = self.grammar_at if self.grammar_at is not None else base
            self._hold_from(at if self.why == "resume" else base + len(self.seg_written) if self.why == "opens" or self.forced_here else None,
                            len(self.prompt))
        return True

    # ---- its end

    def finish(self) -> list[tuple]:
        evs = cut_at_stops(self.stops, self.parser.finish())
        hit = self.stops is not None and self.stops.hit is not None
        if hit and self.finish_reason == "length":
            self.finish_reason = "stop"
        items = []
        if self.channels is not None:
            if hit:
                self.channels.pending.clear()       # the stop string's tokens: not in the answer
            items = [("logprobs", x) for x in self.channels.finish(evs)]
        items += [("event", ev) for ev in evs]
        if self.stops is not None and not hit and self.stops.held:
            items.append(("event", Event("content", self.stops.flush())))   # the held tail was no stop string
        return items

    def result(self, timings: dict | None) -> dict:
        return {**super().result(timings), "reasoning_tokens": self.thinking_n}

    # ---- parts

    def _clean(self) -> bool:
        """No held tag, no split character: the server can write here."""
        return not self.parser.buf and not self.detok.pending()

    def _set_budget(self) -> bool:
        if not self.thinking.on or self.budget_ready:
            return False
        self.budget, self.budget_ready = self.thinking.answer_budget(self.max_new, self.budget), True
        return True

    def _spend(self, clean: bool) -> None:
        """One token more of the thinking. A pass that the budget caps ends by itself."""
        if not clean:
            return
        if self.thought >= self.budget and not self.over and not (self.capped and self.n - self.n0 >= self.cap):
            if self.capped or not self.can_soften or self.max_new - self.n < 2 * WRAP_SOFT_MAX:
                self.why = "budget"
            else:       # the engine stops at its own pace, and what it still writes is kept: the next pass extends what it holds
                self.soften = self.over = True
        elif self.over and self.thought >= self.budget + WRAP_SOFT_MAX:
            self.why = "budget"                     # it did not stop soon enough: the answer keeps its room

    def _show(self, t: int, lp: dict | None) -> list[tuple]:
        self.n += 1
        self.raw_ids.append(t)
        before = self.parser.state
        self.thinking_n += before == "reasoning"
        piece = self.detok.push(t)
        self.tail = (self.tail + piece)[-2:]
        self.events = evs = cut_at_stops(self.stops, self.parser.feed(piece))
        self.answered |= any(ev.kind in ("content", "tool_start", "tool_call") for ev in evs)
        items = [("logprobs", x) for x in self.channels.token(lp, before, self.parser.state, evs)] if self.channels is not None else []
        return items + [("event", ev) for ev in evs]

    def _encode(self, text: str) -> list[int]:
        """`text`, then the forced call's opening."""
        text, self.force = text + (self.force or ""), None
        return self.tok.encode(text, parse_special=True)

    def _after_end(self) -> list[int]:
        self.closed_early = True
        return self._encode(self.thinking.close)

    def _wrap(self) -> list[int]:
        self.budget = None
        force, wrap_up = self.force, self.thinking.wrap_up if self.why == "budget" else ""
        extra = self._encode(wrap_up or self.thinking.close)
        if wrap_up and self.max_new - self.n - len(extra) < 1:      # the wrap-up must not cost the answer
            self.force = force
            extra = self._encode(self.thinking.close)
        return extra

    def _open_call(self) -> list[int]:
        """After the blank line the template puts before a call."""
        return self._encode("\n" * max(0, 2 - (len(self.tail) - len(self.tail.rstrip("\n")))))

    def _hold_from(self, at: int | None, size: int) -> None:
        """The grammar holds the prompt's tokens from `at` on (None: none of them)."""
        self.grammar_at = at if at is not None and 0 < at < size else None
        self.sampling = {k: v for k, v in (self.sampling or {}).items() if k != GPROMPT_KEY}
        if self.grammar_at is not None:
            self.sampling[GPROMPT_KEY] = self.grammar_at
