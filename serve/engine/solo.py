"""One request on an engine without batch slots: GEN, GENI or GENT, and the lines that come back up to its DONE."""
from __future__ import annotations

import queue
import threading
import time

from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine.errors import EngineDied
from serve.engine.protocol import request_err, sampling_keys
from serve.prompt import PromptText

# While a prompt is read the engine may be silent for longer: before the first PP line by the chunk's tokens at PP_FLOOR_TOK_S,
# afterwards a chunk may take PP_SLACK x the previous one's time.
PP_CHUNK_MAX = 32768
PP_FLOOR_TOK_S = 50.0
PP_SLACK = 3.0
HEARTBEAT_S = 10.0
POLL_S = 0.5            # between two looks at `cancel` while no line comes


class Patience:
    """How long the engine may say nothing: `silence` seconds, and as long as its next chunk of the prompt should take."""

    def __init__(self, silence: float, tokens: int):
        self.silence, self.read_to = silence, 0
        self.expect(tokens)

    def expect(self, tokens: int) -> None:
        """A prompt of `tokens` is to be read."""
        self.allowed = self.silence + min(tokens, PP_CHUNK_MAX) / PP_FLOOR_TOK_S

    def chunk(self, read_to: int, rate: float) -> None:
        """The prompt is read up to `read_to`, the last chunk at `rate` tokens a second: the next one is as long."""
        size, self.read_to = read_to - self.read_to, read_to
        if rate > 0 and size > 0:
            self.allowed = max(self.silence, PP_SLACK * size / rate)

    def writes(self) -> None:
        """The reply has begun."""
        self.allowed = self.silence

    def left(self, quiet: float) -> float:
        """The rest after `quiet` seconds without a line."""
        return self.allowed - quiet if self.silence > 0 else float("inf")


def generate_line(ids, max_new: int, sampling: dict | None, embeddings=None) -> str:
    """The command of a request, a text's with the text behind it."""
    keys = f"{max_new}{sampling_keys(sampling or {})}"
    if isinstance(ids, PromptText):
        spans = ids.byte_spans()
        plain = " plain=" + ",".join(f"{a}:{b}" for a, b in spans) if spans else ""
        return f"GENT {keys}{' clip=1' if ids.clip else ''} {len(ids.text.encode('utf-8'))}{plain}\n{ids.text}"
    listed = ",".join(str(int(t)) for t in ids)
    return (f"GENI {keys} {embeddings} {listed}" if embeddings else f"GEN {keys} {listed}") + "\n"


class SoloRequest:
    def __init__(self, engine, ids, max_new, sampling, cancel, embeddings, stop_soon):
        self.e, self.cancel, self.stop_soon = engine, cancel, stop_soon
        self.text = ids if isinstance(ids, PromptText) else None
        self.line = generate_line(ids, int(max_new), sampling, embeddings)
        self.patience = Patience(float(engine.silence_s or 0), len(ids))
        self.lp = None              # the P line of the next T line (logprobs)
        self.softened = False       # STOP was sent for `stop_soon`
        self.over = False           # nothing more comes for this request

    def run(self):
        self.e._write(self.line)
        try:
            yield from self._lines()
        finally:
            if not self.over:       # the consumer left early
                self._drain()

    def _lines(self):
        heard = beat = time.monotonic()
        while not self.over:
            if self.stop_soon is not None and self.stop_soon.is_set() and not self._soften():
                return
            left = self.patience.left(time.monotonic() - heard)
            if left <= 0:
                self.over = True    # nothing is listening: no STOP, no drain
                raise self.e._silent(f"the engine said nothing for {time.monotonic() - heard:.0f} s during the request")
            try:
                line = self.e.lines.get(timeout=min(POLL_S, left))
            except queue.Empty:
                if self.cancel.is_set():
                    return
                now = time.monotonic()
                if now - beat >= HEARTBEAT_S and self.patience.left(now - heard) > 0:   # (a slow consumer would hide the end)
                    beat = now
                    yield None
                continue
            heard = beat = time.monotonic()     # any line counts as output
            if line is None:
                self.over = True
                raise self.e._died()
            word = line.split(" ", 1)[0]
            if word not in self.ON:
                continue
            for item in self.ON[word](self, line):
                if self.cancel.is_set():
                    return
                yield item

    def _soften(self) -> bool:
        """STOP, once; the windows under way still come. False from an engine that cannot stop early."""
        if not self.e.can_stop:
            return False
        if not self.softened:
            self._stop()
            self.softened = True
        return True

    def _stop(self) -> None:
        try:
            self.e._write("STOP\n")
        except EngineDied:
            pass                    # its end comes as a line

    # ---- the lines of a reply: what each says, and what goes to the consumer (None: a heartbeat)

    def _logprobs(self, line: str) -> tuple:
        self.lp = logprob_line(line.split()[1:])
        return ()

    def _token(self, line: str) -> tuple:
        self.patience.writes()
        t, self.lp = logprob_token(int(line[2:]), self.lp), None
        return (t,)

    def _counted(self, line: str) -> tuple:
        """The engine tokenized the text."""
        f = line.split()
        if self.text is not None and len(f) >= 3 and f[1].isdigit() and f[2].lstrip("-").isdigit():
            self.text.set_counted(int(f[1]), int(f[2]))
            self.patience.expect(int(f[1]))
        return (None,)

    def _chunk(self, line: str) -> tuple:
        f = line.split()
        if self.e._note_chunk(f):
            self.patience.chunk(int(f[1]), self.e.prefill_tok_s_mean or 0.0)
        return (None,)

    def _live(self, line: str) -> tuple:
        """Inside a chunk: only the display moves."""
        self.e._note_live(line)
        return (None,)

    def _resumed(self, line: str) -> tuple:
        """Reused tokens: the first chunk starts after them."""
        self.e._note_resume(line)
        self.patience.read_to = self.e.prompt_progress().get("cache", self.patience.read_to)
        return ()

    def _finished(self, line: str) -> tuple:
        self.e._parse_done(line)
        self.over = True
        return ()

    def _refused(self, line: str) -> tuple:
        self.over = True
        err = line[4:].strip()
        raise request_err(err, self.text.explain(err) if self.text is not None else None)

    ON = {"P": _logprobs, "T": _token, "PT": _counted, "PP": _chunk, "PL": _live, "RESUME": _resumed, "DONE": _finished,
          "ERR": _refused}

    def _drain(self) -> None:
        """STOP, then the lines up to DONE. Never a wait without an end: the caller holds the turn. With STOP the whole of it
        gets the current allowance; without it the engine runs to max_new, so each line only has to come in time."""
        if self.e.can_stop:
            self._stop()
        heard = time.monotonic()
        while True:
            left = self.patience.left(time.monotonic() - heard)
            try:
                line = self.e.lines.get(timeout=min(max(left, 0.001), threading.TIMEOUT_MAX))
            except queue.Empty:
                raise self.e._silent("the engine did not finish the request after it was stopped (STOP) "
                                     f"within {self.patience.allowed:.0f} s") from None
            if line is None or line.startswith("ERR"):
                return
            if line.startswith("DONE"):
                return self.e._parse_done(line)
            if not self.e.can_stop:
                heard = time.monotonic()
