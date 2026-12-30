"""ProcessEngine: one resident `basalt --serve` child process, driven over stdin and stdout.

Protocol (one line each):
  * start: stdout `INFO k=v ...` lines, then `READY <ctx> [stop]` (stop: STOP is honoured mid-request).
  * solo: `GEN <max_new> [k=v ...] <ids>` (GENI with embeddings) -> `T <id>`, `PP <read> <total> ...`,
    `RESUME <n>`, then `DONE ...` (its last field: the run's decode windows); `STOP` ends it early. With `logprobs=K` each `T` line follows its
    `P <id> <lp> [<id>:<lp> ...]` line (the pick's log probability and the K likeliest tokens). `ERR ...` is a failure; a prompt that does not fit the
    context is `ERR <context_overflow|context_no_room> prompt=N [max_new=N] context=N [slot=N]: <message>`.
  * any time after READY: `CONV parked=N bytes=N evictions=N refused=N [restored=N restored_ms=X]`, the conversation cache's
    figures after a park or a restore (never a reply line, like INFO).
  * solo, text (INFO text_prompt=1): `GENT <max_new> [k=v ...] <nbytes> [plain=a:b,...]`, a newline, then nbytes of
    raw UTF-8: the engine tokenizes (control literals on; `plain` byte spans are text) and answers like a GEN, with
    `PT <n> <max_new>` before the first PP line. `clip=1` cuts max_new to the room the context leaves after the prompt.
    The slot and batch forms are SGENT and BGENT; the server uses only GENT.
  * held prompts (--batch): `PROMPT <nbytes> [plain=a:b,...]` + text (the engine tokenizes) or `PROMPTI [img] <ids>` ->
    `PROMPT <handle> <n>` at once, even while a request runs (or `PROMPT ERR <why>`). `PMATCH <handle>` -> `PMATCH
    <handle> <match>:<held> ...`, one pair per slot: the tokens of the prompt the slot's idle conversation continues
    (its reply the client sent back, cut into other pieces, still counts; another conversation sharing a head does not)
    and the tokens it holds.
    `BGEN`/`SGEN` then name the prompt where the ids go: `#<handle>[+<id>,...]` (the ids a request that ran in several
    engine runs adds after it); `PFREE <handle>` drops it.
  * batch slots: `BGEN <slot> ...` -> `BADM <slot> <continues>`, `BT <slot> <id>`, `BDONE <slot> <n> <finish> <ms> [<drafts accepted> <drafts offered> [<windows>]]`
    (finish `room`: the KV pool had no room for the slot to go on); `BWAIT <slot>` instead of BADM: the KV pool has no
    room for the request now, it waits for a slot's BDONE and asks again; with
    `logprobs=K`, one `BP <slot> <id> <lp> [...]` line per kept pick ahead of its `BT` line;
    `BSTOP <slot>`; `BYIELD <slot>` makes a long prompt read give way (answered by `YIELDED <slot> <n>`);
    `more=1` on a BGEN: another request waits to be admitted, so the engine waits briefly for its lines before its next round.
  * solo in a slot (INFO solo_any_slot=1): `SGEN <slot> <max_new> [k=v ...] <ids>` (SGENI with embeddings) is a GEN on
    that slot's own state, answered like a GEN.
  * `VRAM [mib]` -> `VRAM k=v ...`; `QUIT` ends the engine.
  * `ENC <image> <out> [<image> <out> ...]` (--vision): one `ENC OK <n> <nx> <ny> <ms>` per image, or `ENC ERR`;
    `ENCV <video> <out> [k=v ...]`: one `ENC OK <groups> <nx> <ny> <ms> <time,...>`, or `ENC ERR`. At start a
    `VIDEO on|off ...` line says whether the encoder reads video.
  * Requests share one pipe, serialized by the service FIFO (batch: by the `ctl` lock).
"""
from __future__ import annotations

import json
import os
import queue
import signal
import subprocess
import threading
import time
from pathlib import Path

from serve.api.logprobs import parse_line as logprob_line, token as logprob_token
from serve.engine import lifeline, suspend
from serve.engine.console import LINES as CONSOLE_LINES, ConsoleLines
from serve.engine.flags import flag_value
from serve.engine.errors import EngineDied, EngineError, EngineSilent, EngineStartError, EngineStuck, WakeBlocked
from serve.engine.lines import (AUTO_FLAGS, conversation_facts, engine_line, frame_pipes, info_facts, log_unparsed,
                                pump_lines, relay_auto_flags, stamped_writer)
from serve.engine.batched import BatchedRequest
from serve.engine.protocol import request_err
from serve.engine.solo import SoloRequest
from serve.engine.slots import AdmissionQueue, pick_slot
from serve.prompt import PromptText
from serve.util import vram
from serve.util.loglevel import unstamp
from serve.engine.progress import narrate_start, start_errors, start_failure_hint, start_last_line


# A running request whose engine prints nothing for this long is out of step: the engine is ended and the request
# fails. ProcessEngine.silence_s overrides it (0: wait forever).
ENGINE_SILENCE_S = 300.0
# The read of the engine's READY line has a timeout: a blocking read that never returns would hold the request turn
# for good (the engine sits idle, so no watchdog fires). Generous: a cold model load is not a hang. A process that
# says nothing for this long is ended, and the next request starts it again.
ENGINE_READY_S = 900.0
QUIT_S = 20.0            # an engine's time to end after QUIT
QUIT_DISK_S = 300.0      # ... with a disk tier (it writes the conversations it holds first)


REQUEST_LINES = False    # --request-lines: echo each request's DONE figures on stdout
# Engine lines for an unrecoverable verifier: the process may stay alive and print DONE, but must take no more requests.
FATAL_PREFIXES = ("ERR verify: timed out at layer ", "ERR verify batch: timed out at layer ",
                  "ERR verify: an earlier window never finished", "ERR verify batch: an earlier window never finished")
class ProcessEngine:
    """The resident engine process. Per-request sampling goes as `k=v` keys between max_new and the ids;
    an absent or zero temperature is greedy and not forwarded."""
    silence_s = ENGINE_SILENCE_S         # kept across restart()
    silent_note = None                   # why the server ended a silent engine
    last_err = None                      # an ERR that was the last stdout line
    slot_drafts = {}                     # batch slot -> (accepted, offered, time) of its last BDONE, counts None when absent
    batch = 0                            # --batch: the engine's batch slots (0: one request at a time)
    takes_text = True                    # generate() accepts a PromptText (sent as GENT when the engine can tokenize)
    stderr_sink = None                   # callable(line): engine stderr when there is no log file
    quit_s = QUIT_S

    # `last`: figures of the last DONE line; per thread with batch slots, since requests run concurrently.
    @property
    def last(self):
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            if not hasattr(tl, "last"):
                tl.last = {}
            return tl.last
        return self.__dict__.get("_last", {})

    @last.setter
    def last(self, value):
        self.__dict__["_last"] = value
        if self.batch:
            tl = self.__dict__.setdefault("_tl", threading.local())
            tl.last = value

    # The batch windows of the engine run in progress on this thread: (windows, tokens in them), counted from its
    # `BT` lines. Only the live figure of the status page; a finished request's windows are the engine's own (`windows`
    # on DONE and BDONE), which also cover its solo runs and every pass.
    def window_stats(self) -> tuple[int, int]:
        tl = self.__dict__.setdefault("_wtl", threading.local())
        return getattr(tl, "windows", 0), getattr(tl, "tokens", 0)

    def _count_window(self, tokens: int) -> None:
        tl = self.__dict__.setdefault("_wtl", threading.local())
        tl.windows, tl.tokens = getattr(tl, "windows", 0) + 1, getattr(tl, "tokens", 0) + tokens

    def _reset_windows(self) -> None:
        tl = self.__dict__.setdefault("_wtl", threading.local())
        tl.windows = tl.tokens = 0

    # `read_ms`: prompt-read time of the request in progress, summed over its engine runs (per thread with batch slots).
    @property
    def read_ms(self) -> float:
        if self.batch:
            return getattr(self.__dict__.setdefault("_tl", threading.local()), "read_ms", 0.0)
        return self.__dict__.get("_read_ms", 0.0)

    @read_ms.setter
    def read_ms(self, value: float):
        self.__dict__["_read_ms"] = value
        if self.batch:
            self.__dict__.setdefault("_tl", threading.local()).read_ms = value

    # The prompt read of the request in progress on this thread (`progress` is the last line of any request):
    # {"read", "total", "ms"} from its PP/PL lines and "cache" from its RESUME line.
    def prompt_progress(self) -> dict:
        return dict(getattr(self.__dict__.setdefault("_ptl", threading.local()), "state", None) or {})

    def _note_read(self, f: list[str]) -> None:
        """A `PP`/`PL <position> <total> <ms> <tok/s>` line: this thread's read, as well as `progress`."""
        self.progress = (int(f[1]), int(f[2]))
        tl = self.__dict__.setdefault("_ptl", threading.local())
        state = dict(getattr(tl, "state", None) or {})
        state.update(read=int(f[1]), total=int(f[2]))
        try:
            state["ms"] = float(f[3])
        except (IndexError, ValueError):
            pass
        tl.state = state

    def _note_resume(self, line: str) -> None:
        """A `RESUME <n>` line: the prompt tokens this request does not read again."""
        try:
            n = int(line.split()[1])
        except (IndexError, ValueError):
            return
        tl = self.__dict__.setdefault("_ptl", threading.local())
        tl.state = {**(getattr(tl, "state", None) or {}), "cache": n}

    def _reset_read(self) -> None:
        self.__dict__.setdefault("_ptl", threading.local()).state = None

    def __init__(self, engine_bin: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, lazy: bool = False):
        self.spawn = (engine_bin, list(args), cwd, log, env)   # to start it again
        self.model_path = flag_value(args, "--model") or ""
        self.quit_s = QUIT_DISK_S if (flag_value(args, "--conversation-cache-disk-mib") or "0") != "0" else QUIT_S
        self.log_path = log
        self._keep_across_restarts()
        self._forget()
        if lazy:
            return
        self.unloaded = False                           # `ended` stays True until READY
        loaded = threading.Event()                      # stops the narrator
        try:
            self._start_process(loaded)
            failure = self._read_ready()
        finally:
            loaded.set()
        if self.narrator is not None:
            self.narrator.join(2)                       # its lines precede what follows READY
        if self.max_context <= 0:
            self._give_up(failure)
        if log:
            self.log_ready_pos = self._log_size()
        self.known_ctx = self.max_context               # survives a failed restart
        # an engine's own version (INFO engine=) beats the BUILD.json fallback
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        self.ended = False                              # READY: alive from here
        self._open_slots()
        self._open_streams()

    def _keep_across_restarts(self) -> None:
        """What restart() finds as it was: requests wait on it."""
        if "slot_cv" in self.__dict__:
            return
        self.slot_cv = threading.Condition()            # restart() wakes waiters even when the start failed
        self.sleep_lock = threading.RLock()             # sleep, wake and close never overlap
        self.loading, self.load_status = False, {}
        self.waiting = 0                                # requests waiting for ctl
        self.wait_lens: list[list[int]] = []            # their prompt lengths
        self.ctl_epoch = 0                              # times ctl was taken
        self.ctl = threading.Lock()                     # one admission or solo request at a time
        self.admission = AdmissionQueue()               # requests waiting for a free slot
        self.prompt_lock = threading.Lock()             # one held prompt asked at a time: its answers come in order
        self.gen = 0                                    # which engine process this is

    def _forget(self) -> None:
        """No process, and nothing known of one."""
        self.proc, self.pump, self.err_pump, self.log, self.narrator = None, None, None, None, None
        self.ended, self.unloaded = True, True
        self.asleep = False              # its GPU state suspended by the driver (sleep/wake)
        self.parked = None               # the VRAM that state held on each card ({gpu: MiB}) from NVML at the sleep; None: unknown
        self.restore_s = 0.0             # the driver's part of the last wake
        self.max_context = int(flag_value(self.spawn[1], "--max-context") or 0)     # the engine's own at READY
        self.can_stop = False            # READY <ctx> stop
        self.last = {}
        self.slot_drafts = {}
        self.info = {}                   # INFO key=value facts
        self.video = None                # the in-engine encoder's VIDEO line: "on ..." or "off <reason>"
        self.conversation = {}           # the cache's figures from the engine's CONV lines; this process's only
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total) prompt tokens, from PP lines
        self.silent_note = None
        self.last_err = None
        try:                             # a release's BUILD.json gives its version
            self.info["version"] = json.loads((Path(self.spawn[0]).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None

    def _log_size(self) -> int:
        try:
            return os.path.getsize(self.log_path)
        except OSError:
            return 0

    def _start_process(self, loaded: threading.Event) -> None:
        engine_bin, args, cwd, log, env = self.spawn
        if log:
            self._rotate_log(log)
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        self.log_start = self._log_size() if log else 0     # where this start's log lines begin
        if log:
            visible = (env or os.environ).get("CUDA_VISIBLE_DEVICES", "")
            gpus = [int(x) for x in visible.split(",") if x.strip().isdigit()]
            self.narrator = threading.Thread(target=narrate_start, args=(log, self.log_start, loaded),
                                             kwargs={"gpus": gpus, "on_progress": self._note_load}, daemon=True)
            self.narrator.start()
        # the engine's stderr reaches its log with the time of each line
        sink = stamped_writer(self.log) if log else ProcessEngine.stderr_sink
        self.max_context = 0                            # before the new process is visible: never its predecessor's
        try:
            self.proc = lifeline.popen([engine_bin, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE,
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE if sink else self.log,
                                       text=True, encoding="utf-8", errors="replace", bufsize=1, env=env)
        except OSError as e:                            # missing or not executable: nothing started, so this is a start error
            self._close_log()
            raise EngineStartError(f"the engine could not be started: {e}", log) from e
        frame_pipes(self.proc, bool(sink))
        if sink:
            pump = threading.Thread(target=pump_lines, args=(self.proc.stderr, sink), daemon=True)
            pump.start()
            self.err_pump = pump if log else None

    def _close_log(self) -> None:
        if self.log not in (None, subprocess.DEVNULL):
            try:
                self.log.close()
            except (OSError, ValueError):
                pass
        self.log = None

    def _read_ready(self) -> str | None:
        """The engine's lines up to READY; why there was none when the time ran out."""
        # they come from a thread, so the read can time out and the rest of the stream stays for _pump
        lines: queue.Queue = queue.Queue()
        threading.Thread(target=self._ready_pump, args=(self.proc, lines, self.log), daemon=True).start()
        deadline = time.monotonic() + ENGINE_READY_S
        while True:
            try:
                line = lines.get(timeout=max(deadline - time.monotonic(), 0))
            except queue.Empty:
                return f"the engine did not report READY within {ENGINE_READY_S:.0f} s"
            if line is None:
                return None
            if relay_auto_flags(line):
                continue
            if line.startswith("INFO "):
                self.info.update(info_facts(line))
            if line.startswith("VIDEO "):               # whether the in-engine encoder reads video
                self.video = line[6:].strip()
            if line.startswith("READY"):
                f = line.split()
                self.max_context, self.can_stop = int(f[1]), "stop" in f[2:]
                return None

    def _give_up(self, timed_out: str | None):
        """A start without READY: the process ends and the error says why."""
        if timed_out:                                   # still loading, or hung: end it so the turn is not held
            try:
                self.proc.kill()
            except OSError:
                pass
        try:
            self.proc.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass
        if self.err_pump is not None:                   # the last lines, a crash's among them, reach the log first
            self.err_pump.join(timeout=2)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except (OSError, ValueError):
                    pass
        self._close_log()
        said = "; ".join(dict.fromkeys(start_errors(self.log_path, self.log_start)))    # the engine's own reason
        reason = timed_out or said or start_last_line(self.log_path, self.log_start) or "the engine exited before it was ready"
        raise EngineStartError(reason + start_failure_hint(self.log_path, self.log_start), self.log_path)

    def _open_slots(self) -> None:
        """The slots the engine runs (INFO batch_slots=N), possibly fewer than asked."""
        asked = next((int(v) for v in (flag_value(self.spawn[1], k) for k in ("--batch", "--slots")) if v), 0)
        self.batch = int(self.info.get("batch_slots") or 0)
        if asked and self.batch != asked:
            print(f"[server] warning: {asked} parallel requests asked, the engine runs {self.batch or 'one'}", flush=True)
        self.slot_order = list(range(self.batch))
        self.slot_q = [queue.Queue() for _ in range(self.batch)]
        self.slot_busy = [False] * self.batch
        # tokens each slot holds (the engine's count, kept up to date as requests end), when it was last used, and a
        # count of its changes: what a prompt's held prefix said of the slot is stale once the slot changed
        self.slot_held: list[int] = [0] * self.batch
        self.slot_used = [0.0] * self.batch
        self.slot_epoch = [0] * self.batch
        self.slot_ends = 0                              # BDONE lines so far: a request that got BWAIT waits for the next
        # session identity (a load-balancer header) -> the slots its conversations run in, one owner per slot: a
        # conversation stays in the slot where its K/V sits, so its next turn continues it instead of being admitted
        # wherever and copied in.  A session may hold several slots: parallel agents of one session (a subagent
        # sends its parent's header), a retry while the first request runs.
        self.slot_owner: dict[int, str] = {}
        # the request thread that last took each slot: the slot table shows a running request on its own slot
        self.slot_thread: list[int | None] = [None] * self.batch

    def _open_streams(self) -> None:
        """The process answers from here on: its stdout is read on a thread, so requests can wait with a timeout."""
        self.lines: queue.Queue = queue.Queue()
        self.prompt_q: queue.Queue = queue.Queue()      # the engine's answers to held prompts
        self.gen += 1
        self._yielded = None                            # (slot, tokens read) of a read that gave way
        self._ctl_erred = False                         # the control lines ended on an ERR
        self.wlock = threading.Lock()                   # serializes stdin writes
        self.console = ConsoleLines()                   # this process's XSLOT and XMAP figures
        self.pump = threading.Thread(target=self._pump, daemon=True)
        self.pump.start()
        try:
            self._send("STATS")                         # the console's figures from now on
        except EngineDied:
            pass

    def _note_load(self, status: dict) -> None:
        self.load_status = status

    @staticmethod
    def _ready_pump(proc, out: queue.Queue, log=None) -> None:
        """The engine's first lines up to READY, for a read that can time out; None when its output closed first."""
        done = False
        try:
            for line in proc.stdout:
                line = engine_line(line)
                log_unparsed(line, log)
                out.put(line)
                if line.startswith("READY"):
                    done = True
                    return
        except (OSError, ValueError):                   # the pipe closed under us (the engine was killed)
            pass
        finally:
            if not done:
                out.put(None)

    def _pump(self):
        proc, lines, log = self.proc, self.lines, self.log   # a restart replaces all three
        slot_q, prompt_q = self.slot_q, self.prompt_q
        line = None
        try:
            for line in proc.stdout:
                line = engine_line(line)
                log_unparsed(line, log)
                if line.startswith(AUTO_FLAGS):             # printed once, before READY; never a reply line
                    continue
                if line.startswith("INFO "):                # a fact the engine updates as it runs; never a reply line
                    if self.proc is proc:
                        self.info.update(info_facts(line))
                    continue
                if line.startswith(CONSOLE_LINES):          # the console's figures (STATS); never a reply line
                    if self.proc is proc:
                        self.console.feed(line)
                    continue
                if line.startswith("CONV "):                # the conversation cache's figures; never a reply line
                    if self.proc is proc:
                        self.conversation = {**self.conversation, **conversation_facts(line)}
                    continue
                if line.startswith(FATAL_PREFIXES):         # before batch routing
                    if self.proc is proc:
                        self.silent_note = "unrecoverable verification failure: " + line[4:].strip()
                        self.ended = True
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    break                                   # publish EOF, never the trailing DONE
                if line.startswith("PROMPT "):              # the answer to a held prompt, for whoever sent it
                    prompt_q.put(line)
                    continue
                if line.startswith(("BT ", "BP ", "BDONE ")) and slot_q:   # a batch slot's own lines (BT <slot> <id> [<id> ..])
                    try:
                        slot_q[int(line.split()[1])].put(line)
                        if line.startswith("BDONE "):       # a request that waits for KV room asks again
                            with self.slot_cv:
                                self.slot_ends += 1
                                self.slot_cv.notify_all()
                        continue
                    except (IndexError, ValueError):
                        pass
                lines.put(line)
        except (OSError, ValueError):                       # pipe closed under us (killed or closed)
            pass
        finally:
            if self.proc is proc:                           # a killed engine's pump must not mark its successor
                self.ended = True                           # output closed: it is gone
                if line and line.startswith("ERR"):         # why it exited, when no request read it
                    self.last_err = line[4:].strip()
            lines.put(None)
            prompt_q.put(None)
            for q in slot_q:
                q.put(None)

    @staticmethod
    def _rotate_log(path: str, max_bytes: int = 10 << 20) -> None:
        try:
            if os.path.getsize(path) >= max_bytes:
                os.replace(path, path + ".1")
        except OSError:
            pass

    @classmethod
    def _format_exit_status(cls, rc: int | None) -> str:
        """Human-readable exit status, decoding POSIX signals."""
        if rc is None:
            return "the engine ended (no exit status)"
        if rc < 0:
            try:
                return f"the engine was killed by {signal.Signals(-rc).name}"
            except ValueError:
                return f"the engine was killed by signal {-rc}"
        return f"the engine exited (code {rc})"

    def _died(self) -> EngineDied:
        return EngineDied(self.death_note())

    def death_note(self) -> str:
        """What is known of why the engine ended: its exit code or signal and its last error line, never a guess."""
        if getattr(self, "silent_note", None):          # the server ended it
            return self.silent_note
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                start = getattr(self, "log_start", None)
                if isinstance(start, bool) or not isinstance(start, int):
                    start = max(0, size - 4096)      # no boundary recorded: the bounded tail
                if 0 <= start <= size:               # a boundary outside the file is not this run's: nothing to attribute
                    f.seek(max(start, size - 4096))
                    tail = f.read(4096).decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return "the engine's watchdog stopped it: " + line.strip()
        proc = self.proc                                 # None between restart's close and start
        if proc is None:
            proc = getattr(self, "_reaped", None)        # a reaped child keeps its exit status
        rc = proc.poll() if proc is not None else None
        status = self._format_exit_status(rc)
        if rc is not None and rc >= 0 and self.last_err:  # its last stdout words
            return f"{status} after it reported: {self.last_err}"
        raw_lines = [unstamp(x) for x in tail.splitlines()]
        err_idx = next((i for i in range(len(raw_lines) - 1, -1, -1)
                        if ": error: " in raw_lines[i] or raw_lines[i].lstrip().startswith("ERR")), None)
        if err_idx is not None:
            block = [raw_lines[err_idx].strip()]
            for nxt in raw_lines[err_idx + 1:]:
                if nxt.startswith(("  ", "\t")) and nxt.strip():
                    block.append(nxt.strip())
                else:
                    break
            return f"{status}, last error in its log: {' | '.join(block)}"
        lines = [x.strip() for x in raw_lines]
        last = next((x for x in reversed(lines) if x.startswith("basalt")), "")
        return f"{status}, last log line: {last}" if last else f"{status}, nothing in its log"

    def alive(self) -> bool:
        proc = self.proc                                 # read once: restart()/close() may clear it
        return proc is not None and not getattr(self, "ended", False) and proc.poll() is None

    def exit_code(self):
        if self.proc is None:
            return None
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def unload(self):
        """Release GPU/RAM between requests, retaining the spawn config for automatic reloading."""
        self.close()
        self.unloaded = True

    def discard(self):
        """End the engine without giving a sleeping one its GPU state back: the VRAM it left is in use by another model,
        so it is killed where it sleeps and its RAM-only conversations are lost."""
        with self.sleep_lock:
            if self.asleep and self.proc is not None:
                self.asleep = False
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=20)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        self.unload()

    def held_mib(self) -> int | None:
        """The RAM this engine's process holds besides file-backed pages: anonymous and shared memory from
        /proc/PID/status; None where that is unreadable."""
        try:
            with open(f"/proc/{self.proc.pid}/status", encoding="ascii") as f:
                kb = {k: int(v.split()[0]) for k, _, v in (line.partition(":") for line in f)
                      if k in ("RssAnon", "RssShmem")}
        except (OSError, AttributeError, ValueError, IndexError):
            return None
        return sum(kb.values()) >> 10 if len(kb) == 2 else None

    RESTART_RETRY_S = 15.0   # between restart() tries, for VRAM to be released

    def restart(self, tries: int = 3):
        """Start the engine again after it died; a start that exits before READY is retried."""
        info = dict(self.info)
        self.starting = True                     # prepare() answers 503 meanwhile
        self.loading, self.load_status = True, {}
        try:
            self.close()
            for i in range(tries):
                # not alive until READY, so no request sees a half-started engine; __init__ clears `ended`
                self.ended = True
                try:
                    self.__init__(*self.spawn)
                    break
                except EngineStartError:
                    if self.proc is None:               # the program could not be started: a retry cannot help
                        raise
                    try:
                        self.proc.wait(timeout=60)
                    except (subprocess.TimeoutExpired, OSError):
                        pass
                    if i == tries - 1:
                        raise
                    print(f"[server] warning: the engine did not start (try {i + 1} of {tries}), retrying in "
                          f"{self.RESTART_RETRY_S:g} s", flush=True)
                    time.sleep(self.RESTART_RETRY_S)
        finally:
            self.starting = False
            self.loading = False
            with self.slot_cv:                   # wake the requests that waited through the restart
                self.slot_cv.notify_all()
        self.info = {**info, **self.info}

    def _parse_done(self, line):
        f = line.split()
        self.read_ms = getattr(self, "read_ms", 0.0) + float(f[3])
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # conversation cache fields
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        if len(f) >= 11:                                  # decode hit rate
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 13:                                  # decode lookups read from the expert file
            self.last.update(file_reads=int(f[12]))
        if len(f) >= 15:                                  # prompt tokens actually read
            self.last.update(prompt_read=int(f[14]))
        if len(f) >= 16:                                  # experts read over PCIe
            self.last.update(offloaded=int(f[15]))
        if len(f) >= 17:                                  # decode windows of this run
            self.last.update(windows=int(f[16]))
        if REQUEST_LINES:
            self._echo_request()

    def _echo_request(self) -> None:
        """--request-lines: one stdout line for the request the last DONE ended."""
        d = self.last
        read, gen = d.get("prompt_read", 0), d["generated"]
        print("[server] request prompt %d cached %d output %d prompt_read %.0f ms total %.0f ms prefill %.1f tok/s "
              "decode %.1f tok/s" % (d["prompt_tokens"], d.get("reused", 0), gen, d["prompt_ms"],
                                     d["prompt_ms"] + d["decode_ms"],
                                     1000.0 * read / d["prompt_ms"] if d["prompt_ms"] > 0 else 0.0,
                                     1000.0 * gen / d["decode_ms"] if d["decode_ms"] > 0 else 0.0), flush=True)

    def vram(self, reserve_mib: int | None, timeout: float = 120.0) -> dict:
        """Resize the expert cache to leave `reserve_mib` free (None: the starting reserve); returns the engine's
        figures. Caller holds the service FIFO. ValueError carries the engine's refusal."""
        return self._vram_command("VRAM" + ("" if reserve_mib is None else f" {int(reserve_mib)}"), timeout)

    def can_sleep(self) -> bool:
        return suspend.available()

    def sleep(self, ram_check=None, timeout: float = 120.0) -> dict:
        """SLEEP: the engine gives its expert cache's VRAM back (its experts stay in RAM), then the driver moves the
        rest of its GPU state to host memory and releases the VRAM. `ram_check()`, asked once the cache is down, says
        why the rest would not fit in RAM (None: it fits). Caller holds the service FIFO and the control lines.
        ValueError: not asleep (the engine is as it was)."""
        with self.sleep_lock:
            out = self._vram_command("SLEEP", timeout)
            why = ram_check() if ram_check is not None else None
            held = None
            if why is None:
                held = vram.process_by_gpu(self.proc.pid)   # what the driver is about to move out of VRAM, per card
                why = suspend.suspend(self.proc.pid)
            if why is not None:
                self._vram_command("WAKE", timeout)
                raise ValueError(why)
            self.parked = held
            self.asleep = True
            return out

    def wake(self, timeout: float = 120.0, vram_check=None) -> dict:
        """The driver puts the GPU state back, then WAKE refills the expert cache from RAM. `vram_check(parked)`,
        asked first, says why the VRAM the state needs is not free (None: it is); WakeBlocked then, the engine untouched
        and still asleep. EngineDied when the GPU state cannot come back (the engine is ended so the next request
        starts it again)."""
        with self.sleep_lock:
            why = vram_check(self.parked) if vram_check is not None else None
            if why is not None:
                raise WakeBlocked(why)
            t = time.time()
            why = suspend.resume(self.proc.pid)
            self.restore_s = time.time() - t
            if why is None:
                self.asleep = False
                try:
                    return self._vram_command("WAKE", timeout)
                except ValueError as e:                 # its caches could not come back: start it again
                    why = str(e)
            self.asleep = False
            self._silent(why)
            raise EngineDied(why)

    def eos_ids(self) -> set[int]:
        """The ids the engine ends a reply on (INFO eos_ids=a,b)."""
        return {int(i) for i in str(self.info.get("eos_ids") or "").split(",") if i}

    def _vram_command(self, command: str, timeout: float) -> dict:
        """Send a VRAM, SLEEP or WAKE command and read its VRAM line."""
        if not self.alive():
            raise EngineDied("the engine is not running")
        what = command.split()[0]
        try:
            self._send(command)
        except EngineDied:
            self._retire(f"the {what} command failed")
            raise
        deadline = time.monotonic() + timeout
        while True:
            try:
                line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
            except queue.Empty:
                self._retire(f"the {what} command timed out")
                raise EngineDied(f"the engine did not answer the {what} command") from None
            if line is None:
                raise EngineDied("the engine ended")
            line = line.strip()
            if line.startswith("ERR"):
                raise ValueError(line[4:].strip() or f"the engine refused the {what} command")
            if line.startswith("VRAM "):
                out = {}
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    out[k] = int(v) if v.lstrip("-").isdigit() else v
                self.info.update({k: out[k] for k in ("expert_slots", "vram_free_mib") if k in out})
                self.info["vram"] = out
                return out
            if time.monotonic() > deadline:
                self._retire(f"the {what} command timed out")
                raise EngineDied(f"the engine did not answer the {what} command")

    ENC_TIMEOUT_S = 300.0

    def encode_images(self, jobs: list, timeout: float | None = None) -> list[str]:
        """ENC: the engine's in-process image encoder reads each (image file, output file) of `jobs` and answers one
        `OK <n> <nx> <ny> <ms>` line per image. Caller holds the service FIFO; with batch slots the control lines are
        taken here too (a decoding slot pauses for the encode). ValueError carries the engine's refusal."""
        return self._encode("ENC " + " ".join(f"{img} {out}" for img, out in jobs), len(jobs), "image", timeout)

    def encode_video(self, video, out, words: str = "", timeout: float | None = None) -> str:
        """ENCV: the engine's in-process encoder reads the video file and writes one record per group to `out`; its
        `OK <groups> <nx> <ny> <ms> <time,...>` line. As encode_images otherwise."""
        return self._encode(f"ENCV {video} {out} {words}".rstrip(), 1, "video", timeout)[0]

    def _retire(self, why: str) -> None:
        """End the engine after an encode timeout: a late reply leaves the command stream unsafe to
        reuse, so the next request restarts a fresh one; the child is stopped now, not left holding
        the VRAM the restart needs."""
        self.ended = True
        proc = self.proc
        if proc is not None and proc.poll() is None and not self.silent_note:   # a live child: retirement is the cause
            self.silent_note = why + "; the engine was retired"
            try:
                proc.kill()
                proc.wait(timeout=20)                   # restart()/close() handles one still exiting
            except (OSError, subprocess.TimeoutExpired):
                pass

    def _encode(self, command: str, replies: int, what: str, timeout: float | None) -> list[str]:
        if not self.alive():
            raise EngineDied("the engine is not running")
        timeout = self.ENC_TIMEOUT_S if timeout is None else timeout
        have_ctl = False
        if self.batch:
            turn = self._take_control(threading.Event(), 1)
            try:
                while True:
                    next(turn)
            except StopIteration:
                have_ctl = True
        try:
            self._send(command)
            deadline = time.monotonic() + timeout
            got: list[str] = []
            while len(got) < replies:
                try:
                    line = self.lines.get(timeout=max(0.1, deadline - time.monotonic()))
                except queue.Empty:
                    self._retire(f"the {what} command timed out")
                    raise EngineDied(f"the engine did not answer the {what} command") from None
                if line is None:
                    raise EngineDied("the engine ended")
                line = line.strip()
                if line.startswith("ENC ERR"):
                    raise ValueError(f"the {what} could not be read: " + (line[8:].strip() or "the engine refused it"))
                if line.startswith("ENC OK "):
                    got.append(line[4:])
                elif time.monotonic() > deadline:
                    self._retire(f"the {what} command timed out")
                    raise EngineDied(f"the engine did not answer the {what} command")
            return got
        finally:
            if have_ctl:
                self.ctl.release()

    def _send(self, line: str):
        self._write(line + "\n")

    def _write(self, text: str):
        try:
            with self.wlock:
                self.proc.stdin.write(text)
                self.proc.stdin.flush()
        except (OSError, ValueError, AttributeError):    # the pipe is gone
            raise self._died() from None

    def _control(self, cancel, on_token, stop_when=None, idle=None, stop_soon=None):
        """Read the control lines of a GEN/BGEN, yielding None as heartbeat and False per token (on_token gets the id).
        Ends at DONE (solo) or BADM; `stop_when()` true at a token sends STOP once, and so do `cancel` and `stop_soon`
        once set. `idle()` runs whenever no line came for 0.5 s: a prompt read beside the slots' windows sends no
        progress line."""
        stopped, beat, lp = False, time.monotonic(), None       # lp: the P line of the next T line (logprobs)
        solo = self._ctl_mode == "solo"
        while True:
            soft = solo and stop_soon is not None and stop_soon.is_set()
            try:
                line = "" if soft and not stopped else self.lines.get(timeout=0.5)
            except queue.Empty:
                line = ""
            if line is None:
                raise self._died()
            word = line.split(" ", 1)[0]
            if not stopped and (soft or (word in ("", "T", "PP", "PL") and cancel.is_set()) or
                                (word == "T" and stop_when is not None and stop_when())):
                self._send("STOP")
                stopped = True
            if word == "P":
                lp = logprob_line(line.split()[1:])
            elif word == "T":
                on_token(logprob_token(int(line[2:]), lp))
                lp = None
                yield False
            elif word == "":
                if idle is not None:
                    idle()
                if time.monotonic() - beat < 10.0:
                    continue
                yield None
            elif self._control_line(word, line):
                return
            elif word in ("PP", "PL"):
                yield None
            beat = time.monotonic()

    def _control_line(self, word: str, line: str) -> bool:
        """What a control line that is no token says; True when it ends the run."""
        f = line.split()
        if word == "PP":
            self._note_chunk(f)
        elif word == "PL":
            self._note_live(line)
        elif word == "RESUME":
            self._note_resume(line)
        elif word == "YIELDED" and len(f) >= 3 and f[1].lstrip("-").isdigit() and f[2].isdigit():
            self._yielded = (int(f[1]), int(f[2]))      # <slot> <tokens read> after BYIELD
        elif word == "DONE":
            self._parse_done(line)
            self._last_done = line
            if self._ctl_mode == "solo":
                self._ctl_result = ("done", None)
                return True
        elif word == "BWAIT":                           # no KV room for the admission now: nothing ran
            self._ctl_result = ("wait",)
            return True
        elif word == "BADM":
            # BADM <slot> 1: continues, the admission's token already sent; 2: continues, no token yet (the slot's
            # first window makes it); 0: done
            self._ctl_result = ("badm", f[2:3] in (["1"], ["2"]), f[2:3] == ["2"])
            return True
        elif word == "ERR":
            self._ctl_erred = True                      # the engine refused it and is idle: no DONE follows
            raise request_err(line[4:].strip())
        return False

    def _drain_control(self, until: str, timeout: float = 300.0, born: int | None = None):
        """Read control lines up to `until` (DONE or BADM) so the next request sees no leftovers; None if the engine
        ended or `born` (the starting engine generation) is gone."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if born is not None and (self.gen != born or not self.alive()):
                return None
            try:
                line = self.lines.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
            except queue.Empty:
                continue
            if line is None:
                return None
            if line.startswith("DONE"):
                self._parse_done(line)
            if line.startswith(until) or line.startswith("ERR"):
                return line
        return None

    def _release_slot_when_done(self, slot: int, stream: int | None = None, wait_s: float = 0.0, cancel=None):
        """BSTOP a slot whose consumer left and free it at BDONE; `stream` (the tokens of the prompt and the tokens so
        far) becomes what the slot holds. Waits up to `wait_s` for the BDONE (or, while `cancel` is unset, until the
        slot finishes or `cancel` fires) and returns its fields (None when it has not come: the rest is freed in the
        background)."""
        if slot >= len(self.slot_q):                    # the engine restarted with fewer slots
            return None
        try:
            self._send(f"BSTOP {slot}")
        except EngineDied:
            pass
        q, busy = self.slot_q[slot], self.slot_busy     # restart() replaces them
        tail = [stream or 0]                            # the tokens the slot holds so far, one counted past the fed ones

        def drain(end, stop_ev=None):   # "done" (fields) | "gone" (engine ended) | "wait" (not yet)
            while time.monotonic() < end:
                if stop_ev is not None and stop_ev.is_set():
                    return "wait", None
                step = 0.2 if stop_ev is not None else 5.0
                try:
                    line = q.get(timeout=max(0.01, min(step, end - time.monotonic())))
                except queue.Empty:
                    if stop_ev is not None and not self.alive():
                        tail[0] = 0
                        return "gone", None
                    continue
                if line is None:
                    tail[0] = 0
                    return "gone", None
                if line.startswith("BT "):
                    tail[0] += len(line.split()) - 2
                if line.startswith("BDONE "):
                    f = line.split()
                    self._note_bdone(slot, f)
                    return "done", f
            return "wait", None

        def free():
            self._hold(slot, tail[0] - 1 if stream and tail[0] else 0)
            with self.slot_cv:
                busy[slot] = False
                self.slot_cv.notify_all()

        if cancel is not None and not cancel.is_set():
            state, fields = drain(time.monotonic() + 600.0, stop_ev=cancel)
        else:
            state, fields = drain(time.monotonic() + wait_s) if wait_s > 0 else ("wait", None)
        if state != "wait":
            free()
            return fields

        def wait():
            drain(time.monotonic() + 600.0)
            free()
        threading.Thread(target=wait, daemon=True).start()
        return None

    def _note_bdone(self, slot: int, f: list[str]):
        """Keep a slot's draft counts from its BDONE line (optional trailing accepted, offered; None when absent)."""
        known = len(f) >= 7 and f[5].isdigit() and f[6].isdigit()
        self.slot_drafts[slot] = (int(f[5]) if known else None, int(f[6]) if known else None, time.time())

    def _bdone_last(self, f: list[str]):
        """This thread's `last` after a BDONE: finish, decode ms and the request's own draft counts and windows
        (optional trailing accepted, offered, windows; without them they are unknown, never an earlier run's)."""
        if len(f) < 5 or not isinstance(self.last, dict):
            return
        prev = {k: v for k, v in self.last.items() if k not in ("drafts_accepted", "drafts_offered", "windows")}
        counts = {"drafts_accepted": int(f[5]), "drafts_offered": int(f[6])} \
            if len(f) >= 7 and f[5].isdigit() and f[6].isdigit() else {}
        if len(f) >= 8 and f[7].isdigit():
            counts["windows"] = int(f[7])
        self.last = {**prev, **counts, "finish": f[3], "decode_ms": float(f[4]),
                     "generated": int(f[2]) if f[2].isdigit() else self.last.get("generated")}

    def _carry_drafts(self, carry: list[int], final: bool):
        """Draft counts and windows of a request that ran in several engine runs (solo, then a slot, ...): the run
        just read adds to `carry`; at the request's last run `carry` joins its counts."""
        last = self.last
        if not isinstance(last, dict):
            last = {}
        drafts = last.get("drafts_offered") is not None and last.get("drafts_accepted") is not None
        windows = last.get("windows") is not None
        if final:
            if drafts:
                last["drafts_accepted"] += carry[0]
                last["drafts_offered"] += carry[1]
            if windows:
                last["windows"] += carry[2]
            carry[:] = [0, 0, 0]
        else:
            if drafts:
                carry[0] += last["drafts_accepted"]
                carry[1] += last["drafts_offered"]
            if windows:
                carry[2] += last["windows"]

    def _note_chunk(self, f: list[str]) -> bool:
        """A `PP <position> <total> <ms> <tok/s>` line: a chunk of the prompt is read. False: not one."""
        if len(f) < 3 or not (f[1].isdigit() and f[2].isdigit()):
            return False
        self._note_read(f)
        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
        return True

    def _note_live(self, line: str):
        """A `PL <position> <total> <ms> <tok/s>` line: the display's position and speed inside a chunk."""
        f = line.split()
        if len(f) >= 5 and f[1].isdigit() and f[2].isdigit():
            self._note_read(f)
            try:
                self.prefill_tok_s_mean = float(f[4])
            except ValueError:
                pass

    def _note_first_reused(self, first: list, last0):
        """Keep the reused-prefix count of the request's first engine run: later runs of the same request (solo, then
        a slot; a read that gave way) find its own prompt and tokens in the slot, which is not an earlier cache."""
        last = self.last
        if not first and isinstance(last, dict) and last is not last0 and last.get("reused") is not None:
            first.append(last["reused"])

    def _carry_run(self, carry: list[int], first: list, last0, final: bool):
        """After an engine run: carry the draft counts and, at the request's last run, report the first run's reuse
        and the prompt-read time of all its runs (a later run only re-reads the token the slot lacks)."""
        self._note_first_reused(first, last0)
        last = self.last
        if final and isinstance(last, dict) and last is not last0:
            if first:
                last["reused"] = first[0]
            if self.read_ms > 0:
                # the read count of the whole request belongs beside the read time of all its runs, else a later run
                # that re-reads almost nothing reports a stamp-sized prompt_ms for the whole prompt
                last["prompt_ms"] = self.read_ms
            first.clear()
        self._carry_drafts(carry, final)

    BDONE_WAIT_S = 2.0   # a leaving consumer waits this long for its slot's BDONE (the request's draft counts)

    YIELDS_MAX = 2   # times one prompt read may give way to a shorter waiting one

    def _take_control(self, cancel, plen: int, after_epoch: int | None = None):
        """Wait for the control lines, yielding None heartbeats; False when cancelled. `after_epoch`: let requests
        already waiting go first."""
        entry = [plen]
        with self.slot_cv:
            self.waiting += 1
            self.wait_lens.append(entry)
        beat = time.monotonic()
        try:
            while True:
                if not self.alive() and not getattr(self, "starting", False):
                    # engine gone and not restarting: end now rather than wait for lines nobody will answer
                    raise EngineDied("the engine stopped while this request waited; it was not sent")
                with self.slot_cv:
                    turn = after_epoch is None or self.ctl_epoch > after_epoch or self.waiting <= 1
                if turn and self.ctl.acquire(timeout=0.5):
                    if self.alive():
                        break
                    self.ctl.release()                  # died or restarting while acquiring: not this request's engine
                    turn = False
                if not turn:
                    with self.slot_cv:
                        self.slot_cv.wait(timeout=0.5)
                if cancel.is_set():
                    return False
                if time.monotonic() - beat >= 10.0:     # heartbeat every 10 s
                    beat = time.monotonic()
                    yield None
        finally:
            with self.slot_cv:
                self.waiting = max(0, self.waiting - 1)
                if entry in self.wait_lens:
                    self.wait_lens.remove(entry)
        with self.slot_cv:
            self.ctl_epoch += 1
            self.slot_cv.notify_all()
        return True

    SOLO_AGAIN_MAX = 2      # times a request alone in a slot returns to the solo path
    SOLO_AGAIN_MIN_LEFT = 32  # ... and only with this many tokens still allowed

    def _may_go_solo(self, left: int, times: int, embeddings) -> bool:
        """Whether a request alone in a slot should go back to the solo path (needs INFO slot_cache=1)."""
        if (embeddings or times >= self.SOLO_AGAIN_MAX or left < self.SOLO_AGAIN_MIN_LEFT or
                not (self.info or {}).get("slot_cache") or
                ((self.info or {}).get("slot0_solo") and not (self.info or {}).get("solo_any_slot"))):
            return False
        with self.slot_cv:
            return sum(1 for b in self.slot_busy if b) == 1 and self.waiting == 0

    def _shorter_waiting(self, plen: int, free: int = 1) -> bool:
        """A waiting prompt under half this length is worth giving way to, when `free` slots are free (the one it
        will run in, and the one the read waits in if it holds none yet)."""
        with self.slot_cv:
            return (sum(1 for b in self.slot_busy if not b) >= free and
                    any(e[0] * 2 <= plen for e in self.wait_lens))

    def generate_batched(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        """--batch: run solo (GEN) while alone, move to a batch slot (BGEN) when others arrive, and return to solo
        when left alone. Prompt reads and admissions take the control lines one at a time; a long read may give way
        to a much shorter waiting one (BYIELD). An early-leaving consumer is STOPped/BSTOPped and drained. The prompt
        goes to the engine once, as a text it tokenizes or as ids, and every run of the request names it by handle."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        self.progress = None
        self._reset_read()
        self._reset_windows()
        handle, n = self._hold_prompt(ids, embeddings)
        held = {"handle": handle, "gen": self.gen}      # the prompt on this engine process (a restart loses it)
        try:
            if isinstance(ids, PromptText):     # counted: an over-long prompt is refused here, before the stream starts
                max_new = ids.settle(n, int(max_new), self.max_context)
                yield None
            yield from BatchedRequest(self, ids, held, n, max_new, sampling, cancel, embeddings, session, stop_soon).run()
        finally:
            if held["gen"] == self.gen and self.alive():
                try:
                    self._send(f"PFREE {held['handle']}")       # the engine drops the held prompt
                except EngineDied:
                    pass

    def _hold(self, slot: int, count: int) -> None:
        """`slot` now holds `count` tokens (the epoch moves: what a prompt's held prefix said of it is stale)."""
        self.slot_held[slot] = max(0, int(count))
        self.slot_epoch[slot] += 1

    def _solo_kept(self, slot, run_size: int, gen: list[int]) -> None:
        """A solo run in `slot` ended: the engine keeps its prompt (`run_size` tokens) and every token it fed (all but
        the last) there."""
        if slot is None:
            return
        self._hold(slot, run_size + len(gen) - 1 if gen else 0)
        self.slot_used[slot] = time.time()

    def _hold_prompt(self, ids, embeddings):
        """Hand the engine the prompt once: its text to tokenize, or its ids (a picture's request, a continued one).
        The engine answers at once, whatever it is doing. Returns (handle, tokens)."""
        with self.prompt_lock:                  # the answers come in the order the prompts were sent
            try:
                with self.wlock:
                    q, gen = self.prompt_q, self.gen
                    if isinstance(ids, PromptText):
                        body = ids.text
                        spans = ids.byte_spans()
                        plain = " plain=" + ",".join(f"{a}:{b}" for a, b in spans) if spans else ""
                        self.proc.stdin.write(f"PROMPT {len(body.encode('utf-8'))}{plain}\n{body}")
                    else:
                        self.proc.stdin.write("PROMPTI" + (" img" if embeddings else "") + " " +
                                              ",".join(str(int(t)) for t in ids) + "\n")
                    self.proc.stdin.flush()
            except (OSError, AttributeError):
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            while True:
                try:
                    line = q.get(timeout=1.0)
                    break
                except queue.Empty:
                    if self.gen != gen or not self.alive():
                        raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        if line is None:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        f = line.split()
        if f[1:2] == ["ERR"]:
            err = line[len("PROMPT ERR "):].strip()
            raise request_err(err, ids.explain(err) if isinstance(ids, PromptText) else None)
        try:
            return int(f[1]), int(f[2])
        except (IndexError, ValueError):
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None

    def _meet(self, handle: int, born: int) -> list[int]:
        """Per slot, the tokens of the held prompt its idle conversation covers (the engine's matching); the caller
        holds the control lines. The engine's counts of what each idle slot holds also correct ours."""
        self._send(f"PMATCH {handle}")
        line = self._drain_control("PMATCH", born=born)
        if line is None:
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
        if line.startswith("ERR"):
            raise request_err(line[4:].strip())
        meet = [0] * self.batch
        try:
            for b, w in enumerate(line.split()[2:self.batch + 2]):
                match, held = (int(v) for v in w.split(":"))
                meet[b] = match
                if not self.slot_busy[b]:
                    self.slot_held[b] = held
        except ValueError:
            raise EngineError(f"the engine's reply to a prompt was not understood: {line}") from None
        return meet

    def queue_depth(self) -> int:
        """Requests waiting for the engine or a free slot."""
        with self.slot_cv:
            return self.waiting + len(self.admission)

    def pick_slot(self, meet: list[int], size: int, session: str | None = None) -> int | None:
        """A free slot of this engine for a prompt of `size` tokens, in slots.pick_slot's order (caller holds slot_cv;
        `meet`: the tokens of it each slot's idle conversation covers).  Read-only: `claim_slot` records the choice."""
        return pick_slot(self.slot_order, self.slot_busy, self.slot_held, self.slot_used, self.slot_owner, meet, size,
                         session)

    def claim_slot(self, slot: int, session: str | None) -> None:
        """Bind `slot` to `session` (caller holds slot_cv), dropping whoever held it: one slot, one owner.  A session
        keeps every slot it took: its agents' conversations may run in several at once."""
        self.slot_thread[slot] = threading.get_ident()
        if session is None:
            return
        self.slot_owner[slot] = session

    def slot_view(self) -> list[dict]:
        """Per batch slot: the thread whose request runs in it (None when idle) and the tokens it holds for the
        next turn."""
        if not self.batch:
            return []
        with self.slot_cv:
            return [{"owner": self.slot_thread[b] if self.slot_busy[b] else None, "held": self.slot_held[b]}
                    for b in range(self.batch)]

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, session=None, stop_soon=None):
        """Yield token ids, and None as a 10 s heartbeat while the engine is quiet. An early-leaving consumer or
        `cancel` makes the engine STOP. `stop_soon` (an Event), once set, makes it STOP too, but the tokens of the
        windows already under way still come and the generator ends at the DONE: the engine holds exactly the prompt
        and every token yielded but the last, so a next request that extends them reads only its new tokens."""
        if not self.alive():
            raise EngineDied("the engine is unavailable; this request was not sent")
        text = ids if isinstance(ids, PromptText) else None
        if text is not None and (embeddings or not self.info.get("text_prompt")):
            ids, max_new = text.resolve(int(max_new), self.max_context)    # this engine takes ids
            text = None
        if getattr(self, "batch", 0):
            yield from self.generate_batched(ids, max_new, sampling, cancel, embeddings, session, stop_soon)
            return
        self.progress = None
        self._reset_read()
        self.prefill_tok_s_mean = None
        yield from SoloRequest(self, text if text is not None else ids, max_new, sampling, cancel, embeddings, stop_soon).run()

    def _silent(self, what: str) -> EngineSilent:
        """Kill an engine that lost step with the server so the next request restarts it."""
        self.silent_note = "the engine and the server lost step (engine_silence_s, 0 = wait forever)"
        self.ended = True                               # the next request restarts it
        proc = self.proc
        try:
            proc.kill()
            proc.wait(timeout=20)                       # restart()/close() handles one still exiting
        except (OSError, AttributeError, subprocess.TimeoutExpired):
            pass
        return EngineSilent(f"{what}; the server ended the engine")

    def reap(self) -> None:
        """Close the child of an engine that already ended (a retirement, a stall, a crash): it may still be
        releasing GPU/RAM, and the load path's free-VRAM check would otherwise blame another program and
        keep rejecting the restart that cleans it up. The child is kept for death_note: close() clears
        self.proc, which would turn a crash's exit status into "no exit status"."""
        if getattr(self, "proc", None) is not None and not self.alive():
            self._reaped = self.proc                     # its returncode survives the close
            self.close()   # EngineStuck here means it is genuinely still exiting: the honest answer

    def close(self):
        """End the engine: QUIT, then terminate, then kill, 20 s each; EngineStuck if it still runs."""
        if self.proc is None:
            return
        with self.sleep_lock:                        # a sleep in progress ends first
            if self.asleep:                          # its GPU state back first: QUIT runs CUDA calls
                self.asleep = False
                if suspend.resume(self.proc.pid) is not None:   # it cannot run, so QUIT would never be answered
                    try:
                        self.proc.kill()
                        self.proc.wait(timeout=20)
                    except (OSError, subprocess.TimeoutExpired):
                        pass
        try:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.stdin.close()  # the engine must see EOF before shutdown
                    self.proc.wait(timeout=self.quit_s)
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    self.proc.terminate()
                    self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            try:
                self.proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                raise EngineStuck("the engine is still releasing GPU/RAM; retry unloading after it exits") from None
        except OSError:
            pass
        finally:
            if self.proc is not None and self.proc.poll() is not None:
                if self.pump is not None:
                    self.pump.join(timeout=2)
                if self.err_pump is not None:
                    self.err_pump.join(timeout=2)
                for stream in (self.proc.stdin, self.proc.stdout, getattr(self.proc, "stderr", None),
                               self.log if self.log not in (None, subprocess.DEVNULL) else None):
                    if stream is not None and hasattr(stream, "close"):
                        try:
                            stream.close()              # buffered data may flush after exit
                        except (OSError, ValueError):
                            pass
                self.log = None
                self.proc = None
                self.ended = True
                self.progress, self.last, self.conversation = None, {}, {}
