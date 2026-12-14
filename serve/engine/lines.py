"""The engine's stdout and stderr lines: the facts of its INFO and CONV lines, its auto-picked flags, and the pipes'
framing, pumping and logging."""
from __future__ import annotations

import io
import time

from serve.engine.console import LINES as CONSOLE_LINES
from serve.engine.progress import server_line
from serve.util.console import tagged
from serve.util.loglevel import STAMP_FORMAT


def conversation_facts(line: str) -> dict:
    """The facts of a `CONV` line (`CONV parked=N bytes=N evictions=N refused=N[ restored=N restored_ms=X]`): the cache's figures
    after a park or, with restored and restored_ms, after a restore."""
    facts = {}
    for kv in line.split()[1:]:
        k, _, v = kv.partition("=")
        try:
            facts[k] = float(v) if k.endswith("_ms") else int(v)
        except ValueError:
            pass
    return facts


def engine_line(line: str) -> str:
    """Drop the `\r` a text-mode stream puts before a line's final `\n`; the line keeps its `\n`."""
    return line[:-2] + "\n" if line.endswith("\r\n") else line


def info_facts(line: str) -> dict:
    """The key=value facts of an `INFO` line, integers as ints."""
    facts = {}
    for kv in line.split()[1:]:
        k, _, v = kv.partition("=")
        facts[k] = int(v) if v.lstrip("-").isdigit() else v
    return facts


AUTO_FLAGS = "auto flags: "
# the console's names: short ones, and `resident` is only the experts held in RAM, not the model
AUTO_NAMES = {"peer-exclusive": "peer-excl", "pool-workers": "pool", "resident": "ram-experts"}


def relay_auto_flags(line: str) -> bool:
    """Print the engine's auto-picked flags as a server line; False when the line is not that line."""
    if not line.startswith(AUTO_FLAGS):
        return False
    pairs = []
    for item in line.rstrip("\n")[len(AUTO_FLAGS):].split(", "):
        name, _, value = item.partition(" ")
        pairs.append(f"{AUTO_NAMES.get(name, name)}={value.replace(' ', '')}" if value else name)
    server_line(tagged("auto", " ".join(pairs)))
    return True


# First words of the stdout lines the server reads (or knowingly ignores); any other line is the engine talking to
# its log, such as a device-side trap message.
PROTOCOL_LINES = (AUTO_FLAGS, "INFO ", "CONV ", "READY", "T ", "P ", "PP ", "PL ", "PT ", "RESUME ", "REUSED ", "DONE", "ERR",
                  "PROMPT ", "PMATCH ", "BADM ", "BWAIT ", "BT ", "BP ", "BDONE ", "YIELDED ", "VRAM ", "ENC ", "VIDEO ") + CONSOLE_LINES


def log_unparsed(line: str, log) -> None:
    """Write an engine stdout line the server does not parse to the engine log, as it came."""
    if line.startswith(PROTOCOL_LINES) or not line.strip() or not hasattr(log, "write"):
        return
    try:
        log.write(line if line.endswith("\n") else line + "\n")
        log.flush()
    except (OSError, ValueError):                       # the log is gone (the engine is being replaced)
        pass


def frame_pipes(proc, stderr_pipe: bool) -> None:
    """Frame a child's pipes on `\n` alone, both directions: the text-mode default for a pipe writes `\r\n` on
    Windows, and ends a line at a `\r` that belongs to the line rather than ending it.  Only Popen's own text
    wrappers carry that default; a stream the caller made is left as it is."""
    if isinstance(proc.stdin, io.TextIOWrapper):
        proc.stdin.reconfigure(newline="\n", write_through=True, line_buffering=True)
    if isinstance(proc.stdout, io.TextIOWrapper):
        proc.stdout.reconfigure(newline="\n")
    if stderr_pipe and isinstance(proc.stderr, io.TextIOWrapper):
        proc.stderr.reconfigure(newline="\n")


def pump_lines(stream, sink) -> None:
    """Pass each line of a child's pipe to `sink` until it closes."""
    try:
        for line in stream:
            sink(engine_line(line))
    except (OSError, ValueError):
        pass
    finally:
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


def stamped_writer(log):
    """The sink that writes each engine stderr line to `log` after the local time it arrived, `MM-DD HH:MM:SS `."""
    def write(line: str) -> None:
        try:
            log.write(time.strftime(STAMP_FORMAT) + line)
            log.flush()
        except (OSError, ValueError):                   # the log is gone (the engine is being replaced)
            pass
    return write
