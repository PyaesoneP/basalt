"""The stats a Service shows, the calculations: rates, slot counts, the state name, the best requests and the
machine block, each from the figures Service read under its lock - no service, no engine, no lock, no clock."""
from __future__ import annotations

# live tok/s is a windowed rate: a mean since the first token spikes at the start of an answer
RATE_WINDOW_S = 2.0
RATE_MIN_SPAN_S = 0.25      # below this span there is no rate yet: use the mean with the span floored
# the fastest whole request counts only when big enough that fixed costs do not decide it
BEST_MIN_OUT = 256          # output tokens, for the best decode rate
BEST_MIN_READ = 4096        # newly read prompt tokens, for the best prefill rate
BEST_MAX_READ_TOK_S = 200000  # a prompt read faster than this pairs the wrong token count with the wrong time


def rate_of(s: dict, rate: list, now: float) -> float:
    """A request's tok/s at `now`: over the last RATE_WINDOW_S of its (time, generated) samples `rate`, else the
    mean since its first token; 0.0 before the first token or when it is not running."""
    if not s.get("busy") or not s.get("first_token"):
        return 0.0
    newest = rate[-1] if rate else None
    oldest = next(((t, g) for t, g in rate if now - t <= RATE_WINDOW_S), None)
    if newest and oldest and newest[0] - oldest[0] >= RATE_MIN_SPAN_S:
        return max(0.0, (newest[1] - oldest[1]) / (newest[0] - oldest[0]))
    return s["generated"] / max(RATE_MIN_SPAN_S, now - s["first_token"])


def slot_counts(total: int, running: int, queued: int, waiting: int) -> dict:
    """Request slots: how many exist (`total` engine slots, 0 for one solo slot), how many requests run in them
    (`running` live, less the `waiting` the engine holds for a slot), and how many wait (`queued` for the turn, and
    the engine's own `waiting`)."""
    return {"total": max(1, total), "active": max(0, min(max(1, total), running - waiting)),
            "queue_depth": queued + waiting}


def activity(loading: bool, busy: bool, reading: bool, decoding: bool, loaded: bool, asleep: bool) -> str:
    """The model's state as /metrics names it.  `reading`: the shown request has no first token yet; `decoding`:
    any parallel request has one."""
    if loading:
        return "loading"
    if busy and reading and not decoding:
        return "reading"
    if busy:
        return "generating"
    if not loaded:
        return "unloaded"
    if asleep:
        return "asleep"
    return "idle"


def best_after(best: dict, r: dict) -> dict:
    """The best decode and prefill after finished request `r` (a history entry): it takes a place when it is the
    fastest big enough one."""
    best = dict(best)
    if (r["output_tokens"] or 0) >= BEST_MIN_OUT and r["decode_tok_s"] and \
            r["decode_tok_s"] > best.get("decode", {}).get("tok_s", 0):
        best["decode"] = {"tok_s": r["decode_tok_s"], "id": r["id"], "time": r["time"],
                          "output_tokens": r["output_tokens"]}
    read = (r["prompt_tokens"] or 0) - (r["reused"] or 0)
    if read >= BEST_MIN_READ and r["prompt_ms"]:
        rate = round(read / (r["prompt_ms"] / 1000), 1)
        # a multi-run request can carry the whole prompt's read count beside one run's read time; no card reads
        # this fast, so the pair is not a record
        if rate <= BEST_MAX_READ_TOK_S and rate > best.get("prefill", {}).get("tok_s", 0):
            best["prefill"] = {"tok_s": rate, "id": r["id"], "time": r["time"], "read_tokens": read}
    return best


def machine_view(tel: dict, now: float) -> dict:
    """/v1/status's machine block from a telemetry snapshot: the first GPU and the RAM."""
    gpus, gpus_static = (tel.get("now") or {}).get("gpus") or [], (tel.get("static") or {}).get("gpus") or []
    hw, name = (gpus[0] if gpus else {}), (gpus_static[0].get("name") if gpus_static else None)
    ram = tel.get("now") or {}

    def scaled(v, unit, digits=0):
        return round(v / unit, digits) if isinstance(v, (int, float)) else None

    return {
        "at": int(now),
        "gpu": {"name": name, "used_mib": scaled(hw.get("mem_used"), 2 ** 20),
                "total_mib": scaled(hw.get("mem_total"), 2 ** 20), "util_pct": hw.get("util"),
                "temp_c": hw.get("temp"), "power_w": hw.get("power")} if name else None,
        "ram": {"used_gib": scaled(ram.get("ram_used"), 2 ** 30, 1),
                "total_gib": scaled(ram.get("ram_total"), 2 ** 30, 1)} if ram.get("ram_total") else None}
