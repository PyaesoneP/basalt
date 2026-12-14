"""A request's turn, the calculations: what Service.run decides from what the engine and the parser said.

Service.run is the action (it drives the engine, holds the turn, writes the status and history under the lock and
yields the events); these functions take what it read and return what it writes - no service, no engine, no lock,
no clock (the times are arguments).
"""
from __future__ import annotations

from serve.frontend import Event

MIN_RATE_TOKENS = 16        # a reply of fewer tokens shows no wall-clock rate
MIN_PP_RATE_TOKENS = 512    # a prompt read of fewer newly read tokens shows its time, not a rate


def cut_at_stops(stops, evs: list) -> list:
    """The events with the answer text cut at a stop string (`stops`: the request's StopMatcher, or None).  The
    matcher keeps the text it holds back and the stop it hit."""
    if stops is None:
        return evs
    out = []
    for ev in evs:
        if stops.hit is not None:
            break                               # nothing after the stop string
        if ev.kind == "content":
            text = stops.push(ev.text or "")
            if text:
                out.append(Event("content", text))
            continue
        held = stops.flush()                    # a stop string does not span a tool call or thinking
        if held:
            out.append(Event("content", held))
        out.append(ev)
    return out


def live_state(parser_state: str, thinking: bool, answered: bool) -> str:
    """What answer now sees a request doing: "thinking" inside the thinking (or before a thinking block opens, when
    nothing was answered yet), else "answering"."""
    if parser_state == "reasoning" or (thinking and parser_state == "between" and not answered):
        return "thinking"
    return "answering"


def cancelled_result() -> dict:
    """The "done" of a request cancelled while it waited for its turn."""
    return {"finish": "cancel", "completion_tokens": 0, "reused": 0, "timings": None, "reasoning_tokens": 0}


def done_result(finish: str, generated: int, timings: dict | None, reasoning_tokens: int, prompt_tokens: int,
                stop_hit: str | None) -> dict:
    """The "done" of a request that ran: its end, counts and timings, and the stop string it ended on."""
    done = {"finish": finish, "completion_tokens": generated, "reused": (timings or {}).get("cache_n", 0),
            "timings": timings, "reasoning_tokens": reasoning_tokens, "prompt_tokens": prompt_tokens}
    if stop_hit is not None:
        done["stop_sequence"] = stop_hit
    return done


def settled_last(last: dict, st: dict, reused0: int | None, prompt_ms0: float | None) -> dict:
    """The engine's DONE figures for the whole request: a request of several passes decoded in all of them (its
    status counts every pass), and its prompt was read in the first pass only."""
    last = dict(last)
    if (st.get("passes") or 0) > 1 and last.get("decode_ms") is not None:
        last["decode_ms"], last["generated"] = st["decode_ms"], st["decoded"]
    if reused0 is not None and last.get("reused") is not None:
        last["reused"] = reused0
        if prompt_ms0 is not None:
            last["prompt_ms"] = prompt_ms0
    return last


def request_figures(last: dict, st: dict) -> dict:
    """A finished request's shares and times: the expert cache's hit rate, the PCIe and SSD shares of the routed
    experts (those read over PCIe or computed elsewhere are not in the hit rate's lookups), the time to the first
    token and the tokens per draft window."""
    hit = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
    routed = (last.get("lookups") or 0) + (last.get("offloaded") or 0)
    pcie = round(last["offloaded"] / routed, 3) if last.get("offloaded") is not None and routed else None
    ssd = round(last["file_reads"] / routed, 3) if last.get("file_reads") and routed else None
    ft = st.get("first_token")
    ttft = ft - st["started"] if ft and st.get("started") else None
    windows, window_tokens = st.get("windows") or 0, st.get("window_tokens") or 0
    dl = window_tokens / windows if windows else None
    return {"hit_rate": hit, "pcie_share": pcie, "ssd_share": ssd, "ttft": ttft, "draft_len": dl}


def history_entry(rid: str, path: str | None, slot: int | None, started: float, now: float, finish: str, seen: int,
                  generated: int, last: dict, fig: dict) -> dict:
    """A finished request as /metrics lists it (`fig`: request_figures)."""
    return {
        "id": rid, "path": path, "slot": slot,
        "time": started, "duration_s": round(now - started, 1), "finish": finish,
        "prompt_tokens": seen, "reused": last.get("reused"), "output_tokens": generated,
        "prompt_ms": last.get("prompt_ms"),
        "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
        if generated and last.get("generated") and last.get("decode_ms") else None,
        "hit_rate": fig["hit_rate"], "pcie_share": fig["pcie_share"], "ssd_share": fig["ssd_share"],
        "drafts_offered": last.get("drafts_offered"),
        "drafts_accepted": last.get("drafts_accepted"),
        "ttft_s": round(fig["ttft"], 2) if fig["ttft"] is not None else None,
        "draft_len": round(fig["draft_len"], 2) if fig["draft_len"] is not None else None}


def prompt_tokens_seen(prompt_tokens: int, last: dict) -> int:
    """Prompt tokens a request got through: all, unless the DONE line shows a cancel mid-read (reused + read)."""
    read = last.get("prompt_read")
    if read is None or last.get("finish") != "cancel":
        return prompt_tokens
    return min(prompt_tokens, int(last.get("reused") or 0) + int(read))


def slot_tag(slot: int | None) -> str:
    """A slot as the console names it: s1, s2, ..."""
    return "s?" if slot is None else f"s{slot + 1}"


def spill_of(info: dict) -> dict | None:
    """The experts only the file holds, from the engine's INFO words: {experts, total, bytes}, None when none are.
    The words leave `info`."""
    words = {k: info.pop(f"spill_{k}", None) for k in ("experts", "total", "bytes")}
    return words if isinstance(words["experts"], int) and words["experts"] > 0 else None


def done_line(slot: int | None, prompt_total: int, generated: int, finish: str, cancelled: bool,
              timings: dict | None, ttft: float | None, wall_rate: float, dl: float | None = None,
              hit: float | None = None, pcie: float | None = None, ssd: float | None = None) -> str:
    """The request's closing log line: slot, prompt (total, cached, read time, read rate), reply (count, rate,
    drafts accepted, tokens per window), time to the first token, end, expert cache hit and PCIe share.
    `timings` is request_timings(); None when the engine gave no clock."""
    t = timings or {}
    pp = f"pp={prompt_total}/{t.get('cache_n') or 0}c"
    if t.get("prompt_ms") is not None:
        pp += f" {t['prompt_ms'] / 1000:.1f}s"
        if (t.get("prompt_n") or 0) >= MIN_PP_RATE_TOKENS and t.get("prompt_per_second"):
            pp += f" {t['prompt_per_second']:.0f}t/s"
    rate = t.get("predicted_per_second") or (wall_rate if generated >= MIN_RATE_TOKENS else 0.0)
    tg = f"tg={generated}" + (f" {rate:.1f}t/s" if generated and rate else "")
    if t.get("draft_n"):
        tg += f" acc={t['draft_n_accepted'] / t['draft_n'] * 100:.0f}%"
        if dl is not None:
            tg += f" dl={dl:.1f}"
    groups = [pp, tg]
    if ttft is not None:
        groups.append(f"ttft={ttft:.1f}s")
    groups.append("end=" + ("cancelled" if cancelled or finish == "cancel" else finish))
    if hit is not None:
        groups.append(f"hit={hit * 100:.1f}%")
        if pcie is not None:
            groups.append(f"pcie={pcie * 100:.1f}%")
        if ssd:
            groups.append(f"ssd={ssd * 100:.1f}%")
    return f"[server] {slot_tag(slot)} done  " + "  ".join(groups)


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """A request's `timings` in llama.cpp's names from the engine's DONE figures; None without an engine clock."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives the rate
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            # draft counts only when reported
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}
