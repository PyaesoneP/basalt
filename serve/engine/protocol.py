"""The engine's request protocol, the calculations: a GEN line's sampling keys, where its ids are, what the slots
still cover of a prompt, and what an ERR line means for the request."""
from __future__ import annotations

import math

from serve.api.grammar import GPROMPT_KEY, REQUEST_KEY as GRAMMAR_KEY, engine_key as grammar_key, gprompt_key
from serve.api.logit_bias import REQUEST_KEY as BIAS_KEY, engine_key as bias_key
from serve.api.logprobs import REQUEST_KEY as LOGPROBS_KEY, engine_key as logprobs_key
from serve.engine.errors import EngineError, split_err
from serve.prompt import REPLY_KEY

PENALTY_LAST_N_DEFAULT = 64  # the penalty window of a request that sets a penalty but no penalty_last_n


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# Engine ERR texts that are the request's fault (a 400); any other ERR of a request is an engine failure (a 500).
REQUEST_ERRS = ("prompt (", "bad request:", "sampling ", "logit_bias:", "grammar:", "ppl:",
                "a token id is outside the vocabulary", "this engine was started without --vision",
                "the prompt cannot end in an image")


def request_err(err: str, shown: str | None = None) -> ValueError:
    """The exception for a request's ERR text, raised with `shown` when given: ValueError when the request caused it,
    else EngineError."""
    message = split_err(err)[2]
    return (ValueError if message.startswith(REQUEST_ERRS) else EngineError)(message if shown is None else shown)


def sampling_keys(sampling: dict) -> str:
    """The GEN line's sampling keys, each value as sent (the handler refused what is out of range,
    config.checked_sampling); a field left out is not sent.  A temperature of 0 is greedy, as an absent one;
    penalties that change nothing (repetition 1, frequency and presence 0) are not sent."""
    keys = ""
    t = sampling.get("temperature")
    if _number(t) and float(t) > 0.0:
        keys += f" temperature={float(t)!r}"
    tp = sampling.get("top_p")
    if _number(tp):
        keys += f" top_p={float(tp)!r}"
    tk = sampling.get("top_k")
    if _number(tk) and tk == int(tk):
        keys += f" top_k={int(tk)}"
    mp = sampling.get("min_p")
    if _number(mp):
        keys += f" min_p={float(mp)!r}"
    rp = sampling.get("repetition_penalty")
    rp_on = _number(rp) and float(rp) != 1.0
    pf = sampling.get("frequency_penalty")
    pf_on = _number(pf) and float(pf) != 0.0
    pp = sampling.get("presence_penalty")
    pp_on = _number(pp) and float(pp) != 0.0
    if rp_on:
        keys += f" penalty_repeat={float(rp)!r}"
    if pf_on:
        keys += f" penalty_freq={float(pf)!r}"
    if pp_on:
        keys += f" penalty_present={float(pp)!r}"
    if rp_on or pf_on or pp_on:
        # the window the penalties count over: the request's, else llama.cpp's default
        pln = sampling.get("penalty_last_n")
        keys += f" penalty_last_n={int(pln) if _number(pln) else PENALTY_LAST_N_DEFAULT}"
    seed = sampling.get("seed")
    if _number(seed) and seed == int(seed):
        keys += f" seed={int(seed)}"
    # the horde/koboldcpp filters and the dynamic temperature + smoothing (the engine refuses a list
    # filter or a dynamic temperature on the wide path; config.checked_sampling validates the ranges)
    z = sampling.get("tfs")
    if _number(z) and 0.0 < float(z) < 1.0:
        keys += f" tfs={float(z)!r}"
    ty = sampling.get("typical")
    if _number(ty) and 0.0 < float(ty) < 1.0:
        keys += f" typ={float(ty)!r}"
    ta = sampling.get("top_a")
    if _number(ta) and float(ta) > 0.0:
        keys += f" top_a={float(ta)!r}"
    xp = sampling.get("xtc_probability")
    if _number(xp) and float(xp) > 0.0:
        keys += f" xtc_p={float(xp)!r}"
        xt = sampling.get("xtc_threshold")
        if _number(xt) and float(xt) > 0.0:
            keys += f" xtc_t={float(xt)!r}"
    lo, hi = sampling.get("dynatemp_min"), sampling.get("dynatemp_max")
    if _number(lo) and _number(hi) and float(lo) != float(hi):
        keys += f" dyna_lo={float(lo)!r} dyna_hi={float(hi)!r}"
        ex = sampling.get("dynatemp_exponent")
        if _number(ex) and float(ex) > 0.0:
            keys += f" dyna_exp={float(ex)!r}"
    sf = sampling.get("smoothing_factor")
    if _number(sf) and float(sf) > 0.0:
        keys += f" sm_f={float(sf)!r}"
        sc = sampling.get("smoothing_curve")
        if _number(sc):
            keys += f" sm_c={float(sc)!r}"
    # relaxed_drafting: this request's --relaxed-drafting threshold, 0 or false for exact sampling
    rd = sampling.get("relaxed_drafting")
    if rd is False:
        keys += " relax=0"
    elif _number(rd):
        keys += f" relax={float(rd)!r}"
    gram = grammar_key(sampling.get(GRAMMAR_KEY))
    gp = gprompt_key(sampling.get(GPROMPT_KEY)) if gram else ""
    reply = sampling.get(REPLY_KEY)
    rk = f" reply={int(reply)}" if _number(reply) and int(reply) > 0 else ""   # the ids past it are the reply so far
    return keys + projection_key(sampling) + bias_key(sampling.get(BIAS_KEY)) \
        + gram + gp + rk + logprobs_key(sampling.get(LOGPROBS_KEY))

def projection_key(sampling: dict) -> str:
    """`cvec=0|1` key for the speed-projection control vector (ignored by engines without one)."""
    on = sampling.get("experimental_speed_projection")
    return f" cvec={int(on)}" if isinstance(on, bool) else ""


def run_keys(keys: str, prompt_tokens: int, generated: bool) -> str:
    """A run's GEN keys: a run that continues after tokens were generated tells the grammar where the prompt ends."""
    return keys + (f" gprompt={prompt_tokens}" if generated and " grammar=" in keys and " gprompt=" not in keys else "")


def prompt_ref(handle: int, extra: list[int]) -> str:
    """Where a GEN line has its ids: the held prompt, then the ids an earlier run of the request generated."""
    return f"#{handle}" + ("+" + ",".join(str(int(t)) for t in extra) if extra else "")


def still_met(meet: list[int], epoch: list[int], slot_epoch: list[int]) -> list[int]:
    """What each slot still covers of the prompt (`meet`, said at `epoch`): nothing once the slot changed."""
    return [m if e == slot_epoch[b] else 0 for b, (m, e) in enumerate(zip(meet, epoch))]
