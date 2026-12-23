"""The drafter's sections of an EXL3 Flash-Next pack (mtp/dense, mtp/dense.index, mtp/experts), from the checkpoint alone,
for checkpoint_exl3_pack.py.

The checkpoint's MTP layer is one decoder block: its projections and 512 routed experts EXL3, its router, gates and
hyper-connection matrices F16, its norms BF16 or F16. Every tensor is in the sections as the checkpoint stores it, except
the norms, which are widened to F32 with the engine's +1 fold (one exact F32 sum, the rule widen_pack_vectors applies to
the main model's norms at load).

mtp/dense.index has one line per tensor, `name kind rows cols offset bytes` (rows: outputs, cols: inputs; offset in
mtp/dense, each tensor at a 256-byte boundary). Names drop the checkpoint's `mtp.` and `mtp.layers.0.` prefixes.

    exl3_<t>   an EXL3 matrix (GGUF type t = 160 + K2) as the engine's device blob: the trellis as stored, suh, svh,
               each at a 256-byte boundary (exl3_native.hpp blob_layout, pack_host)
    f16, bf16  a matrix or row as stored
    f32        a norm weight, widened with +1

A last line `experts exl3_<t> n_ff n_embd 0 blob` says mtp/experts holds the layer's experts in id order, `blob` bytes
each: the gate, up and down matrices' device blobs one after another.

    sections(ck) -> Mtp | None   # None: the checkpoint has no MTP layer; else .index_text, .dense_chunks(),
                                 # .expert_chunks(), .expert_bytes, .records, .describe()
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import checkpoint_exl3 as X  # noqa: E402
import model_sections as S  # noqa: E402

ALIGN = 256
PREFIX = re.compile(r"^mtp\.(?:layers\.0\.)?")
# the tensors the engine reads as F32: RMSNorm weights, stored with the reference's constant bias of 1 left out
NORM = re.compile(r"(?:^|\.)(?:pre_fc_norm_hidden|pre_fc_norm_embedding|q_norm|k_norm|q_layernorm|k_layernorm|hc_norm)"
                  r"\.weight$")


def _a(n: int) -> int:
    return (n + ALIGN - 1) // ALIGN * ALIGN


def blob_layout(k2: int, n_in: int, n_out: int) -> tuple[int, int, int]:
    """(suh offset, svh offset, bytes) of a device blob, as exl3_native.hpp's blob_layout."""
    tr = (n_in // 16) * (n_out // 16) * 16 * k2
    suh = _a(tr)
    svh = suh + _a(n_in * 2)
    return suh, svh, svh + _a(n_out * 2)


def device_blob(ck, lin: X.Linear) -> bytes:
    """The matrix's device blob: the trellis bytes as stored, then suh and svh (FP16), each zero padded to 256 B."""
    suh, svh, total = blob_layout(lin.k2, lin.k, lin.n)
    out = bytearray(total)
    tr = ck.raw(lin.trellis_name).tobytes()
    out[:len(tr)] = tr
    out[suh:suh + lin.k * 2] = ck.raw(lin.base + ".suh").tobytes()
    out[svh:svh + lin.n * 2] = ck.raw(lin.base + ".svh").tobytes()
    return bytes(out)


def plus_one(raw: np.ndarray, dtype: str) -> np.ndarray:
    """A BF16 or F16 norm weight as F32 with +1: the stored value widened exactly, then one F32 sum."""
    if dtype == "BF16":
        w = (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    elif dtype == "F16":
        w = raw.view("<f2").astype(np.float32)
    else:
        raise S.ConvertError(f"a drafter norm is {dtype}, not BF16 or F16")
    return (np.float32(1.0) + w).astype("<f4")


class Mtp:
    def __init__(self, ck):
        self.ck = ck
        tc = ck.text
        self.n_embd, self.n_ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        self.n_expert = int(tc["num_experts"])
        if int(tc.get("mtp_num_hidden_layers", 1)) != 1:
            raise S.ConvertError("the engine's drafter is one layer; the checkpoint has "
                                 f"{tc.get('mtp_num_hidden_layers')} MTP layers")
        names = sorted(k for k in ck.t if k.startswith("mtp."))
        expert = re.compile(r"^mtp\.layers\.0\.mlp\.experts\.(\d+)\.")
        self.rows: list[tuple[str, str, int, int, object]] = []   # name, kind, rows, cols, source
        self.records: list[dict] = []
        part = re.compile(r"\.(?:suh|svh|mul1)$")
        for k in names:
            if expert.match(k) or part.search(k):
                continue
            name = PREFIX.sub("", k)
            if k.endswith(".trellis"):
                lin = X.Linear(ck, k[:-len(".trellis")])
                self.rows.append((name[:-len(".trellis")] + ".weight", f"exl3_{160 + lin.k2}", lin.n, lin.k, lin))
                continue
            _, _, dt, shape, _ = ck.t[k]
            if NORM.search(name):
                if len(shape) != 1:
                    raise S.ConvertError(f"{k} is {shape}: a norm weight is a vector")
                self.rows.append((name, "f32", 1, int(shape[0]), ("norm", k, dt)))
                self.records.append({"tensor": "mtp/" + name, "from": dt, "to": "F32", "method": "+1 in F32 (exact widening)"})
                continue
            if dt not in ("F16", "BF16") or len(shape) not in (1, 2):
                raise S.ConvertError(f"{k} is {dt} {shape}: the drafter keeps 16-bit matrices and rows as stored")
            rows, cols = (int(shape[0]), int(shape[1])) if len(shape) == 2 else (1, int(shape[0]))
            self.rows.append((name, dt.lower(), rows, cols, ("copy", k)))
        # the routed experts: gate, up and down of every expert, one EXL3 K for all
        self.experts = []
        for e in range(self.n_expert):
            b = f"mtp.layers.0.mlp.experts.{e}."
            lins = [X.Linear(ck, b + p) for p in ("gate_proj", "up_proj", "down_proj")]
            want = [(self.n_embd, self.n_ff), (self.n_embd, self.n_ff), (self.n_ff, self.n_embd)]
            if [(l.k, l.n) for l in lins] != want:
                raise S.ConvertError(f"{b}*: shapes {[(l.k, l.n) for l in lins]}, not {want}")
            self.experts.append(lins)
        k2s = {l.k2 for lins in self.experts for l in lins}
        if len(k2s) != 1:
            raise S.ConvertError(f"the drafter's experts mix EXL3 bit widths ({sorted(k2s)}); the engine reads one")
        self.expert_k2 = k2s.pop()
        self.expert_bytes = sum(blob_layout(self.expert_k2, l.k, l.n)[2] for l in self.experts[0])
        # offsets in mtp/dense
        self.offsets, off = [], 0
        for r in self.rows:
            self.offsets.append(off)
            off = _a(off + self._bytes(r))
        self.dense_bytes = off

    def _bytes(self, r) -> int:
        name, kind, rows, cols, src = r
        if kind.startswith("exl3_"):
            return blob_layout(src.k2, src.k, src.n)[2]
        return rows * cols * (4 if kind == "f32" else 2)

    @property
    def index_text(self) -> bytes:
        lines = ["# basalt mtp dense v2: name kind rows cols offset bytes (rows: outputs); exl3_<t>: a device blob"]
        for r, off in zip(self.rows, self.offsets):
            lines.append(f"{r[0]} {r[1]} {r[2]} {r[3]} {off} {self._bytes(r)}")
        lines.append(f"experts exl3_{160 + self.expert_k2} {self.n_ff} {self.n_embd} 0 {self.expert_bytes}")
        return ("\n".join(lines) + "\n").encode("utf-8")

    def _tensor(self, r) -> bytes:
        name, kind, rows, cols, src = r
        if kind.startswith("exl3_"):
            return device_blob(self.ck, src)
        if src[0] == "norm":
            return plus_one(self.ck.raw(src[1]), src[2]).tobytes()
        return self.ck.raw(src[1]).tobytes()

    def dense_chunks(self):
        pos = 0
        for r, off in zip(self.rows, self.offsets):
            if off > pos:
                yield bytes(off - pos)
            b = self._tensor(r)
            if len(b) != self._bytes(r):
                raise S.ConvertError(f"mtp/{r[0]}: {len(b)} B, not {self._bytes(r)}")
            yield b
            pos = off + len(b)
        if self.dense_bytes > pos:
            yield bytes(self.dense_bytes - pos)

    def expert_chunks(self):
        for lins in self.experts:
            b = b"".join(device_blob(self.ck, l) for l in lins)
            if len(b) != self.expert_bytes:
                raise S.ConvertError(f"{lins[0].base}: an expert blob of {len(b)} B, not {self.expert_bytes}")
            yield b

    def describe(self) -> dict:
        return {"from": "checkpoint", "layers": 1, "experts": self.n_expert,
                "expert_type": f"EXL3_K{self.expert_k2 / 2:g}", "expert_blob_bytes": self.expert_bytes,
                "dense_bytes": self.dense_bytes, "draft_vocab": None, "head": "the model's own output.weight"}


def sections(ck) -> Mtp | None:
    return Mtp(ck) if any(k.startswith("mtp.") for k in ck.t) else None
