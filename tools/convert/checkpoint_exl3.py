"""The EXL3 (exllamav3) parts of a Qwen3.8-Flash-Next checkpoint, for tools/convert/checkpoint.py and convert.py.

A linear is `<base>.trellis` (int16 [k/16, n/16, 8 K2]: 16x16 tiles of a tail-biting trellis, K2 = 2 K), `<base>.suh`
and `<base>.svh` (FP16 [k] and [n]) and `<base>.mul1` (the codebook, which must be the engine's mul1).  The dense
tensors keep their Flash-Next names and forms (checkpoint.py); what this module adds is the EXL3 part of the pack:

  experts.layout v8  each layer's blob is [gate | up | down], each role's suh, svh, mul1 and trellis contiguous as the
                     checkpoint stores them
  experts.exl3       every expert's region of the checkpoint (its twelve tensors), byte for byte, layer by layer
  experts.idx        v2: each region's offset in experts.exl3
  ngram              ngram_embedding.safetensors, whole
  ngram.idx          v2: turboderp's n-gram table (exl3_ngram_trellis v1) in the ngram section: rows, bias, head offsets

The pack holds everything: it names no file outside itself.
"""
from __future__ import annotations

import pathlib
import re
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import exl3_ref as R  # noqa: E402
import model_sections as S  # noqa: E402

EXL3_TYPE_BASE = 160                          # the type id of an EXL3 matrix is 160 + K2
K2_ENGINE = (2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16)   # the K2 values the engine's kernels read (exl3n::is_type)
TILE = 16
HADAMARD = 128                                # the rotation mixes 128 consecutive channels (exl3_ref.hadamard128)
ROLES = ("gate", "up", "down")
ROLE_PROJ = {"gate": "gate_proj", "up": "up_proj", "down": "down_proj"}
PART_DTYPE = {"suh": "F16", "svh": "F16", "mul1": "I32", "trellis": "I16"}
LAYERS = "model.language_model.layers."
PART_SUFFIX = re.compile(r"\.(suh|svh|mul1)$")
NGRAM_SHARD = re.compile(r"ngram_embedding\.shard_(\d+)\.trellis$")
# the n-gram table (PleTable::open_exl3 checks the same): 320001536 rows of 8 heads x 2 n-gram orders
PLE_TABLE_ROWS = 320001536
PLE_HEAD_DIM = 160
PLE_HEADS = 16
PLE_HEAD_OFFSETS = (0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297, 160000374,
                    180000455, 200000548, 220000655, 240000802, 260000955, 280001114, 300001275)
# the pack's form of a tensor the checkpoint stores in another one (GGUF name -> type); token_embd is served from its
# BF16 copy (the engine's embedding gather reads BF16)
FORM = {"token_embd.weight": "BF16"}


def is_exl3(config: dict) -> bool:
    return (config.get("quantization_config") or {}).get("quant_method") == "exl3"


def type_name(k2: int) -> str:
    """The GGUF name of an EXL3 type (tools/gguf_reader.py): EXL3_<K>, EXL3_<K>H for a half-integer K."""
    return f"EXL3_{k2 // 2}" + ("H" if k2 % 2 else "")


def type_id(k2: int) -> int:
    return EXL3_TYPE_BASE + k2


def is_part(name: str) -> bool:
    return PART_SUFFIX.search(name) is not None


def tile_order(order) -> np.ndarray:
    """The tiles of a channel order: `order` must move whole 16-channel tiles, and its tile j is tile order[16 j] / 16."""
    blocks = np.asarray(order).reshape(-1, TILE)
    if not ((blocks[:, 0] % TILE == 0).all() and (blocks == blocks[:, :1] + np.arange(TILE)).all()):
        raise S.ConvertError("a reordered EXL3 axis does not move whole 16-value tiles")
    return blocks[:, 0] // TILE


class Linear:
    """One EXL3 linear of the checkpoint: its trellis, and its scale vectors and codebook checked against the shapes."""

    def __init__(self, ck, base: str):
        self.ck, self.base = ck, base
        self.trellis_name = base + ".trellis"
        if self.trellis_name not in ck.t:
            raise S.ConvertError(f"the checkpoint has no {self.trellis_name}")
        self.path, self.trellis_off, dt, shape, self.trellis_bytes = ck.t[self.trellis_name]
        if dt != "I16" or len(shape) != 3 or shape[2] % 8 or shape[2] // 8 not in K2_ENGINE:
            raise S.ConvertError(f"{self.trellis_name} is {dt} {shape}: not an EXL3 matrix the engine reads (16 K int16 "
                                 f"per tile, K2 in {K2_ENGINE})")
        kt, nt, last = shape
        self.k, self.n, self.k2 = kt * TILE, nt * TILE, last // 8
        if self.trellis_bytes != kt * nt * last * 2:
            raise S.ConvertError(f"{self.trellis_name}: {self.trellis_bytes} bytes for shape {shape}")
        ck.need(base + ".suh", "F16", [self.k])
        ck.need(base + ".svh", "F16", [self.n])
        ck.need(base + ".mul1", "I32", [])
        mul = int(ck.raw(base + ".mul1").view("<u4")[0])
        if mul != R.MUL1:
            raise S.ConvertError(f"{base}: mul1 multiplier {mul:#x}; the engine knows the mul1 codebook ({R.MUL1:#x}) only")

    def trellis(self) -> np.ndarray:
        """int16 [k/16, n/16, 8 K2]."""
        return self.ck.raw(self.trellis_name).view("<i2").reshape(self.k // TILE, self.n // TILE, 8 * self.k2)

    def scale(self, part: str) -> np.ndarray:
        """The suh (length k) or svh (length n) vector as float32 (exact: they are FP16)."""
        return self.ck.raw(self.base + "." + part).view("<f2").astype(np.float32)


class Experts:
    """The routed experts of an EXL3 checkpoint, read in place.  Layer L's expert e is one region of a shard: its twelve
    tensors (gate, up, down; suh, svh, mul1, trellis) are contiguous, in the same order and at the same offsets for every
    expert of the layer.  `layers[L]` holds the blob the engine assembles from a region: `offs` the parts' offsets in the
    blob (suh, svh, trellis of gate, up and down), `ranges` each role's (start, bytes) in the region; the down role's
    bytes are padded to 256 B of blob, from the region's own bytes after it, so every copy of a blob is the same."""

    def __init__(self, ck):
        tc = ck.text
        self.n_layers = int(tc["num_hidden_layers"])
        self.n_expert = int(tc["num_experts"])
        self.hidden, self.ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        if self.hidden % 128 or self.ff % 128:
            raise S.ConvertError(f"the expert widths ({self.hidden}, {self.ff}) are not whole 128-value blocks")
        self.layers = [self._layer(ck, L) for L in range(self.n_layers)]
        self.total = 0

    def _layer(self, ck, L: int) -> dict:
        rel0 = size = k2s = None
        ext = []                                      # each expert's (shard, absolute offset of its region)
        for e in range(self.n_expert):
            parts = {}
            for r in ROLES:
                for s in PART_DTYPE:
                    nm = f"{LAYERS}{L}.mlp.experts.{e}.{ROLE_PROJ[r]}.{s}"
                    if nm not in ck.t:
                        raise S.ConvertError(f"the checkpoint has no {nm}")
                    p, off, dt, shape, nb = ck.t[nm]
                    if dt != PART_DTYPE[s]:
                        raise S.ConvertError(f"{nm} is {dt}, expected {PART_DTYPE[s]}")
                    parts[(r, s)] = (p, off, nb, shape)
            files = {v[0] for v in parts.values()}
            if len(files) != 1:
                raise S.ConvertError(f"layer {L} expert {e}: its tensors span {len(files)} files")
            start = min(v[1] for v in parts.values())
            end = max(v[1] + v[2] for v in parts.values())
            if end - start != sum(v[2] for v in parts.values()):
                raise S.ConvertError(f"layer {L} expert {e}: its tensors are not one contiguous region")
            rel = {key: v[1] - start for key, v in parts.items()}
            k2 = tuple(parts[(r, "trellis")][3][2] // 8 for r in ROLES)
            if rel0 is None:
                rel0, size, k2s = rel, end - start, k2
            elif rel != rel0 or end - start != size or k2 != k2s:
                raise S.ConvertError(f"layer {L} expert {e}: its layout differs from expert 0 of the layer")
            ext.append((next(iter(files)).resolve(), start))
        if len(set(k2s)) != 1:
            raise S.ConvertError(f"layer {L}: gate, up and down are K2 {k2s}; the engine needs one K for a layer")
        k2 = k2s[0]
        if k2 not in K2_ENGINE:
            raise S.ConvertError(f"layer {L}: K2 {k2} is not one the engine reads")
        ranges, offs, at = [], [], 0
        for r in ROLES:
            start = rel0[(r, "suh")]
            if not start < rel0[(r, "svh")] < rel0[(r, "mul1")] < rel0[(r, "trellis")]:
                raise S.ConvertError(f"layer {L}: {r}'s tensors are not suh, svh, mul1, trellis in order")
            tr_bytes = ck.t[f"{LAYERS}{L}.mlp.experts.0.{ROLE_PROJ[r]}.trellis"][4]
            end = rel0[(r, "trellis")] + tr_bytes
            ranges.append((start, end - start))
            offs += [at, at + rel0[(r, "svh")] - start, at + rel0[(r, "trellis")] - start]
            at += end - start
        if at != size:
            raise S.ConvertError(f"layer {L}: the roles make {at} bytes of the {size}-byte region")
        pad = -at % 256
        ds, dn = ranges[2]
        if ds + dn + pad > size:
            raise S.ConvertError(f"layer {L}: no room in the region to pad the blob")
        ranges[2] = (ds, dn + pad)
        if any(offs[i] % 4 for i in (2, 5, 8)):
            raise S.ConvertError(f"layer {L}: a trellis is not 4-byte aligned in the blob")
        return {"layer": L, "k2": k2, "ext": ext, "blob": at + pad, "offs": offs, "region": size,
                "ranges": [c for rg in ranges for c in rg]}

    def layout_text(self) -> str:
        """experts.layout v8: `layer gu_type d_type offset blob_bytes up_type`, the nine part offsets, the six role
        ranges; each layer's blobs follow the last layer's in the experts' virtual section."""
        rows, off = [], 0
        for l in self.layers:
            t = type_id(l["k2"])
            cols = [str(c) for c in l["offs"] + l["ranges"]]
            rows.append(f"{l['layer']} {t} {t} {off} {l['blob']} {t} " + " ".join(cols))
            off += l["blob"] * self.n_expert
        self.total = off
        head = (f"# experts v8: layer gu_type d_type offset blob_bytes up_type (n_expert {self.n_expert}, "
                f"total {off}); the regions are in experts.idx\n")
        return head + "".join(r + "\n" for r in rows)

    def index_text(self) -> str:
        """experts.idx v2: `l e offset` per expert region, the offset in the pack's experts.exl3 section (regions_chunks'
        order: layer by layer, expert by expert)."""
        lines = ["# basalt exl3 experts v2: the regions are in the experts.exl3 section; `l e offset` per expert region"]
        at = 0
        for l in self.layers:
            for e in range(self.n_expert):
                lines.append(f"{l['layer']} {e} {at}")
                at += l["region"]
        self.region_total = at
        return "\n".join(lines) + "\n"

    def regions_chunks(self, step: int = 64 << 20):
        """The experts.exl3 section: every expert's region as the checkpoint stores it, in index_text's order."""
        files = {}
        try:
            for l in self.layers:
                n = l["region"]
                for p, off in l["ext"]:
                    f = files.get(p) or files.setdefault(p, open(p, "rb"))
                    f.seek(off)
                    left = n
                    while left:
                        b = f.read(min(step, left))
                        if not b:
                            raise S.ConvertError(f"{p}: ends inside an expert region at {off}")
                        left -= len(b)
                        yield b
        finally:
            for f in files.values():
                f.close()

    def k2_values(self) -> list[int]:
        return sorted({l["k2"] for l in self.layers})


class NgramIndex:
    """turboderp's n-gram table in place (exl3_ngram_trellis v1): one I16 tensor `ngram_embedding.trellis` of 320001536
    rows, or `ngram_embedding.shard_N.trellis` for N = 0.. in order, all in one file with the head bias (FP16 [16, 160]),
    head offsets, head vocabulary sizes and layer multipliers.  `text` is the pack's ngram.idx section."""

    def __init__(self, ck):
        single = [k for k in ck.t if k.endswith("ngram_embedding.trellis")]
        shards = sorted((int(m.group(1)), k) for k in ck.t for m in [NGRAM_SHARD.search(k)] if m)
        if bool(single) == bool(shards):
            raise S.ConvertError("the checkpoint's n-gram table is either ngram_embedding.trellis or its shard_N tensors")
        names = single or [k for _, k in shards]
        first = names[0]
        prefix = first[: first.index("ngram_embedding.") + len("ngram_embedding.")]
        files = {ck.t[n][0] for n in names}
        if len(files) != 1:
            raise S.ConvertError("the n-gram table's tensors are in more than one file")
        self.path = files.pop().resolve()
        head, _ = S.read_safetensors_header(self.path)
        meta = head.get("__metadata__", {})
        if meta.get("format") != "exl3_ngram_trellis" or meta.get("codebook") != "mul1" or \
                meta.get("row_dim") != str(PLE_HEAD_DIM):
            raise S.ConvertError(f"{self.path.name}: not an exl3_ngram_trellis table of mul1 rows of {PLE_HEAD_DIM}")
        self.K, self.rows = int(meta.get("K", 0)), int(meta.get("rows", 0))
        if not 1 <= self.K <= 8 or self.rows != PLE_TABLE_ROWS:
            raise S.ConvertError(f"{self.path.name}: K {self.K}, {self.rows} rows (the engine reads K 1..8 and "
                                 f"{PLE_TABLE_ROWS} rows)")
        self.rb = 2 + PLE_HEAD_DIM * self.K // 8
        if single:
            _, self.table_off, dt, shape, _ = ck.t[single[0]]
            if dt != "I16" or shape != [self.rows, self.rb // 2]:
                raise S.ConvertError(f"{single[0]} is {dt} {shape}, expected I16 [{self.rows}, {self.rb // 2}]")
        else:
            total, expect = 0, None
            for j, (n_, name) in enumerate(shards):
                _, off, dt, shape, nb = ck.t[name]
                if n_ != j or dt != "I16" or len(shape) != 2 or shape[1] * 2 != self.rb:
                    raise S.ConvertError(f"{name} is not shard {j} of {self.rb}-byte rows")
                if expect is None:
                    self.table_off = off
                elif off != expect:
                    raise S.ConvertError(f"{name} does not continue the n-gram table where shard {j - 1} ends")
                expect = off + nb
                total += shape[0]
            if total != self.rows:
                raise S.ConvertError(f"the n-gram shards hold {total} rows, the metadata says {self.rows}")
        for part, dtype, shape in (("head_bias", "F16", [PLE_HEADS, PLE_HEAD_DIM]), ("head_offsets", "I64", [PLE_HEADS]),
                                   ("head_vocab_sizes", "I64", [PLE_HEADS]), ("layer_multipliers", "I64", [3])):
            ck.need(prefix + part, dtype, shape)
        self.bias_off = ck.t[prefix + "head_bias"][1]
        offsets = [int(v) for v in ck.values(prefix + "head_offsets")]
        if tuple(offsets) != PLE_HEAD_OFFSETS:
            raise S.ConvertError("the n-gram head offsets are not the engine's (ple_artifact_consts)")
        self.vectors = {"layer_multipliers": [int(v) for v in ck.values(prefix + "layer_multipliers")],
                        "head_offsets": offsets,
                        "head_vocab_sizes": [int(v) for v in ck.values(prefix + "head_vocab_sizes")]}
        self.paths = [self.path]

    @property
    def text(self) -> str:
        """ngram.idx v2: the table in the pack's ngram section (the checkpoint's file whole), offsets in that section."""
        return ("basalt exl3 ngram v2\n"
                f"section ngram\nsize {self.path.stat().st_size}\nK {self.K}\nrows {self.rows}\n"
                f"row_bytes {self.rb}\ntable_offset {self.table_off}\nbias_offset {self.bias_off}\n"
                "head_offsets " + " ".join(map(str, PLE_HEAD_OFFSETS)) + "\n")


def provenance(ck) -> dict:
    """The metadata that names the checkpoint's quantization (the pack's gguf_kv)."""
    qc = ck.config.get("quantization_config", {})
    return {"basalt.exl3.version": 1, "basalt.exl3.codebook": "mul1", "basalt.exl3.exllamav3": str(qc.get("version", "")),
            "basalt.exl3.bits": qc.get("bits"), "basalt.exl3.source": ck.dir.name}


def describe(ck, experts: Experts, ngram: NgramIndex, config_sha256: str) -> dict:
    """The meta `checkpoint` entry of an EXL3 pack."""
    qc = ck.config.get("quantization_config", {})
    return {"dir": ck.dir.name, "config_sha256": config_sha256, "format": "exl3",
            "exl3": {"version": qc.get("version"), "bits": qc.get("bits"), "head_bits": qc.get("head_bits"),
                     "vision_bits": qc.get("vision_bits"), "codebook": "mul1"},
            "experts": {"format": "exl3", "k2": experts.k2_values(), "count": experts.n_expert,
                        "layers": experts.n_layers, "source": "each expert's checkpoint region, byte for byte (experts.exl3)"},
            "ngram": {"format": "exl3_ngram_trellis", "K": ngram.K, "rows": ngram.rows,
                      "source": ngram.path.name + ", byte for byte (ngram)"}}
