"""A qwen4moe pack (Qwen4-35B-A3B, the FP8 release) from its safetensors checkpoint, for tools/convert/convert.py.

  experts / experts.layout   each routed expert as one FP8 blob, kept as the checkpoint stores it: gate codes [FF][H] |
                             up codes [FF][H] | down codes [H][FF] (E4M3 bytes), then the FP32 block scales of gate
                             [FF/128][H/128], up the same and down [H/128][FF/128], little-endian. Layers in order,
                             256 experts each. The layout's type is FP8_BLOCK (200) for gate, up and down.
  ngram.idx                  the PLE n-gram table is not copied. The index names its 128 FP8 shards where they sit in the
                             checkpoint's files (11 files of 12 shards, 1,250,028 rows each), the BF16 weight_scale, and
                             the hash vectors (layer multipliers, head offsets, head vocabulary sizes).
  gguf, dense, dense.index   every other language-model tensor in the GGUF names, order and forms the engine reads
                             (checkpoint.py's LAYER and GLOBAL tables). Every float tensor is BF16 as the checkpoint
                             stores it: nothing is requantised or upcast in the pack, and the engine widens the vectors
                             it reads as F32 at load. GDN value heads in the GGUF order (32 value heads here). The token
                             embedding and the head are read through the gguf section.
  hc8                        the 8-bit copies of the hyper-connection matrices (tools/convert/hc8.py): int8 codes in
                             blocks of 32 with an FP16 scale per block.
  vision/mmproj             the vision tower as llama.cpp's clip GGUF (projector qwen3vl_merger), every tensor BF16 as
                             the checkpoint stores it. The patch embedding keeps its two temporal taps.
  tokenizer/*, meta          the tokenizer from tokenizer-compat/ (its vocabulary is the one tiktoken.model ranks), and
                             the metadata.

The pack has no drafter: the checkpoint's mtp.* tensors are not written.
"""
from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import pathlib
import re
import tempfile
import time

import numpy as np

import arch as A
import checkpoint as C
import model_sections as S
import tokenizer as T
from gguf_writer import GGUFWriter
from model_file import TENSOR_ALIGN, ModelWriter, Stream

ARCH = "qwen4moe"
PREFIX = "qwen4moe."
FP8_BLOCK = 200                 # the expert layout's type id of an FP8 block-128 blob (native_fmt / fp8block.hpp)
BLOCK = 128                     # the FP8 scale block (weight_block_size [128, 128])
EXPECT = {"n_layers": 40, "n_expert": 256, "hidden": 2048, "ff": 512, "heads": 16, "kv_heads": 2, "head_dim": 256,
          "ple_dim": 2048, "head_width": 128, "shard_rows": 1250028, "shards": 128, "hc": 4, "lowrank": 256}
LAYER_PREFIX = "model.language_model.layers."
NGRAM_SHARD = re.compile(r"\.ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")
ROLES = ("gate_proj", "up_proj", "down_proj")


def blob_bytes(h: int, ff: int) -> int:
    """One expert's blob: three FP8 code planes, then the FP32 block-scale grids (gate, up, down)."""
    return 3 * h * ff + 4 * (2 * (ff // BLOCK) * (h // BLOCK) + (h // BLOCK) * (ff // BLOCK))


def _check_codes(codes: np.ndarray, what: str):
    """E4M3's two NaN codes (0x7F, 0xFF) are not weights; a checkpoint holding one is refused."""
    if ((codes & 0x7F) == 0x7F).any():
        raise S.ConvertError(f"{what}: an E4M3 NaN code")


def _expert_job(args):
    """The blobs of consecutive experts. `args` holds, per expert, six (path, offset, nbytes) ranges: the gate, up and
    down codes, then the gate, up and down scale grids."""
    out = []
    for ranges in args:
        parts = []
        for k, (path, off, n) in enumerate(ranges):
            b = np.fromfile(path, dtype=np.uint8, count=n, offset=off)
            if b.size != n:
                return f"{path}: short read at {off}"
            if k < 3:
                try:
                    _check_codes(b, f"{pathlib.Path(path).name}+{off}")
                except S.ConvertError as e:
                    return str(e)
            parts.append(b)
        out.append(np.concatenate(parts).tobytes())
    return b"".join(out)


class Fp8Experts:
    """The `experts` section: layers in order, each layer's 256 blobs in expert order."""

    def __init__(self, ck: C.Checkpoint):
        tc = ck.text
        self.ck = ck
        h, ff = int(tc["hidden_size"]), int(tc["moe_intermediate_size"])
        self.n_layers, self.n_expert = int(tc["num_hidden_layers"]), int(tc["num_experts"])
        if (h, ff, self.n_layers, self.n_expert) != (EXPECT["hidden"], EXPECT["ff"], EXPECT["n_layers"], EXPECT["n_expert"]):
            raise S.ConvertError(f"config.json: {self.n_layers} layers of {self.n_expert} experts, hidden {h}, "
                                 f"expert width {ff}; this converter reads the 35B shape")
        if ff % BLOCK or h % BLOCK:
            raise S.ConvertError("expert dimensions are not whole 128-value blocks")
        self.h, self.ff = h, ff
        self.blob = blob_bytes(h, ff)
        gq, dq = (ff // BLOCK, h // BLOCK), (h // BLOCK, ff // BLOCK)
        self.entries = []                      # per layer: per expert: six (path, offset, nbytes) ranges
        for l in range(self.n_layers):
            layer = []
            for e in range(self.n_expert):
                p = f"{LAYER_PREFIX}{l}.mlp.experts.{e}."
                codes, scales = [], []
                for role in ROLES:
                    shape = (ff, h) if role != "down_proj" else (h, ff)
                    ck.need(p + role + ".weight", "F8_E4M3", shape)
                    ck.need(p + role + ".weight_scale_inv", "F32", gq if role != "down_proj" else dq)
                    codes.append(ck.t[p + role + ".weight"])
                    scales.append(ck.t[p + role + ".weight_scale_inv"])
                layer.append([(t[0], t[1], t[4]) for t in codes] + [(t[0], t[1], t[4]) for t in scales])
            self.entries.append(layer)
        self.total = self.n_layers * self.n_expert * self.blob

    def layout_text(self) -> bytes:
        head = ("# experts v5: layer gu_type d_type offset blob_bytes (n_expert %d, total %d); an FP8 blob is the gate, "
                "up and down E4M3 code planes, then the FP32 block scales of each\n" % (self.n_expert, self.total))
        rows = []
        for l in range(self.n_layers):
            rows.append("%d %d %d %d %d\n" % (l, FP8_BLOCK, FP8_BLOCK, l * self.n_expert * self.blob, self.blob))
        return (head + "".join(rows)).encode("utf-8")

    def jobs(self, group: int):
        for l in range(self.n_layers):
            for s in range(0, self.n_expert, group):
                yield self.entries[l][s:s + group]

    def chunks(self, pool, group: int = 16, depth: int = 12):
        for b in S.bounded_imap(pool, _expert_job, self.jobs(group), depth):
            if isinstance(b, str):
                raise S.ConvertError(b)
            yield b


class Fp8Ngram:
    """The PLE n-gram table, read in place: 128 FP8 shards (`...ple.ple_embedding.ngram_embedding.shard_K.weight`, one row
    of 128 E4M3 codes per table row, rows of shard K before shard K+1) with one BF16 `...ngram_embedding.weight_scale`.
    A value is the code's E4M3 value times that scale. `text` is the pack's ngram.idx section."""

    def __init__(self, ck: C.Checkpoint):
        shards = {}
        for k in ck.t:
            m = NGRAM_SHARD.search(k)
            if m and k.startswith(LAYER_PREFIX):
                shards[int(m.group(1))] = k
        if sorted(shards) != list(range(EXPECT["shards"])):
            raise S.ConvertError(f"the n-gram table has shards {sorted(shards)[:4]}..., expected 0..127")
        pe = shards[0][: shards[0].index(".ple_embedding.") + len(".ple_embedding.")]   # the table's own prefix
        self.rows_per_shard = EXPECT["shard_rows"]
        segments = []                          # (path, file size, first offset, rows), one per run of shards in a file
        for j in range(EXPECT["shards"]):
            name = shards[j]
            ck.need(name, "F8_E4M3", (self.rows_per_shard, EXPECT["head_width"]))
            p, off, _, _, n = ck.t[name]
            if segments and segments[-1][0] == p and segments[-1][2] + segments[-1][3] * EXPECT["head_width"] == off:
                segments[-1] = (p, segments[-1][1], segments[-1][2], segments[-1][3] + self.rows_per_shard)
            else:
                segments.append((p, p.stat().st_size, off, self.rows_per_shard))
        self.segments = [(p.resolve(), size, off, rows) for p, size, off, rows in segments]
        for p, size, off, rows in self.segments:
            if off + rows * EXPECT["head_width"] > size:
                raise S.ConvertError(f"{p.name}: the n-gram shards run past its end")
        self.rows = sum(r for _, _, _, r in self.segments)
        ck.need(pe + "ngram_embedding.weight_scale", "BF16", (1,))
        self.scale_bits = int(ck.raw(pe + "ngram_embedding.weight_scale").view("<u2")[0])
        self.scale = float(np.uint32(self.scale_bits << 16).view(np.float32))
        for part, dtype, shape in (("layer_multipliers", "I64", [3]), ("ngram_heads_offsets", "I64", [16]),
                                   ("ngram_heads_vocab_sizes", "I64", [16])):
            ck.need(pe + part, dtype, shape)
        self.mult = [int(v) for v in ck.values(pe + "layer_multipliers")]
        self.offsets = [int(v) for v in ck.values(pe + "ngram_heads_offsets")]
        self.vocab = [int(v) for v in ck.values(pe + "ngram_heads_vocab_sizes")]
        run = 0
        for o, v in zip(self.offsets, self.vocab):
            if o != run:
                raise S.ConvertError("the n-gram head offsets are not the running sum of the head vocabulary sizes")
            run += v
        if run > self.rows:
            raise S.ConvertError(f"the heads address {run} rows, the shards hold {self.rows}")
        self.paths = sorted({p for p, _, _, _ in self.segments})
        self.conversion = {"src_type": "F8_E4M3", "dst_type": "FP8 in place", "method": "rows read where they sit: "
                           "e4m3 code x BF16 weight_scale, no copy"}

    @property
    def text(self) -> str:
        out = ["basalt fp8 ngram v1\n", f"rows {self.rows}\n", f"row_bytes {EXPECT['head_width']}\n",
               f"dim {EXPECT['head_width']}\n", f"scale_bits {self.scale_bits}\n", f"scale {self.scale!r}\n",
               "mult " + " ".join(str(v) for v in self.mult) + "\n",
               "head_offsets " + " ".join(str(v) for v in self.offsets) + "\n",
               "head_vocab_sizes " + " ".join(str(v) for v in self.vocab) + "\n",
               f"segments {len(self.segments)}\n"]
        for p, size, off, rows in self.segments:
            out.append(f"seg {rows} {off} {size} {p}\n")
        return "".join(out)


def model_kv(ck: C.Checkpoint, ngram: Fp8Ngram, name: str | None) -> dict:
    """The GGUF metadata of the pack, from config.json, generation_config.json, README.md and the tokenizer files."""
    c, tc = ck.config, ck.text
    if tc.get("model_type") != "qwen4_moe_text":
        raise S.ConvertError(f"config.json: text model_type {tc.get('model_type')}, expected qwen4_moe_text")
    d = ck.dir
    gen = json.loads((d / "generation_config.json").read_text(encoding="utf-8"))
    card = C.front_matter(d / "README.md")
    kinds = tc["layer_types"]
    rope = tc.get("rope_parameters", {})
    head = int(tc["head_dim"])
    ple_layers = sorted({int(m.group(1)) for k in ck.t for m in [re.match(r"model\.language_model\.layers\.(\d+)\.ple\.key_proj\.weight$", k)] if m})
    if len(ple_layers) != 1:
        raise S.ConvertError(f"the checkpoint has PLE weights in layers {ple_layers}")
    kv = {"general.architecture": ARCH, "general.type": "model"}
    if "top_k" in gen:
        kv["general.sampling.top_k"] = int(gen["top_k"])
    if "top_p" in gen:
        kv["general.sampling.top_p"] = C.f32(gen["top_p"])
    if "temperature" in gen:
        kv["general.sampling.temp"] = C.f32(gen["temperature"])
    if name:
        kv["general.name"] = name
    if "license" in card:
        kv["general.license"] = card["license"]
    tags = list(card.get("tags") or [])
    if tags:
        kv["general.tags"] = tags
    kv.update({
        PREFIX + "block_count": int(tc["num_hidden_layers"]),
        PREFIX + "context_length": int(tc["max_position_embeddings"]),
        PREFIX + "embedding_length": int(tc["hidden_size"]),
        PREFIX + "attention.head_count": int(tc["num_attention_heads"]),
        PREFIX + "attention.head_count_kv": int(tc["num_key_value_heads"]),
        PREFIX + "rope.dimension_sections": (list(rope.get("mrope_section", [])) + [0, 0, 0, 0])[:4],
        PREFIX + "rope.freq_base": C.f32(rope.get("rope_theta", tc.get("rope_theta"))),
        PREFIX + "attention.layer_norm_rms_epsilon": C.f32(tc["rms_norm_eps"]),
        PREFIX + "expert_count": int(tc["num_experts"]),
        PREFIX + "expert_used_count": int(tc["num_experts_per_tok"]),
        PREFIX + "attention.key_length": head,
        PREFIX + "attention.value_length": head,
        PREFIX + "expert_feed_forward_length": int(tc["moe_intermediate_size"]),
        PREFIX + "expert_shared_feed_forward_length": int(tc["shared_expert_intermediate_size"]),
        PREFIX + "ssm.conv_kernel": int(tc["linear_conv_kernel_dim"]),
        PREFIX + "ssm.state_size": int(tc["linear_key_head_dim"]),
        PREFIX + "ssm.group_count": int(tc["linear_num_key_heads"]),
        PREFIX + "ssm.time_step_rank": int(tc["linear_num_value_heads"]),
        PREFIX + "ssm.inner_size": int(tc["linear_num_value_heads"]) * int(tc["linear_value_head_dim"]),
        PREFIX + "attention.recurrent_layers": [k == "linear_attention" for k in kinds],
        PREFIX + "full_attention_interval": int(tc["full_attention_interval"]),
        PREFIX + "rope.dimension_count": int(head * float(rope.get("partial_rotary_factor", tc.get("partial_rotary_factor")))),
        PREFIX + "hyper_connection.count": int(tc["hc_count"]),
        PREFIX + "hyper_connection.low_rank": int(tc["hc_lowrank"]),
        PREFIX + "attention.indexer.head_count": int(tc["indexer_n_heads"]),
        PREFIX + "attention.indexer.key_length": int(tc["indexer_head_dim"]),
        PREFIX + "attention.indexer.top_k": int(tc["indexer_budget"]),
        PREFIX + "attention.compress_ratios": [int(tc["indexer_compress_ratio"]) if k == "full_attention" else 0 for k in kinds],
        PREFIX + "ple.layers": ple_layers,
        PREFIX + "ple.ngram_size": int(tc["ngram_size"]),
        PREFIX + "ple.heads_per_ngram": int(tc["heads_per_ngram"]),
        PREFIX + "ple.conv_kernel": int(tc["ple_conv_kernel_size"]),
        PREFIX + "ple.eos_token_id": int(tc["eos_token_id"]),
        PREFIX + "ple.image_token_id": int(c["image_token_id"]),
        PREFIX + "embedding_length_per_layer_input": int(tc["ple_embed_dim"]),
        PREFIX + "ple.layer_multipliers": ngram.mult,
        PREFIX + "ple.head_offsets": ngram.offsets,
        PREFIX + "ple.head_vocab_sizes": ngram.vocab,
        "general.quantization_version": 2,
    })
    kv.update(C.tokenizer_kv(ck, vocab_dir=d / "tokenizer-compat"))
    return kv


def check_config(ck: C.Checkpoint) -> None:
    """The shape this converter writes: the 35B text model with hyper-connections and PLE in layer 1."""
    tc = ck.text
    want = {"num_hidden_layers": 40, "hidden_size": 2048, "num_attention_heads": 16, "num_key_value_heads": 2,
            "head_dim": 256, "num_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            "shared_expert_intermediate_size": 512, "hc_count": 4, "hc_lowrank": 256, "ple_embed_dim": 2048,
            "vocab_size": 248320, "linear_num_value_heads": 32, "linear_num_key_heads": 16,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128, "indexer_n_heads": 4,
            "indexer_head_dim": 128, "indexer_budget": 2048, "indexer_compress_ratio": 4, "heads_per_ngram": 8,
            "ngram_size": 3, "ngram_vocab_size_base": 10000000}
    bad = [f"{k}={tc.get(k)} (want {v})" for k, v in want.items() if tc.get(k) != v]
    if bad:
        raise S.ConvertError("config.json: not the 35B text model this converter reads: " + ", ".join(bad))
    if (ck.config.get("quantization_config") or {}).get("weight_block_size") != [128, 128]:
        raise S.ConvertError("config.json: the FP8 weights are not in 128 x 128 blocks")


# ------------------------------------------------------------------ the vision tower (vision/mmproj)
# The clip names of the tower's tensors (llama.cpp's qwen3vl_merger layout, the one the engine's encoder reads). Every
# tensor is BF16 as the checkpoint stores it; the encoder widens the values it reads as F32 when it stages them.
VISION_BLOCK = {
    "attn.qkv.weight": "attn_qkv.weight", "attn.qkv.bias": "attn_qkv.bias",
    "attn.proj.weight": "attn_out.weight", "attn.proj.bias": "attn_out.bias",
    "mlp.linear_fc1.weight": "ffn_up.weight", "mlp.linear_fc1.bias": "ffn_up.bias",
    "mlp.linear_fc2.weight": "ffn_down.weight", "mlp.linear_fc2.bias": "ffn_down.bias",
    "norm1.weight": "ln1.weight", "norm1.bias": "ln1.bias", "norm2.weight": "ln2.weight", "norm2.bias": "ln2.bias",
}
VISION_GLOBAL = {
    "model.visual.merger.norm.weight": "v.post_ln.weight", "model.visual.merger.norm.bias": "v.post_ln.bias",
    "model.visual.merger.linear_fc1.weight": "mm.0.weight", "model.visual.merger.linear_fc1.bias": "mm.0.bias",
    "model.visual.merger.linear_fc2.weight": "mm.2.weight", "model.visual.merger.linear_fc2.bias": "mm.2.bias",
    "model.visual.patch_embed.proj.bias": "v.patch_embd.bias",
    "model.visual.pos_embed.weight": "v.position_embd.weight",
}
VISION_PATCH = "model.visual.patch_embed.proj.weight"      # [out, 3, temporal 2, 16, 16]


def _bf16_of(x: np.ndarray) -> bytes:
    """The BF16 bytes of float32 values that came from BF16: their low 16 bits are zero, so the truncation is exact."""
    return (np.ascontiguousarray(x, dtype="<f4").view("<u4") >> 16).astype("<u2").tobytes()


def mmproj(ck: C.Checkpoint, out: pathlib.Path, name: str) -> None:
    """The vision tower as the clip GGUF the engine's encoder reads (llama.cpp's qwen3vl_merger layout), BF16 throughout."""
    vc = ck.config["vision_config"]
    if vc.get("model_type") != "qwen4_moe_vision" or vc.get("deepstack_visual_indexes") \
            or vc.get("hidden_act") != "gelu_pytorch_tanh" or int(vc["temporal_patch_size"]) != 2:
        raise S.ConvertError("config.json: the vision tower is not the Qwen3-VL one without deepstack layers")
    pp = json.loads((ck.dir / "preprocessor_config.json").read_text(encoding="utf-8"))
    w = GGUFWriter()
    for k, v, t in (("general.architecture", "clip", "string"), ("general.type", "mmproj", "string"),
                    ("general.name", name + " (mmproj)", "string"), ("clip.has_vision_encoder", True, "bool"),
                    ("clip.projector_type", "qwen3vl_merger", "string"), ("clip.use_gelu", True, "bool"),
                    ("clip.vision.projection_dim", int(vc["out_hidden_size"]), "u32"),
                    # the reader requires this key; the encoder sizes each picture from the picture itself
                    ("clip.vision.image_size", 768, "u32"), ("clip.vision.patch_size", int(vc["patch_size"]), "u32"),
                    ("clip.vision.embedding_length", int(vc["hidden_size"]), "u32"),
                    ("clip.vision.feed_forward_length", int(vc["intermediate_size"]), "u32"),
                    ("clip.vision.block_count", int(vc["depth"]), "u32"),
                    ("clip.vision.attention.head_count", int(vc["num_heads"]), "u32"),
                    ("clip.vision.attention.layer_norm_epsilon", 1e-6, "f32"),
                    ("clip.vision.spatial_merge_size", int(vc["spatial_merge_size"]), "u32")):
        w.add(k, v, t)
    w.add("clip.vision.image_mean", [float(x) for x in pp["image_mean"]], "array:f32")
    w.add("clip.vision.image_std", [float(x) for x in pp["image_std"]], "array:f32")
    for l in range(int(vc["depth"])):
        for k, g in VISION_BLOCK.items():
            x = ck.values(f"model.visual.blocks.{l}.{k}")
            w.add_raw(f"v.blk.{l}.{g}", list(reversed(x.shape)), "BF16", _bf16_of(x))
    for k, g in VISION_GLOBAL.items():
        x = ck.values(k)
        w.add_raw(g, list(reversed(x.shape)), "BF16", _bf16_of(x))
    pw = ck.values(VISION_PATCH)
    if pw.ndim != 5 or pw.shape[2] != 2:
        raise S.ConvertError(f"{VISION_PATCH} has shape {list(pw.shape)}")
    for t, g in ((0, "v.patch_embd.weight"), (1, "v.patch_embd.weight.1")):
        x = pw[:, :, t]                                     # [out, 3, 16, 16]: ne [16, 16, 3, out]
        w.add_raw(g, list(reversed(x.shape)), "BF16", _bf16_of(x))
    w.write(out)


def build(a, Job, fingerprint, die) -> None:
    """Writes the pack `a.out` from the checkpoint `a.checkpoint` (the entry point convert.py calls)."""
    out = pathlib.Path(a.out)
    if a.dense_q8_0:
        die("--dense-q8-0 does not apply to the qwen4moe checkpoint (its projections are BF16)")
    if a.dry_run:
        die("--dry-run is not supported for the qwen4moe checkpoint")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    partial = pathlib.Path(str(out) + ".partial")
    try:
        ck = C.Checkpoint(a.checkpoint)
        check_config(ck)
        dense_src = C.CheckpointDense(ck, q6k=True, compat_bf16=a.compat_bf16, v_heads=32, mat_bf16=True, native_dtype=True)
        # the head and the token embedding are read through the GGUF view (NativeHead, NativeEmbed); every other
        # tensor is in the dense pool only (one copy each)
        for n in ("token_embd.weight", "output.weight"):
            dense_src.tensors[n].served = True
        experts = Fp8Experts(ck)
        ngram = Fp8Ngram(ck)
        kv = model_kv(ck, ngram, a.name)
        dense = S.Dense(dense_src, False, arch=A.for_architecture(ARCH))
    except S.ConvertError as e:
        die(str(e))
    if partial.exists():
        partial.unlink()
    w = ModelWriter(str(partial))
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            T.extract_metadata(kv, pathlib.Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (pathlib.Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            job.hc8()
            job.chunks("experts", experts.chunks(pool))
            job.bytes("experts.layout", experts.layout_text())
            job.bytes("ngram.idx", ngram.text.encode("utf-8"))
            mp = pathlib.Path(tmp) / "mmproj.gguf"
            mmproj(ck, mp, a.name or "Qwen4-35B-A3B")
            job.file("vision/mmproj", mp)
            t = time.time()
            items = [(n, t) for n, t in dense_src.gguf_items() if t.served]
            parts, names = [], []
            for n, info in items:
                names.append(n)
                if info.type_name in ("Q8_0", "Q6_K"):
                    parts.append(Stream(info.expected_bytes(), dense_src.chunks(n, pool)))
                else:
                    parts.append(dense_src.copy_part(n) or dense_src.bytes(n).tobytes())
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tens = {n: {"type": t_.type_name, "type_id": t_.type_id, "shape": [int(d) for d in t_.ne],
                        "bytes": t_.expected_bytes(), "offset": offs[i]} for i, (n, t_) in enumerate(items)}
            ck_files = sorted(set(ck.shards))
            meta = {
                "format": "basalt", "version": 2, "name": a.name or "Qwen4-35B-A3B",
                "converter": {"tool": "tools/convert/convert.py", "module": "checkpoint_qwen4moe.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck_files],
                "gguf_kv": kv,
                "tensors": tens,
                "conversions": {"compat_bf16": a.compat_bf16, "tensors": list(dense_src.records.values())},
                "license": {"name": "Apache License 2.0 (checkpoint's LICENSE)",
                            "text": (ck.dir / "LICENSE").read_text(encoding="utf-8") if (ck.dir / "LICENSE").is_file() else ""},
                "checkpoint": {
                    "dir": ck.dir.name,
                    "config_sha256": hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest(),
                    "experts": {"format": "fp8_block128", "source": "F8_E4M3 gate_proj, up_proj, down_proj codes and their "
                                "F32 weight_scale_inv block scales (128 x 128)", "repack": "codes and scales unchanged, "
                                "one blob per expert in gate | up | down | scales order"},
                    "ngram": {"in_place": True, "shards": EXPECT["shards"], "files": [p.name for p in ngram.paths]},
                    "dense": {"projections": "BF16 as the checkpoint stores them",
                              "transforms": {k: C.METHODS[k] for k in sorted({t_.how for t_ in dense_src.tensors.values()})}},
                    "hc8": {"copies": "int8 codes, blocks of 32, FP16 scale per block (tools/convert/hc8.py)"},
                    "vision": {"projector": "qwen3vl_merger", "source": "the checkpoint's model.visual.* tensors, BF16 as stored"},
                    "gdn_value_heads": 32,
                },
            }
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        die(str(e))
    finally:
        if not ok:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    os.replace(partial, out)
    print(f"done: {len(job.rows)} sections, {out.stat().st_size / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")
