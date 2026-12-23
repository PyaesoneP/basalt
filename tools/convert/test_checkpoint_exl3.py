"""Tests for the EXL3 path (checkpoint_exl3.py, the EXL3 tensors of checkpoint.py, checkpoint_exl3_pack.py) on a
small synthetic EXL3 checkpoint.  Its n-gram table has the engine's 320001536 rows; the file is sparse, so it costs no
disk space.

    python3 -m unittest discover -s tools/convert -p 'test_checkpoint_exl3.py'"""
import argparse
import json
import os
import struct
import sys
import tempfile
import types
import unittest
import zlib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import checkpoint as C  # noqa: E402
import checkpoint_exl3 as X  # noqa: E402
import checkpoint_exl3_pack as XP  # noqa: E402
from arch.qwen4exp import Qwen4ExpStored  # noqa: E402
import convert as CV  # noqa: E402
import exl3_ref as R  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelFile, ModelWriter  # noqa: E402

H, FF, V, NE, NL = 256, 128, 32, 4, 2          # hidden, expert width, vocabulary, experts, layers
HC, HC_LR = 4, 32                              # hyper-connection count and low rank (whole 32-value groups)
HC_DIM = HC * H
QK_ROWS = 4 * 128                              # the indexer's query rows
QKV_N, Z_N = 2 * 16 * 128 + 48 * 128, 48 * 128 # GDN qkv and z output channels (16 key and 48 value heads)
PLE_LAYER = 1
L = "model.language_model."
rng = np.random.default_rng(3)


def exl3(t, prefix, k, n, k2):
    """The four tensors of one EXL3 linear, in the checkpoint's file order (suh, svh, mul1, trellis): random trellis
    bits, FP16 scale vectors, the mul1 codebook."""
    t[prefix + ".suh"] = ("F16", [k], rng.uniform(0.5, 1.5, k).astype("<f2").tobytes())
    t[prefix + ".svh"] = ("F16", [n], rng.uniform(0.002, 0.02, n).astype("<f2").tobytes())
    t[prefix + ".mul1"] = ("I32", [], np.array([R.MUL1], "<u4").tobytes())
    t[prefix + ".trellis"] = ("I16", [k // 16, n // 16, 8 * k2],
                              rng.integers(-32768, 32768, size=(k // 16, n // 16, 8 * k2), dtype=np.int16).tobytes())


def plain(t, name, dtype, shape):
    x = rng.standard_normal(int(np.prod(shape))).astype(np.float32)
    if dtype == "BF16":
        raw = (x.view(np.uint32) >> 16).astype("<u2").tobytes()      # exact BF16 values
    elif dtype == "F16":
        raw = x.astype("<f2").tobytes()
    else:
        raw = x.astype("<f4").tobytes()
    t[name] = (dtype, list(shape), raw)


def checkpoint_tensors(second_shard_layers, vision_ff=None):
    """(first shard, second shard): the model's tensors, and the routed experts of `second_shard_layers` in the second."""
    first, second = {}, {}
    plain(first, L + "embed_tokens.weight", "BF16", (V, H))
    plain(first, L + "hyper_connection_mixer.hc_norm.weight", "F16", (HC_DIM,))
    plain(first, L + "hyper_connection_mixer.input_mix_weight_down.weight", "F16", (HC_LR, HC_DIM))
    plain(first, L + "hyper_connection_mixer.input_mix_weight_up.weight", "F16", (HC_DIM, HC_LR))
    exl3(first, "lm_head", H, V, 12)
    for l in range(NL):
        p = f"{L}layers.{l}."
        for hc in ("attn", "mlp"):
            plain(first, p + f"{hc}_hyper_connection.block_inject_weight.weight", "F16", (HC, HC_DIM))
            plain(first, p + f"{hc}_hyper_connection.hc_norm.weight", "F16", (HC_DIM,))
            plain(first, p + f"{hc}_hyper_connection.input_mix_weight_down.weight", "F16", (HC_LR, HC_DIM))
            plain(first, p + f"{hc}_hyper_connection.input_mix_weight_up.weight", "F16", (HC_DIM, HC_LR))
        plain(first, p + "mlp.gate.weight", "F16", (NE, H))
        plain(first, p + "mlp.shared_expert_gate.weight", "F16", (1, H))
        exl3(first, p + "mlp.shared_expert.gate_proj", H, FF, 10)
        exl3(first, p + "mlp.shared_expert.up_proj", H, FF, 10)
        exl3(first, p + "mlp.shared_expert.down_proj", FF, H, 10)
        if l == 0:
            exl3(first, p + "linear_attn.in_proj_qkv", H, QKV_N, 10)
            exl3(first, p + "linear_attn.in_proj_z", H, Z_N, 10)
            exl3(first, p + "linear_attn.out_proj", Z_N, H, 10)
            plain(first, p + "linear_attn.in_proj_a.weight", "F16", (48, H))
            plain(first, p + "linear_attn.in_proj_b.weight", "F16", (48, H))
            plain(first, p + "linear_attn.A_log", "BF16", (48,))
            plain(first, p + "linear_attn.conv1d.weight", "BF16", (QKV_N, 1, 4))
            plain(first, p + "linear_attn.dt_bias", "BF16", (48,))
            plain(first, p + "linear_attn.norm.weight", "BF16", (128,))
        else:
            exl3(first, p + "self_attn.q_proj", H, 256, 10)
            exl3(first, p + "self_attn.k_proj", H, 128, 10)
            exl3(first, p + "self_attn.v_proj", H, 128, 10)
            exl3(first, p + "self_attn.o_proj", 128, H, 10)
            exl3(first, p + "self_attn.indexer.index_qk_proj", H, QK_ROWS + 128, 10)
            plain(first, p + "self_attn.q_norm.weight", "BF16", (64,))
            plain(first, p + "self_attn.k_norm.weight", "F32", (64,))    # one F32 vector among the 16-bit ones
            plain(first, p + "self_attn.indexer.q_layernorm.weight", "BF16", (128,))
            plain(first, p + "self_attn.indexer.k_layernorm.weight", "BF16", (128,))
        if l == PLE_LAYER:
            plain(first, p + "ple.conv1d.weight", "F16", (160, 1, 4))
            plain(first, p + "ple.key_proj.weight", "F16", (160, H))
            plain(first, p + "ple.value_proj.weight", "F16", (H, H))
            for nm in ("norm_conv", "norm_key", "norm_query"):
                plain(first, p + f"ple.{nm}.weight", "BF16", (160,))
        target = second if l in second_shard_layers else first
        for e in range(NE):
            # the file order of a region: down first, then gate and up (as the checkpoint stores it)
            for proj, (k, n) in (("down_proj", (FF, H)), ("gate_proj", (H, FF)), ("up_proj", (H, FF))):
                exl3(target, f"{p}mlp.experts.{e}.{proj}", k, n, 10)
    mtp_tensors(first)
    vision_tensors(first, vision_ff or VF)
    return first, second


VE, VF, VD = 128, 256, 2   # the vision tower's width, MLP width and depth


def vision_tensors(t, vf=VF):
    """The vision tower as turboderp stores it: EXL3 projections (K 6) with F16 biases, F16 norms and patch embedding,
    BF16 position table, and the fused BF16 qkv copy exllamav3 does not run."""
    v = "model.visual."
    for l in range(VD):
        b = f"{v}blocks.{l}."
        for stem, (k, n) in (("attn.q_proj", (VE, VE)), ("attn.k_proj", (VE, VE)), ("attn.v_proj", (VE, VE)),
                             ("attn.proj", (VE, VE)), ("mlp.linear_fc1", (VE, vf)), ("mlp.linear_fc2", (vf, VE))):
            exl3(t, b + stem, k, n, 12)
            plain(t, b + stem + ".bias", "F16", (n,))
        plain(t, b + "attn.qkv.weight", "BF16", (3 * VE, VE))
        plain(t, b + "attn.qkv.bias", "BF16", (3 * VE,))
        for nm in ("norm1.weight", "norm1.bias", "norm2.weight", "norm2.bias"):
            plain(t, b + nm, "F16", (VE,))
    exl3(t, v + "merger.linear_fc1", 4 * VE, 4 * VE, 12)
    plain(t, v + "merger.linear_fc1.bias", "F16", (4 * VE,))
    exl3(t, v + "merger.linear_fc2", 4 * VE, H, 12)
    plain(t, v + "merger.linear_fc2.bias", "F16", (H,))
    plain(t, v + "merger.norm.weight", "F16", (VE,))
    plain(t, v + "merger.norm.bias", "F16", (VE,))
    plain(t, v + "patch_embed.proj.weight", "F16", (VE, 3, 2, 16, 16))
    plain(t, v + "patch_embed.proj.bias", "F16", (VE,))
    plain(t, v + "pos_embed.weight", "BF16", (64, VE))


def mtp_tensors(t):
    """The checkpoint's MTP layer, named as turboderp's: EXL3 projections and experts (K 4), F16 router, gates and
    hyper-connection matrices, BF16 and F16 norms."""
    m = "mtp."
    p = m + "layers.0."
    plain(t, m + "pre_fc_norm_hidden.weight", "F16", (HC_DIM,))
    plain(t, m + "pre_fc_norm_embedding.weight", "BF16", (H,))
    exl3(t, m + "fc_hidden", H, H, 12)
    exl3(t, m + "fc_embedding", H, H, 12)
    for e in range(NE):
        for proj, (k, n) in (("down_proj", (FF, H)), ("gate_proj", (H, FF)), ("up_proj", (H, FF))):
            exl3(t, f"{p}mlp.experts.{e}.{proj}", k, n, 8)
    exl3(t, p + "mlp.shared_expert.gate_proj", H, FF, 8)
    exl3(t, p + "mlp.shared_expert.up_proj", H, FF, 8)
    exl3(t, p + "mlp.shared_expert.down_proj", FF, H, 8)
    plain(t, p + "mlp.shared_expert_gate.weight", "F16", (1, H))
    plain(t, p + "mlp.gate.weight", "F16", (NE, H))
    for hc in ("attn", "mlp"):
        plain(t, p + f"{hc}_hyper_connection.input_mix_weight_down.weight", "F16", (HC_LR, HC_DIM))
        plain(t, p + f"{hc}_hyper_connection.input_mix_weight_up.weight", "F16", (HC_DIM, HC_LR))
        plain(t, p + f"{hc}_hyper_connection.block_inject_weight.weight", "F16", (HC, HC_DIM))
        plain(t, p + f"{hc}_hyper_connection.hc_norm.weight", "F16", (HC_DIM,))
    exl3(t, p + "self_attn.indexer.index_qk_proj", H, QK_ROWS + 128, 8)
    plain(t, p + "self_attn.indexer.k_layernorm.weight", "BF16", (128,))
    plain(t, p + "self_attn.indexer.q_layernorm.weight", "BF16", (128,))
    exl3(t, p + "self_attn.q_proj", H, 256, 16)
    exl3(t, p + "self_attn.k_proj", H, 128, 16)
    exl3(t, p + "self_attn.v_proj", H, 128, 16)
    exl3(t, p + "self_attn.o_proj", 128, H, 16)
    plain(t, p + "self_attn.q_norm.weight", "BF16", (64,))
    plain(t, p + "self_attn.k_norm.weight", "BF16", (64,))
    plain(t, m + "hyper_connection_mixer.input_mix_weight_down.weight", "F16", (HC_LR, HC_DIM))
    plain(t, m + "hyper_connection_mixer.input_mix_weight_up.weight", "F16", (HC_DIM, HC_LR))
    plain(t, m + "hyper_connection_mixer.hc_norm.weight", "F16", (HC_DIM,))


def write_safetensors(path, tensors):
    """name -> (dtype, shape, raw bytes), in order."""
    head, blobs, at = {}, [], 0
    for k, (dt, shape, raw) in tensors.items():
        head[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    hb = json.dumps(head).encode()
    Path(path).write_bytes(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))


def read_header(path):
    """(header length, header) of a safetensors file, reading the header only."""
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return n, json.loads(f.read(n))


def sparse_ngram(path, rows=320001536, K=6, shards=0, meta=None):
    """turboderp's n-gram side file: the head tensors and the rows (one trellis, or `shards` pieces of it), the rows
    sparse so the file has the engine's size without the disk."""
    rb = 2 + 20 * K
    pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding."
    small = {pre + "head_bias": ("F16", [16, 160], rng.standard_normal(16 * 160).astype("<f2").tobytes()),
             pre + "head_offsets": ("I64", [16], np.array(X.PLE_HEAD_OFFSETS, "<i8").tobytes()),
             pre + "head_vocab_sizes": ("I64", [16], np.arange(16, dtype="<i8").tobytes()),
             pre + "layer_multipliers": ("I64", [3], np.array([1, 2, 3], "<i8").tobytes())}
    meta = meta or {"format": "exl3_ngram_trellis", "version": "1", "K": str(K), "codebook": "mul1",
                    "row_dim": "160", "rows": str(rows), "source": "synthetic"}
    head, at, blobs = {"__metadata__": meta}, 0, []
    for k, (dt, shape, raw) in small.items():
        head[k] = {"dtype": dt, "shape": list(shape), "data_offsets": [at, at + len(raw)]}
        blobs.append(raw)
        at += len(raw)
    if shards:
        per = rows // shards
        for j in range(shards):
            head[pre + f"shard_{j}.trellis"] = {"dtype": "I16", "shape": [per, rb // 2],
                                                "data_offsets": [at, at + per * rb]}
            at += per * rb
    else:
        head[pre + "trellis"] = {"dtype": "I16", "shape": [rows, rb // 2], "data_offsets": [at, at + rows * rb]}
        at += rows * rb
    hb = json.dumps(head).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + b"".join(blobs))
        f.truncate(8 + len(hb) + at)
    return Path(path)


def build_checkpoint(d: Path, vision_ff=VF, vision_pad=16) -> Path:
    """A synthetic EXL3 Flash-Next checkpoint in `d` (without its n-gram table): its vision MLP stored `vision_ff` wide,
    `vision_pad` of that padding."""
    d.mkdir(parents=True, exist_ok=True)
    first, second = checkpoint_tensors(second_shard_layers=[PLE_LAYER], vision_ff=vision_ff)
    write_safetensors(d / "model-00001-of-00002.safetensors", first)
    write_safetensors(d / "model-00002-of-00002.safetensors", second)
    tc = {"model_type": "qwen4_exp_text", "num_hidden_layers": NL, "hidden_size": H, "num_experts": NE,
          "num_experts_per_tok": 2, "moe_intermediate_size": FF, "shared_expert_intermediate_size": FF,
          "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64, "vocab_size": V,
          "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128,
          "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4,
          "layer_types": ["linear_attention", "full_attention"], "full_attention_interval": 2,
          "max_position_embeddings": 4096, "rms_norm_eps": 1e-6,
          "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
          "hc_count": HC, "hc_lowrank": HC_LR, "indexer_n_heads": 4, "indexer_head_dim": 128,
          "indexer_budget": 512, "indexer_compress_ratio": 4, "ple_conv_kernel_size": 4, "eos_token_id": 1,
          "ngram_size": 3, "heads_per_ngram": 8, "bos_token_id": 0}
    # the stored MLP is wider than the config's, as turboderp pads it
    vc = {"hidden_size": VE, "intermediate_size": vision_ff - vision_pad, "depth": VD, "num_heads": 2, "patch_size": 16,
          "temporal_patch_size": 2, "spatial_merge_size": 2, "out_hidden_size": H, "hidden_act": "gelu_pytorch_tanh"}
    (d / "preprocessor_config.json").write_text(json.dumps({"image_mean": [0.5] * 3, "image_std": [0.5] * 3}))
    config = {"model_type": "qwen4_exp", "text_config": tc, "vision_config": vc, "image_token_id": 9,
              "quantization_config": {"quant_method": "exl3", "version": "1.4.4", "bits": 5.05, "head_bits": 6,
                                      "vision_bits": 6, "mtp_bits": 5, "codebook": "mul1"}}
    (d / "config.json").write_text(json.dumps(config))
    vocab = {ch: i for i, ch in enumerate("abcdefghijklmnopqrstuvwxyz ABCDE")}     # V = 32 tokens
    tok = {"model": {"type": "BPE", "vocab": vocab, "merges": []},
           "pre_tokenizer": {"pretokenizers": [{"type": "Split", "pattern": {"Regex": C.QWEN35_HF_SPLIT}}]},
           "added_tokens": []}
    (d / "tokenizer.json").write_text(json.dumps(tok))
    (d / "tokenizer_config.json").write_text("{}")
    return d


class CheckpointFixture(unittest.TestCase):
    """One synthetic checkpoint for the class: its headers are read once."""

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = build_checkpoint(Path(cls.tmp.name) / "exl3")
        sparse_ngram(cls.dir / "ngram_embedding.safetensors")
        cls.ck = C.Checkpoint(cls.dir)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def dense(self):
        return C.CheckpointDense(self.ck)


class LinearsTest(CheckpointFixture):
    def test_linears_are_exl3_with_their_scale_vectors(self):
        d = self.dense()
        t = d.tensors["blk.0.attn_qkv.weight"]
        self.assertEqual((t.type_name, t.type_id, t.ne), ("EXL3_5", 170, [H, QKV_N]))
        self.assertEqual(t.expected_bytes(), H * QKV_N * 10 // 16)
        self.assertEqual((d.tensors["output.weight"].type_name, d.tensors["output.weight"].type_id), ("EXL3_6", 172))
        self.assertEqual(d.extra["blk.0.attn_qkv.exl3_suh"].ne, [H])
        self.assertEqual(d.extra["blk.0.attn_qkv.exl3_svh"].ne, [QKV_N])
        self.assertEqual(d.extra["blk.0.attn_qkv.exl3_svh"].type_name, "F16")
        self.assertEqual(d.tensors["blk.1.indexer.q_proj.weight"].ne, [H, QK_ROWS])
        self.assertEqual(d.tensors["blk.1.indexer.k_proj.weight"].ne, [H, 128])
        self.assertNotIn("blk.0.mlp.experts.0.gate_proj.weight", d.tensors)      # the experts are not in the pack

    def test_the_shared_expert_gate_is_one_dimensional(self):
        self.assertEqual(self.dense().tensors["blk.0.ffn_gate_inp_shexp.weight"].ne, [H])

    def test_reordered_axes_are_whole_tile_permutations(self):
        d = self.dense()
        for name in ("blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight"):
            t = d.tensors[name]
            lin = t.qsrc["lin"]
            axis, order = d._reorder(t)
            permuted = np.frombuffer(d.gguf_part(name), dtype="<i2").reshape(lin.trellis().shape)
            suh, svh = lin.scale("suh"), lin.scale("svh")
            suh_p = suh[order] if axis == 0 else suh
            svh_p = svh[order] if axis == 1 else svh
            want = R.reconstruct(lin.trellis(), suh, svh)
            want = want[order, :] if axis == 0 else want[:, order]
            got = R.reconstruct(permuted, suh_p, svh_p)
            self.assertLess(float(np.abs(got - want).max()), 1e-9, name)


class ValuesTest(CheckpointFixture):
    def test_float_tensors_keep_their_dtype_and_bytes(self):
        d = self.dense()
        for name, src in (("blk.0.ffn_gate_inp.weight", "layers.0.mlp.gate.weight"),
                          ("blk.0.hc_attn_down.weight", "layers.0.attn_hyper_connection.input_mix_weight_down.weight"),
                          ("blk.0.hc_attn_norm.weight", "layers.0.attn_hyper_connection.hc_norm.weight"),
                          ("blk.1.ple_value.weight", "layers.1.ple.value_proj.weight"),
                          ("output_hc_norm.weight", "hyper_connection_mixer.hc_norm.weight")):
            t = d.tensors[name]
            self.assertEqual(t.type_name, "F16", name)
            self.assertEqual(d.bytes(name).tobytes(), self.ck.raw(L + src).tobytes(), name)
        for name, src in (("blk.0.ssm_norm.weight", "layers.0.linear_attn.norm.weight"),
                          ("blk.1.attn_q_norm.weight", "layers.1.self_attn.q_norm.weight")):
            self.assertEqual(d.tensors[name].type_name, "BF16", name)
            self.assertEqual(d.bytes(name).tobytes(), self.ck.raw(L + src).tobytes(), name)
        self.assertEqual(d.records, {})

    def test_an_f32_norm_gets_its_plus_one_here(self):
        # the engine widens only 16-bit vectors; an F32 one is final in the pack, as every pack's F32 vectors are
        d = self.dense()
        t = d.tensors["blk.1.attn_k_norm.weight"]
        self.assertEqual((t.type_name, t.how), ("F32", "norm"))
        want = (self.ck.raw(L + "layers.1.self_attn.k_norm.weight").view("<f4") + np.float32(1)).astype("<f4")
        self.assertEqual(d.bytes("blk.1.attn_k_norm.weight").tobytes(), want.tobytes())

    def test_norms_and_a_are_left_to_the_engine(self):
        d = self.dense()
        self.assertEqual(d.tensors["blk.1.attn_q_norm.weight"].how, "id")
        self.assertEqual(d.tensors["blk.0.ssm_a"].how, "heads")
        a = d.values("blk.0.ssm_a")
        want = self.ck.values(L + "layers.0.linear_attn.A_log")[S.gdn_block_source(48)]
        self.assertTrue(np.array_equal(a, want))

    def test_value_head_rows_move_whole(self):
        d = self.dense()
        got = np.frombuffer(d.bytes("blk.0.ssm_alpha.weight").tobytes(), "<u2").reshape(48, H)
        src = self.ck.raw(L + "layers.0.linear_attn.in_proj_a.weight").view("<u2").reshape(48, H)
        self.assertTrue(np.array_equal(got, src[S.gdn_block_source(48)]))

    def test_token_embedding_is_served_from_gguf_not_the_dense_pool(self):
        d = self.dense()
        t = d.tensors["token_embd.weight"]
        self.assertTrue(t.served)
        self.assertEqual((t.type_name, t.ne), ("BF16", [H, V]))
        self.assertEqual(d.copy_part("token_embd.weight")[2], 2 * H * V)
        dn = S.Dense(d, False, Qwen4ExpStored())
        for _ in dn.chunks():
            pass
        row = [r for r in dn.rows if r[0] == "token_embd.weight"][0]
        self.assertEqual((row[1], row[2], row[6]), ("0", "0", "0"))            # a native row: no dense bytes

    def test_the_indexer_split_is_two_exl3_matrices_of_the_same_values(self):
        d = self.dense()
        lin = d.tensors["blk.1.indexer.q_proj.weight"].qsrc["lin"]
        W = R.reconstruct(lin.trellis(), lin.scale("suh"), lin.scale("svh"))
        for nm, (c0, c1) in (("indexer.q_proj", (0, QK_ROWS)), ("indexer.k_proj", (QK_ROWS, QK_ROWS + 128))):
            t = d.tensors[f"blk.1.{nm}.weight"]
            self.assertEqual((t.type_name, t.ne), ("EXL3_5", [H, c1 - c0]))
            tr = np.frombuffer(d.gguf_part(f"blk.1.{nm}.weight"), "<i2").reshape(H // 16, (c1 - c0) // 16, 80)
            suh = np.frombuffer(d.gguf_part(f"blk.1.{nm}.exl3_suh"), "<f2").astype(np.float32)
            svh = np.frombuffer(d.gguf_part(f"blk.1.{nm}.exl3_svh"), "<f2").astype(np.float32)
            self.assertEqual(svh.size, c1 - c0)
            self.assertTrue(np.array_equal(tr, lin.trellis()[:, c0 // 16:c1 // 16]))
            self.assertLess(float(np.abs(R.reconstruct(tr, suh, svh) - W[:, c0:c1]).max()), 1e-12, nm)


class ExpertsTest(CheckpointFixture):
    def setUp(self):
        self.ex = X.Experts(self.ck)

    def test_layout_rows_describe_each_blob(self):
        lines = self.ex.layout_text().splitlines()
        self.assertTrue(lines[0].startswith("# experts v8:"))
        self.assertIn(f"(n_expert {NE},", lines[0])
        self.assertEqual(len(lines) - 1, NL)
        off = 0
        for row in lines[1:]:
            cols = [int(c) for c in row.split()]
            self.assertEqual(len(cols), 21)
            layer, gu, dt, offset, blob, ut = cols[:6]
            self.assertEqual((gu, dt, ut), (170, 170, 170))                    # K2 10 everywhere in this fixture
            self.assertEqual((offset, blob % 256), (off, 0))
            off += blob * NE
            offs, ranges = cols[6:15], cols[15:21]
            self.assertEqual(sum(ranges[1::2]), blob)                          # the roles and their pad fill the blob
            for r in range(3):
                self.assertLess(offs[3 * r], offs[3 * r + 1])
                self.assertLess(offs[3 * r + 1], offs[3 * r + 2])
                self.assertEqual(offs[3 * r + 2] % 4, 0)                       # each trellis is 4-byte aligned

    def test_role_ranges_hold_the_checkpoint_tensors(self):
        """The bytes at a role's range in an expert's region begin with that role's suh."""
        layer = self.ex.layers[0]
        path, start = layer["ext"][0]
        for r, role in enumerate(("gate_proj", "up_proj", "down_proj")):
            rel_start, rel_n = layer["ranges"][2 * r], layer["ranges"][2 * r + 1]
            region = np.fromfile(path, dtype=np.uint8, count=rel_n, offset=start + rel_start)
            want = self.ck.raw(f"model.language_model.layers.0.mlp.experts.0.{role}.suh")
            self.assertEqual(region[:want.size].tobytes(), want.tobytes(), role)

    def test_index_and_regions_are_the_checkpoint_regions(self):
        lines = self.ex.index_text().splitlines()
        self.assertTrue(lines[0].startswith("# basalt exl3 experts v2"))
        rows = [tuple(map(int, ln.split())) for ln in lines[1:]]
        self.assertEqual(len(rows), NL * NE)
        data = b"".join(self.ex.regions_chunks(step=1000))
        self.assertEqual(len(data), self.ex.region_total)
        for l, e, off in rows:
            layer = self.ex.layers[l]
            path, start = layer["ext"][e]
            want = Path(path).read_bytes()[start:start + layer["region"]]
            self.assertEqual(data[off:off + layer["region"]], want, (l, e))

    def test_missing_expert_tensor_is_refused(self):
        partial = types.SimpleNamespace(text=self.ck.text, t=dict(self.ck.t))
        del partial.t["model.language_model.layers.0.mlp.experts.2.up_proj.svh"]
        with self.assertRaisesRegex(S.ConvertError, "the checkpoint has no"):
            X.Experts(partial)


class NgramTest(unittest.TestCase):
    def checkpoint_with(self, d: Path, **kw) -> C.Checkpoint:
        build_checkpoint(d)
        sparse_ngram(d / "ngram_embedding.safetensors", **kw)
        return C.Checkpoint(d)

    def test_single_trellis(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "exl3"
            ng = X.NgramIndex(self.checkpoint_with(d))
            self.assertEqual((ng.K, ng.rows, ng.rb), (6, 320001536, 122))
            header_len, head = read_header(d / "ngram_embedding.safetensors")
            trellis = head["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.trellis"]
            self.assertEqual(ng.table_off, 8 + header_len + trellis["data_offsets"][0])
            lines = ng.text.splitlines()
            self.assertEqual(lines[0], "basalt exl3 ngram v2")
            self.assertEqual(lines[1], "section ngram")
            self.assertEqual(lines[2], f"size {os.path.getsize(d / 'ngram_embedding.safetensors')}")
            self.assertEqual(lines[5], "row_bytes 122")
            self.assertEqual(lines[6], f"table_offset {ng.table_off}")
            self.assertEqual(lines[7], f"bias_offset {ng.bias_off}")
            self.assertEqual(list(map(int, lines[8].split()[1:])), list(X.PLE_HEAD_OFFSETS))

    def test_shards_are_read_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            ng = X.NgramIndex(self.checkpoint_with(Path(tmp) / "exl3", shards=128))
            self.assertEqual((ng.K, ng.rows), (6, 320001536))

    def test_bad_tables_are_refused(self):
        cases = {
            "K 9": {"format": "exl3_ngram_trellis", "version": "1", "K": "9", "codebook": "mul1",
                    "row_dim": "160", "rows": "320001536"},
            "rows": {"format": "exl3_ngram_trellis", "version": "1", "K": "6", "codebook": "mul1",
                     "row_dim": "160", "rows": "1000"},
            "codebook": {"format": "exl3_ngram_trellis", "version": "1", "K": "6", "codebook": "3inst",
                         "row_dim": "160", "rows": "320001536"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "exl3"
            build_checkpoint(d)
            for label, meta in cases.items():
                sparse_ngram(d / "ngram_embedding.safetensors", meta=meta)
                with self.subTest(label), self.assertRaises(S.ConvertError):
                    X.NgramIndex(C.Checkpoint(d))


class BuildTest(CheckpointFixture):
    """checkpoint_exl3_pack.build writes a whole, self-contained pack from the checkpoint alone."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.out = Path(cls.tmp.name) / "exl3.basalt"
        XP.build(argparse.Namespace(out=str(cls.out), checkpoint=str(cls.dir), name="synthetic", workers=2,
                                    force=False, no_vision=False), CV.Job, CV.fingerprint, CV.die)
        cls.m = ModelFile(str(cls.out))
        cls.meta = json.loads(cls.m.read("meta"))

    def section_bytes(self, name):
        """A small section's bytes (the index texts); large ones go through same_bytes."""
        off, size = self.m.section(name)
        self.assertLess(size, 64 << 20, name)
        with open(self.out, "rb") as f:
            f.seek(off)
            return f.read(size)

    def tensor_bytes(self, name):
        t = self.meta["tensors"][name]
        gguf_off, _ = self.m.section("gguf")
        with open(self.out, "rb") as f:
            f.seek(gguf_off + t["offset"])
            return f.read(t["bytes"])

    def test_sections_and_metadata(self):
        names = self.m.names()
        for want in ("dense", "dense.index", "experts.layout", "experts.idx", "experts.exl3", "ngram", "ngram.idx",
                     "gguf", "hc8", "meta", "tokenizer/tokenizer.json"):
            self.assertIn(want, names)
        self.assertNotIn("experts", names)
        meta = self.meta
        self.assertEqual(meta["checkpoint"]["format"], "exl3")
        self.assertTrue(meta["conversions"]["lossless"])
        self.assertEqual(meta["conversions"]["tensors"], [])
        self.assertEqual(meta["tensors"]["blk.0.attn_qkv.weight"]["type"], "EXL3_5")
        self.assertEqual(meta["tensors"]["blk.0.ffn_gate_inp.weight"]["type"], "F16")
        self.assertEqual(meta["gguf_kv"]["basalt.exl3.codebook"], "mul1")
        self.assertNotIn(str(self.dir), self.section_bytes("experts.idx").decode() + self.section_bytes("ngram.idx").decode())

    def same_bytes(self, name, chunks):
        """The section equals the concatenated chunks, compared 8 MiB at a time (a section can be tens of GiB)."""
        off, size = self.m.section(name)
        n = 0
        with open(self.out, "rb") as f:
            f.seek(off)
            for want in chunks:
                for i in range(0, len(want), 8 << 20):
                    w = want[i:i + (8 << 20)]
                    if f.read(len(w)) != w:
                        return False
                    n += len(w)
        return n == size

    def file_chunks(self, path):
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(8 << 20), b""):
                yield b

    def test_experts_and_ngram_are_byte_copies(self):
        ex = X.Experts(self.ck)
        self.assertTrue(self.same_bytes("experts.exl3", ex.regions_chunks()))
        self.assertTrue(self.same_bytes("ngram", self.file_chunks(X.NgramIndex(self.ck).path)))

    def test_tensors_are_the_checkpoint_bytes(self):
        want = self.ck.raw("model.language_model.layers.0.mlp.shared_expert.gate_proj.trellis").tobytes()
        self.assertEqual(self.tensor_bytes("blk.0.ffn_gate_shexp.weight"), want)
        self.assertEqual(self.tensor_bytes("blk.0.ffn_gate_shexp.exl3_svh"),
                         self.ck.raw("model.language_model.layers.0.mlp.shared_expert.gate_proj.svh").tobytes())
        self.assertEqual(self.tensor_bytes("token_embd.weight"), self.ck.raw(L + "embed_tokens.weight").tobytes())

    def mtp_rows(self):
        rows = {}
        for line in self.section_bytes("mtp/dense.index").decode().splitlines():
            if line.startswith("#"):
                continue
            f = line.split()
            rows[f[0]] = (f[1], int(f[2]), int(f[3]), int(f[4]), int(f[5]))
        return rows

    @staticmethod
    def blob(raw, base):
        """An EXL3 matrix's device blob built here from the raw tensors: trellis | suh | svh, each from a 256 B boundary."""
        a = lambda n: (n + 255) // 256 * 256
        tr, suh, svh = (raw(base + x).tobytes() for x in (".trellis", ".suh", ".svh"))
        return tr + bytes(a(len(tr)) - len(tr)) + suh + bytes(a(len(suh)) - len(suh)) + svh + bytes(a(len(svh)) - len(svh))

    def test_drafter_sections_hold_the_checkpoint_layer(self):
        for want in ("mtp/dense", "mtp/dense.index", "mtp/experts"):
            self.assertIn(want, self.m.names())
        rows = self.mtp_rows()
        moff, _ = self.m.section("mtp/dense")
        raw = self.ck.raw

        def at(name):
            kind, r, c, off, nb = rows[name]
            self.assertEqual(off % 256, 0, name)
            with open(self.out, "rb") as f:
                f.seek(moff + off)
                return f.read(nb)

        p = "mtp.layers.0."
        # EXL3 projections: the device blob of the stored trellis and scales; rows are outputs
        for name, src in (("fc_hidden.weight", "mtp.fc_hidden"), ("self_attn.q_proj.weight", p + "self_attn.q_proj"),
                          ("mlp.shared_expert.down_proj.weight", p + "mlp.shared_expert.down_proj"),
                          ("self_attn.indexer.index_qk_proj.weight", p + "self_attn.indexer.index_qk_proj")):
            self.assertEqual(at(name), self.blob(raw, src), name)
        self.assertEqual(rows["self_attn.q_proj.weight"][:3], ("exl3_176", 256, H))
        self.assertEqual(rows["mlp.shared_expert.down_proj.weight"][:3], ("exl3_168", H, FF))
        # 16-bit matrices and rows as stored
        for name in ("mlp.gate.weight", "mlp.shared_expert_gate.weight", "attn_hyper_connection.block_inject_weight.weight",
                     "mlp_hyper_connection.input_mix_weight_down.weight"):
            self.assertEqual(rows[name][0], "f16", name)
            self.assertEqual(at(name), raw(p + name).tobytes(), name)
        self.assertEqual(at("hyper_connection_mixer.input_mix_weight_up.weight"),
                         raw("mtp.hyper_connection_mixer.input_mix_weight_up.weight").tobytes())
        # norms: F32 of 1 + the stored value
        for name, src, dt in (("pre_fc_norm_hidden.weight", "mtp.pre_fc_norm_hidden.weight", "<f2"),
                              ("self_attn.q_norm.weight", p + "self_attn.q_norm.weight", "bf16"),
                              ("mlp_hyper_connection.hc_norm.weight", p + "mlp_hyper_connection.hc_norm.weight", "<f2")):
            b = raw(src)
            v = (b.view("<u2").astype(np.uint32) << 16).view(np.float32) if dt == "bf16" else b.view("<f2").astype(np.float32)
            self.assertEqual(rows[name][0], "f32", name)
            self.assertEqual(np.frombuffer(at(name), "<f4").tolist(), [float(np.float32(1) + x) for x in v], name)
        # the experts: in id order, gate | up | down device blobs each
        kind, ff, n_embd, _, blob = rows["experts"]
        self.assertEqual((kind, ff, n_embd), ("exl3_168", FF, H))
        want = [b"".join(self.blob(raw, f"{p}mlp.experts.{e}.{pr}") for pr in ("gate_proj", "up_proj", "down_proj"))
                for e in range(NE)]
        self.assertEqual(len(want[0]), blob)
        self.assertTrue(self.same_bytes("mtp/experts", want))
        # every name the engine's drafter reads, and the hyper-connection copies the engine adopts
        for name in ("fc_embedding.weight", "pre_fc_norm_embedding.weight", "self_attn.k_proj.weight",
                     "self_attn.v_proj.weight", "self_attn.o_proj.weight", "self_attn.k_norm.weight",
                     "mlp.shared_expert.gate_proj.weight", "mlp.shared_expert.up_proj.weight",
                     "attn_hyper_connection.hc_norm.weight", "hyper_connection_mixer.hc_norm.weight"):
            self.assertIn(name, rows)
        self.assertEqual(self.meta["mtp"]["experts"], NE)
        self.assertEqual(len(self.meta["conversions"]["mtp"]), 9)   # the nine norms, +1 in F32

    def test_vision_tower_is_the_checkpoint_tensors(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from gguf_reader import GGUFFile
        off, size = self.m.section("vision/mmproj")
        p = Path(self.tmp.name) / "mmproj.gguf"
        with open(self.out, "rb") as f:
            f.seek(off)
            p.write_bytes(f.read(size))
        g = GGUFFile(p)
        t = {x.name: x for x in g.tensors}
        blob = p.read_bytes()

        def data(n):
            x = t[n]
            nb = x.expected_bytes()
            return blob[g.data_start + x.offset:g.data_start + x.offset + nb]
        raw = lambda n: self.ck.raw(n).tobytes()
        v = "model.visual."
        self.assertEqual(g.metadata["clip.projector_type"], "qwen3vl_merger")
        self.assertEqual(g.metadata["clip.vision.block_count"], VD)
        for l in range(VD):
            b, c = f"{v}blocks.{l}.", f"v.blk.{l}."
            for stem, dst in (("attn.q_proj", "attn_q"), ("attn.v_proj", "attn_v"), ("mlp.linear_fc2", "ffn_down")):
                self.assertEqual(t[c + dst + ".weight"].type_name, "EXL3_6")
                self.assertEqual(data(c + dst + ".weight"), raw(b + stem + ".trellis"))
                self.assertEqual(data(c + dst + ".exl3_suh"), raw(b + stem + ".suh"))
                self.assertEqual(data(c + dst + ".exl3_svh"), raw(b + stem + ".svh"))
                self.assertEqual(data(c + dst + ".bias"), raw(b + stem + ".bias"))
            self.assertEqual(data(c + "ln2.bias"), raw(b + "norm2.bias"))
            self.assertNotIn(c + "attn_qkv.weight", t)
        self.assertEqual(data("mm.2.weight"), raw(v + "merger.linear_fc2.trellis"))
        self.assertEqual(data("v.post_ln.weight"), raw(v + "merger.norm.weight"))
        self.assertEqual(data("v.position_embd.weight"), raw(v + "pos_embed.weight"))
        pw = self.ck.raw(v + "patch_embed.proj.weight").view("<f2").reshape(VE, 3, 2, 16, 16)
        self.assertEqual(data("v.patch_embd.weight"), np.ascontiguousarray(pw[:, :, 0]).tobytes())
        self.assertEqual(data("v.patch_embd.weight.1"), np.ascontiguousarray(pw[:, :, 1]).tobytes())
        self.assertEqual(self.meta["vision"]["projector"], "qwen3vl_merger")

    def test_an_mlp_width_off_the_128_tiles_is_refused(self):
        # an unpadded MLP (4304 wide in Flash-Next) cannot be rebuilt by the engine, so the pack is not written
        import checkpoint_exl3_vision as XV
        with tempfile.TemporaryDirectory() as tmp:
            ck = C.Checkpoint(build_checkpoint(Path(tmp) / "unpadded", vision_ff=VF - 48, vision_pad=0))
            with self.assertRaisesRegex(S.ConvertError, "multiples of 128"):
                XV.write(ck, Path(tmp) / "mmproj.gguf", "x")

    def test_with_sections_from_an_exl3_checkpoint_is_refused(self):
        argv = sys.argv
        sys.argv = ["convert.py", "--sections-from", str(self.out), "--checkpoint", str(self.dir), "--out", "/tmp/x"]
        try:
            with self.assertRaises(SystemExit):
                CV.main()
        finally:
            sys.argv = argv


if __name__ == "__main__":
    unittest.main()
