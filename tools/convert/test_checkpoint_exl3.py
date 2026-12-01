"""Tests for the EXL3 path (checkpoint_exl3.py, the EXL3 tensors of checkpoint.py, from_checkpoint in convert.py) on a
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


def checkpoint_tensors(second_shard_layers):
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
            plain(first, p + "self_attn.k_norm.weight", "BF16", (64,))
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
    return first, second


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


def build_checkpoint(d: Path) -> Path:
    """A synthetic EXL3 Flash-Next checkpoint in `d` (without its n-gram table)."""
    d.mkdir(parents=True, exist_ok=True)
    first, second = checkpoint_tensors(second_shard_layers=[PLE_LAYER])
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
    config = {"model_type": "qwen4_exp", "text_config": tc, "image_token_id": 9,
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

    def dense(self, compat=True):
        return C.CheckpointDense(self.ck, True, compat_bf16=compat)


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
    def test_f16_sources_are_refused_without_compat_and_rounded_with_it(self):
        with self.assertRaisesRegex(S.ConvertError, "use --compat-bf16"):
            self.dense(compat=False)
        d = self.dense(compat=True)
        bits = np.frombuffer(d.bytes("blk.0.ffn_gate_inp.weight").tobytes(), dtype="<u2")
        got = (bits.astype(np.uint32) << 16).view(np.float32)
        x = self.ck.values("model.language_model.layers.0.mlp.gate.weight").reshape(-1)
        self.assertLessEqual(float(np.max(np.abs(got - x) / np.maximum(np.abs(x), 1e-30))), 2.0 ** -8)
        self.assertEqual(d.records["blk.0.ffn_gate_inp.weight"]["src_type"], "F16")
        self.assertFalse(d.records["blk.0.ffn_gate_inp.weight"]["exact"])

    def test_bf16_rounding_is_to_nearest_even(self):
        x = np.array([1.0, 1.0 + 2.0 ** -8, 1.0 + 3 * 2.0 ** -8, -3 * 2.0 ** -9], np.float32)
        got = (C.bf16_bits(x).astype(np.uint32) << 16).view(np.float32)
        self.assertEqual(got.tolist(), [1.0, 1.0, 1.0 + 2.0 ** -6, -3 * 2.0 ** -9])

    def test_token_embedding_is_served_from_gguf_not_the_dense_pool(self):
        d = self.dense()
        t = d.tensors["token_embd.weight"]
        self.assertTrue(t.served)
        self.assertEqual((t.type_name, t.ne), ("BF16", [H, V]))
        self.assertEqual(d.copy_part("token_embd.weight")[2], 2 * H * V)
        dn = S.Dense(d, False)
        for _ in dn.chunks():
            pass
        row = [r for r in dn.rows if r[0] == "token_embd.weight"][0]
        self.assertEqual((row[1], row[2], row[6]), ("0", "0", "0"))            # a native row: no dense bytes

    def test_the_indexer_split_is_the_decoded_matrix(self):
        d = self.dense()
        lin = d.tensors["blk.1.indexer.q_proj.weight"].qsrc["lin"]
        W = R.reconstruct(lin.trellis(), lin.scale("suh"), lin.scale("svh"))
        q = d.values("blk.1.indexer.q_proj.weight")
        self.assertEqual(q.shape, (QK_ROWS, H))
        self.assertLess(float(np.abs(q - W[:, :QK_ROWS].T).max()), 1e-6)
        self.assertEqual(d.sources["blk.1.indexer.q_proj.weight"], "exl3")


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

    def test_index_lists_shards_and_regions(self):
        lines = self.ex.index_text().splitlines()
        shard_lines = [ln for ln in lines if ln.startswith("s ")]
        region_lines = [ln for ln in lines if ln and not ln.startswith(("#", "s "))]
        self.assertEqual(len(shard_lines), 2)
        self.assertEqual(len(region_lines), NL * NE)
        for ln in shard_lines:
            _, i, size, header_len, crc, path = ln.split(" ", 5)
            with open(path, "rb") as f:               # the head of the shard only
                raw = f.read(64 << 10)
            self.assertTrue(Path(path).is_absolute())
            self.assertEqual(int(size), Path(path).stat().st_size)
            self.assertEqual(int(header_len), struct.unpack("<Q", raw[:8])[0])
            self.assertEqual(crc, f"{zlib.crc32(raw):08x}")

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
            self.assertEqual(lines[0], "basalt exl3 ngram v1")
            self.assertEqual(lines[1], f"path {(d / 'ngram_embedding.safetensors').resolve()}")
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


class FromCheckpointTest(CheckpointFixture):
    """convert.from_checkpoint writes an EXL3 pack from the checkpoint and a BASE pack's sections."""

    def base_pack(self, path: Path) -> Path:
        tokens = C.tokenizer_kv(self.ck)["tokenizer.ggml.tokens"]
        meta = {"format": "basalt", "version": 2, "name": "base", "gguf_kv": {"tokenizer.ggml.tokens": tokens},
                "tensors": {}, "mtp": None, "vision": None, "converter": {}, "sources": []}
        w = ModelWriter(str(path))
        w.add_bytes("experts.layout", f"# experts v5: layer gu_type d_type offset blob_bytes (n_expert {NE}, total 0)\n"
                    "0 0 0 0 0\n1 0 0 0 0\n".encode())
        w.add_bytes("meta", json.dumps(meta).encode())
        w.close()
        return path

    def args(self, base, out, compat):
        return argparse.Namespace(out=str(out), sections_from=str(base), checkpoint=str(self.dir), dense_q8_0=False,
                                  compat_bf16=compat, name="synthetic", workers=2, force=False, mtp_dense=None,
                                  stream_shards=False)

    def test_pack_sections_metadata_and_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.base_pack(Path(tmp) / "base.basalt")
            out = Path(tmp) / "exl3.basalt"
            CV.from_checkpoint(self.args(base, out, compat=True))
            m = ModelFile(str(out))
            names = m.names()
            for want in ("dense", "dense.index", "experts.layout", "experts.idx", "ngram.idx", "gguf", "hc8", "meta"):
                self.assertIn(want, names)
            self.assertNotIn("experts", names)                                 # the experts stay in the checkpoint
            meta = json.loads(m.read("meta"))
            self.assertEqual(meta["checkpoint"]["format"], "exl3")
            self.assertEqual(meta["tensors"]["blk.0.attn_qkv.weight"]["type"], "EXL3_5")
            self.assertEqual(meta["tensors"]["blk.0.attn_qkv.weight"]["type_id"], 170)
            self.assertEqual(meta["tensors"]["blk.0.attn_qkv.exl3_suh"]["type"], "F16")
            self.assertEqual(meta["tensors"]["token_embd.weight"]["type"], "BF16")
            self.assertNotIn("per_layer_token_embd.weight", meta["tensors"])
            self.assertNotIn("general.file_type", meta["gguf_kv"])
            self.assertEqual(meta["gguf_kv"]["basalt.exl3.codebook"], "mul1")
            self.assertTrue(any(r["src_type"] == "F16" for r in meta["conversions"]["tensors"]))
            layout = m.read("experts.layout").decode().splitlines()
            self.assertIn(f"(n_expert {NE},", layout[0])
            self.assertEqual(len(layout) - 1, NL)
            idx = m.read("experts.idx").decode().splitlines()
            self.assertEqual(sum(1 for ln in idx if ln.startswith("s ")), 2)
            ngram = m.read("ngram.idx").decode().splitlines()
            self.assertEqual(ngram[0], "basalt exl3 ngram v1")
            self.assertEqual(ngram[4], "rows 320001536")

    def test_an_unreordered_trellis_is_the_checkpoint_bytes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.base_pack(Path(tmp) / "base.basalt")
            out = Path(tmp) / "exl3.basalt"
            CV.from_checkpoint(self.args(base, out, compat=True))
            m = ModelFile(str(out))
            meta = json.loads(m.read("meta"))
            t = meta["tensors"]["blk.0.ffn_gate_shexp.weight"]
            gguf_off, _ = m.section("gguf")
            want = self.ck.raw("model.language_model.layers.0.mlp.shared_expert.gate_proj.trellis").tobytes()
            self.assertEqual(t["bytes"], len(want))
            with open(out, "rb") as f:
                f.seek(gguf_off + t["offset"])
                self.assertEqual(f.read(t["bytes"]), want)

    def test_without_compat_bf16_the_conversion_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = self.base_pack(Path(tmp) / "base.basalt")
            with self.assertRaises(SystemExit):
                CV.from_checkpoint(self.args(base, Path(tmp) / "x.basalt", compat=False))

    def test_checkpoint_alone_is_refused(self):
        argv = sys.argv
        sys.argv = ["convert.py", "--checkpoint", str(self.dir), "--out", "/tmp/unused.basalt"]
        try:
            with self.assertRaises(SystemExit):
                CV.main()
        finally:
            sys.argv = argv


if __name__ == "__main__":
    unittest.main()
