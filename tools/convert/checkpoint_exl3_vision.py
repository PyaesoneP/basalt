"""The vision tower of an EXL3 Flash-Next pack (vision/mmproj), from the checkpoint alone, for checkpoint_exl3_pack.py.

The section is the clip GGUF the engine's encoder reads (llama.cpp's qwen3vl_merger names, as checkpoint_qwen4moe.py
writes them), with every tensor as the checkpoint stores it:

    v.blk.L.attn_q / attn_k / attn_v / attn_out / ffn_up / ffn_down, mm.0, mm.2 (.weight)
        EXL3 matrices: GGUF type 160 + K2, ne [n_in, n_out], the trellis as stored, its suh and svh as the F16 tensors
        `<stem>.exl3_suh` and `<stem>.exl3_svh` beside it (the main gguf section's form)
    their biases, the layer norms and the merger norm: F16 as stored (attn_q/k/v.bias apart, as the checkpoint has them)
    v.patch_embd.weight, v.patch_embd.weight.1: the F16 patch embedding's two temporal taps ([out, 3, 16, 16] each, a
        slice of the stored tensor)
    v.patch_embd.bias: F16; v.position_embd.weight: BF16

The checkpoint's fused BF16 `attn.qkv` copy is not what exllamav3 runs (its q/k/v projections are EXL3, loaded first) and
is left out. The encoder reconstructs the EXL3 matrices with exllamav3's kernel at load and runs them as F16.

    write(ck, path, name)   # the GGUF file
    describe(ck) -> dict    # for meta.vision
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import checkpoint_exl3 as X  # noqa: E402
import model_sections as S  # noqa: E402
from gguf_writer import GGUFWriter  # noqa: E402

V = "model.visual."
# EXL3 linears of a block: checkpoint stem -> clip stem
BLOCK_EXL3 = {"attn.q_proj": "attn_q", "attn.k_proj": "attn_k", "attn.v_proj": "attn_v", "attn.proj": "attn_out",
              "mlp.linear_fc1": "ffn_up", "mlp.linear_fc2": "ffn_down"}
BLOCK_F16 = {"norm1.weight": "ln1.weight", "norm1.bias": "ln1.bias", "norm2.weight": "ln2.weight", "norm2.bias": "ln2.bias"}
GLOBAL_EXL3 = {"merger.linear_fc1": "mm.0", "merger.linear_fc2": "mm.2"}
GLOBAL_PLAIN = {"merger.norm.weight": "v.post_ln.weight", "merger.norm.bias": "v.post_ln.bias",
                "patch_embed.proj.bias": "v.patch_embd.bias", "pos_embed.weight": "v.position_embd.weight"}
PATCH = V + "patch_embed.proj.weight"      # [out, 3, temporal 2, 16, 16]


def _config(ck) -> tuple[dict, dict]:
    vc = ck.config.get("vision_config") or {}
    if int(vc.get("temporal_patch_size", 0)) != 2 or vc.get("deepstack_visual_indexes") \
            or vc.get("hidden_act") != "gelu_pytorch_tanh":
        raise S.ConvertError("config.json: the vision tower is not the Qwen3-VL one without deepstack layers")
    p = ck.dir / "preprocessor_config.json"
    if not p.is_file():
        raise S.ConvertError(f"{p} is missing: the vision tower's image mean and std come from it")
    return vc, json.loads(p.read_text(encoding="utf-8"))


def has_vision(ck) -> bool:
    return any(k.startswith(V) for k in ck.t)


def _plain(w: GGUFWriter, ck, src: str, dst: str, want: tuple[str, ...] = ("F16", "BF16")) -> None:
    _, _, dt, shape, _ = ck.t[src]
    if dt not in want:
        raise S.ConvertError(f"{src} is {dt}, not {' or '.join(want)}")
    w.add_raw(dst, list(reversed(shape)), dt, ck.raw(src).tobytes())


def _exl3(w: GGUFWriter, ck, src: str, dst: str) -> X.Linear:
    lin = X.Linear(ck, src)
    # the engine rebuilds each projection as FP16 rows in 128-wide tiles (load/vision.cpp), so a side off the tiles
    # (an unpadded MLP of 4304, a projector output that is not a 128-multiple) is refused here, not at its start
    if lin.k % 128 or lin.n % 128:
        raise S.ConvertError(f"{src}: {lin.k} x {lin.n}; the sides of a vision projection must be multiples of 128 "
                             "(the engine rebuilds it in 128-wide tiles)")
    w.add_raw(dst + ".weight", [lin.k, lin.n], X.type_name(lin.k2), ck.raw(lin.trellis_name).tobytes())
    w.add_raw(dst + ".exl3_suh", [lin.k], "F16", ck.raw(src + ".suh").tobytes())
    w.add_raw(dst + ".exl3_svh", [lin.n], "F16", ck.raw(src + ".svh").tobytes())
    return lin


def write(ck, out: Path, name: str) -> None:
    vc, pp = _config(ck)
    E, F, depth = int(vc["hidden_size"]), int(vc["intermediate_size"]), int(vc["depth"])
    w = GGUFWriter()
    for k, v, t in (("general.architecture", "clip", "string"), ("general.type", "mmproj", "string"),
                    ("general.name", name + " (mmproj)", "string"), ("clip.has_vision_encoder", True, "bool"),
                    ("clip.projector_type", "qwen3vl_merger", "string"), ("clip.use_gelu", True, "bool"),
                    ("clip.vision.projection_dim", int(vc["out_hidden_size"]), "u32"),
                    # the reader requires this key; the encoder sizes each picture from the picture itself
                    ("clip.vision.image_size", 768, "u32"), ("clip.vision.patch_size", int(vc["patch_size"]), "u32"),
                    ("clip.vision.embedding_length", E, "u32"), ("clip.vision.feed_forward_length", F, "u32"),
                    ("clip.vision.block_count", depth, "u32"),
                    ("clip.vision.attention.head_count", int(vc["num_heads"]), "u32"),
                    ("clip.vision.attention.layer_norm_epsilon", 1e-6, "f32"),
                    ("clip.vision.spatial_merge_size", int(vc["spatial_merge_size"]), "u32")):
        w.add(k, v, t)
    w.add("clip.vision.image_mean", [float(x) for x in pp["image_mean"]], "array:f32")
    w.add("clip.vision.image_std", [float(x) for x in pp["image_std"]], "array:f32")
    for l in range(depth):
        b = f"{V}blocks.{l}."
        shape = {}
        for src, dst in BLOCK_EXL3.items():
            lin = _exl3(w, ck, b + src, f"v.blk.{l}.{dst}")
            shape[dst] = (lin.k, lin.n)
        # the MLP width may be padded past F (to 4352 = 34 x 128): the padding rows of fc1 have svh and bias 0, so the
        # encoder drops them exactly; it checks that (each side is a 128-multiple: _exl3)
        pf = shape["ffn_up"][1]
        want = {"attn_q": (E, E), "attn_k": (E, E), "attn_v": (E, E), "attn_out": (E, E), "ffn_up": (E, pf), "ffn_down": (pf, E)}
        if pf < F or shape != want:
            raise S.ConvertError(f"{b}: projection shapes {shape}, not {want} with an MLP width of at least {F}")
        for src, dst in BLOCK_EXL3.items():
            _plain(w, ck, b + src + ".bias", f"v.blk.{l}.{dst}.bias", ("F16",))
        for src, dst in BLOCK_F16.items():
            _plain(w, ck, b + src, f"v.blk.{l}.{dst}", ("F16",))
    for src, dst in GLOBAL_EXL3.items():
        _exl3(w, ck, V + src, dst)
        _plain(w, ck, V + src + ".bias", dst + ".bias", ("F16",))
    for src, dst in GLOBAL_PLAIN.items():
        _plain(w, ck, V + src, dst)
    _, _, dt, shape, _ = ck.t[PATCH]
    if dt != "F16" or len(shape) != 5 or shape[2] != 2:
        raise S.ConvertError(f"{PATCH} is {dt} {shape}, not F16 [out, 3, 2, p, p]")
    pw = ck.raw(PATCH).view("<f2").reshape(shape)
    for t, g in ((0, "v.patch_embd.weight"), (1, "v.patch_embd.weight.1")):
        x = np.ascontiguousarray(pw[:, :, t])               # [out, 3, p, p]: ne [p, p, 3, out]
        w.add_raw(g, list(reversed(x.shape)), "F16", x.tobytes())
    w.write(out)


def describe(ck) -> dict:
    return {"projector": "qwen3vl_merger", "source": "the checkpoint's model.visual.* tensors as stored",
            "exl3": "q/k/v/out, fc1/fc2 and the merger as EXL3, reconstructed by the encoder at load",
            "left_out": "attn.qkv (a fused BF16 copy exllamav3 does not run)"}
