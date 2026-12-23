"""A whole .basalt pack from turboderp's EXL3 Qwen3.8-Flash-Next checkpoint alone, lossless, for tools/convert/convert.py.

Every tensor the checkpoint's model runs is in the pack as the checkpoint stores it: the EXL3 linears as their
trellis, suh and svh; the routed experts as their checkpoint regions (experts.exl3); the n-gram table as its file
(ngram); the drafter's layer from its own tensors (checkpoint_exl3_mtp.py); the F16, BF16 and F32 tensors in their own
dtype. The only changes are exact moves: GDN value-head rows and whole trellis tiles in the GGUF order, and the indexer's
fused q/k projection split on a Hadamard block. The main model's RMSNorm +1 and A's -exp(A_log) are left to the engine;
the drafter's norms carry the +1 as F32 (the same exact sum). The tokenizer and metadata come from the checkpoint's files. The pack
names no file outside itself.

    build(args, Job, fingerprint, die)   # args: checkpoint, out, name, workers, force, no_vision
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import arch as A  # noqa: E402
from arch.qwen4exp import Qwen4ExpStored  # noqa: E402
import checkpoint as C  # noqa: E402
import checkpoint_exl3 as X  # noqa: E402
import checkpoint_exl3_mtp as M  # noqa: E402
import checkpoint_exl3_vision as XV  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import ModelWriter  # noqa: E402

TENSOR_ALIGN = 4096


def build(a, Job, fingerprint, die) -> None:
    import multiprocessing
    import tokenizer
    out = Path(a.out)
    partial = Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    try:
        ck = C.Checkpoint(a.checkpoint)
        if not X.is_exl3(ck.config):
            die(f"{a.checkpoint}: not an EXL3 checkpoint (quantization_config.quant_method is not exl3)")
        dense_src = C.CheckpointDense(ck)
        experts = X.Experts(ck)
        ngram = X.NgramIndex(ck)
        mtp = M.sections(ck)
        vision = XV.has_vision(ck) and not a.no_vision
        kv = C.model_kv(ck, S.PLE_DIM, None, a.name, ngram=ngram.vectors)
        kv.update(X.provenance(ck))
        dense = S.Dense(dense_src, False, Qwen4ExpStored())
    except S.ConvertError as e:
        die(str(e))
    if partial.exists():
        partial.unlink()
    w = ModelWriter(str(partial))
    job = Job(w)
    ok = False
    try:
        # scratch files beside the pack (the vision GGUF is hundreds of MB; /tmp can be RAM)
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp, multiprocessing.Pool(a.workers) as pool:
            tokenizer.extract_metadata(kv, Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            job.bytes("experts.layout", experts.layout_text().encode("utf-8"))
            job.bytes("experts.idx", experts.index_text().encode("utf-8"))
            job.chunks("experts.exl3", experts.regions_chunks())
            if w.entries[-1][2] != experts.region_total:
                raise S.ConvertError(f"experts.exl3 is {w.entries[-1][2]} B, the regions make {experts.region_total}")
            job.file("ngram", ngram.path)
            job.bytes("ngram.idx", ngram.text.encode("utf-8"))
            if vision:   # the vision tower as the encoder's clip GGUF
                mp = Path(tmp) / "mmproj.gguf"
                XV.write(ck, mp, a.name or "Qwen3.8-Flash-Next")
                job.file("vision/mmproj", mp)
            if mtp is not None:   # the drafter (a checkpoint without an MTP layer has none)
                job.chunks("mtp/dense", mtp.dense_chunks())
                job.bytes("mtp/dense.index", mtp.index_text)
                job.chunks("mtp/experts", mtp.expert_chunks())
            t = time.time()
            items = dense_src.gguf_items()
            parts, names = [], []
            for n, info in items:
                names.append(n)
                if info.type_name.startswith("EXL3_") or n in dense_src.extra:
                    parts.append(dense_src.gguf_part(n))
                else:
                    parts.append(dense_src.copy_part(n) or dense_src.bytes(n).tobytes())
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tensor_offsets = dict(zip(names, offs))
            job.hc8()
            tens = {n: {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.ne],
                        "bytes": t.expected_bytes(), "offset": tensor_offsets[n]} for n, t in items}
            ck_files = sorted(set(ck.shards) | set(ngram.paths))
            used = sorted({t.how for t in dense_src.tensors.values()})
            srcs = list(dense_src.sources.values())
            config_sha = hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest()
            meta = {
                "format": "basalt", "version": 2, "name": a.name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck_files],
                "gguf_kv": kv,
                "tensors": tens,
                "conversions": {"lossless": True, "compat_bf16": False, "tensors": list(dense_src.records.values()),
                                "mtp": mtp.records if mtp is not None else []},
                "license": A.for_architecture("qwen4exp").license(kv),
                "mtp": mtp.describe() if mtp is not None else None,
                "vision": XV.describe(ck) if vision else None,
                "checkpoint": {**X.describe(ck, experts, ngram, config_sha),
                               "dense": {"from": {f: srcs.count(f) for f in sorted(set(srcs))},
                                         "transforms": {k: C.METHODS[k] for k in used}}},
            }
            if dense_src.records:
                raise S.ConvertError("a tensor was rounded: " + ", ".join(sorted(dense_src.records)))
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
