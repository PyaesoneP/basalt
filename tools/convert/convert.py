"""Build the single .basalt model file from the source GGUF shards.

    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --mmproj MMPROJ.gguf --out MODEL.basalt \\
        [--mtp-source DIR] [--mtp-dense FILE] [--draft-vocab FILE] [--name NAME] [--compat-bf16] [--no-vision] [--force]
    python3 tools/convert/convert.py --gguf MODEL-00001-of-0000N.gguf --sections-from BASE.basalt --out MODEL.basalt [--name NAME] [--force]
    python3 tools/convert/convert.py --verify PACK.basalt --gguf MODEL-00001-of-0000N.gguf
    python3 tools/convert/convert.py --sections-from BASE.basalt --checkpoint DIR --out MODEL.basalt [--dense-q8-0] [--mtp-dense FILE] \\
        [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --sections-from BASE.basalt --checkpoint EXL3_DIR --out MODEL.basalt --compat-bf16 [--name NAME] [--workers N] [--force]
    python3 tools/convert/convert.py --checkpoint QWEN4_MOE_DIR --out MODEL.basalt [--name NAME] [--workers N] [--force]

Inputs
  --gguf FILE        the model's GGUF: shard 1 of a split model (the others are found beside it) or --gguf per shard
  --sections-from BASE.basalt  with --gguf: the drafter and vision sections are copied from BASE byte for byte
                     (BASE's vocabulary must be the GGUF's); replaces --mmproj, --mtp-* and --draft-vocab
  --mmproj FILE      the vision projector GGUF (required unless --no-vision)
  --verify PACK      read PACK back against its source --gguf: every section's SHA-256, and every source tensor's
                     bytes (type, shape and SHA-256) at the place the pack's index and layout name; writes nothing.
  --mtp-source DIR   the draft layer's BF16 tensors from `mtp_fetch.py fetch --out DIR`; without it there is no drafter
  --mtp-dense FILE   a tuned `mtp/dense` section (raw bytes, same layout as the source; needs --mtp-source); the packs
                     with a self-distilled MTP layer carry one. Its size is checked and its SHA-256 goes to meta.mtp.
                     With --sections-from and --checkpoint it replaces the mtp/dense copied from BASE (same size required)
  --draft-vocab FILE the token subset the draft head may propose (int32 ids; needs --mtp-source)

From an NVFP4 checkpoint (--sections-from with --checkpoint)
  --checkpoint DIR   NVIDIA Model Optimizer's NVFP4 safetensors (config.json, the model-NNNNN-of-NNNNN shards, the FP8
                     n-gram table shards, tokenizer files, generation_config.json, README.md). The routed experts keep
                     their E2M1 codes and UE4M3 scales, moved into Basalt's blocks with the FP32 tail {s_gate, s_up,
                     s_down, 0} from weight_scale_2. A dense projection the checkpoint stores in a quantized form is
                     decoded to its values and quantized once: MXFP8 (E4M3 codes, one E8M0 scale per 32) and FP8 (one
                     FP32 scale) to Q6_K, NVFP4 (as NVIDIA's quantization-aware distillation exports its shared
                     experts) likewise to Q6_K or Q8_0, and BF16 where the checkpoint has BF16. Each form goes to Q6_K
                     where rows are whole 256-value blocks, Q8_0 elsewhere and for the output head and token embedding;
                     the other tensors keep BF16 or become F32/F16 as the engine reads them; the n-gram table is FP8
                     code x scale as Q8_0. The GGUF metadata and the tokenizer come from the checkpoint's files.
                     Model Optimizer's FP4-Local layout is read too: the shards in tensors/, expert scales as CSF stream
                     pairs (decoded bit for bit), MXFP8 projections, F32 norm weights, and an NVFP4 n-gram table (E2M1
                     code x UE4M3 block scale x weight_scale_2 as Q8_0)
  --dense-q8-0       Q8_0 projections instead of Q6_K (the 8-bit dense variant)
  The drafter and vision sections come from BASE byte for byte; BASE's vocabulary must be the checkpoint's.

From an EXL3 (exllamav3) checkpoint (--sections-from with --checkpoint; tools/convert/checkpoint_exl3.py)
  --checkpoint DIR   turboderp's EXL3 Qwen3.8-Flash-Next checkpoint: config.json with quantization_config quant_method exl3,
                     the model-NNNNN-of-NNNNN shards and ngram_embedding.safetensors. Every linear stays EXL3 in the gguf
                     section; the routed experts (experts.layout v8, experts.idx) and the n-gram table (ngram.idx) are read
                     in place from the checkpoint's files, which the pack names by absolute path, so the checkpoint must stay
                     where it is. The token embedding stays BF16.
  --compat-bf16      required: the indexer's projections are decoded to BF16, and an F16 tensor the engine reads as BF16
                     (the router, the hyper-connections, ...) is rounded to nearest-even; each conversion goes to meta.conversions
  The drafter and vision sections come from BASE byte for byte; BASE's vocabulary must be the checkpoint's.

From Qwen's Qwen4-MoE checkpoint (no --sections-from; tools/convert/checkpoint_qwen4moe.py)
  --checkpoint DIR   a checkpoint whose config.json says model_type qwen4_moe: the whole pack from DIR

From Mistral's consolidated release (Mistral 5 Nano; tools/convert/checkpoint_mistral5.py)
  --checkpoint DIR   a directory with params.json, tekken.json and consolidated-*.safetensors: the whole pack from DIR
                     (--no-vision leaves the image encoder out)

Dense requantization
    python3 tools/convert/convert.py --requant-dense-q6k PACK.basalt [--checkpoint DIR] --out MODEL.basalt [--workers N] [--force]
  Every Q8_0 dense projection whose rows are whole 256-value blocks (GDN qkv/z/out, attention q/k/v/o, the shared
  experts' gate and up) is written as Q6_K; everything else is copied byte for byte. --checkpoint DIR quantizes from the
  BF16 shards (each tensor is checked against the Q8_0 copy in PACK); without it the Q8_0 values are requantized.

Options
  --name NAME        the model's name, reported by the server
  --compat-bf16      convert small projections stored in another form to BF16 (round-to-nearest-even, recorded in
                     meta.conversions)
  --no-vision        leave out the vision projector
  --force            overwrite --out

Every mode writes a version 2 file; its `hc8` section is computed from the file's own hyper-connection matrices
(tools/convert/hc8.py). Sections are listed in include/basalt/core/model_format.hpp. Everything is streamed.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))   # for model_file, gguf_reader, tokenizer
import arch as A  # noqa: E402
import hc8 as H  # noqa: E402
import model_sections as S  # noqa: E402
from model_file import SECTION_ALIGN, TENSOR_ALIGN, ModelFile, ModelWriter, Stream  # noqa: E402

FINGERPRINT_BYTES = 64 << 20

QWEN = A.for_architecture("qwen4exp")


def model_license(kv: dict) -> dict:
    """Flash-Next's license, with its full text (the license requires it in every copy)."""
    return QWEN.license(kv)


def die(msg: str):
    raise SystemExit(f"convert: {msg}")


# ------------------------------------------------------------------ helpers
def fingerprint(path: Path) -> str:
    """sha256 over the first and last 64 MiB and the size: fast, and enough to tell two files apart."""
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open("rb") as f:
        h.update(f.read(FINGERPRINT_BYTES))
        f.seek(max(0, size - FINGERPRINT_BYTES))
        h.update(f.read(FINGERPRINT_BYTES))
    h.update(struct.pack("<Q", size))
    return h.hexdigest()


def source_record(path: Path) -> dict:
    return {"path": path.name, "size": path.stat().st_size, "fingerprint_sha256_first_last_64mib_and_size": fingerprint(path)}


def json_safe(v):
    """GGUF metadata as JSON: non-finite floats become strings, which JSON cannot carry."""
    if isinstance(v, float) and not math.isfinite(v):
        return repr(v)
    if isinstance(v, list):
        return [json_safe(x) for x in v]
    return v


def load_vision_helper():
    import pack_vision
    return pack_vision.vision_sections


def export_tokenizer(first_gguf: Path, out_dir: Path) -> list[Path]:
    """The tokenizer files (tools/tokenizer.py) of the model's first shard, written under `out_dir`/tokenizer."""
    import tokenizer
    tokenizer.extract(first_gguf, out_dir)
    return sorted(p for p in (out_dir / "tokenizer").iterdir() if p.is_file())


def source_architecture(first_gguf: Path) -> str | None:
    """`general.architecture` from the first shard's header."""
    from gguf_reader import GGUFFile
    return GGUFFile(first_gguf).metadata.get("general.architecture")


def source_tensors(model: S.SourceModel):
    """(kv, [(name, shard path, absolute offset, size, TensorInfo)]) over every shard, expert tensors excluded."""
    kv, tensors = {}, []
    for p, g in zip(model.paths, model.files):
        for k, v in g.metadata.items():
            kv.setdefault(k, json_safe(v))
    for name, (g, t, p) in model.where.items():
        if S.is_expert(name):
            continue
        a, n = g.data_start + t.offset, t.expected_bytes()
        tensors.append((name, p, a, n, t))
    order = {p: i for i, p in enumerate(model.paths)}
    tensors.sort(key=lambda x: (order[x[1]], x[2]))      # sequential reads per shard
    return kv, tensors


# ------------------------------------------------------------------ the conversion
class DryWriter:
    """ModelWriter's interface without writing: sections get the offsets and sizes a real build would give them."""

    def __init__(self):
        self.pos = 64 << 10
        self.entries: list[tuple[str, int, int, bytes]] = []

    def _start(self, name):
        if any(e[0] == name for e in self.entries):
            raise ValueError(f"duplicate section: {name}")
        self.pos = (self.pos + SECTION_ALIGN - 1) // SECTION_ALIGN * SECTION_ALIGN
        return self.pos

    def add_size(self, name, size):
        off = self._start(name)
        self.pos = off + size
        self.entries.append((name, off, size, b""))
        return size

    def add_bytes(self, name, data):
        self.add_size(name, len(data))

    def add_file(self, name, src, offset=0, size=None):
        self.add_size(name, os.path.getsize(src) - offset if size is None else size)

    def add_chunks(self, name, chunks):
        return self.add_size(name, sum(len(b) for b in chunks))

    def add_parts(self, name, parts, align=TENSOR_ALIGN):
        pos, offsets = 0, []
        for part in parts:
            pos += (-pos) % align
            offsets.append(pos)
            pos += len(part) if isinstance(part, (bytes, bytearray)) else part.size if isinstance(part, Stream) else part[2]
        self.add_size(name, pos)
        return offsets

    def close(self):
        pass


class Job:
    def __init__(self, writer: ModelWriter):
        self.w = writer
        self.rows: list[tuple[str, int]] = []
        self.t0 = time.time()
        self.dry = isinstance(writer, DryWriter)
        self.index: dict[str, bytes] = {}        # a dry run's dense indexes: the hc8 section's size comes from them

    def _report(self, name, nbytes, secs):
        mbs = nbytes / (1 << 20) / secs if secs > 0 else float("inf")
        print(f"  {name:<44} {nbytes / (1 << 30):9.3f} GiB {mbs:9.0f} MB/s", flush=True)
        self.rows.append((name, nbytes))

    def bytes(self, name, data: bytes):
        t = time.time()
        self.w.add_bytes(name, data)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            self.index[name] = data
        self._report(name, len(data), time.time() - t)

    def file(self, name, src, offset=0, size=None):
        t = time.time()
        self.w.add_file(name, str(src), offset, size)
        if self.dry and name in ("dense.index", "mtp/dense.index"):
            with open(src, "rb") as f:
                f.seek(offset)
                self.index[name] = f.read() if size is None else f.read(size)
        self._report(name, self.w.entries[-1][2], time.time() - t)

    def chunks(self, name, chunks, size=None):
        t = time.time()
        n = self.w.add_size(name, size) if size is not None and self.dry else self.w.add_chunks(name, chunks)
        self._report(name, n, time.time() - t)

    def hc8(self):
        """The `hc8` section, from the `dense` and `mtp/dense` sections already written."""
        t = time.time()
        if self.dry:
            try:
                n = self.w.add_size("hc8", H.size(self.index["dense.index"], self.index.get("mtp/dense.index")))
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
            self._report("hc8", n, time.time() - t)
            return
        self.w.f.flush()
        at = {e[0]: (e[1], e[2]) for e in self.w.entries}
        with open(self.w.path, "rb") as f:
            def read(name, off, size):
                f.seek(at[name][0] + off)
                return f.read(size)
            whole = lambda n: read(n, 0, at[n][1]) if n in at else None
            try:
                data = H.section(read, whole("dense.index"), whole("mtp/dense.index"))
            except H.Hc8Error as e:
                raise S.ConvertError(f"hc8: {e}")
        self.w.add_bytes("hc8", data)
        self._report("hc8", len(data), time.time() - t)


def source_paths(given) -> list[Path]:
    paths = [Path(p) for p in given]
    for p in paths:
        if not p.is_file():
            die(f"missing input: {p}")
    return S.expand_shards(paths[0]) if len(paths) == 1 else paths


def convert(a) -> None:
    out = Path(a.out)
    partial = Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    base = None
    dry = getattr(a, "dry_run", False)
    try:
        paths = source_paths(a.gguf)
    except S.ConvertError as e:
        die(str(e))
    arch = A.for_architecture(source_architecture(paths[0]))
    vision = not a.no_vision
    if a.sections_from:
        base = ModelFile(a.sections_from) if Path(a.sections_from).is_file() else die(f"missing input: {a.sections_from}")
        if a.mtp_source or a.mtp_dense or a.draft_vocab or a.mmproj or a.no_vision:
            die("--sections-from supplies the drafter and vision sections; do not combine it with "
                "--mtp-source, --mtp-dense, --draft-vocab, --mmproj or --no-vision")
        base_meta = json.loads(base.read("meta"))
    mmproj = Path(a.mmproj) if a.mmproj else None
    side = [Path(x) for x in (a.draft_vocab, a.mtp_dense) if x]
    if vision and base is None:
        side.append(mmproj if mmproj else Path("<--mmproj>"))
    for p in side:
        if not p.is_file():
            die(f"missing input: {p}")
    if a.draft_vocab and not a.mtp_source:
        die("--draft-vocab needs --mtp-source")
    if a.mtp_dense and not a.mtp_source:
        die("--mtp-dense needs --mtp-source")

    err = None
    try:
        print("reading the source GGUFs ...", flush=True)
        model = S.SourceModel(paths)
        kv, tensors = source_tensors(model)
        for k, v in arch.sampling_kv.items():
            kv.setdefault(k, v)
        dense = S.Dense(model, a.compat_bf16, arch)
        experts = S.Experts(model)
        mtp = S.Mtp(a.mtp_source, a.mtp_dense) if a.mtp_source else None
        n_vocab = len(kv.get("tokenizer.ggml.tokens") or []) or None
        draft_vocab = S.draft_vocab_bytes(a.draft_vocab, n_vocab) if a.draft_vocab else None
        if base is not None:
            if base_meta.get("gguf_kv", {}).get("tokenizer.ggml.tokens") != kv.get("tokenizer.ggml.tokens"):
                die(f"{a.sections_from}s vocabulary differs from the GGUFs; its drafter and vision sections would not fit")
    except S.ConvertError as e:
        err = str(e)
    if err is not None:
        # Drop every view of the source files so they are unmapped (and deletable) before the process exits.
        model = dense = experts = mtp = None
        gc.collect()
        die(err)

    vision_extra = []
    if vision and base is None:
        fn = load_vision_helper()
        if fn is None:
            print("note: pack_vision.py (vision_sections) not found; only vision/mmproj is written")
        else:
            vision_extra = list(fn(str(mmproj), [str(p) for p in model.paths]))

    if out.parent and not out.parent.exists():
        die(f"{out.parent} does not exist")
    if partial.exists():
        partial.unlink()
    w = DryWriter() if dry else ModelWriter(str(partial))
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp:
            print("planning sections:" if dry else "writing sections:", flush=True)
            for p in export_tokenizer(model.paths[0], Path(tmp)):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            job.chunks("experts", experts.chunks(), experts.total)
            job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            offs = w.add_parts("gguf", [(src, off, size) for _, src, off, size, _ in tensors], TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tensor_offsets = dict(zip((x[0] for x in tensors), offs))
            copied = []
            if base is not None:
                for name in base.names():
                    if name != "vision/text_vocab" and name.startswith(("mtp/", "vision/")):
                        off, size = base.section(name)
                        job.file(name, a.sections_from, off, size)
                        if not dry and w.entries[-1][3] != base.sections[name][2]:
                            die(f"section {name}: the copy's SHA-256 differs from {a.sections_from}'s")
                        copied.append(name)
                if "vision/text_vocab" in base.sections:
                    import pack_vision
                    for p in model.paths:
                        data = pack_vision.vocab_only_gguf(str(p))
                        if data is not None:
                            job.bytes("vision/text_vocab", data)
                            break
                    else:
                        die("none of the source GGUF files carries the tokenizer metadata the vision sidecar needs")
            if mtp is not None:
                job.chunks("mtp/dense", mtp.dense_chunks())
                job.bytes("mtp/dense.index", mtp.dense_index())
                if dry:
                    job.chunks("mtp/experts", iter(()), mtp.expert_bytes)
                else:
                    import multiprocessing
                    workers = max(1, min(getattr(a, "workers", 16), S.MTP_NE))
                    if workers > 1:
                        with multiprocessing.Pool(workers) as pool:
                            job.chunks("mtp/experts", mtp.expert_chunks(pool), mtp.expert_bytes)
                    else:
                        job.chunks("mtp/experts", mtp.expert_chunks(), mtp.expert_bytes)
                if draft_vocab is not None:
                    job.bytes("mtp/draft_vocab", draft_vocab)
            job.hc8()
            written = {e[0] for e in w.entries}
            if vision and base is None:
                job.file("vision/mmproj", mmproj)
                for name, data, src, off, size in vision_extra:
                    if name in written or name == "vision/mmproj":
                        print(f"note: vision section {name} already written, skipped")
                        continue
                    if data is not None:
                        job.bytes(name, data)
                    else:
                        job.file(name, src, off, size)

            sources = [source_record(p) for p in model.paths + ([mmproj] if vision and base is None else [])]
            meta = {
                "format": "basalt", "version": 2, "name": a.name,
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": sources,
                "gguf_kv": kv,
                "tensors": {**{n: {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.shape],
                                   "bytes": nb, "offset": tensor_offsets[n]}
                               for n, _, _, nb, t in tensors}},
                "conversions": {"compat_bf16": a.compat_bf16, "tensors": dense.records},
                "license": arch.license(kv),
                "mtp": base_meta.get("mtp") if base is not None else None if mtp is None else {"source_sha256": mtp.source_sha256(),
                                                  "expert_format": "q2_0", "draft_vocab": draft_vocab is not None,
                                                  "dense": ({"tuning": "self_distilled", "sha256": mtp.tuned_sha256}
                                                            if mtp.tuned else {"tuning": None})},
                "vision": base_meta.get("vision") if base is not None else None if not vision else {"mmproj": "vision/mmproj", "mmproj_bytes": mmproj.stat().st_size,
                                                    "extra": [v[0] for v in vision_extra]},
            }
            if base is not None:
                meta["sections_from"] = {"path": Path(a.sections_from).name, "size": Path(a.sections_from).stat().st_size,
                                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(Path(a.sections_from)),
                                         "copied": copied, "regenerated": ["vision/text_vocab"]}
            job.bytes("meta", json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))
        w.close()
        ok = True
    except S.ConvertError as e:
        err = str(e)
    finally:
        if not ok and not dry:
            try:
                w.f.close()
            except OSError:
                pass
            partial.unlink(missing_ok=True)
    if err is not None:
        model = dense = experts = mtp = job = None
        gc.collect()
        die(err)
    if dry:
        end = w.pos
        print(f"dry run: {'section':<28} {'offset':>16} {'bytes':>16}")
        for name, off, size, _ in w.entries:
            print(f"         {name:<28} {off:>16} {size:>16}")
        print(f"dry run: {len(w.entries)} sections, {end} bytes ({end / (1 << 30):.3f} GiB) -> {out}")
        return
    os.replace(partial, out)
    total = out.stat().st_size
    print(f"done: {len(job.rows)} sections, {total / (1 << 30):.3f} GiB, {time.time() - job.t0:.1f} s -> {out}")


def warn_unofficial():
    msg = ("WARNING: packs converted yourself are significantly slower than the official .basalt files. "
           "Download them from https://huggingface.co/jesdga/Qwen3.8-Flash-Next-Basalt")
    if sys.stderr.isatty():
        msg = f"\033[1;31m{msg}\033[0m"
    print(msg, file=sys.stderr, flush=True)


def from_checkpoint(a) -> None:
    """The language model straight from an NVFP4 safetensors checkpoint (routed experts moved into Basalt's layout,
    every other tensor converted once from BF16, the n-gram table from FP8 or NVFP4, metadata and tokenizer from the
    checkpoint's files); drafter and vision are copied from BASE byte for byte."""
    import multiprocessing
    import checkpoint as C
    import checkpoint_exl3 as X
    out, src = Path(a.out), Path(a.sections_from)
    partial = Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if not src.is_file():
        die(f"missing input: {src}")
    base = ModelFile(str(src))
    base_meta = json.loads(base.read("meta"))
    q6k = not a.dense_q8_0
    try:
        ck = C.Checkpoint(a.checkpoint)
        exl3 = X.is_exl3(ck.config)
        if exl3 and a.dense_q8_0:
            die("--dense-q8-0 does not apply to an EXL3 checkpoint, whose projections stay EXL3")
        dense_src = C.CheckpointDense(ck, q6k, compat_bf16=a.compat_bf16)
        if exl3:
            experts = X.Experts(ck)
            ngram = X.NgramIndex(ck)
            ple = None
            kv = C.model_kv(ck, S.PLE_DIM, None, a.name, ngram=ngram.vectors)
            kv.update(X.provenance(ck))
        else:
            experts = C.CheckpointExperts(ck)
            ple = C.ple_table(ck)
            kv = C.model_kv(ck, S.PLE_DIM, 18 if q6k else 7, a.name)
        dense = S.Dense(dense_src, False)
    except S.ConvertError as e:
        die(str(e))
    old = base.read("experts.layout").decode("utf-8").splitlines()
    m = re.search(r"\(n_expert (\d+)", old[0])
    n_layers = sum(1 for x in old if x.strip() and not x.startswith("#"))
    if not m or int(m.group(1)) != experts.n_expert or n_layers != experts.n_layers:
        die(f"{src} has {n_layers} layers of {m.group(1) if m else '?'} experts, the checkpoint {experts.n_layers} "
            f"of {experts.n_expert}")
    if base_meta.get("gguf_kv", {}).get("tokenizer.ggml.tokens") != kv["tokenizer.ggml.tokens"]:
        die(f"{src}'s vocabulary differs from the checkpoint's; its drafter and vision sections would not fit")
    if partial.exists():
        partial.unlink()
    w = ModelWriter(str(partial))
    job = Job(w)
    ok = False
    try:
        with tempfile.TemporaryDirectory() as tmp, multiprocessing.Pool(a.workers) as pool:
            import tokenizer
            tokenizer.extract_metadata(kv, Path(tmp))
            print("writing sections:", flush=True)
            for p in sorted(q for q in (Path(tmp) / "tokenizer").iterdir() if q.is_file()):
                job.file(f"tokenizer/{p.name}", p)
            job.chunks("dense", dense.chunks())
            job.bytes("dense.index", dense.index_text())
            if exl3:
                job.bytes("experts.layout", experts.layout_text().encode("utf-8"))
                job.bytes("experts.idx", experts.index_text().encode("utf-8"))
                job.bytes("ngram.idx", ngram.text.encode("utf-8"))
            else:
                job.chunks("experts", experts.chunks(pool))
                job.bytes("experts.layout", experts.layout_text())
            t = time.time()
            items = dense_src.gguf_items()
            parts, names = [], []
            for n, info in items:
                names.append(n)
                if info.type_name in ("Q8_0", "Q6_K"):
                    parts.append(Stream(info.expected_bytes(), dense_src.chunks(n, pool)))
                elif info.type_name.startswith("EXL3_") or n in dense_src.extra:
                    parts.append(dense_src.gguf_part(n))
                else:
                    parts.append(dense_src.copy_part(n) or dense_src.bytes(n).tobytes())
            if not exl3:
                parts.append(Stream(ple.nbytes, ple.chunks(pool)))
                names.append("per_layer_token_embd.weight")
            offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
            job._report("gguf", w.entries[-1][2], time.time() - t)
            tensor_offsets = dict(zip(names, offs))
            tuned_sha = None
            for name in base.names():
                if name.startswith(("mtp/", "vision/")):
                    off, size = base.section(name)
                    if name == "mtp/dense" and a.mtp_dense:
                        tuned = Path(a.mtp_dense)
                        if tuned.stat().st_size != size:
                            die(f"{tuned}: {tuned.stat().st_size} bytes, {src}'s mtp/dense is {size}")
                        h = hashlib.sha256()
                        with open(tuned, "rb") as f:
                            for b in iter(lambda: f.read(1 << 24), b""):
                                h.update(b)
                        tuned_sha = h.hexdigest()
                        job.file(name, tuned)
                        continue
                    job.file(name, src, off, size)
            job.hc8()
            for name, _, _, digest in w.entries:
                if name in base.sections and name.startswith(("mtp/", "vision/")) \
                        and not (name == "mtp/dense" and a.mtp_dense) \
                        and digest != base.sections[name][2]:
                    die(f"section {name}: the copy's SHA-256 differs from {src}'s")
            tens = {n: {"type": t.type_name, "type_id": t.type_id, "shape": [int(d) for d in t.ne],
                        "bytes": t.expected_bytes(), "offset": tensor_offsets[n]} for n, t in items}
            if not exl3:
                tens["per_layer_token_embd.weight"] = {"type": "Q8_0", "type_id": 8, "shape": [S.PLE_DIM, ple.rows],
                                                      "bytes": ple.nbytes, "offset": tensor_offsets["per_layer_token_embd.weight"]}
            ck_files = sorted(set(ck.shards) | set(ngram.paths if exl3 else ple.paths))
            meta = {
                "format": "basalt", "version": 2, "name": a.name or base_meta.get("name"),
                "converter": {"tool": "tools/convert/convert.py"},
                "sources": [{"path": p.name, "size": p.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(p)} for p in ck_files],
                "gguf_kv": kv,
                "tensors": tens,
                "conversions": {"compat_bf16": a.compat_bf16, "tensors": list(dense_src.records.values())} if exl3 else
                               {"compat_bf16": False, "tensors": [{"name": "per_layer_token_embd.weight", **ple.conversion}]},
                "license": model_license(kv),
            }
            for k in ("mtp", "vision"):
                meta[k] = base_meta.get(k)
            if tuned_sha:
                meta["mtp"] = {**meta["mtp"], "dense": {"tuning": "self_distilled", "sha256": tuned_sha}}
            used = sorted({t.how for t in dense_src.tensors.values()})
            srcs = list(dense_src.sources.values())
            sections_from = {"path": src.name, "size": src.stat().st_size,
                             "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src),
                             "copied": [n for n in base.names() if n.startswith(("mtp/", "vision/"))]}
            config_sha = hashlib.sha256((ck.dir / "config.json").read_bytes()).hexdigest()
            if exl3:
                meta["checkpoint"] = {**X.describe(ck, experts, ngram, config_sha),
                                      "dense": {"from": {f: srcs.count(f) for f in sorted(set(srcs))},
                                                "transforms": {k: C.METHODS[k] for k in used}},
                                      "sections_from": sections_from}
            else:
                meta["checkpoint"] = {
                    "dir": Path(a.checkpoint).name, "config_sha256": config_sha,
                    "experts": {"format": "nvfp4", "source": "weight (E2M1 pairs), weight_scale (UE4M3 per 16"
                                + (", stored as CSF stream pairs and decoded bit for bit" if experts.csf else "")
                                + "), weight_scale_2 (FP32); input_scale unused",
                                "repack": "codes and scales unchanged, nibbles moved into 64-value blocks",
                                "tail": "fp32 {s_gate, s_up, s_down, 0} per expert"},
                    "dense": {"projections": "Q6_K where rows are whole 256-value blocks, else Q8_0" if q6k else "Q8_0",
                              "q6_k_method": "least-squares 16-value group scales, 8-bit group scales, fp16 super-scale",
                              "q8_0_method": "ggml reference rounding",
                              "from": {f: srcs.count(f) for f in sorted(set(srcs))},
                              "transforms": {k: C.METHODS[k] for k in used}},
                    "sections_from": sections_from}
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


def requant_dense(a) -> None:
    """BASE with its Q8_0 dense projections written as Q6_K; every other section and tensor is copied byte for byte."""
    import multiprocessing
    out, src = Path(a.out), Path(a.requant_dense_q6k)
    partial = Path(str(out) + ".partial")
    if out.exists() and not a.force:
        die(f"{out} exists (use --force to overwrite)")
    if not src.is_file():
        die(f"missing input: {src}")
    if a.checkpoint and not Path(a.checkpoint).is_dir():
        die(f"missing input: {a.checkpoint}")
    base = ModelFile(str(src))
    meta = json.loads(base.read("meta"))
    gguf_off, _ = base.section("gguf")
    tensors = meta["tensors"]
    gguf_tensors = {n: info for n, info in tensors.items() if info.get("section", "gguf") == "gguf"}
    try:
        plan = S.DenseQ6K(gguf_tensors, a.checkpoint)
    except S.ConvertError as e:
        die(str(e))
    if not plan.plan:
        die(f"{src} has no Q8_0 dense projection to requantize")
    order = sorted(gguf_tensors, key=lambda n: gguf_tensors[n]["offset"])
    if partial.exists():
        partial.unlink()
    w = ModelWriter(str(partial))
    job = Job(w)
    ok = False
    try:
        with multiprocessing.Pool(a.workers) as pool:
            for name in base.names():
                if name == "meta":
                    continue
                if name != "gguf":
                    off, size = base.section(name)
                    job.file(name, src, off, size)
                    continue
                t = time.time()
                parts, sizes = [], {}
                for n in order:
                    info = tensors[n]
                    if n in plan.plan:
                        sizes[n] = plan.nbytes(info)
                        parts.append(Stream(sizes[n], plan.chunks(n, info, str(src), gguf_off, pool)))
                    else:
                        sizes[n] = info["bytes"]
                        parts.append((str(src), gguf_off + info["offset"], info["bytes"]))
                offs = w.add_parts("gguf", parts, TENSOR_ALIGN)
                job._report("gguf", w.entries[-1][2], time.time() - t)
            new = {n: dict(tensors[n]) for n in tensors}
            for n, o in zip(order, offs):
                new[n]["offset"] = o
                if n in plan.plan:
                    new[n].update({"type": "Q6_K", "type_id": 14, "bytes": sizes[n]})
            meta["tensors"] = new
            meta["converter"] = {"tool": "tools/convert/convert.py"}
            meta["dense_requant"] = {
                "from": {"path": src.name, "size": src.stat().st_size,
                         "fingerprint_sha256_first_last_64mib_and_size": fingerprint(src)},
                "to": "Q6_K", "source": "checkpoint BF16" if a.checkpoint else "pack Q8_0 values (two roundings)",
                "tensors": sorted(plan.plan), "max_bf16_to_q8_0_steps": plan.worst,
                "method": "least-squares 16-value group scales, 8-bit group scales, fp16 super-scale"}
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
    print(f"done: {len(job.rows)} sections, {len(plan.plan)} tensors to Q6_K, {out.stat().st_size / (1 << 30):.3f} GiB,"
          f" max BF16-to-Q8_0 distance {plan.worst:.3f} steps -> {out}")


def checkpoint_model_type(d: Path) -> str | None:
    """The `model_type` of a checkpoint directory's config.json (None when it has none)."""
    cfg = d / "config.json"
    if not cfg.is_file():
        return None
    return json.loads(cfg.read_text(encoding="utf-8")).get("model_type")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sections-from", metavar="PACK.basalt",
                    help="with --checkpoint or --gguf: the drafter and vision projector come from this .basalt; everything "
                         "else from the checkpoint or the GGUF")
    ap.add_argument("--gguf", action="append", metavar="FILE",
                    help="the model's GGUF: shard 1 of a split model (the others are found beside it), or repeat per shard")
    ap.add_argument("--mmproj", help="vision projector GGUF (required unless --no-vision)")
    ap.add_argument("--verify", metavar="PACK.basalt", help="read PACK back against its source --gguf and report; writes nothing")
    ap.add_argument("--out", help="the .basalt file to write")
    ap.add_argument("--mtp-source", metavar="DIR", help="the drafter's BF16 tensors written by tools/convert/mtp_fetch.py fetch")
    ap.add_argument("--mtp-dense", metavar="FILE", help="a tuned (self-distilled) mtp/dense section to embed (needs --mtp-source)")
    ap.add_argument("--draft-vocab", metavar="FILE", help="int32 token ids the draft head may propose (needs --mtp-source)")
    ap.add_argument("--name")
    ap.add_argument("--compat-bf16", action="store_true",
                    help="convert small projections stored in another form to BF16 (rounds)")
    ap.add_argument("--no-vision", action="store_true")
    ap.add_argument("--requant-dense-q6k", metavar="PACK.basalt",
                    help="copy PACK with its Q8_0 dense projections requantized to Q6_K")
    ap.add_argument("--checkpoint", metavar="DIR",
                    help="an NVFP4, FP4-Local or EXL3 safetensors checkpoint: with --sections-from, the language model is read "
                         "from it; with --requant-dense-q6k, the BF16 projections; alone, a whole qwen4_moe pack")
    ap.add_argument("--dense-q8-0", action="store_true",
                    help="with --checkpoint and --sections-from: Q8_0 projections instead of Q6_K")
    ap.add_argument("--workers", type=int, default=16, help="with --checkpoint: converter processes")
    ap.add_argument("--force", action="store_true", help="overwrite --out")
    ap.add_argument("--dry-run", action="store_true",
                    help="with --gguf: print every section's offset and size and write nothing")
    a = ap.parse_args()
    if a.verify:
        if not a.gguf or a.out or a.sections_from or a.checkpoint:
            ap.error("--verify takes --gguf and nothing else")
        import verify_pack
        try:
            ok = verify_pack.verify(a.verify, a.gguf, a.workers)
        except S.ConvertError as e:
            die(str(e))
        sys.exit(0 if ok else 1)
    if not a.out:
        ap.error("--out is required")
    if a.requant_dense_q6k:
        if a.sections_from or a.gguf or a.dense_q8_0 or a.dry_run:
            ap.error("--requant-dense-q6k takes only --checkpoint, --out, --workers and --force")
        requant_dense(a)
        return
    if a.sections_from and a.checkpoint:
        if a.gguf or a.mmproj or a.mtp_source or a.draft_vocab or a.dry_run:
            ap.error("--checkpoint with --sections-from takes only --out, --name, --mtp-dense, --dense-q8-0, "
                     "--workers and --force")
        if not Path(a.checkpoint).is_dir():
            ap.error(f"missing input: {a.checkpoint}")
        if a.mtp_dense and not Path(a.mtp_dense).is_file():
            ap.error(f"missing input: {a.mtp_dense}")
        from_checkpoint(a)
        return
    if a.checkpoint:
        if a.gguf or a.mmproj or a.mtp_source or a.mtp_dense or a.draft_vocab or a.dense_q8_0 or a.dry_run:
            ap.error("--checkpoint without --sections-from takes only --out, --name, --no-vision, --workers and --force")
        if not Path(a.checkpoint).is_dir():
            ap.error(f"missing input: {a.checkpoint}")
        if (Path(a.checkpoint) / "params.json").is_file() and (Path(a.checkpoint) / "tekken.json").is_file():
            import checkpoint_mistral5 as M5   # Mistral's consolidated release (Mistral 5 Nano)
            M5.build(a, Job, fingerprint, die)
            return
        if checkpoint_model_type(Path(a.checkpoint)) != "qwen4_moe":
            ap.error("--checkpoint without --sections-from takes a qwen4_moe checkpoint; an NVFP4 or EXL3 one takes "
                     "--sections-from BASE.basalt (its tokenizer, drafter and vision come from BASE)")
        import checkpoint_qwen4moe as Q4
        Q4.build(a, Job, fingerprint, die)
        return
    if a.dense_q8_0:
        ap.error("--dense-q8-0 needs --checkpoint and --sections-from")
    if not a.gguf:
        ap.error("--gguf is required")
    if not Path(a.gguf[0]).is_file():
        ap.error(f"missing input: {a.gguf[0]}")
    arch = A.for_architecture(source_architecture(Path(a.gguf[0])))
    a.name = a.name or arch.default_name(a.gguf[0], {}, bool(a.sections_from))
    if not a.no_vision and not a.mmproj and not a.sections_from:
        ap.error("--mmproj is required unless --no-vision")
    warn_unofficial()
    convert(a)


if __name__ == "__main__":
    main()
