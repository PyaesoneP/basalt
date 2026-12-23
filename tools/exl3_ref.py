"""tools/exl3_ref.py - a numpy reference for EXL3 (exllamav3, MIT, turboderp) weights. Slow and plain on purpose.

The format, as the engine's kernels read it (include/basalt/kernels/vendor/exl3/exl3.hpp):

  trellis  int16 [k/16][n/16][16 K]: each 16x16 tile is a tail-biting trellis of 256 steps, read MSB-first from its
           8 K uint32 words (little-endian pairs of the int16s).  Step p's state is the 16-bit window that ends at
           bit end(p), modulo the tile's 256 K bits:
             integer K:          end(p) = (p + 1) K
             half-integer K:     end(p) = (p + 1) KA + (p + 1) // 2   (K = KA + 1/2: odd steps carry one more bit;
                                 exllamav3 v1.6.6 quant/frac.cu with MASK 0xAAAA, quant/exl3_dq.cuh)
           mul1 codebook: fp16(1024 + bytesum(state * 0x83DCD12D)) * fp16(0x1eee) + fp16(0xc931), one FP16 FMA.
           Step p sits at tile row (p/8 % 4) * 2 + (p & 1) + 8 (p/2 & 1), column p/32 + 8 (p/4 & 1).  The tile row
           is the input index (k), the column the output index (n).
  suh, svh FP16 [k], [n].
  y = H(H(x * suh) W') * svh, H the 128-point Sylvester Hadamard over sqrt(128) on each 128 consecutive values.

So the plain weight is W = diag(suh) Hk W' Hn diag(svh) (k x n, y = x W).

    python tools/exl3_ref.py selftest
    python tools/exl3_ref.py fixtures <dir>          matrices for the kernel parity tests
    python tools/exl3_ref.py ngram-rows <pack>       <pack>.rows for tests/exl3/exl3_ngram_test.cpp
"""
from __future__ import annotations

import json
import pathlib
import struct
import sys

import numpy as np

MUL1 = 0x83DCD12D


# --------------------------------------------------------------------------- codebook
def _fp16_fma(a: np.ndarray, b: float, c: float) -> np.ndarray:
    """fp16(a * b + c) with one rounding (the product of two fp16 values is exact in float64)."""
    return (a.astype(np.float64) * b + c).astype(np.float16)


def mul1_table() -> np.ndarray:
    """All 65536 mul1 values as float16."""
    s = np.arange(65536, dtype=np.uint64)
    prod = (s * np.uint64(MUL1)) & np.uint64(0xFFFFFFFF)
    bsum = (prod & 255) + ((prod >> 8) & 255) + ((prod >> 16) & 255) + ((prod >> 24) & 255)
    h = (1024 + bsum).astype(np.float16)          # 1024..2044: exact in fp16
    k_inv = float(np.array([0x1EEE], np.uint16).view(np.float16)[0])
    k_bias = float(np.array([0xC931], np.uint16).view(np.float16)[0])
    return _fp16_fma(h, k_inv, k_bias)


_TABLE: np.ndarray | None = None


def table() -> np.ndarray:
    global _TABLE
    if _TABLE is None:
        _TABLE = mul1_table()
    return _TABLE


# --------------------------------------------------------------------------- bit layout
def k2_of(trellis_last_dim: int) -> int:
    """K2 = 2 K from the trellis's last dimension (16 K int16 per tile)."""
    if trellis_last_dim % 8:
        raise ValueError("trellis last dim %d is not 16 K for a half-integer K" % trellis_last_dim)
    return trellis_last_dim // 8


def step_ends(k2: int) -> np.ndarray:
    """end(p) for p = 0..255, in bits."""
    p1 = np.arange(1, 257, dtype=np.int64)
    if k2 % 2 == 0:
        return p1 * (k2 // 2)
    return p1 * (k2 // 2) + p1 // 2


def tile_pos() -> tuple[np.ndarray, np.ndarray]:
    """(row, col) inside the 16x16 tile of each step p."""
    p = np.arange(256)
    row = (p // 8 % 4) * 2 + (p & 1) + 8 * ((p // 2) & 1)
    col = p // 32 + 8 * ((p // 4) & 1)
    return row, col


def tile_bits(tiles_i16: np.ndarray) -> np.ndarray:
    """[T, 16 K] int16 -> [T, 256 K] uint8 bits, MSB-first over the uint32 words (little-endian int16 pairs)."""
    t = np.ascontiguousarray(tiles_i16).view(np.uint16)
    words = t.reshape(t.shape[0], -1, 2).astype(np.uint32)
    words = words[..., 0] | (words[..., 1] << 16)                    # [T, 8K] uint32
    be = words.astype(">u4").view(np.uint8).reshape(t.shape[0], -1)  # big-endian bytes: MSB first
    return np.unpackbits(be, axis=1)


def tile_words(tiles_i16: np.ndarray) -> np.ndarray:
    """[T, 16 K] int16 -> [T, 8 K] uint32 words (little-endian int16 pairs), the stream read MSB-first."""
    t = np.ascontiguousarray(tiles_i16).view(np.uint16)
    w = t.reshape(t.shape[0], -1, 2).astype(np.uint32)
    return w[..., 0] | (w[..., 1] << 16)


def states(tiles_i16: np.ndarray, k2: int, chunk: int = 8192) -> np.ndarray:
    """[T, 256] uint16 trellis states (vectorized: each 16-bit window read from two words, in tile chunks)."""
    nw = 4 * k2                       # words per tile (256 K bits / 32)
    start = (step_ends(k2) - 16) % (32 * nw)
    wi, o = start >> 5, (start & 31).astype(np.uint64)
    wj = (wi + 1) % nw
    T = tiles_i16.shape[0]
    out = np.empty((T, 256), np.uint16)
    for a in range(0, T, chunk):
        w = tile_words(tiles_i16[a:a + chunk]).astype(np.uint64)
        assert w.shape[1] == nw, (w.shape, k2)
        v = (w[:, wi] << np.uint64(32)) | w[:, wj]
        out[a:a + chunk] = ((v >> (np.uint64(48) - o)) & np.uint64(0xFFFF)).astype(np.uint16)
    return out


def states_brute(tile_i16: np.ndarray, k2: int) -> list[int]:
    """One tile's states, bit by bit with Python ints (the cross-check for states())."""
    u16 = [int(v) & 0xFFFF for v in np.asarray(tile_i16).ravel()]
    words = [u16[2 * i] | (u16[2 * i + 1] << 16) for i in range(len(u16) // 2)]
    L = 32 * len(words)

    def bit(b):
        b %= L
        return (words[b // 32] >> (31 - b % 32)) & 1

    out = []
    for p in range(256):
        if k2 % 2 == 0:
            end = (p + 1) * (k2 // 2)
        else:
            end = (p + 1) * (k2 // 2) + (p + 1) // 2
        s = 0
        for j in range(16):
            s = (s << 1) | bit(end - 16 + j)
        out.append(s)
    return out


# --------------------------------------------------------------------------- decode
def decode_inner(trellis: np.ndarray) -> np.ndarray:
    """trellis int16 [k/16, n/16, 16K] -> W' float16 [k, n] (the decoded values, no scales or rotations)."""
    trellis = np.ascontiguousarray(trellis)
    kt, nt, d = trellis.shape
    k2 = k2_of(d)
    st = states(trellis.reshape(kt * nt, d), k2)          # [T, 256]
    vals = table()[st]                                     # [T, 256] f16
    row, col = tile_pos()
    tiles = np.zeros((kt * nt, 16, 16), np.float16)
    tiles[:, row, col] = vals
    return tiles.reshape(kt, nt, 16, 16).transpose(0, 2, 1, 3).reshape(kt * 16, nt * 16)


def hadamard128() -> np.ndarray:
    i = np.arange(128)
    pc = np.vectorize(lambda v: bin(v).count("1"))(i[:, None] & i[None, :])
    return np.where(pc % 2 == 0, 1.0, -1.0) / np.sqrt(128.0)


def had_blocks(x: np.ndarray, axis: int) -> np.ndarray:
    """H on each 128 consecutive values along `axis` (float64)."""
    H = hadamard128()
    x = np.moveaxis(np.asarray(x, np.float64), axis, -1)
    sh = x.shape
    y = (x.reshape(*sh[:-1], sh[-1] // 128, 128) @ H).reshape(sh)
    return np.moveaxis(y, -1, axis)


def f16(u16: np.ndarray) -> np.ndarray:
    return np.asarray(u16).view(np.float16) if np.asarray(u16).dtype == np.uint16 else np.asarray(u16, np.float16)


def reconstruct(trellis: np.ndarray, suh: np.ndarray, svh: np.ndarray) -> np.ndarray:
    """The plain weight W (float64 [k, n], y = x W)."""
    Wp = decode_inner(trellis).astype(np.float64)
    W = had_blocks(Wp, 0) * f16(suh).astype(np.float64)[:, None]   # diag(suh) Hk W'
    W = had_blocks(W, 1) * f16(svh).astype(np.float64)[None, :]    # ... Hn diag(svh)
    return W


def reconstruct_cols(trellis: np.ndarray, suh, svh, c0: int, c1: int) -> np.ndarray:
    """Columns [c0, c1) of W (multiples of 128), float64 [k, c1 - c0] - the big matrices a slice at a time."""
    assert c0 % 128 == 0 and c1 % 128 == 0
    return reconstruct(trellis[:, c0 // 16:c1 // 16], suh, np.asarray(svh)[c0:c1])


def matvec(x: np.ndarray, trellis, suh, svh) -> np.ndarray:
    """y = H(H(x * suh) W') * svh in float64 (x [..., k])."""
    xr = had_blocks(np.asarray(x, np.float64) * f16(suh).astype(np.float64), -1)
    y = xr @ decode_inner(trellis).astype(np.float64)
    return had_blocks(y, -1) * f16(svh).astype(np.float64)


# --------------------------------------------------------------------------- safetensors
_ST_DT = {"F16": np.float16, "BF16": np.uint16, "F32": np.float32, "I16": np.int16, "I32": np.int32,
          "I64": np.int64, "U8": np.uint8, "I8": np.int8}


class SafeTensors:
    """The tensors of a folder of .safetensors files (index.json or every *.safetensors), read with mmap."""

    def __init__(self, folder):
        self.folder = pathlib.Path(folder)
        self.where: dict[str, tuple[pathlib.Path, dict, int]] = {}
        files = sorted(self.folder.glob("*.safetensors"))
        for f in files:
            with f.open("rb") as fh:
                (n,) = struct.unpack("<Q", fh.read(8))
                hdr = json.loads(fh.read(n))
            hdr.pop("__metadata__", None)
            for name, info in hdr.items():
                self.where[name] = (f, info, 8 + n)
        self._maps: dict[pathlib.Path, np.memmap] = {}

    def __contains__(self, name):
        return name in self.where

    def names(self):
        return self.where.keys()

    def info(self, name):
        return self.where[name][1]

    def file_offset(self, name) -> tuple[pathlib.Path, int, int]:
        """(file, absolute byte offset, bytes) of a tensor's data."""
        f, info, base = self.where[name]
        a, b = info["data_offsets"]
        return f, base + a, b - a

    def array(self, name) -> np.ndarray:
        f, info, base = self.where[name]
        if f not in self._maps:
            self._maps[f] = np.memmap(f, np.uint8, "r")
        a, b = info["data_offsets"]
        raw = self._maps[f][base + a: base + b]
        return np.frombuffer(raw, _ST_DT[info["dtype"]]).reshape(info["shape"])

    def exl3(self, prefix):
        """(trellis, suh, svh, mul1) of one EXL3 linear."""
        mul = int(self.array(prefix + ".mul1").reshape(-1)[0]) & 0xFFFFFFFF if prefix + ".mul1" in self else None
        return (self.array(prefix + ".trellis"), self.array(prefix + ".suh").view(np.uint16),
                self.array(prefix + ".svh").view(np.uint16), mul)


# --------------------------------------------------------------------------- n-gram table (exl3_ngram_trellis v1)
def ngram_rows(packed: np.ndarray, K: int) -> np.ndarray:
    """Packed rings [N, 1 + 10 K] int16 (word 0 the fp16 scale; then the stream: bits [i K, (i + 1) K) are the low K bits
    of position i's state, whose higher bits are the preceding positions' symbols, mod 160) -> values [N, 160] float32
    = decode_mul1(state) * scale (exllamav3 modules/quant/exl3_lib/ngram_codec.py; the per-head bias is the caller's)."""
    packed = np.ascontiguousarray(packed).view(np.uint16)
    words = packed.shape[1] - 1
    dim = words * 16 // K
    scale = packed[:, 0].view(np.float16).astype(np.float32)
    st = packed[:, 1:].astype(np.int64)
    bit = np.arange(dim) * K
    window = st[:, bit >> 4] | (st[:, ((bit >> 4) + 1) % words] << 16)
    sym = (window >> (bit & 15)) & ((1 << K) - 1)
    states = np.zeros_like(sym)
    for j in range((15 + K) // K):
        states |= np.roll(sym, j, axis=1) << (j * K)
    return table()[states & 0xFFFF].astype(np.float32) * scale[:, None]


def write_ngram_rows(pack: str, n: int = 64, seed: int = 7) -> str:
    """`<pack>.rows` for tests/exl3/exl3_ngram_test.cpp: a row id, then its 160 values (ngram_rows plus its head's FP16
    bias), one line per row, for each head's first row, the table's last row and n others at random.  Reads only those
    rows of the pack's ngram section (ngram.idx v2, tools/convert/checkpoint_exl3.py)."""
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from model_file import ModelFile
    m = ModelFile(pack)
    idx = dict(line.split(" ", 1) for line in m.read("ngram.idx").decode().splitlines()[1:] if " " in line)
    K, rows, rb = int(idx["K"]), int(idx["rows"]), int(idx["row_bytes"])
    heads = [int(v) for v in idx["head_offsets"].split()]
    sec_off, _ = m.section(idx["section"].strip())
    dim = (rb - 2) * 8 // K
    with open(pack, "rb") as f:
        f.seek(sec_off + int(idx["bias_offset"]))
        bias = np.frombuffer(f.read(len(heads) * dim * 2), dtype="<f2").astype(np.float32).reshape(len(heads), dim)
        rng = np.random.default_rng(seed)
        ids = sorted(set(heads + [rows - 1] + [int(v) for v in rng.integers(0, rows, n)]))
        out = pack + ".rows"
        with open(out, "w") as o:
            for r in ids:
                f.seek(sec_off + int(idx["table_offset"]) + r * rb)
                v = ngram_rows(np.frombuffer(f.read(rb), dtype="<i2")[None, :], K)[0]
                v = v + bias[max(h for h in range(len(heads)) if heads[h] <= r)]
                o.write("%d %s\n" % (r, " ".join("%.9g" % x for x in v)))
    return out


# --------------------------------------------------------------------------- fixtures
def code_of_k2(k2: int) -> int:
    """The engine's K code (include/basalt/kernels/vendor/exl3/exl3.hpp code_of_k2): K for even K2, 10 + KA for K = KA + 1/2."""
    return k2 // 2 if k2 % 2 == 0 else 10 + k2 // 2


def write_fixture(path, k: int, n: int, k2: int, seed: int, ncol: int = 3) -> None:
    """A random EXL3 matrix (any bits are a valid trellis), ncol activations and the reference y = x W (float64 -> f32):
    int32 k, n, code, ncol; int16 trellis; u16 suh [k]; u16 svh [n]; f32 x [ncol][k]; f32 y [ncol][n];
    f16 bits W' [k][n] (decoded, row-major) for the device's reconstruct_inner."""
    rng = np.random.default_rng(seed)
    tr = rng.integers(-32768, 32768, size=(k // 16, n // 16, 8 * k2), dtype=np.int64).astype(np.int16)
    suh = (rng.choice([-1.0, 1.0], k) * rng.uniform(0.5, 1.5, k)).astype(np.float16).view(np.uint16)
    svh = (rng.choice([-1.0, 1.0], n) * rng.uniform(0.002, 0.02, n)).astype(np.float16).view(np.uint16)
    x = rng.standard_normal((ncol, k)).astype(np.float32)
    y = matvec(x.astype(np.float64), tr, suh, svh).astype(np.float32)
    with open(path, "wb") as f:
        f.write(struct.pack("<4i", k, n, code_of_k2(k2), ncol))
        for a in (tr, suh, svh, x, y, decode_inner(tr).view(np.uint16)):
            f.write(np.ascontiguousarray(a).tobytes())


# --------------------------------------------------------------------------- self test
def selftest() -> int:
    rng = np.random.default_rng(1)
    t = table()
    assert t.dtype == np.float16 and np.isfinite(t.astype(np.float32)).all()
    print("mul1 table: mean %.4f std %.4f" % (t.astype(np.float64).mean(), t.astype(np.float64).std()))
    for k2 in (2, 3, 4, 5, 6, 7, 8, 10, 12, 16):
        tile = rng.integers(-32768, 32768, size=(1, 8 * k2), dtype=np.int64).astype(np.int16)
        a = states(tile, k2)[0].tolist()
        b = states_brute(tile[0], k2)
        assert a == b, "states mismatch at K2=%d" % k2
        e = step_ends(k2)
        assert e[-1] == 128 * k2, (k2, e[-1])       # the ring closes exactly
    H = hadamard128()
    assert np.allclose(H @ H, np.eye(128))
    # a small matrix: reconstruct == matvec
    tr = rng.integers(-32768, 32768, size=(16, 16, 40), dtype=np.int64).astype(np.int16)   # K = 2.5
    suh = (rng.choice([-1, 1], 256) * rng.uniform(0.5, 2, 256)).astype(np.float16).view(np.uint16)
    svh = (rng.choice([-1, 1], 256) * rng.uniform(0.5, 2, 256)).astype(np.float16).view(np.uint16)
    x = rng.standard_normal((3, 256))
    assert np.allclose(x @ reconstruct(tr, suh, svh), matvec(x, tr, suh, svh))
    print("exl3_ref selftest: ok (states brute == vectorized for K2 2..16, ring closes, H orthogonal, W == matvec)")
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        raise SystemExit(selftest())
    if len(sys.argv) > 2 and sys.argv[1] == "fixtures":       # fixtures <dir>: K2 2..8 and 16, k = 512, n = 256
        d = pathlib.Path(sys.argv[2])
        d.mkdir(parents=True, exist_ok=True)
        for k2 in (2, 3, 4, 5, 6, 7, 8, 10, 12, 16):
            write_fixture(d / ("k2_%02d.bin" % k2), 512, 256, k2, seed=100 + k2)
        print("fixtures: wrote %s" % d)
        raise SystemExit(0)
    if len(sys.argv) > 2 and sys.argv[1] == "ngram-rows":     # ngram-rows <pack.basalt>: the n-gram test's reference
        print("ngram-rows: wrote %s" % write_ngram_rows(sys.argv[2]))
        raise SystemExit(0)
    print(__doc__)
