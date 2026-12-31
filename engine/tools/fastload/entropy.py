#!/usr/bin/env python3
"""How compressible are quantised weights? And how much do related files share?

Public GGUF files only. Run:
  python3 -I entropy.py entropy FILE.gguf ...
  python3 -I entropy.py dedup A.gguf B.gguf ...
"""
import functools, hashlib, os, subprocess, sys
from collections import defaultdict
import numpy as np

# Needs llama.cpp's gguf-py: set GGUF_PY to its directory, or pip install gguf.
if os.environ.get("GGUF_PY"):
    sys.path.insert(0, os.environ["GGUF_PY"])
from gguf import GGUFReader  # noqa: E402

print = functools.partial(print, flush=True)


CAP = 256 << 20


def h(counts):
    """Order-0 entropy in bits per symbol."""
    p = counts[counts > 0] / counts.sum()
    return float(-(p * np.log2(p)).sum())


def byte_h(a):
    return h(np.bincount(a.reshape(-1), minlength=256))


def nibble_h(a):
    a = a.reshape(-1)
    return h(np.bincount(a & 15, minlength=16) + np.bincount(a >> 4, minlength=16))


def fields(kind, raw):
    """Split a block format into (name, bytes per block, entropy bits per stored bit)."""
    if kind == "Q4_K":  # 144 B: d, dmin f16 | 12 B packed 6-bit scales | 128 B nibbles
        b = raw.reshape(-1, 144)
        return [("f16 d,dmin", 4, byte_h(b[:, :4]) / 8), ("scales", 12, byte_h(b[:, 4:16]) / 8),
                ("4-bit quants", 128, nibble_h(b[:, 16:]) / 4)]
    if kind == "Q4_0":  # 18 B: d f16 | 16 B nibbles
        b = raw.reshape(-1, 18)
        return [("f16 d", 2, byte_h(b[:, :2]) / 8), ("4-bit quants", 16, nibble_h(b[:, 2:]) / 4)]
    if kind == "Q5_0":  # 22 B: d f16 | 4 B high bits | 16 B nibbles
        b = raw.reshape(-1, 22)
        return [("f16 d", 2, byte_h(b[:, :2]) / 8), ("high bits", 4, byte_h(b[:, 2:6]) / 8),
                ("low nibbles", 16, nibble_h(b[:, 6:]) / 4)]
    if kind == "Q6_K":  # 210 B: 128 B low nibbles | 64 B high 2 bits | 16 B scales | d f16
        b = raw.reshape(-1, 210)
        return [("low nibbles", 128, nibble_h(b[:, :128]) / 4), ("high 2 bits", 64, byte_h(b[:, 128:192]) / 8),
                ("scales", 16, byte_h(b[:, 192:208]) / 8), ("f16 d", 2, byte_h(b[:, 208:]) / 8)]
    if kind == "Q8_0":  # 34 B: d f16 | 32 int8
        b = raw.reshape(-1, 34)
        return [("f16 d", 2, byte_h(b[:, :2]) / 8), ("int8 quants", 32, byte_h(b[:, 2:]) / 8)]
    if kind in ("F16", "BF16"):
        b = raw.reshape(-1, 2)
        return [("low byte", 1, byte_h(b[:, 0]) / 8), ("high byte", 1, byte_h(b[:, 1]) / 8)]
    if kind == "F32":
        b = raw.reshape(-1, 4)
        return [(f"byte {i}", 1, byte_h(b[:, i]) / 8) for i in range(4)]
    return [("bytes", 1, byte_h(raw) / 8)]


def squeeze(cmd, data):
    return len(subprocess.run(cmd, input=data, capture_output=True, check=True).stdout) / len(data)


def entropy(path):
    r = GGUFReader(path)
    by = defaultdict(list)
    size = defaultdict(int)
    for t in r.tensors:
        k = t.tensor_type.name
        size[k] += int(t.n_bytes)
        if sum(a.size for a in by[k]) < CAP:  # analyse at most CAP bytes per type to stay light
            by[k].append(np.frombuffer(t.data, dtype=np.uint8))
    total = sum(size.values())
    print(f"\n{os.path.basename(path)}: {total / 2**20:.0f} MiB of tensor data")
    ideal_total = 0.0
    for kind, parts in sorted(by.items(), key=lambda kv: -size[kv[0]]):
        raw = np.concatenate(parts)
        fs = fields(kind, raw)
        per = sum(n for _, n, _ in fs)
        ideal = sum(n * e for _, n, e in fs) / per
        ideal_total += ideal * size[kind]
        sample = raw[: 32 << 20].tobytes()  # cap the compressor input
        z3 = squeeze(["zstd", "-3", "-c", "-q", "-T1"], sample)
        z19 = squeeze(["zstd", "-19", "-c", "-q", "-T1"], sample[: 8 << 20])
        xz = squeeze(["xz", "-6", "-c", "-T1"], sample[: 8 << 20])
        print(f"  {kind:6s} {size[kind] / 2**20:8.1f} MiB ({100 * size[kind] / total:4.1f}%)"
              f"  whole-byte H {byte_h(raw):.3f} b/B  per-field ideal {ideal:.3f}"
              f"  zstd-3 {z3:.3f}  zstd-19 {z19:.3f}  xz-6 {xz:.3f}")
        for name, n, e in fs:
            print(f"         {name:14s} {100 * n / per:5.1f}% of block, entropy {e:.3f} of stored bits")
    print(f"  whole file: per-field order-0 ideal = {ideal_total / total:.3f} of original size")


def dedup(paths):
    seen = {}
    for p in paths:
        r = GGUFReader(p)
        mine = {}
        for t in r.tensors:
            mine[hashlib.sha1(np.frombuffer(t.data, dtype=np.uint8)).digest()] = (t.name, int(t.n_bytes), t.tensor_type.name)
        total = sum(v[1] for v in mine.values())
        print(f"\n{os.path.basename(p)}: {len(mine)} distinct tensors, {total / 2**20:.0f} MiB")
        for q, other in seen.items():
            common = [v for k, v in mine.items() if k in other]
            nb = sum(v[1] for v in common)
            kinds = defaultdict(int)
            for v in common:
                kinds[v[2]] += v[1]
            print(f"  shares {len(common)} tensors, {nb / 2**20:.1f} MiB ({100 * nb / total:.1f}%) with {os.path.basename(q)}"
                  f"  {dict((k, round(v / 2**20, 1)) for k, v in kinds.items())}")
        seen[p] = mine


if sys.argv[1] == "entropy":
    for f in sys.argv[2:]:
        entropy(f)
else:
    dedup(sys.argv[2:])
