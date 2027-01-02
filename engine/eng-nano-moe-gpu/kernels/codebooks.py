"""Writes codebooks.cuh: the i-quant codebooks of eng-gpu/kernels with two or three bits a weight.
    python3 codebooks.py GRIDS_CUH WEIGHT_CUH > codebooks.cuh"""
import re
import sys


def table(text, name):
    body = re.search(r"\b" + name + r"\[\d+\] = \{(.*?)\};", text, re.S).group(1)
    return [int(v.rstrip("uUlL"), 0) for v in re.findall(r"0x[0-9a-fA-F]+[uUlL]*|\b\d+[uUlL]*", body)]


def packed(values, width, levels, bits):
    return [sum(levels.index(v >> (8 * i) & 255) << (bits * i) for i in range(width)) for v in values]


grids, weight = open(sys.argv[1]).read(), open(sys.argv[2]).read()
two, three, odd = [8, 25, 43], [4, 12, 20, 28, 36, 44, 52, 62], [1, 3, 5, 7, 9, 11, 13, 15]
print("// Made by codebooks.py from eng-gpu/kernels/{grids.cuh,weight.cuh}; MIT, see eng-gpu/kernels/LICENSE-ggml.")
for name, text, old, size, width, levels, bits in [
    ("IQ2XXS_16", grids, "IQ2XXS", 256, 8, two, 2), ("IQ2XS_16", grids, "IQ2XS", 512, 8, two, 2),
    ("IQ2S_16", grids, "IQ2S", 1024, 8, two, 2), ("IQ3XXS_16", grids, "IQ3XXS", 256, 4, three, 3),
    ("IQ3S_16", weight, "iq3_grid", 512, 4, odd, 3)]:
    values = packed(table(text, old), width, levels, bits)
    assert len(values) == size, (name, len(values))
    print(f"static __device__ const unsigned short {name}[{size}] = {{")
    for i in range(0, size, 16):
        print("    " + " ".join(f"{v}," for v in values[i:i + 16]))
    print("};")
