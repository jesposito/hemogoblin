"""Reproduce the gguf-py reference hashes for iq_tests.blood, using gguf-py 4066b9d."""
import struct
import hashlib
import numpy as np
import gguf

for kind in [16, 17, 18, 20, 21, 22, 23, 30]:
    t = gguf.GGMLQuantizationType(kind)
    n, size = gguf.GGML_QUANT_SIZES[t]
    count = 67 if kind == 30 else 8
    data = bytearray()
    for i in range(8 * count):
        block = bytearray((j * 73 + i * 31 + 41) % 256 for j in range(size))
        if kind == 30:
            bits = (0x3e01 + (71 * i) % 640) | ((i % 2) << 15)
        else:
            bits = (0x2043 + 7 * i) | ((i % 2) << 15)
        struct.pack_into('<H', block, 0, bits)
        if kind == 21:
            for j in range(64):
                block[2+j] = (64*i+j) % 256
            for j in range(8):
                block[66+j] = (255 * ((i//4) % 2) if i < 8 else (19*i+31*j) % 256)
        if kind == 23:
            for j in range(4):
                block[4+j] = (i*8+2*j) % 16 + 16*((i*8+2*j+1) % 16)
            struct.pack_into('<H', block, 2, ((i//2 % 4)*0x5555 if i < 8 else (i*5311) % 65536))
        data.extend(block)
    rows = np.frombuffer(data, dtype=np.uint8).reshape(8,-1)
    a = gguf.dequantize(rows, t)
    assert a.shape == (8, count*n)
    print(t.name, a.shape, hashlib.sha256(a.astype('<f4').tobytes()).hexdigest())
