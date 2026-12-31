"""Copy just architecture and tokenizer key-value entries into a zero-tensor GGUF."""
import struct
import sys
from pathlib import Path

path = sys.argv[1]
sizes = [1, 1, 2, 2, 4, 4, 4, 1, None, None, 8, 8, 8]
parts = []
with open(path, 'rb', buffering=0) as src:
    def read(n):
        if n < 0 or n > 10948108 - src.tell():
            raise ValueError("exceeds known first-shard header")
        data = src.read(n)
        if len(data) != n:
            raise EOFError
        parts.append(data)
        return data

    def integer(size):
        return int.from_bytes(read(size), "little")

    def string():
        return read(integer(8))

    if struct.unpack("<4sIQQ", read(24)) != (b"GGUF", 3, 911, 70):
        raise ValueError("expected the Q3_K_XL first shard")
    selected = []
    for _ in range(70):
        parts.clear()
        name = string().decode()
        type_id = integer(4)
        if type_id == 8:
            value = string()
        elif type_id == 9:
            kind, count = integer(4), integer(8)
            if kind == 8:
                for _ in range(count):
                    string()
            else:
                read(sizes[kind] * count)
            value = f"array[{count}] kind {kind}"
        else:
            value = integer(sizes[type_id])
        if name.startswith('tokenizer.') or name == 'general.architecture':
            selected.append(b''.join(parts))
            if name == 'tokenizer.chat_template':
                Path('template.jinja').write_bytes(value)
                value = f'{len(value)} bytes'
            print(name, value)
    if src.tell() != 10948108:
        raise ValueError("unexpected metadata length")
    print('metadata end, exclusive', src.tell())
data = struct.pack('<4sIQQ', b'GGUF', 3, 0, len(selected)) + b''.join(selected)
Path('vocab.gguf').write_bytes(data + bytes(-len(data) % 32))
