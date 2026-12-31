# Rewrites a GGUF file with every quantised tensor expanded and stored as F16, so the engine and
# llama.cpp read the same plain weights: to_f16.py IN.gguf OUT.gguf
import sys
import numpy as np
import gguf
from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType as T, GGUFValueType as V
r = GGUFReader(sys.argv[1])
arch = r.fields["general.architecture"].contents()
w = GGUFWriter(sys.argv[2], arch)
for name, f in r.fields.items():
    if name.startswith("GGUF.") or name in ("general.architecture", "general.file_type"):
        continue
    kind = f.types[0]
    w.add_key_value(name, f.contents(), kind, sub_type=f.types[-1] if kind == V.ARRAY else None)
w.add_file_type(gguf.LlamaFileType.MOSTLY_F16)
for t in r.tensors:
    if t.tensor_type in (T.F32, T.F16):
        w.add_tensor(t.name, np.array(t.data), raw_dtype=t.tensor_type)
        continue
    x = gguf.quants.dequantize(t.data, t.tensor_type).astype(np.float16)
    w.add_tensor(t.name, x, raw_dtype=T.F16)
w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
