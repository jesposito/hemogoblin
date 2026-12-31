"""Tiny made-up Qwen2.5 and Qwen3 files. Run in this directory; dump with ../ref-qwen35/dump-file."""
import ctypes as ct
import sys
sys.path.insert(0, "../ref-qwen4/llama.cpp/gguf-py")
import numpy as np
import gguf

Q = gguf.GGMLQuantizationType
lib = ct.CDLL('../ref-qwen4/build/bin/libggml-base.so')
quant = lib.ggml_quantize_chunk
quant.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int64, ct.c_int64, ct.c_int64, ct.c_void_p]
quant.restype = ct.c_size_t
VOCAB = 64

def make(name, arch, seed, d, heads, kv, head, ff, packed, tied):
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(name + '.gguf', arch)
    w.add_name('Synthetic dense ' + arch)
    w.add_tokenizer_model('none')
    w.add_vocab_size(VOCAB)
    w.add_context_length(256)
    w.add_embedding_length(d)
    w.add_block_count(2)
    w.add_feed_forward_length(ff)
    w.add_head_count(heads)
    w.add_head_count_kv(kv)
    if head * heads != d:
        w.add_key_length(head)
        w.add_value_length(head)
    w.add_layer_norm_rms_eps(1e-6)
    w.add_rope_freq_base(1000000.)
    def vector(key, n, bias=False):
        t = rng.normal(0, .3, n) if bias else rng.uniform(.5, 1.25, n)
        w.add_tensor(key + ('.bias' if bias else '.weight'), t.astype('<f4'))
    def matrix(key, rows, cols, kind=Q.Q4_K):
        src = rng.normal(0, .42 / np.sqrt(cols), (rows, cols)).astype('<f4')
        if not packed:
            return w.add_tensor(key + '.weight', src)
        block, size = gguf.GGML_QUANT_SIZES[kind]
        dst = np.empty((rows, cols // block * size), np.uint8)
        assert quant(kind.value, src.ctypes.data, dst.ctypes.data, 0, rows, cols, None) == dst.nbytes
        w.add_tensor(key + '.weight', dst, raw_dtype=kind)
    matrix('token_embd', VOCAB, d, Q.Q8_0)
    vector('output_norm', d)
    if not tied:
        matrix('output', VOCAB, d, Q.Q6_K)
    for i in range(2):
        p = f'blk.{i}.'
        vector(p + 'attn_norm', d)
        for key, n, kind in ('attn_q', heads, Q.Q4_K), ('attn_k', kv, Q.Q4_K), ('attn_v', kv, Q.Q6_K):
            matrix(p + key, n * head, d, kind)
            if arch == 'qwen2':
                vector(p + key, n * head, True)
        if arch == 'qwen3':
            vector(p + 'attn_q_norm', head)
            vector(p + 'attn_k_norm', head)
        matrix(p + 'attn_output', d, heads * head)
        vector(p + 'ffn_norm', d)
        matrix(p + 'ffn_gate', ff, d)
        matrix(p + 'ffn_up', ff, d, Q.Q8_0 if i else Q.Q4_K)
        matrix(p + 'ffn_down', d, ff, Q.Q6_K)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()

make('qwen25', 'qwen2', 251, 16, 4, 2, 4, 32, False, False)
make('qwen3', 'qwen3', 252, 16, 4, 2, 8, 32, False, True)
make('qwen25_packed', 'qwen2', 253, 256, 4, 2, 64, 256, True, True)
make('qwen3_packed', 'qwen3', 254, 256, 4, 2, 128, 256, True, False)
