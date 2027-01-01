"""Tiny made-up Dory 2 files in F32. usage: generate.py GGUF_PY OUTDIR
Every kind of layer sits before, in and after the loop. Two value heads share a key, and a value has
another width than a key. loops1 to loops4 differ only in the loop count they ask for, so the tests keep loops2 alone."""
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
OUT = Path(sys.argv[2])
import numpy as np
import gguf

VOCAB, D, FF, COND, RANK, HEADS, KV, HEAD = 260, 40, 72, 12, 6, 6, 2, 8
KEY_HEADS, VALUE_HEADS, KEY, VALUE, STEPS, TAPS = 2, 4, 16, 12, 3, 4
PARTS = 'M-*-', '*-M-', 'M-*-'


def make(name, seed, loops, mode='last_loop', extras=True):
    rng = np.random.default_rng(seed)
    w = gguf.GGUFWriter(OUT / (name + '.gguf'), 'dory2')
    w.add_name('Synthetic Dory 2 ' + name)
    plain = [*range(33, 127), *range(161, 173), *range(174, 256)]
    spare = iter(range(256, 512))
    w.add_tokenizer_model('gpt2')
    w.add_tokenizer_pre('gpt-2')
    w.add_token_list([chr(b if b in plain else next(spare)) for b in range(256)] + ['<bos>', '<eos>', '<|start|>', '<|eot|>'])
    w.add_token_types([1] * 256 + [3] * 4)
    w.add_token_merges(['a b'])
    w.add_eos_token_id(257)
    pattern = ''.join(PARTS)
    for key, value in {'context_length': 512, 'embedding_length': D, 'block_count': len(pattern), 'feed_forward_length': FF,
                       'attention.head_count': HEADS, 'attention.head_count_kv': KV, 'attention.key_length': HEAD, 'attention.value_length': HEAD,
                       'input_layer_count': len(PARTS[0]), 'recurrent_layer_count': len(PARTS[1]), 'output_layer_count': len(PARTS[2]),
                       'num_loops': loops, 'loop_conditioning.hidden_size': COND, 'loop_conditioning.max_loops': 4,
                       'loop_adapter_rank': RANK if extras else 0, 'ssm.conv_kernel': TAPS, 'ssm.inner_size': VALUE_HEADS * VALUE,
                       'ssm.state_size': KEY, 'ssm.time_step_rank': VALUE_HEADS, 'ssm.group_count': KEY_HEADS, 'ssm.householder_count': STEPS}.items():
        w.add_uint32('dory2.' + key, value)
    w.add_float32('dory2.attention.layer_norm_rms_epsilon', 1e-5)
    w.add_string('dory2.layer_pattern', pattern)
    w.add_string('dory2.recurrent_kv_cache_mode', mode)
    w.add_bool('dory2.loop_input_mixing', extras)

    def vector(key, n, low=.5, high=1.25):
        w.add_tensor(key, rng.uniform(low, high, n).astype('<f4'))

    def matrix(key, rows, cols, by=1.2):
        w.add_tensor(key + '.weight', rng.normal(0, by / np.sqrt(cols), (rows, cols)).astype('<f4'))

    def linear(key, rows, cols, by=1.2):
        matrix(key, rows, cols, by)
        w.add_tensor(key + '.bias', rng.normal(0, .2, rows).astype('<f4'))

    matrix('token_embd', VOCAB, D)
    vector('output_norm.weight', D)
    if extras:
        matrix('output', VOCAB, D)
        # Any product may carry a scale for the whole tensor, as the NVFP4 ones do.
        vector('output.scale', 1)
    linear('loop_cond_up', COND, 2 * COND)
    linear('loop_cond_down', COND, COND)
    for key in 'loop_entry_gamma', 'loop_entry_beta', 'loop_exit_gate':
        linear(key, D, COND, .5)
    if extras:
        linear('loop_input_mix', D, COND, .5)
    linear('state_update', D, D)
    vector('loop_entry_norm.weight', D)
    vector('state_alpha.weight', D, -.5, 1.)
    keys, values = KEY_HEADS * KEY, VALUE_HEADS * VALUE
    for i, kind in enumerate(pattern):
        p = f'blk.{i}.'
        vector(p + 'attn_norm.weight', D)
        if i >= len(PARTS[0]):
            for key in 'loop_gamma', 'loop_beta', 'loop_gate':
                linear(p + key, D, COND, .5)
            if extras:
                linear(p + 'loop_adapter_gate', RANK, COND)
                matrix(p + 'loop_adapter_up', D, RANK)
                matrix(p + 'loop_adapter_down', RANK, D)
        if kind == '-':
            shapes = ('ffn_up', FF, D), ('ffn_down', D, FF)
        elif kind == '*':
            shapes = ('attn_q', HEADS * HEAD, D), ('attn_k', KV * HEAD, D), ('attn_v', KV * HEAD, D), ('attn_output', D, HEADS * HEAD)
        else:
            shapes = (('attn_q', keys, D), ('attn_k', STEPS * keys, D), ('attn_v', STEPS * values, D), ('attn_gate', values, D),
                      ('ssm_alpha', VALUE_HEADS, D), ('ssm_beta', STEPS * VALUE_HEADS, D), ('ssm_out', D, values))
            vector(p + 'ssm_a', VALUE_HEADS, -1.5, -.1)
            vector(p + 'ssm_dt.bias', VALUE_HEADS, -3., 0.)
            matrix(p + 'ssm_conv1d', STEPS * values + (STEPS + 1) * keys, TAPS, 2.)
            vector(p + 'ssm_norm.weight', values)
            if extras:
                vector(p + 'attn_k.scale', 1)
        for key, rows, cols in shapes:
            matrix(p + key, rows, cols)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


for n in 1, 2, 3, 4:
    make(f'loops{n}', 701, n)
make('per_loop', 702, 3, 'per_loop')
make('plain', 703, 2, extras=False)
