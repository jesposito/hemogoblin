"""Float64 oracle for the two recurrent branches in eng-arch/SPEC.md.

Run with one BLAS thread. Standard output is the checked-in Blood fixture.
"""
import numpy as np


def values(seed, *shape):
    i = np.arange(np.prod(shape), dtype=np.int64)
    return (((3 * i**2 + seed * (i + 1)) % 127 - 63) / 64).reshape(shape)


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def evaluate(qwen4):
    tokens, embed, keys, d = 7, 4, 2, 3
    heads = 4 if qwen4 else 6
    eps = 1e-6
    inner = heads * d
    channels = 2 * keys * d + inner
    x = values(17, tokens, embed)
    proj = values(23, channels + inner, embed)
    rates = values(31, 2 * heads, embed)
    taps = values(11, channels, 4)
    bias = values(7, heads)
    coefficient = -np.abs(values(29, heads))
    norm = values(19, d)
    out = values(43, embed, inner)
    if qwen4:
        raw, z = np.split(x @ proj.T, [channels], axis=1)
        beta, alpha = np.split(x @ rates.T, 2, axis=1)
    else:
        raw = x @ proj[:channels].T
        z = x @ proj[channels:].T
        beta = x @ rates[:heads].T
        alpha = x @ rates[heads:].T

    # Form all causal windows at once, independently of streaming state.
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(raw, ((3, 0), (0, 0))), 4, axis=0
    )
    conv = np.einsum("tck,ck->tc", windows, taps)
    q, k, v = np.split((conv * sigmoid(conv)).reshape(tokens, -1, d),
                       [keys, 2 * keys], axis=1)

    def unit(x):
        length2 = (x * x).sum(axis=-1, keepdims=True)
        length = np.sqrt(length2 + eps) if qwen4 else np.maximum(np.sqrt(length2), eps)
        return np.tile(x / length, (1, heads // keys, 1))

    q, k = unit(q), unit(k)
    keep = np.exp(coefficient * np.logaddexp(0, alpha + bias))
    state = np.zeros((heads, d, d), dtype=np.float64)
    result = []
    for t in range(tokens):
        state *= keep[t, :, None, None]
        predicted = np.einsum("hij,hj->hi", state, k[t])
        delta = sigmoid(beta[t])[:, None] * (v[t] - predicted)
        state += np.einsum("hi,hj->hij", delta, k[t])
        result.append(np.einsum("hij,hj->hi", state, q[t]) / np.sqrt(d))
    o = np.stack(result)
    normalized = norm * o / np.sqrt((o**2).mean(axis=-1, keepdims=True) + eps)
    gate = sigmoid(z) if qwen4 else z * sigmoid(z)
    y = (normalized.reshape(tokens, inner) * gate) @ out.T
    return y, state


def fixture(array):
    rows = array.reshape(-1, array.shape[-1])
    return "[\n" + "".join(
        "            " + ", ".join(f"{value:.12f}" for value in row) + ",\n"
        for row in rows
    ) + "        ]"


if __name__ == "__main__":
    print("// Regenerate with reference.py. Each case checks seven outputs and the final state.")
    print("namespace recurrent")
    for family in ("Qwen4Exp", "Qwen35"):
        output, state = evaluate(family == "Qwen4Exp")
        print(f'\ntest "{family} agrees with the NumPy float64 recurrence" {{')
        print("    provide { std.tasks.PoolTasks } {")
        print(f"        verify_numpy(.{family}, {fixture(output)}, {fixture(state)})?")
        print("    }")
        print("}")
