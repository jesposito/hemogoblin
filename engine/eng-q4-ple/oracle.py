"""Float64 check of block 1 PLE against the fabricated Qwen4Exp dumps only."""

import argparse
from pathlib import Path

import gguf
import numpy as np


def rows(ids, eos, image, factors, sizes, offsets):
    # None marks a continuous embedding. Each window is independent.
    tokens = [int(token) if token is not None else image or eos for token in ids]
    windows = np.full((len(tokens), 3), eos, dtype=np.uint64)
    for t, token in enumerate(tokens):
        windows[t, 0] = token
        for back in (1, 2):
            if t < back or tokens[t - back] == eos:
                break
            windows[t, back] = tokens[t - back]
    terms = windows * np.asarray(factors, dtype=np.uint64)
    hashes = np.bitwise_xor.accumulate(terms, axis=1)[:, 1:]
    return np.repeat(hashes, len(sizes) // 2, axis=1) % np.uint64(sizes) + np.uint64(offsets)


def evaluate(model, ids, hidden):
    def meta(name):
        return model.get_field("qwen4exp." + name).contents()

    tensors = {tensor.name: tensor.data for tensor in model.tensors}
    d = meta("embedding_length")
    streams = meta("hyper_connection.count")
    eps = float(meta("attention.layer_norm_rms_epsilon"))
    assert (d, streams) == (64, 4)
    index = rows(ids, meta("ple.eos_token_id"), meta("ple.image_token_id"),
                 meta("ple.layer_multipliers"), meta("ple.head_vocab_sizes"),
                 meta("ple.head_offsets"))
    emb = tensors["per_layer_token_embd.weight"][index].reshape(len(ids), d).astype(np.float64)

    def weight(name):
        return tensors[f"blk.1.ple_{name}.weight"].astype(np.float64)

    def normalize(x, name):
        rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
        return x / rms * weight("norm_" + name).reshape(streams, d)

    key = normalize((emb @ weight("key").T).reshape(hidden.shape), "key")
    query = normalize(hidden, "query")
    value = emb @ weight("value").T
    score = np.einsum("tsd,tsd->ts", key, query) / np.sqrt(d)
    signed = np.sign(score) * np.sqrt(np.maximum(abs(score), 1e-6))
    gate = 1 / (1 + np.exp(-signed))
    gated = value[:, None, :] * gate[..., None]
    # All time windows at once, padded on the left for an empty sequence.
    padded = np.pad(normalize(gated, "conv"), ((9, 0), (0, 0), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, 10, axis=0)[..., ::3]
    conv = np.einsum("tsdk,sdk->tsd", windows, weight("conv1d").reshape(streams, d, 4))
    activated = conv / (1 + np.exp(-conv))
    return {
        "ple_rows": index,
        "ple_embd": emb,
        "ple_gate-1": gate,
        "ple_gated_value-1": gated,
        "ple_conv_out-1": activated,
        "ple_out-1": hidden + (gated + activated),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--out", type=Path, help="optional float64 prefill output for PLE_NUMPY")
    args = parser.parse_args()
    root = args.root
    ids = [int(x) for x in (root / "tokens.txt").read_text().split()]
    model = gguf.GGUFReader(root / "tiny.gguf")
    for mode in ("plain", "loop2", "loop3"):
        folder = root / mode / "prefill"
        hidden = np.fromfile(folder / "l_last-0.f32", "<f4").astype(np.float64).reshape(len(ids), 4, 64)
        taps = evaluate(model, ids, hidden)
        for name, actual in taps.items():
            if name == "ple_rows":
                expected = np.fromfile(folder / "ple_rows.i32", "<i4")
                np.testing.assert_array_equal(actual.ravel(), expected)
                continue
            expected = np.fromfile(folder / f"{name}.f32", "<f4")
            np.testing.assert_allclose(actual.ravel(), expected, rtol=0, atol=1e-4, equal_nan=False)
            print(mode, name, "max abs", np.max(abs(actual.ravel() - expected)))
        if mode == "plain" and args.out:
            taps["ple_out-1"].astype("<f8").tofile(args.out)


if __name__ == "__main__":
    main()
