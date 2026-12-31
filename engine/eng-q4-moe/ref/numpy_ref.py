"""A float64 second opinion on q4moe, written from eng-arch/SPEC.md alone ('Hyper-connections and
the output', 'Mixture of experts and NextN'). Prints numpy_tests.blood:

    python3 ref/numpy_ref.py > numpy_tests.blood
"""
import numpy as np

D, HC, RANK, EXPERTS, USED, FF, SHARED_FF, VOCAB = 8, 4, 5, 12, 4, 3, 5, 7
rng = np.random.default_rng(20261231)


def weights(*shape, scale=1.0):
    return (rng.standard_normal(shape) * scale).astype(np.float32)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def mix(x, norm, down, up):
    """SPEC steps 1-3. x and norm are [HC, D]; returns the branch input and the logits J."""
    streams = x.astype(np.float64)
    r = np.sqrt((streams ** 2).mean(axis=1, keepdims=True) + 1e-6)
    u = (norm.astype(np.float64) * streams / r).reshape(-1)
    proj = down.astype(np.float64) @ u / HC
    low, j = proj[:up.shape[1]], proj[up.shape[1]:]
    g = up.astype(np.float64) @ silu(low)
    return (u * sigmoid(g)).reshape(HC, D).mean(axis=0), j


def inject(x, branch, j):
    return x + 2.0 * sigmoid(j)[:, None] * branch[None, :]


def moe(x, m):
    logits = m["router"].astype(np.float64) @ x
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(-p, kind="stable")[:USED]
    share = p[top] / max(p[top].sum(), 6.103515625e-5)
    out = np.zeros(D)
    for e, w in zip(top, share):
        gate, up, down = (m[k][e].astype(np.float64) for k in ("gate", "up", "down"))
        out += w * (down @ (silu(gate @ x) * (up @ x)))
    sg, su, sd = (m[k].astype(np.float64) for k in ("shared_gate", "shared_up", "shared_down"))
    out += sigmoid(m["shared_router"].astype(np.float64) @ x) * (sd @ (silu(sg @ x) * (su @ x)))
    return out, sorted(int(e) for e in top), share


def lit(a):
    return "[" + ", ".join(repr(float(v)) for v in np.asarray(a, dtype=np.float32).reshape(-1)) + "]"


def mixer():
    return dict(norm=1 + weights(HC, D, scale=0.3), down=weights(RANK + HC, HC * D, scale=0.5), up=weights(HC * D, RANK, scale=0.7))


attn, ffn = mixer(), mixer()
head = dict(norm=1 + weights(HC, D, scale=0.3), down=weights(RANK, HC * D, scale=0.5), up=weights(HC * D, RANK, scale=0.7))
m = dict(router=weights(EXPERTS, D, scale=1.5), gate=weights(EXPERTS, FF, D), up=weights(EXPERTS, FF, D),
         down=weights(EXPERTS, D, FF), shared_router=weights(D), shared_gate=weights(SHARED_FF, D),
         shared_up=weights(SHARED_FF, D), shared_down=weights(D, SHARED_FF))
output = weights(VOCAB, D)

print("// Written by ref/numpy_ref.py; do not edit by hand.")
print("namespace q4moe")
print()
print('test "one block and the head agree with the float64 numpy reference for three tokens" {')
print("    provide { std.tasks.PoolTasks } {")
for name, w in (("attn", attn), ("ffn", ffn), ("top", head)):
    for k in ("norm", "down", "up"):
        print(f"        let {name}_{k}: Vec<f32> = {lit(w[k])}")
for k, w in m.items():
    print(f"        let {k}: Vec<f32> = {lit(w)}")
print(f"        let output: Vec<f32> = {lit(output)}")
print(f"        let attn = Mixer {{ norm: attn_norm, down: forward.Dense {{ w: attn_down, inputs: {HC * D} }}, up: forward.Dense {{ w: attn_up, inputs: {RANK} }} }}")
print(f"        let ffn = Mixer {{ norm: ffn_norm, down: forward.Dense {{ w: ffn_down, inputs: {HC * D} }}, up: forward.Dense {{ w: ffn_up, inputs: {RANK} }} }}")
print(f"        let top = Mixer {{ norm: top_norm, down: forward.Dense {{ w: top_down, inputs: {HC * D} }}, up: forward.Dense {{ w: top_up, inputs: {RANK} }} }}")
print(f"        let experts = Moe {{ router: forward.Dense {{ w: router, inputs: {D} }}, gate: forward.Dense {{ w: gate, inputs: {D} }}, up: forward.Dense {{ w: up, inputs: {D} }}, down: forward.Dense {{ w: down, inputs: {FF} }},")
print(f"            shared_router, shared_gate: forward.Dense {{ w: shared_gate, inputs: {D} }}, shared_up: forward.Dense {{ w: shared_up, inputs: {D} }}, shared_down: forward.Dense {{ w: shared_down, inputs: {SHARED_FF} }} }}")
print("        let s = Scratch.new()")
routes = set()
for t in range(3):
    x = weights(HC, D, scale=1.0 + t)
    branch = weights(D)
    a, ja = mix(x, attn["norm"], attn["down"], attn["up"])
    x1 = inject(x.astype(np.float64), branch.astype(np.float64), ja)
    x1 = x1.astype(np.float32)
    f, jf = mix(x1, ffn["norm"], ffn["down"], ffn["up"])
    f32 = f.astype(np.float32)
    y, ids, share = moe(f32.astype(np.float64), m)
    x2 = inject(x1.astype(np.float64), y, jf).astype(np.float32)
    h, _ = mix(x2, head["norm"], head["down"], head["up"])
    logits = output.astype(np.float64) @ h
    routes.add(tuple(ids))
    print(f"        // Token {t}.")
    print(f"        let x: Vec<f32> = {lit(x)}")
    print(f"        let mixed: Vec<f32> = Vec.filled({D}, 0.0f32)")
    print(f"        let logits: Vec<f32> = Vec.filled({HC}, 0.0f32)")
    print("        mix(attn, x, mut s, mut mixed, mut logits, 1)")
    print(f"        assert near(mixed, {lit(a)}, 1.0e-5)")
    print(f"        assert near(logits, {lit(ja)}, 1.0e-5)")
    print(f"        inject(mut x, {lit(branch)}, logits)")
    print(f"        assert near(x, {lit(x1)}, 1.0e-5)")
    print(f"        let x: Vec<f32> = {lit(x1)}")
    print("        mix(ffn, x, mut s, mut mixed, mut logits, 1)")
    print(f"        assert near(mixed, {lit(f)}, 1.0e-5)")
    print(f"        assert near(logits, {lit(jf)}, 1.0e-5)")
    print(f"        let y: Vec<f32> = Vec.filled({D}, 0.0f32)")
    print(f"        moe(experts, {USED}, {lit(f32)}, mut s, mut y, 1)")
    print(f"        assert near(y, {lit(y)}, 1.0e-5)")
    print(f"        assert chosen(s) == {ids}")
    print(f"        let out: Vec<f32> = Vec.filled({VOCAB}, 0.0f32)")
    print(f"        head(top, forward.Dense {{ w: output, inputs: {D} }}, {lit(x2)}, mut s, mut out, 1)")
    print(f"        assert near(out, {lit(logits)}, 1.0e-5)")
assert len(routes) == 3, "the three tokens should take three routes"
print("    }")
print("}")
