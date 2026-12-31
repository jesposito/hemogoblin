// Grouped one-token decode. grid.y selects an independent model and KV
// sequence. grid.x spans the widest model, with the usual per-row guards.
// Layout matches descriptor() in driver/group.blood. All words are u64.
using Word = unsigned long long;
struct PackedWeight { const void *ptr; Word kind; };
struct LayerDesc {
    PackedWeight attn, q, k, v, o, ffn, gate, up, down;
};
struct ModelDesc {
    Word e, kv, heads, head, kv_heads, eps, scale, ff, layers, vocab, capacity;
    float *x, *h, *q, *a, *g, *u, *logits, *scores, *keys, *values, *angles;
    PackedWeight embedding, norm, output;
};
static_assert(sizeof(ModelDesc) == 28 * sizeof(Word), "model layout");
static_assert(sizeof(LayerDesc) == 18 * sizeof(Word), "layer layout");

struct Decode {
    const ModelDesc &m;
    U pos;
    __device__ Decode(const Word *base, U stride, const U *inputs, U step)
        : m(*reinterpret_cast<const ModelDesc *>(base + blockIdx.y * stride)),
          pos(inputs[2 * blockIdx.y] + step) {}
    __device__ const LayerDesc &layer(U i) const {
        return reinterpret_cast<const LayerDesc *>(&m + 1)[i];
    }
    __device__ float *keys(U i) const { return m.keys + i * m.capacity * m.kv; }
    __device__ float *values(U i) const { return m.values + i * m.capacity * m.kv; }
};

#define GROUP_OP(name) extern "C" __global__ void group_##name( \
        const Word *base, U stride, const U *inputs, U *outputs, U step, U layer)
#define MODEL Decode d(base, stride, inputs, step); const ModelDesc &m = d.m
#define LAYER MODEL; if (layer >= m.layers) return; const LayerDesc &w = d.layer(layer)

GROUP_OP(embed) {
    MODEL;
    U token = step ? outputs[(step - 1) * gridDim.y + blockIdx.y] : inputs[2 * blockIdx.y + 1];
    run_embedding(m.embedding.ptr, m.x, nullptr, token, m.e, 1, m.embedding.kind);
}
GROUP_OP(norm) {
    MODEL;
    if (layer != mask && layer / 2 >= m.layers) return;
    auto norm = layer == mask ? m.norm : layer & 1 ? d.layer(layer/2).ffn : d.layer(layer/2).attn;
    run_rms(m.x, norm.ptr, m.h, m.e, __uint_as_float(m.eps), norm.kind);
}
GROUP_OP(qkv) {
    LAYER;
    run_qkv(w.q.ptr, w.k.ptr, w.v.ptr, m.h, m.q, d.keys(layer) + d.pos * m.kv,
            d.values(layer) + d.pos * m.kv, m.e, m.kv, w.q.kind, w.k.kind, w.v.kind);
}
GROUP_OP(rotate) {
    MODEL;
    if (layer >= m.layers) return;
    run_rotate(m.q, d.keys(layer) + d.pos * m.kv, m.angles + d.pos * m.head, m.head, m.e, m.kv, 1);
}
GROUP_OP(scores) {
    MODEL;
    if (layer >= m.layers) return;
    run_scores(m.q, d.keys(layer), m.scores, m.heads, m.head, m.kv_heads, d.pos + 1, 1, __uint_as_float(m.scale));
}
GROUP_OP(softmax) {
    MODEL;
    if (layer >= m.layers) return;
    if (d.pos >= 63) run_softmax_warp(m.scores, m.heads, d.pos + 1, 1);
    else run_softmax(m.scores, m.heads, d.pos + 1, 1);
}
GROUP_OP(attend) {
    MODEL;
    if (layer >= m.layers) return;
    run_attend(m.scores, d.values(layer), m.a, m.heads, m.head, m.kv_heads, d.pos + 1, 1);
}
GROUP_OP(o) {
    LAYER;
    run_residual(w.o.ptr, m.a, m.x, m.e, m.e, w.o.kind);
}
GROUP_OP(gate) {
    LAYER;
    run_gate_up(w.gate.ptr, w.up.ptr, m.h, m.g, m.u, m.ff, m.e, w.gate.kind, w.up.kind);
}
GROUP_OP(combine) {
    MODEL;
    if (layer < m.layers) run_combine(m.g, m.u, m.ff, 2);
}
GROUP_OP(down) {
    LAYER;
    run_residual(w.down.ptr, m.g, m.x, m.e, m.ff, w.down.kind);
}
GROUP_OP(head) {
    MODEL;
    run_project(m.output.ptr, m.h, m.logits, m.vocab, m.e, 1, m.output.kind);
}
GROUP_OP(pick) {
    MODEL;
    run_argmax(m.logits, m.vocab, outputs + step * gridDim.y + blockIdx.y);
}
#undef LAYER
#undef MODEL
#undef GROUP_OP
