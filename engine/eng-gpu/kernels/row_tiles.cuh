#pragma once
#include "weight.cuh"

// Dense tiles have consecutive slots. Routed tiles hold up to eight
// arbitrary output slots sharing a bank. Input vector i = slot / fan.
// A null tile is dense. The bound is in tiles, not output slots.
struct RowTile { U bank, count, slot[8]; };
struct RowGroup {
    const RowTile *tile;
    U count, first;
    unsigned long long offset;
    __device__ U slot(U i) const { return tile ? tile->slot[i] : first + i; }
};

// Call once per cooperating group, before advancing the weight pointer.
// Reject stale slot values even when the arena storage has been reused.
__device__ __forceinline__ bool row_group(RowGroup &g, const RowTile *tiles, U i,
        U n, U bound, U banks, unsigned long long bank_bytes) {
    if (i >= bound) return false;
    g.first = i * 8;
    g.tile = bank_bytes ? tiles + i : nullptr;
    g.offset = 0;
    if (!g.tile) {
        if (g.first >= n) return false;
        g.count = min(8u, n - g.first);
        return true;
    }
    g.count = g.tile->count;
    if (!g.count || g.count > 8 || g.tile->bank >= banks) return false;
    for (U t = 0; t < g.count; ++t) if (g.tile->slot[t] >= n) return false;
    g.offset = g.tile->bank * bank_bytes;
    return true;
}
