// The pools llama.cpp's CPU top-k keeps: std::partial_sort (libstdc++) by descending score over
// pools in index order, whose heap decides which of several equal scores survive. `heap` gets
// the `limit` kept pool indices in no useful order; needs n > limit > 0.
#ifndef TOP_DEVICE
#define TOP_DEVICE
#endif

// libstdc++'s __adjust_heap with "a before b when a scores higher": the smallest score on top.
TOP_DEVICE static void top_sift(const float *score, unsigned *heap, unsigned hole, unsigned len, unsigned value) {
    const unsigned top = hole;
    unsigned child = hole;
    while (child < (len - 1) / 2) {
        child = 2 * (child + 1);
        if (score[heap[child]] > score[heap[child - 1]]) --child;
        heap[hole] = heap[child];
        hole = child;
    }
    if ((len & 1) == 0 && child == (len - 2) / 2) {
        child = 2 * (child + 1);
        heap[hole] = heap[child - 1];
        hole = child - 1;
    }
    while (hole > top) {
        const unsigned parent = (hole - 1) / 2;
        if (!(score[heap[parent]] > score[value])) break;
        heap[hole] = heap[parent];
        hole = parent;
    }
    heap[hole] = value;
}

TOP_DEVICE static void top_pools(const float *score, unsigned *heap, unsigned n, unsigned limit) {
    for (unsigned i = 0; i < limit; ++i) heap[i] = i;
    if (limit > 1) {
        for (unsigned parent = (limit - 2) / 2 + 1; parent-- > 0;) top_sift(score, heap, parent, limit, heap[parent]);
    }
    for (unsigned p = limit; p < n; ++p) {
        if (score[p] > score[heap[0]]) top_sift(score, heap, 0, limit, p);
    }
}
