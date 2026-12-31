// Offline PTX input. The caller supplies n contiguous floats.
extern "C" __global__ void scale(float *values, unsigned int n, float factor) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) values[i] *= factor;
}
