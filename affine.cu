__global__ void affine(const float *v, float *dst, int len) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < len) dst[k] = v[k]*1.5f - 0.25f;
}
