__global__ void add(const float *a, const float *b, float *out, int count) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if(j < count) out[j] = a[j] + b[j];
}
