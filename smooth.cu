extern "C" __global__ void smooth(const float *x, float *y, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = (i == 0 || i == n-1) ? x[i] :
        0.25f * (x[i-1] + 2.0f*x[i] + x[i+1]);
}
