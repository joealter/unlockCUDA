__global__ void offset(const float *src, const float *rhs, float *dst, int n) {
    int i=threadIdx.x, g=blockIdx.x;
    int k=g*64+i;
    if(k<n) dst[k]=src[k]+rhs[g];
}
