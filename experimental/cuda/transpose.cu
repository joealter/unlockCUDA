__global__ void transpose(const float *src, float *dst, int n) {
    __shared__ float a[64];
    int i=threadIdx.x, g=blockIdx.x;
    int side=(int)sqrt((float)n), x=i%8, y=i/8;
    int row=(g/(side/8))*8, col=(g%(side/8))*8;

        a[i]=src[(row+y)*side+col+x];
        __syncthreads();
        dst[(col+y)*side+row+x]=a[x*8+y];
}
