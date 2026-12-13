__global__ void matrixMul(const float *src, const float *rhs, float *dst, int n) {
    __shared__ float a[64];
    __shared__ float b[64];
    int i=threadIdx.x, g=blockIdx.x;
    int side=(int)sqrt((float)n), x=i%8, y=i/8;
    int row=(g/(side/8))*8, col=(g%(side/8))*8;

        float acc=0.0f;
        for(int k=0;k<side;k+=8){
          a[i]=src[(row+y)*side+k+x];
          b[i]=rhs[(k+y)*side+col+x];
          __syncthreads();
          for(int j=0;j<8;j++) acc+=a[y*8+j]*b[j*8+x];
          __syncthreads();
        }
        dst[(row+y)*side+col+x]=acc;
}
