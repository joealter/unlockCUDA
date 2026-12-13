__global__ void scan(const float *src, float *dst, int n) {
    __shared__ float a[64];
    int i=threadIdx.x, g=blockIdx.x;
    int k=g*64+i;
    a[i]=k<n?src[k]:0.0f;
    __syncthreads();
    for(int stride=1;stride<64;stride*=2){
      float value=a[i];
      if(i>=stride) value+=a[i-stride];
      __syncthreads();
      a[i]=value;
      __syncthreads();
    }
    if(k<n) dst[k]=a[i];
}
