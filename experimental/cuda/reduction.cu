__global__ void reduction(const float *src, float *dst, int n) {
    __shared__ float a[64];
    int i=threadIdx.x, g=blockIdx.x;
    int k=g*64+i;
    a[i]=k<n?src[k]:0.0f;
    __syncthreads();
    for(int stepSize=32;stepSize>0;stepSize/=2){
      if(i<stepSize) a[i]+=a[i+stepSize];
      __syncthreads();
    }
    if(i==0) dst[g]=a[0];
}
