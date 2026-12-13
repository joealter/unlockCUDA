__global__ void bitonic(const float *src, float *dst, int n) {
    __shared__ float a[64];
    int i=threadIdx.x, g=blockIdx.x;
    int k=g*64+i;
    a[i]=k<n?src[k]:1.0e30f;
    __syncthreads();
    for(int width=2;width<=64;width*=2){
      for(int stride=width/2;stride>0;stride/=2){
        int peer=i^stride;
        if(i<peer){
          float x=a[i], y=a[peer];
          bool up=(i&width)==0;
          a[i]=up?min(x,y):max(x,y);
          a[peer]=up?max(x,y):min(x,y);
        }
        __syncthreads();
      }
    }
    if(k<n) dst[k]=a[i];
}
