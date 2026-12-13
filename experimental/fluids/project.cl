/* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without
 * modification, are permitted provided that the following conditions
 * are met:
 *  * Redistributions of source code must retain the above copyright
 *    notice, this list of conditions and the following disclaimer.
 *  * Redistributions in binary form must reproduce the above copyright
 *    notice, this list of conditions and the following disclaimer in the
 *    documentation and/or other materials provided with the distribution.
 *  * Neither the name of NVIDIA CORPORATION nor the names of its
 *    contributors may be used to endorse or promote products derived
 *    from this software without specific prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
 * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
 * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
 * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
 * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
 * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
 * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 */
// Adapted from NVIDIA fluidsGL and fluidsGLES diffuseProject_k. Fixed 512-square domain.
__kernel void execute(__global float *d,int n){
    int j=(int)get_global_id(0);
    if(j>=n/4) return;

    int gtidx = j % 257, fi = j / 257, dy = 512;
    float visc = 0.0025f, dt = 0.09f;
    int baseIndex = 4*j;
    float xr=d[baseIndex], xi=d[baseIndex+1], yr=d[baseIndex+2], yi=d[baseIndex+3];
    int iix = gtidx;
    int iiy = (fi > dy / 2) ? (fi - (dy)) : fi;
    float kk   = (float)(iix * iix + iiy * iiy);
    float diff = 1.f / (1.f + visc * dt * kk);
    xr *= diff;
    xi *= diff;
    yr *= diff;
    yi *= diff;
    if (kk > 0.f) {
        float rkk = 1.f / kk;
        float rkp = (iix * xr + iiy * yr);
        float ikp = (iix * xi + iiy * yi);
        xr -= rkk * rkp * iix;
        xi -= rkk * ikp * iix;
        yr -= rkk * rkp * iiy;
        yi -= rkk * ikp * iiy;
    }
    d[n+baseIndex]=xr; d[n+baseIndex+1]=xi;
    d[n+baseIndex+2]=yr; d[n+baseIndex+3]=yi;
}
