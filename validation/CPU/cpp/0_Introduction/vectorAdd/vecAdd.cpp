/* Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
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
// Adapted by Unlock CUDA. See adjacent README.md.
#include <thread>
#include <vector>
#include <algorithm>
// Valid length range 1 through 16777216. Buffers must not overlap.
extern "C" void vecAdd(const float *A, const float *B, float *C, int vectorLength) {
    if (vectorLength<1 || vectorLength>16777216) return;
    const int workers=std::min({int(std::max(1u,std::thread::hardware_concurrency())),16,1+(vectorLength-1)/16384});
    auto one=[&](int uc_i) {
        
    int workIndex = uc_i;
    if (workIndex < vectorLength) C[workIndex] = A[workIndex]+B[workIndex];

    };
    auto chunk=[&](int j){
        for (int k=j*vectorLength/workers;k<(j+1)*vectorLength/workers;++k) one(k);
    };
    std::vector<std::thread> pool;
    for(int j=1;j<workers;++j) pool.emplace_back(chunk,j);
    chunk(0);
    for(auto &worker:pool) worker.join();
}
