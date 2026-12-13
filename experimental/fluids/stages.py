# /* Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
#  *
#  * Redistribution and use in source and binary forms, with or without
#  * modification, are permitted provided that the following conditions
#  * are met:
#  *  * Redistributions of source code must retain the above copyright
#  *    notice, this list of conditions and the following disclaimer.
#  *  * Redistributions in binary form must reproduce the above copyright
#  *    notice, this list of conditions and the following disclaimer in the
#  *    documentation and/or other materials provided with the distribution.
#  *  * Neither the name of NVIDIA CORPORATION nor the names of its
#  *    contributors may be used to endorse or promote products derived
#  *    from this software without specific prior written permission.
#  *
#  * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ``AS IS'' AND ANY
#  * EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
#  * IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
#  * PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT OWNER OR
#  * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
#  * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
#  * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
#  * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY
#  * OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
#  * (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
#  * OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
#  */
"""Specialized translations of NVIDIA fluidsGL stages and a portable row FFT."""

# Per-component operations use packed (x,y) fields. The second input follows at n.
FIELDS = {
    "force": """
    int x=j%512-256, y=j/512-256;
    float v=d[t];
    if(abs(x)<=4 && abs(y)<=4){
        float s=1.0f/(1.0f+F(x*x*x*x+y*y*y*y));
        v+=s*(c==0?0.012f:-0.007f);
    }
    d[n+t]=v;
""",
    "advect": """
    int x=j%512,y=j/512;
    float px=F(x)+0.5f-0.09f*sampleField(F(x),F(y),0)*512.0f;
    float py=F(y)+0.5f-0.09f*sampleField(F(x),F(y),1)*512.0f;
    d[n+t]=sampleField(px,py,c);
""",
    "update": """
    d[n+t]=d[t]*(1.0f/262144.0f);
""",
    "particles": """
    int x=I(512.0f*d[2*j]),y=I(512.0f*d[2*j+1]);
    float v=d[t]+0.09f*d[n+2*(512*y+x)+c];
    v=v-trunc(v);
    v+=1.0f;
    d[2*n+t]=v-trunc(v);
""",
}

FILTER = """
    x=clamp(x-0.5f,0.0f,511.0f);
    y=clamp(y-0.5f,0.0f,511.0f);
    int a=I(x),b=I(y),e=min(511,a+1),f=min(511,b+1);
    float u=x-F(a),v=y-F(b);
    return mix(mix(d[2*(512*b+a)+c],d[2*(512*b+e)+c],u),
               mix(d[2*(512*f+a)+c],d[2*(512*f+e)+c],u),v);
}
"""

# Each 64-lane group transforms one complex row and writes it transposed.
FFT = """
    if(row>=1024) return;
    for(int k=lane;k<512;k+=64){
        int rev=0;
        for(int b=0;b<9;b++)rev=(rev<<1)|((k>>b)&1);
        re[rev]=d[1024*row+2*k]; im[rev]=d[1024*row+2*k+1];
    }
    SYNC
    for(int span=2;span<=512;span*=2){
        for(int k=lane;k<256;k+=64){
            int h=span/2,r=k%h,i=(k/h)*span+r,j=i+h;
            float angle=SIGN*6.28318530718f*F(r)/F(span);
            float cs=cos(angle),sn=sin(angle);
            float a=re[i],b=im[i],x=re[j]*cs-im[j]*sn,y=re[j]*sn+im[j]*cs;
            re[i]=a+x; im[i]=b+y; re[j]=a-x; im[j]=b-y;
        }
        SYNC
    }
    for(int k=lane;k<512;k+=64){
        int dst=n+2*((row/512)*262144+512*k+row%512);
        d[dst]=re[k];d[dst+1]=im[k];
    }
"""


def shader(kind, backend):
    vk = backend == "vk"
    fft = kind in ("forward", "inverse")
    head = (
        """#version 450
#define I(x) int(x)
#define F(x) float(x)
layout(local_size_x=64) in;
layout(set=0,binding=0,std430) buffer Storage { float d[]; };
layout(push_constant) uniform Params {int n;};
"""
        if vk
        else """#define I(x) ((int)(x))
#define F(x) ((float)(x))
"""
    )
    decl = "float re[512], im[512];\n"
    if fft and vk:
        head += "shared " + decl
    if kind == "advect":
        head += (
            "float sampleField(float x,float y,int c){"
            if vk
            else "float sampleField(__global float *d,float x,float y,int c){"
        ) + FILTER
    head += (
        "void main(){int t=int(gl_GlobalInvocationID.x);\n"
        if vk
        else "__kernel void execute(__global float *d,int n){int t=get_global_id(0);\n"
    )
    if fft:
        body = ("" if vk else "__local " + decl) + "int lane=t%64,row=t/64;\n"
        body += FFT.replace("SIGN", "-1.0f" if kind == "forward" else "1.0f").replace(
            "SYNC", "barrier();" if vk else "barrier(CLK_LOCAL_MEM_FENCE);"
        )
    else:
        body = "int j=t/2,c=t%2;\n" + FIELDS[kind]
        if not vk:
            body = body.replace("sampleField(", "sampleField(d,")
    return head + body + "}\n"
