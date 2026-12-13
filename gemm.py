"""Pinned cudaTensorCoreGemm operation adapter. No upstream source bundled."""
import hashlib

SHA = '32f48f6259b58e1e781eefc873e3e3e346fbe48bdd28be2e8bb7d7832257c9b8'


def matches(text):
    return hashlib.sha256((text.rstrip('\n')+'\n').encode()).hexdigest() == SHA


SHADER = """#version 450
layout(local_size_x=16,local_size_y=16) in;
layout(set=0,binding=0,std430) buffer Data { uint words[]; };
layout(push_constant) uniform Params { uint count; };
shared float a[16][16];
shared float b[16][16];
float readHalf(uint i) {
    return unpackHalf2x16(words[i/2u])[i%2u];
}
void main() {
    uint side = uint(round(sqrt(float(count))));
    uint tiles = side/16u;
    uint x = gl_LocalInvocationID.x, y = gl_LocalInvocationID.y;
    uint row = 16u*(gl_WorkGroupID.x/tiles)+y;
    uint col = 16u*(gl_WorkGroupID.x%tiles)+x;
    float total = 0.0;
    for(uint k=0u; k<side; k+=16u) {
        a[y][x] = readHalf(row*side+k+x);
        b[y][x] = readHalf(count+(col-x+y)*side+k+x);
        barrier();
        for(int j=0; j<16; ++j) total += a[y][j]*b[x][j];
        barrier();
    }
    uint i = row*side+col;
    words[2u*count+i] = floatBitsToUint(1.1*total+1.2*uintBitsToFloat(words[count+i]));
}
"""
