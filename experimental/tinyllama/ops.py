"""Independent scalar references for small TinyLlama-shaped test batches."""
from array import array
import math
import random


def rotate(vector, pos):
    result = [0.0]*64
    for j in range(32):
        angle = pos/(10000**(j/32))
        a,b = vector[j],vector[j+32]
        c,s = math.cos(angle),math.sin(angle)
        result[j],result[j+32] = a*c-b*s,b*c+a*s
    return result


def attention(q,k,v,tokens):
    keys = [rotate(k[i:i+64],i//256) for i in range(0,len(k),64)]
    for t in range(tokens):
        for head in range(32):
            start = (32*t+head)*64
            query = rotate(q[start:start+64],t)
            indices = [4*i+head//8 for i in range(t+1)]
            scores = [math.fsum(a*b for a,b in zip(query,keys[i]))/8 for i in indices]
            peak = max(scores)
            weights = [math.exp(s-peak) for s in scores]
            total = math.fsum(weights)
            for j in range(64):
                yield math.fsum(w*v[64*i+j] for w,i in zip(weights,indices))/total


def compare(name, actual, expected, tol):
    expected = list(expected)
    if len(actual)!=len(expected):
        raise ValueError('wrong output size')
    worst = 0
    for i,(x,y) in enumerate(zip(actual,expected)):
        if not math.isclose(x,y,abs_tol=tol,rel_tol=tol):
            raise ValueError(f'{name} output {i}: {x} expected {y}')
        worst = max(worst,abs(x-y))
    print(f'PASS {name} {len(actual)} values, max error {worst:.3g}',flush=True)


def test(run):
    rng = random.Random(4080)
    def inputs(n,scale=1):
        return array('f',(rng.uniform(-scale,scale) for _ in range(n)))
    for tokens in (1,7,32):
        q = inputs(2048*tokens)
        k,v = inputs(256*tokens),inputs(256*tokens)
        spare = array('f',[0])*(len(q)-2*len(k))
        actual = run('attention',q,k+v+spare,64)
        compare(f'RoPE + causal GQA ({tokens} tokens)',actual,
                attention(q,k,v,tokens),0.00005)
    gate,up = inputs(5632*3,10),inputs(5632*3)
    gate[:3] = array('f',[-100,0,100])
    compare('SwiGLU',run('swiglu',gate,up,256),
            (a*b/(1+math.exp(-a)) for a,b in zip(gate,up)),0.00002)
