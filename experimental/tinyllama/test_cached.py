"""Cache protocol and independent numerical check for split-half rotation."""
import unittest
import numpy as np
from cached import Cache


class TestCache(unittest.TestCase):
    def test_prefix(self):
        calls = []
        def step(pos,token):
            calls.append((pos,token))
            return token
        cache = Cache(step)
        self.assertEqual(cache([1,2]),2)
        self.assertEqual(cache([1,2,3]),3)
        cache([1,2,3])
        cache([1,4])
        cache([1])
        self.assertEqual(calls,[(0,1),(1,2),(2,3),(0,1),(1,4),(0,1)])
        cache(range(256))
        self.assertEqual(calls[-1],(255,255))
        with self.assertRaises(ValueError):
            cache(range(257))

    def test_incremental_attention(self):
        rng = np.random.default_rng(757)
        q,k,v = [rng.standard_normal((256,h,64)).astype('f') for h in (32,4,4)]
        keys = np.empty_like(k)
        freq = 10000.0**(-np.arange(32)/32)
        def rotate(x,t):
            a,b = np.split(x,2,-1)
            c,s = np.cos(t*freq),np.sin(t*freq)
            return np.concatenate((a*c-b*s,a*s+b*c),axis=-1)
        def output(scores,values):
            p = np.exp(scores-scores.max())
            return p@values/p.sum()
        for t in range(256):
            keys[t] = rotate(k[t],t)
            if t not in (0,1,31,32,63,64,127,128,255):
                continue
            for h in range(32):
                g=h//8
                scores = keys[:t+1,g]@rotate(q[t,h],t)/8
                # Independent relative-position identity, no stored rotations.
                relative = rotate(k[:t+1,g],(np.arange(t+1)-t)[:,None])
                expected = relative@q[t,h]/8
                values = v[:t+1,g]
                np.testing.assert_allclose(output(scores,values),output(expected,values),
                                           atol=2e-5,rtol=2e-5)


if __name__=='__main__':
    unittest.main()
