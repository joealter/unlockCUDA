"""Regression checks for the narrow grid-stride translator."""

import unittest
from pathlib import Path
import sys

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parent))
from translate import elementwise


class Maps(unittest.TestCase):
    def setUp(self):
        # Synthetic fixtures use different identifiers from the upstream kernels.
        self.square = """__global__ void power(const float* x,float* y,int n){
            const unsigned int tid=threadIdx.x+blockIdx.x*blockDim.x;
            for(int i=tid;i<n;i+=gridDim.x*blockDim.x){ y[i]=x[i] * x[i]; }
        }"""
        self.add = """__global__ void combine(float*c,const float*a,const float*b,int N){
            size_t tid=blockIdx.x*blockDim.x+threadIdx.x;
            size_t stride=gridDim.x*blockDim.x;
            for(size_t i=tid;i < N;i += stride){ c[i]=a[i] + b[i]; }
        }"""

    def test_expression_and_output(self):
        self.assertIn("y[i] = x[i]*x[i]", elementwise(self.square))
        self.assertIn("c[i] = a[i]+b[i]", elementwise(self.add))
        self.assertIn("float *c, int N", elementwise(self.add))

    def test_reject_unknown_semantics(self):
        for bad in [
            self.square.replace("x[i] * x[i]", "y[i] + x[i]"),
            self.add.replace("i += stride", "i += 2"),
            self.add.replace("i < N", "i <= N"),
            self.add.replace("a[i] + b[i]", "a[i+1] + b[i]"),
        ]:
            with self.assertRaises(ValueError):
                elementwise(bad)


if __name__ == "__main__":
    unittest.main()
