# streamOrderedAllocation · CPU

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/streamOrderedAllocation) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [vectorAddGPU.cpp](vectorAddGPU.cpp) · add

- [NVIDIA vectorAddGPU](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L55)

## Optimization notes

Reuse the allocated buffer over timed dispatches. This excludes allocation cost and does not validate asynchronous lifetimes.

Each worker receives a contiguous range. Small inputs stay serial to avoid thread creation costs.

From the repository root run `python3 -S validation/check.py cpu` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B03** in the blocker list.
