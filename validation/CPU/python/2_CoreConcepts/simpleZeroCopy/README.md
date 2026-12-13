# simpleZeroCopy · CPU

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/2_CoreConcepts/simpleZeroCopy) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [vectorAddGPU.cpp](vectorAddGPU.cpp) · add

- [NVIDIA vectorAddGPU](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/2_CoreConcepts/simpleZeroCopy/simpleZeroCopy.py#L85)

## Optimization notes

The caller supplies nonoverlapping buffers. The test makes no claim about zero-copy mappings. Move the output pointer last and replace the grid-stride loop with one guarded store per element. Dispatch enough threads to cover all elements.

Each worker receives a contiguous range. Small inputs stay serial to avoid thread creation costs.

From the repository root run `python3 -S validation/check.py cpu` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B04** in the blocker list.
