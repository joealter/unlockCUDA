# simpleZeroCopy · Vulkan

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/2_CoreConcepts/simpleZeroCopy) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [vectorAddGPU.comp](vectorAddGPU.comp) · add

- [NVIDIA vectorAddGPU](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/2_CoreConcepts/simpleZeroCopy/simpleZeroCopy.py#L85)

## Optimization notes

The caller supplies nonoverlapping buffers. The test makes no claim about zero-copy mappings. Move the output pointer last and replace the grid-stride loop with one guarded store per element. Dispatch enough threads to cover all elements.

Use the native global invocation index with zero offset and a width of 64. This simplifies indexing. No speedup is claimed for this change.

From the repository root run `python3 -S validation/check.py vk` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B04** in the blocker list.
