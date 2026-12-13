# streamOrderedAllocation · Vulkan

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/streamOrderedAllocation) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [vectorAddGPU.comp](vectorAddGPU.comp) · add

- [NVIDIA vectorAddGPU](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu#L55)

## Optimization notes

Reuse the allocated buffer over timed dispatches. This excludes allocation cost and does not validate asynchronous lifetimes.

Use the native global invocation index with zero offset and a width of 64. This simplifies indexing. No speedup is claimed for this change.

From the repository root run `python3 -S validation/check.py vk` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B03** in the blocker list.
