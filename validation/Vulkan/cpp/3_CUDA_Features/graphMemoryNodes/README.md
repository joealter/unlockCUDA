# graphMemoryNodes · Vulkan

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/graphMemoryNodes) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [squareArray.comp](squareArray.comp) · square
- [negateArray.comp](negateArray.comp) · negative
- [negativeSquare.comp](negativeSquare.comp) · fused

- [NVIDIA squareArray](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L46)
- [NVIDIA negateArray](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/graphMemoryNodes/graphMemoryNodes.cu#L56)

## Optimization notes

Keep square and negate as standalone kernels. The extra negativeSquare variant eliminates one dispatch and the intermediate array when only the final output matters. Retain both steps if the caller reads the square. See the benchmark in the validation overview.

Use the native global invocation index with zero offset and a width of 64. This simplifies indexing. No speedup is claimed for this change.

From the repository root run `python3 -S validation/check.py vk` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B06** in the blocker list.
