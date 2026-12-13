# simpleStreams · Vulkan

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/0_Introduction/simpleStreams) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [square_kernel.comp](square_kernel.comp) · square

- [NVIDIA square_kernel](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/0_Introduction/simpleStreams/simpleStreams.cu#L57)

## Optimization notes

Keep squaring in one pointwise pass. The kernel test does not split transfers across four streams or measure overlap.

Use the native global invocation index with zero offset and a width of 64. This simplifies indexing. No speedup is claimed for this change.

From the repository root run `python3 -S validation/check.py vk` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B03** in the blocker list.
