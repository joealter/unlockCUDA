# simpleDrvRuntime · Vulkan

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/0_Introduction/simpleDrvRuntime) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [VecAdd_kernel.comp](VecAdd_kernel.comp) · add

- [NVIDIA VecAdd_kernel](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/0_Introduction/simpleDrvRuntime/vectorAdd_kernel.cu#L37)

## Optimization notes

Use a single global index for the add. Module loading and CUDA driver/runtime interaction are outside this test.

Use the native global invocation index with zero offset and a width of 64. This simplifies indexing. No speedup is claimed for this change.

From the repository root run `python3 -S validation/check.py vk` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B05** in the blocker list.
