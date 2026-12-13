# customPyTorchKernel · Vulkan

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/3_FrameworkInterop/customPyTorchKernel) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [square_kernel.comp](square_kernel.comp) · square

- [NVIDIA square_kernel](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/3_FrameworkInterop/customPyTorchKernel/customPyTorchKernel.py#L58)

## Optimization notes

Flatten the grid-stride square into one guarded store per element. This requires full dispatch coverage and omits the framework binding.

Use the native global invocation index with zero offset and a width of 64. This simplifies indexing. No speedup is claimed for this change.

From the repository root run `python3 -S validation/check.py vk` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B10** in the blocker list.
