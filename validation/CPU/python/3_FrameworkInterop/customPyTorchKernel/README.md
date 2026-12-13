# customPyTorchKernel · CPU

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/3_FrameworkInterop/customPyTorchKernel) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [square_kernel.cpp](square_kernel.cpp) · square

- [NVIDIA square_kernel](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/3_FrameworkInterop/customPyTorchKernel/customPyTorchKernel.py#L58)

## Optimization notes

Flatten the grid-stride square into one guarded store per element. This requires full dispatch coverage and omits the framework binding.

Each worker receives a contiguous range. Small inputs stay serial to avoid thread creation costs.

From the repository root run `python3 -S validation/check.py cpu` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B10** in the blocker list.
