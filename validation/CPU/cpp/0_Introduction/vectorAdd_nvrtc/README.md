# vectorAdd_nvrtc · CPU

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/0_Introduction/vectorAdd_nvrtc) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [vectorAdd.cpp](vectorAdd.cpp) · add

- [NVIDIA vectorAdd](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd_kernel.cu#L35)

## Optimization notes

Emit inspectable shader source. Runtime NVRTC compilation and caching are outside this port.

Each worker receives a contiguous range. Small inputs stay serial to avoid thread creation costs.

From the repository root run `python3 -S validation/check.py cpu` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B05** in the blocker list.
