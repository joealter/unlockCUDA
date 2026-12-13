# vectorAdd · Vulkan

[Original NVIDIA project](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/1_GettingStarted/vectorAdd) · [Validation index](../../../../README.md) · [Blockers](../../../../BLOCKERS.md)

## Tested kernel arithmetic

- [vectorAdd.comp](vectorAdd.comp) · add

- [NVIDIA vectorAdd](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/python/1_GettingStarted/vectorAdd/vectorAdd.py#L58)

## Optimization notes

Specialize the template to float32 and use one store per sum. Other template types and the Python runtime compiler are outside this test.

Use the native global invocation index with zero offset and a width of 64. This simplifies indexing. No speedup is claimed for this change.

From the repository root run `python3 -S validation/check.py vk` to check this backend.

[NVIDIA license](../../../../NVIDIA-LICENSE)

Tracked gap **B04** in the blocker list.
