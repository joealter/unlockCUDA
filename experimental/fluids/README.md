# NVIDIA fluid diffusion and projection

The two samples contain the same `diffuseProject_k` function. This experiment counts it once. Follow the links to the exact upstream lines or fetch either source file.

| NVIDIA kernel | Pinned source |
| --- | --- |
| [fluidsGL](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu#L167-L216) | [Download fluidsGL_kernels.cu](https://raw.githubusercontent.com/NVIDIA/cuda-samples/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu) |
| [fluidsGLES](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/8_Platform_Specific/Tegra/fluidsGLES/fluidsGLES_kernels.cu#L166-L215) | [Download fluidsGLES_kernels.cu](https://raw.githubusercontent.com/NVIDIA/cuda-samples/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/8_Platform_Specific/Tegra/fluidsGLES/fluidsGLES_kernels.cu) |

## Reproduce from the repository root

    python3 -S experimental/fluids/check.py vk --fetch
    python3 -S experimental/fluids/check.py cl --fetch

Only `--fetch` contacts GitHub. It downloads both files into a temporary directory. Alternatively pass `--samples /path/to/cuda-samples` for a local checkout. Both modes verify the pinned SHA-256 hashes after newline normalization, compare the functions and regenerate the selected shader in memory. They compile the original function with g++ and emulate CUDA thread indices on the CPU. Omit both options for offline analytic checks alone. A trusted Windows runner can be selected through UCC_VK_RUNNER as in [the workgroup tests](../README.md).

## Test settings

[settings.json](settings.json) defines reproducible profiles. The default baseline uses seed 757 and inputs from −1 to 1. Stress uses seed 4080 and 64 times the amplitude and absolute tolerance. Both use identical solver constants and launch width. Add `--profile stress --report stress.json` to either command for a higher-amplitude test and a local report. Reports are created only after verification and never overwrite an existing file. No results are uploaded.

## What passed

The [OpenCL](project.cl) and [Vulkan](project.comp) translations flatten the launch to one active lane per frequency bin and pack complex velocity components into adjacent floats. The [specialized generator](generate.py) fixes the original 512-square grid, time step 0.09 and viscosity 0.0025. The runner checks 131,584 bins of synthetic spectral inputs, including the zero mode, against transverse projection and checks the input and guard regions. Baseline absolute tolerance is 0.000002.

Maximum absolute differences from the original function on CPU were 0 for Mesa llvmpipe Vulkan and 0.000000179 for PoCL OpenCL. These results cover one stage. Native CUDA, advection, cuFFT, graphics interop and a complete solver run remain untested.

## Redistribution

The two shader translations contain NVIDIA’s copyright notice, conditions and disclaimer. Retain those notices in source distributions and reproduce them in documentation or other materials for binary distributions. See [NVIDIA’s license](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/LICENSE).
