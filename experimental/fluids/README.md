# NVIDIA fluid diffusion and projection

The fluid benchmark uses a specialized port. The [PTX timing suite](../ptx/README.md) uses separate energy and blocksum fixtures and shares the WSL launcher.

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

[settings.json](settings.json) defines reproducible profiles. The default baseline uses seed 757 and inputs from −1 to 1. Stress uses seed 4080 and 64 times the amplitude and absolute tolerance. Both use identical solver constants and launch width. Add `--profile stress --report stress.json` to either command for a higher-amplitude test and a local report. Reports are created only after verification and never overwrite an existing file. A collision adds a numeric suffix to the filename. No results are uploaded.

## What passed

The [OpenCL](project.cl) and [Vulkan](project.comp) translations flatten the launch to one active lane per frequency bin and pack complex velocity components into adjacent floats. The [specialized generator](generate.py) fixes the original 512-square grid, time step 0.09 and viscosity 0.0025. The runner checks 131,584 bins of synthetic spectral inputs, including the zero mode, against transverse projection and checks the input and guard regions. Baseline absolute tolerance is 0.000002.

Maximum absolute differences from the original function on CPU were 0 for Mesa llvmpipe Vulkan and 0.000000179 for PoCL OpenCL. These results cover one stage. See the separate multi-step experiment below for advection and transforms.

## Headless solver

Run from the repository root with Python 3, NumPy, g++, and the usual backend prerequisites. Only this multi-step experiment requires NumPy. No installer downloads any sample. Use either command for an explicit temporary download or substitute `--samples /path/to/cuda-samples` for `--fetch` to stay offline.

    python3 experimental/fluids/solve.py vk --fetch
    python3 experimental/fluids/solve.py cl --fetch

The [pinned fluidsGL sample](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu) supplies all five reference functions at runtime. The harness verifies the files before compiling a CPU indexing shim in a temporary directory. The reference uses NumPy FFTs and a full-precision bilinear approximation to unnormalized texture reads with clamp addressing. Native CUDA texture precision, cuFFT and graphics interop remain untested.

Start with zero velocity and a particle at each cell center. Apply a center force (0.012, −0.007) with radius 4 on each of three 512×512 steps. The backend runs force, velocity advection, two radix-2 FFT passes per transform, diffusion/projection, normalization and particle transport. Python handles packing, conjugate reconstruction, transfers and dispatch. The stage ports are specialized by hand. The standard translator cannot generate this whole application automatically.

The three-step run passed on PoCL, Mesa llvmpipe and a user-reported RTX 4080 SUPER Vulkan run. Compare each field against a separately evolving CPU state with absolute error limits of 0.000002 in physical space and 0.0002 in frequency space. Additional step counts via `--steps` are experimental. The harness starts a runner process per dispatch, so elapsed solver time includes substantial overhead.

## Native projection benchmark

On Linux or WSL with an NVIDIA device, a compatible CUDA toolkit (nvcc on PATH), g++ and libcuda.so.1, run the following. For a trusted WSL bridge set UCC_VK_RUNNER to its absolute path first.

    python3 -S experimental/fluids/check.py vk --fetch --compare-cuda --report baseline.json
    python3 -S experimental/fluids/check.py vk --fetch --compare-cuda --profile stress --report stress.json

The [RTX 4080 SUPER results](../../README.md#geforce-rtx-4080-super--fluidsgl-projection) cover both profiles. It compiles the verified external projection function to temporary PTX and uses CUDA device 0. Check that both device names match. Both backends use identical numerical inputs and discard one warmup before nine timed submissions. CUDA restores in-place inputs before each timer. Vulkan reads separate inputs. Host timings include submission and synchronization, exclude compilation and explicit host transfers, and use different APIs (Python CUDA driver calls versus C++ Vulkan). Under WSL the Windows bridge adds a platform difference. These are latency measurements, not isolated GPU execution times or whole-solver frame rates. JSON stays local. Review device text before sharing.

## Redistribution

The two shader translations contain NVIDIA’s copyright notice, conditions and disclaimer. Retain those notices in source distributions and reproduce them in documentation or other materials for binary distributions. See [NVIDIA’s license](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/LICENSE).

## GPU timestamps and memory comparison

For the WSL setup described above, use this from the repository root. It builds a temporary Windows Vulkan runner with MinGW-w64 and uses Linux CUDA. Set UCC_VULKAN_SDK if the Windows SDK is outside /mnt/c/VulkanSDK/1.4.309.0.

    bash experimental/fluids/profile-wsl.sh --fetch --report timing.json

On native Linux use `python3 -S experimental/fluids/check.py vk --fetch --profile-gpu --compare-cuda --report timing.json`. Drop `--compare-cuda` for Vulkan alone. Add `--profile stress` for the second input set.

The first trial uses the first compatible host-visible coherent heap. The local trial prefers a directly mapped device-local type, with a separate local buffer and untimed staging copies if needed. Ordinary runs prefer directly mappable device-local memory but retain the original mapped fallback. Check the printed type, device_local and staged values. Both policies can select identical memory.

Vulkan timestamps bracket dispatch before the host visibility barrier. Unsupported queue timestamps are reported as unavailable. CUDA uses a second series of event pairs around kernel launches. Each median excludes one warmup and includes nine samples. Event intervals may include host submission gaps, especially for tiny kernels. Host timings and device timings are separate measurements. Compare repeated runs on the same device before drawing performance conclusions. This experiment measures projection only.

### Automatic batch verification

The same profiling command also records 16 projections in one Vulkan command buffer and, with native CUDA enabled, one CUDA graph. Each dispatch has a separate copy of the same input. CUDA inputs are restored outside the timed interval before each replay. Every final slot must match the corresponding standalone calculation, with Vulkan slots compared to the first batch slot and all Vulkan policies checked against the reference. The graph uses a single stream. Vulkan dispatches on distinct slots may overlap. The working sets differ because CUDA writes in place.

Batch results are microseconds per projection (median of nine warmed batches divided by 16), a throughput measure. GPU intervals may still include scheduling gaps. Host batch times include synchronization, and CUDA host batch times also include event submission. Avoid generalizing these numbers to single-launch latency or whole-solver performance. Run `python3 -S experimental/fluids/test_batch.py` to exercise CUDA graph buffer bookkeeping with a simulated driver.
