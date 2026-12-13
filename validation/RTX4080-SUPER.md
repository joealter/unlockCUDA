# GeForce RTX 4080 SUPER · Vulkan validation

See the [separate PTX sweep](../experimental/ptx/README.md#rtx-4080-super-results) for CUDA, Vulkan and OpenCL throughput on this card.

**138 of 138 comparisons passed across 14 kernel cases.** This is a user-reported hardware run of [Unlock CUDA 0.2.1 at eb4a172](https://github.com/joealter/unlockCUDA/commit/eb4a1726522bb8c3eb355a790c80b440ae262f2f). The table transcribes the console output. Comparison counts and final input lengths follow [the runner](check.py) and [case order](operations.json).

## Execution path

Ubuntu 24.04.3 under WSL ran the test harness and compiled the shaders to SPIR-V. Linux Vulkan enumerated only llvmpipe. The tester cross-compiled runner.cpp with MinGW-w64 using the Windows Vulkan SDK 1.4.309.0, adding binary mode for standard input and output. A bridge converted each shader path with `wslpath -w` and launched the Windows executable instead of the default Linux runner. Windows Vulkan reported API 1.4.341 and NVIDIA driver 610.88. Every kernel line reported NVIDIA GeForce RTX 4080 SUPER and raw driver value 2559967232.

The [validation command](README.md) checks pretranslated kernels against independent arithmetic. On WSL, inspect the device names before reporting GPU results. Installing the Linux software driver alone does not reproduce this setup.

## Results

| Kernel | Passed | Final input length | Median µs |
|---|---:|---:|---:|
| [cpp/0_Introduction/simpleDrvRuntime/VecAdd_kernel](Vulkan/cpp/0_Introduction/simpleDrvRuntime/VecAdd_kernel.comp) | 12 | 65,537 | 74.0 |
| [cpp/0_Introduction/simpleStreams/square_kernel](Vulkan/cpp/0_Introduction/simpleStreams/square_kernel.comp) | 12 | 65,537 | 64.0 |
| [cpp/0_Introduction/simpleZeroCopy/vectorAddGPU](Vulkan/cpp/0_Introduction/simpleZeroCopy/vectorAddGPU.comp) | 9 | 131,071 | 114.0 |
| [cpp/0_Introduction/vectorAdd/vecAdd](Vulkan/cpp/0_Introduction/vectorAdd/vecAdd.comp) | 9 | 131,071 | 110.0 |
| [cpp/0_Introduction/vectorAddDrv/VecAdd_kernel](Vulkan/cpp/0_Introduction/vectorAddDrv/VecAdd_kernel.comp) | 9 | 131,071 | 122.0 |
| [cpp/0_Introduction/vectorAddMMAP/VecAdd_kernel](Vulkan/cpp/0_Introduction/vectorAddMMAP/VecAdd_kernel.comp) | 9 | 131,071 | 119.0 |
| [cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd](Vulkan/cpp/0_Introduction/vectorAdd_nvrtc/vectorAdd.comp) | 9 | 131,071 | 113.0 |
| [cpp/2_Concepts_and_Techniques/streamOrderedAllocation/vectorAddGPU](Vulkan/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/vectorAddGPU.comp) | 9 | 131,071 | 200.0 |
| [cpp/3_CUDA_Features/graphMemoryNodes/squareArray](Vulkan/cpp/3_CUDA_Features/graphMemoryNodes/squareArray.comp) | 9 | 131,071 | 86.0 |
| [cpp/3_CUDA_Features/graphMemoryNodes/negateArray](Vulkan/cpp/3_CUDA_Features/graphMemoryNodes/negateArray.comp) | 12 | 65,537 | 66.0 |
| [python/1_GettingStarted/vectorAdd/vectorAdd](Vulkan/python/1_GettingStarted/vectorAdd/vectorAdd.comp) | 9 | 131,071 | 111.0 |
| [python/2_CoreConcepts/simpleZeroCopy/vectorAddGPU](Vulkan/python/2_CoreConcepts/simpleZeroCopy/vectorAddGPU.comp) | 9 | 131,071 | 123.0 |
| [python/3_FrameworkInterop/customPyTorchKernel/square_kernel](Vulkan/python/3_FrameworkInterop/customPyTorchKernel/square_kernel.comp) | 9 | 131,071 | 86.0 |
| [cpp/3_CUDA_Features/graphMemoryNodes/negativeSquare](Vulkan/cpp/3_CUDA_Features/graphMemoryNodes/negativeSquare.comp) | 12 | 65,537 | 72.0 |

The first case of each operation includes three additional lengths. The reported time covers the final length only and includes CPU submission and queue synchronization. These are diagnostic timings. The run did not measure native CUDA, validate full host applications or test OpenCL on this card.
