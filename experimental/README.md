# Workgroup experiments

See also the [PTX translator, hardware results and build tuning](ptx/README.md) and the [fluid solver experiments](fluids/README.md).

Run `python3 -S experimental/tiles.py` from the repository root with the [Linux prerequisites](../docs/guide.md). Add `cl` or `vk` to run a single backend. The harness now translates six original [CUDA inputs](cuda/) on each run, compiles the generated kernels, then compares five algorithms with Python references. The offset helper is part of the scan. Host orchestration remains manual. These are restricted examples, not ports of entire NVIDIA projects. They are separate from the 414 comparisons in the standard suite.

- Matrix multiplication and transpose use 8×8 tiles, workgroup storage and barriers. The host zero-pads square inputs of sides 1, 7, 8, 9, 16, 23 and 33. Tests compare all output cells with an independent Python calculation, including padded regions.
- Reduction uses a 64-lane tree and multiple host-dispatched passes. Each partial sum and final total is checked at lengths 1, 2, 63, 64, 65, 257 and 4097.
- Inclusive prefix sum scans each block in shared memory, recursively scans the block totals and adds offsets in a separate dispatch. The host gathers the totals. Each stage is checked against Python accumulation.
- Bitonic sort orders each independent block of up to 64 values using 21 compare-exchange stages. This is a block sort only. Both new tests use the reduction lengths, with signed inputs and duplicates. A large sentinel pads partial sort blocks for the tested input range.
- Inputs use small integer values represented as float32 for exact comparison. General floating-point accuracy, rectangular matrices and performance remain untested.

All 70 size/backend combinations passed on Linux CPU software drivers (PoCL and Mesa llvmpipe). A user reported 35/35 Vulkan checks on an RTX 4080 SUPER at c07dad0 via the WSL bridge. See also [NVIDIA fluid kernel validation](fluids/README.md).

## Try one translation

    python3 ucc.pyz --workgroup experimental/cuda/scan.cu -o scan.comp

This opt-in mode targets OpenCL and Vulkan with 64 threads per block. It handles direct buffer indexing, static shared float arrays of length 64, standalone barriers and the specific loop forms in the examples. Use trusted sources only. The frontend cannot prove barrier convergence, bounds or race freedom. Review output before running. It does not generate the host dispatches or a CPU implementation.

For WSL users who already have a trusted Windows Vulkan runner bridge, set UCC_VK_RUNNER to its absolute path when running the Vulkan tests. Check the printed device for each kernel. See [the hardware setup](../validation/RTX4080-SUPER.md). The bridge is external and executes with your permissions.

Run `python3 -S experimental/test_workgroup.py` to check the portable frontend, rejection cases and setup prompt without a GPU.
