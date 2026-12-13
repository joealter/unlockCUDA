# Porting blockers

These are specific gaps found in the pinned [sample collection](README.md). An unreviewed project is not evidence of a blocker. Keep an item open until its acceptance test passes and link the evidence when closing it.

| ID | Example | Missing behavior | Acceptance test |
|---|---|---|---|
| B01 | matrixMul | Two-dimensional threads, shared tiles and barriers cannot be expressed by the current independent 1D runner. | Compare tiled multiplication with a CPU oracle on rectangular arrays including partial tiles. |
| B02 | shfl_scan | CUDA lane masks and shuffle widths need subgroup support or a shared-memory fallback. | Verify every prefix sum on partial and full groups including subgroup boundaries. |
| B03 | simpleStreams, streamOrderedAllocation | A correct arithmetic result leaves transfer overlap and allocation ordering untested. | Verify dependency ordering, buffer reuse and results, then capture a timeline of actual overlap. |
| B04 | simpleZeroCopy, vectorAdd, vectorAddMMAP | Packed test buffers do not exercise host mapping, unified allocation or virtual addressing. | Report backend capabilities and verify host/device visibility and lifetime explicitly. |
| B05 | simpleDrvRuntime, vectorAddDrv, vectorAdd_nvrtc | Driver module loading, runtime interop and dynamic compilation need separate host code. | Compile and load at runtime, execute a known input and check invalid-source diagnostics. |
| B06 | graphMemoryNodes | Fusing operations drops the observable intermediate square. Graph dependencies and allocation nodes remain unported. | Verify both arrays and safe release under repeated graph runs. |
| B07 | simpleVulkan | Graphics buffer sharing and cross-API semaphore ownership are outside the compute runner. | Render and compare several frames with synchronization validation enabled. |
| B08 | oceanFFT | cuFFT needs a backend implementation or a substitute with matching layout and scaling. | Compare impulses, sinusoids and round trips with a direct transform. |
| B09 | deviceQuery | Device properties are API-specific. No arithmetic kernel can replace the host query. | Map comparable capabilities and clearly label unavailable attributes. |
| B10 | customPyTorchKernel | Raw buffers omit tensor ownership, device and stream management. | Run on framework tensors and verify output, shape and synchronization. |
| B11 | All projects | [RTX 4080 SUPER Vulkan](RTX4080-SUPER.md) passed. Physical OpenCL, other vendors and native CUDA comparisons remain open. | Archive identical test inputs, outputs, versions and timings from hardware. |

## Resolved in 0.2.1

An early grid-stride rewrite assumed all loop bodies performed addition. The opt-in elementwise translator now preserves a checked right-hand expression. Python simpleZeroCopy and customPyTorchKernel exercise different math with similar loops. Ambiguous stores, aliasing the output on the right, and unsupported strides are rejected. Grid-stride lowering assumes a full launch over the length.
