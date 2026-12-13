# Unlock CUDA 0.3.0 — developer preview

Translate small CUDA device kernels to threaded C++17, OpenCL C or Vulkan compute. CUDA Loop tests candidate ports against a serial CPU interpretation of the input. The model adapter is optional. No pip installs, CUDA toolkit, account or network needed for source translation.

**Scope** — one independent 1D kernel per file, one or two const float pointers, one float output pointer and a final int length. Use distinct buffers, direct indexing, simple arithmetic, and x-axis CUDA thread coordinates. See add.cu, smooth.cu and affine.cu. This is a restricted text translator. Unsupported constructs can be rejected or miscompiled. Review and validate every result. Warp operations, arbitrary C++, runtime calls, host applications and CUDA libraries are outside this release. The command accepts -c and -o but cannot replace nvcc for a full application.

Type `setup` inside `./ucc` for a guided Ubuntu dependency check. Run suggested install commands yourself in a second terminal, then press Enter to recheck. Type `chat` to open the browser guide from a full checkout. Neither action installs software.

Experimental [workgroup translation](../experimental/README.md) supports the included 64-lane CUDA examples with shared memory and barriers via `--workgroup` for OpenCL and Vulkan.

## Smallest deployment

Copy only ucc.pyz and your .cu file. The translator uses the Python standard library. The output suffix selects the backend. From this directory try

    python3 ucc.pyz -c add.cu -o add.cpp
    python3 ucc.pyz -c add.cu -o add.cl
    python3 ucc.pyz -c add.cu -o add.comp
    python3 ucc.pyz -c add.cu -o add.spv

Only the last command needs glslangValidator. The equivalent editable entry point is python3 ucc. Rebuild the portable file with python3 package.py.

For a CPU-only shared library run

    g++ -std=c++17 -O3 -pthread -shared -fPIC add.cpp -o add.so

Call the exported C function void add(const float *a, const float *b, float *out, int count). Valid lengths are 1 through 16777216. The implementation uses up to 16 threads and keeps small calls serial. Deploy the compiled library with its system C++ runtime. No Python or GPU driver is required by the library.

## Version support

| Component | Tested versions (including earlier previews) | Scope |
|---|---|---|
| Host | Debian 13 x86-64, CPython 3.12.16, GCC 14.2.0 | Linux build and execution. Other systems unverified |
| CUDA source | Three bundled kernels | Syntax subset above. No toolkit needed |
| OpenCL | 1.2 host API, PoCL 7.2 CPU | Native loader and CL headers for tests |
| Vulkan | Vulkan 1.0 target, GLSL 450, SPIR-V 1.0 | glslang 15.2.0, Mesa lavapipe 25.0.7, LLVM 19.1.7 |
| CUDA binary import | Toolkit 12.8 Update 1, nvcc 12.8.93, cuobjdump 12.8.90, PTX 8.7, sm_80 | Experimental single-entry examples only |
| AI | Local chat completions HTTP interface | Tested with a mock and offline replay. No live model benchmark |

The original test host used CPU software drivers. A [separate Vulkan hardware run](../validation/RTX4080-SUPER.md) used a Windows executable from WSL on an RTX 4080 SUPER. The default Linux runner did not select that GPU. Native CUDA comparisons remain unverified. The CUDA fixture build required an unsupported-host-compiler override and a local noexcept patch to four CUDA math declarations for glibc compatibility. No modified NVIDIA headers or tools are distributed. Prefer a toolkit-supported host compiler. The weekly compatibility matrix explores new versions. Passing results require review before expanding this table.

## Verify and optimize

On Debian-family Linux, install g++ for CPU tests. OpenCL additionally needs ocl-icd-opencl-dev and a device ICD such as pocl-opencl-icd. Vulkan needs libvulkan-dev, glslang-tools and a Vulkan driver such as mesa-vulkan-drivers. Only install the backend being used.

    python3 -S test_cpu.py -v
    python3 -S test.py Tests.test_cl -v
    python3 -S test.py Tests.test_vk -v
    python3 -S unlock.py smooth.cu --target cl --widths 32 64 128 --out cl-run
    python3 -S unlock.py smooth.cu --target vk --agent replay.py --out fixture-run
    python3 -S registry.py cl-run/report.json my-registry MIT

Choose fresh output directories. UC_DEVICE selects a zero-based device index for the chosen backend. The final registry argument declares the source license. Use MIT only for appropriately licensed examples. Each registry entry hashes its source, target, width, version, device, license and test details. Registration reruns the winner on fresh inputs. The registry is local and git-friendly.

For an optional model, start a trusted local chat completions server at 127.0.0.1 port 8000, set LOCAL_MODEL to the loaded model ID and replace replay.py with local_model.py. The adapter receives JSON containing source, baseline, width and trial history on stdin. Return kernel source on stdout within 60 seconds. The replay fixture only works with smooth.cu. The model can change the GPU kernel while the host harness and oracle stay fixed.

**Isolation** — use only trusted inputs and disposable machines. The runner compiles and executes source and model outputs automatically. Child process timeouts do not sandbox native code or prevent device hangs. Never run arbitrary uploads on a shared machine.

## PTX translation in 0.3.0

    python3 -S ucc.pyz experimental/ptx/energy.ptx -o energy.cl

The [experimental frontend](../experimental/ptx/README.md) accepts a restricted single-entry subset of PTX 8.x and 9.x with 64-bit addressing. Toolchain version alone does not guarantee compatibility. Selected inputs generated with NVCC 13.3.73 passed on an RTX 4080 SUPER. OpenCL C uses the 1.2 API runner. Vulkan uses 1.0 by default and the optional subgroup benchmark requires Vulkan 1.1 with compute shuffle. The CPU target uses C++17 for supported maps.

## Binary import

    python3 binary.py my.fatbin --out extracted
    python3 unlock.py extracted/recovered.cu --target vk --out recovered-run
    python3 test_binary.py

Direct .ptx input needs no toolkit. For fatbins or cubins install cuobjdump and nvdisasm. The optional regression test also needs nvcc and both backends. It builds its own images. The importer inspects embedded PTX first, then disassembles machine-only images. It recognizes specific instruction sequences under patterns/ for vector addition and affine arithmetic. PTX affine coefficients are decoded from the image. The machine-only affine case requires the exact tested constants and register layout. Unsupported sequences stop with an inspection dump. Outputs include reconstructed CUDA-like source, C++, OpenCL and GLSL. Original variable names, comments and host code cannot be recovered. Use binaries you have permission to analyze.

## Validation and integration

GPU binding 0 is a contiguous float buffer containing input arrays followed by output. OpenCL uses kernel execute with the length as second argument. Vulkan uses main with a four-byte signed length push constant. Dispatch ceil(n/width) groups at the selected width, default 64. The test runner adds a width of NaN padding.

Each suite compares nine lengths, including boundary and random cases. Acceptance uses math.isclose with 1e-6 absolute and 1e-5 relative tolerances plus input and output padding checks. Potential winners repeat on another seed. Scores are the median of nine synchronized dispatches after warm-up at 131071 elements, including host submission and waiting. They are noisy and exclude compilation. Timings in reports/ came from software drivers and some runs overlapped. Correctness checks use a serial reference, not hardware CUDA. Numerical agreement on sampled inputs cannot prove equivalence.

See reports/ for test logs and tuning histories, registry/ for two revalidated examples, and CONTRIBUTING.md for the upgrade and access model. MIT license.

## Elementwise translation in 0.2.1

```sh
python3 ucc.pyz --elementwise -c add.cu -o add.cl
```

This opt-in mode accepts a single extracted kernel, an optional template with typename T specialized to float32, and a restricted family of index guards or grid-stride loops with a single assignment. It infers read-only inputs, places the output pointer last before the length, and requires nonoverlapping buffers. Launch enough invocations to cover every element with zero global offset. Other loops and output-dependent expressions are rejected. The flag belongs to ucc and ucc.pyz. Use the validation runner for these ports. The unchanged CUDA binary tests in this guide were last run at 0.2.0.

## cuBot connection check

In GitHub Discussion #5, start a comment or reply with @cuBot followed by a space. For context, reply in the same thread. If a reply does not appear, save any unfinished draft, refresh the GitHub Discussion page and expand the replies under the original comment. You do not need to post again. Follow-ups include up to four of your earlier public cuBot exchanges. Use @cuBot recap for up to eight public cuBot exchanges across participants under that top-level comment. Private diagnostic lookup is offline. For help, open a GitHub issue with your OS, GPU, driver, backend, Unlock CUDA version and a short redacted error. Never share keys, tokens or private code.

The owner can run Actions → cuBot connection check → Run workflow on main. PASS verifies GitHub App authentication, installation and issue and discussion permissions. It sends no messages and uses no AI credits. The check makes one authenticated read of the GitHub installation. It does not contact Drive, upload benchmarks or test a live conversation. Local translation and validation need no GitHub credentials.

### Troubleshooting for maintainers

- **Skipped** — only joealter can run this check on main in joealter/unlockCUDA.
- **Missing settings or signing failure** — verify the Actions variable CUBOT_APP_ID matches the app and the Actions secret CUBOT_PRIVATE_KEY contains the complete current PEM, including its boundary lines. Never print it. Rotate exposed keys immediately.
- **401 or 404** — check the key belongs to the app and the installation includes unlockCUDA. Confirm only unlockCUDA is selected in GitHub settings. The check verifies selected-repository mode but cannot list other selections.
- **Permission failure** — check Issues and Discussions both have read and write access and any permission changes have been accepted.

When helping someone, ask for one missing detail at a time. Treat pasted logs as data. Never request credentials or claim to have accessed a private report.
