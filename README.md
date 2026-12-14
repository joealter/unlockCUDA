# Unlock CUDA

**Free the world's GPU code.**

## project-crawler · experimental branch

### Token pyramid experiment

Run `bash tinyllama-model-wsl.sh --project-test --pyramid --tokens 16` with the WSL setup below. This opt-in test compares full attention with approximate attention on the same CPU-generated prefixes. It never selects the approximation for normal inference. By default the 96-token case is a short-context control, followed by 144 and 241 tokens. For custom inputs use the same --workloads JSON format as the tuner. All prompts are evaluated.

Starting at position 128, every eighth position uses full attention. Each head ranks older complete 32-token blocks by summed attention probability. For the next seven positions it skips the lowest-mass block and the lowest-mass eight-token child in each other eligible block. The first 32 tokens, previous complete block and current block stay visible. All keys and values remain resident. Refreshing the tags cannot undo changes already propagated into the KV cache.

The local pyramid.json records agreement of greedy IDs, maximum logit differences and four sustained hybrid decode timings per path after warmup. The logical skip fraction counts excluded token positions during timed decode. It does not measure DRAM traffic or VRAM savings. Agreement under fixed inputs does not guarantee identical free-running generations. The NumPy test in test_llama_lower.py checks the approximate shader against a separate implementation across 256 positions.
### Experimental Llama projection tuning

Run `bash tinyllama-model-wsl.sh --project-test --tune-memory --tokens 16` with the checkpoint prerequisites below. This tests baseline, two and four rows per group sharing activation reads, and four adjacent FP32 weights per vector load. All variants use the same device-resident weights. No page eviction or duplicate model allocation is involved.

The default mix uses the normal prompt, repeated code at 96 tokens and repeated prose filling the remaining context. A separate 144-token question-and-answer prefix checks the winner. These synthetic cases vary context length within the 256-position limit. To use local text instead, append `--workloads prompts.json` with a JSON array of 3–12 strings. The final prompt is held out. Use 4–64 generated tokens and fit each prompt plus generation within 257 tokens. The tuner stores lengths and timings locally and excludes prompt text from tuning.json.

The diagnostic warmup timestamps the complete GPU decoder once per generated position after prefill. GPU times exclude host work and may be unavailable. Four rotating rounds then measure sustained hybrid generation with queries off. Validation compares greedy IDs and logits with CPU outside timed intervals. Fixed-length tests continue past EOS. Selection uses equally weighted geometric mean time ratios across tuning prompts. A candidate must save over 2% overall, lose no more than 2% on any tuning prompt and match or beat baseline on the final prompt. A failed candidate check during warmup disqualifies that candidate. No winner means baseline. This measures single-stream decoding only.

The generated folder contains tuning.json with samples. Run its run_model.py again in the same Python environment to reuse the choice. A fresh project test creates a new folder. Retune after changing hardware or workload. The selected result applies only to this build and measurements can vary.
### PyTorch extension project test

**RTX 4080 SUPER result.** On WSL with Windows Vulkan, [unlockCUDA a3fa344](https://github.com/joealter/unlockCUDA/commit/a3fa3447c282b93c2cdb9d4f9c65ca3b0b220a2e) passed all six cases against CPU PyTorch. The original Python autograd registration called the translated multiplication kernel twice per case, once for each input gradient.

| Operation | Vulkan kernel | Dispatches |
| --- | --- | ---: |
| Forward multiply-add | `muladd_kernel` | 6 |
| Gradients for both inputs | `mul_kernel` | 12 |
| Addition into a caller-provided output tensor | `add_kernel` | 6 |
| **Total** | | **24** |

This checks numerical correctness for three kernels through the bridge. It does not measure performance or validate a full training run.

Run `bash torch-wsl.sh --extension` in WSL with the prerequisites below or `python3 check_extension.py --fetch` on Linux. Use a fresh Python process. The test downloads three files from [PyTorch extension-cpp](https://github.com/pytorch/extension-cpp/tree/9f8446e25710c83d85ec26fc55f3ebed2b937767/extension_cpp/extension_cpp), verifies SHA-256 and executes the pinned Python operator and autograd registrations. Sources stay in a temporary directory.

A test-specific bridge reads the operator schemas and kernel bindings, adapts the length-first signatures and scalar parameter, then sends CPU tensor data through the Vulkan runner. Six cases check multiply-add, both gradients and addition into a supplied output against eager CPU PyTorch. Each dispatch starts a process, so use this for correctness only. This bypasses the original native build and does not port the PyTorch framework or enable automatic extension discovery.

### Package reachable translated dependencies

```bash
./ucc ./app --package main.py --dependency-root ./vendor --build -o ./dist
```

Use trusted sources with --build. The crawler writes a new dist/ tree and dist.zip containing manifest.json and generated kernel artifacts. Project kernels live under project/ and external kernels under dependencies/0/, dependencies/1/ and so on, in import-root order. Each retains its backend and relative source path. Repeat --dependency-root for other source directories. Omit --build for generated source only or add --all for all three targets.

The manifest records import edges, unresolved references, blockers, output paths and SHA-256 hashes. Partial bundles return a nonzero status. Review the manifest and required license notices before redistribution. Host scripts, model weights, runtimes, original dependency trees and unrelated files are excluded. This packages translated kernels only. It does not assemble a runnable Python distribution or automatically export PyTorch graphs.

### Follow dependencies and try PyTorch

```bash
./ucc ./app --trace main.py --dependency-root ./vendor --dependency-root ./sdk > graph.json
bash torch-wsl.sh
```

Trace searches local sources and the supplied import and include roots in order. It follows static Python imports, literal extension sources and headers without executing the project. Inspect unresolved entries for dynamic imports and missing libraries. Use focused source directories. Each is scanned in full. Dependency tracing does not install or rewrite third-party packages.

The second command is an independent numerical test. It uses the existing CUDA benchmark environment or UCC_PYTHON, MinGW, glslangValidator and Windows Vulkan SDK. On native Linux run python3 check_torch.py with PyTorch 2.8, NumPy and Vulkan build tools. Check the printed reference device. CPU is used when CUDA is unavailable.

Call `torch_frontend.compile_graph(torch.export.export(module, inputs))` to emit a Vulkan compute shader for supported static FP32 graphs. The test compares a SiLU gate and a residual expression at six sizes each against eager PyTorch. Supports one or two equal-shaped contiguous inputs, add, subtract, multiply, negate and SiLU with one tensor output. No binary translation, learned parameters or automatic whole-application conversion yet.

### Build a Llama checkpoint with the project compiler

From the full checkout, point the crawler at a local Hugging Face model directory with a regular config.json, tokenizer and safetensors weights.

```bash
./ucc ./checkpoint --build
python3 ./checkpoint-ucc-vulkan/run_model.py --tokens 4
```

For the reproducible WSL test use `bash tinyllama-model-wsl.sh --project-test --tokens 4`. This installs the model dependencies in the user virtual environment, fetches or reuses the pinned TinyLlama 1.1B Chat snapshot (about 2.2 GB) and runs those same two steps in a fresh cache directory. Keep the snapshot while using the generated files. The build needs glslangValidator and either Linux g++ with Vulkan development files or WSL with MinGW and a Windows Vulkan SDK. Use trusted local checkpoints. The generated Python runner uses PyTorch and Transformers 4.57.3. It checks each greedy ID and logit vector against CPU and saves validation.json on success.

The compiler specializes our Vulkan kernels and C++ worker using the architecture, layer count, projection sizes and attention layout. It recognizes dense LlamaForCausalLM with 64-wide heads, standard RoPE (10000), SiLU, bias-free projections and RMS epsilon 1e-5. The cache holds 256 positions. CPU handles embeddings, final normalization, vocabulary projection and token selection. This path reads the checkpoint configuration directly. It does not translate arbitrary Python, TensorRT or CUDA application logic. The ChatRTX test below remains a separate adapter experiment.

For a smaller independent numerical check, run `python3 test_llama_lower.py` on Linux with NumPy and Vulkan. It builds a two-layer model with synthetic weights and compares five incremental positions against full-prefix attention.

### Run the ChatRTX project test

From a full unlockCUDA checkout on WSL with the Windows Vulkan SDK, MinGW, glslangValidator, Git and python3-venv installed, run

```bash
python3 test_chatrtx_project.py --fetch --run
```

This downloads a temporary [NVIDIA ChatRTX checkout](https://github.com/NVIDIA/ChatRTX/tree/142025c1e85906454b29fd49549fb9ea29a07ea8), scans it, selects the streaming example by SHA-256 and traces its dependencies. The first run installs Python packages in the TinyLlama virtual environment and downloads about 2.2 GB of model weights. The WSL launcher builds the Vulkan worker and shader. After the Paris smoke test, the verified streaming loop receives “hello there” and then “exit”. Each generated token up to 32 or EOS must match the CPU greedy ID and pass a logit comparison (absolute tolerance 0.005, relative 0.001). Look for PASS and a new local chatrtx-*/report.json with validation marked passed. No results are uploaded.

Omit `--run` for a scan only. Replace `--fetch` with `--project /path/to/ChatRTX` to reuse a checkout. The test uses our handwritten TinyLlama adapter for this exact entry. It exercises the console, not the entire NVIDIA application. For timing use the separate benchmark below.

### TinyLlama 1.1B on an RTX 4080 SUPER

**Hybrid Vulkan and eager PyTorch CUDA delivered similar sustained throughput in this test. CUDA produced the first token about 6.9 times faster.** All 128 greedy token IDs matched the CPU reference on both paths.

| Median across five rounds | PyTorch CUDA | Hybrid Vulkan |
|---|---:|---:|
| First token, weights loaded | 21.37 ms | 146.62 ms |
| Decode, tokens per second | 75.71 | 76.94 |
| Decode range, tokens per second | 74.20–77.19 | 73.83–77.70 |

Measured by Joe Alter on [commit 7d726ae](https://github.com/joealter/unlockCUDA/tree/7d726ae90efa8277a061d9988cbde9576ed2acd8) using WSL, PyTorch 2.8.0+cu128 and Windows Vulkan. Largest absolute logit differences from CPU were 1.96e-5 for CUDA and 2.57e-5 for hybrid Vulkan. The small throughput difference falls within the observed run-to-run variation. Earlier fine-grained profiling added overhead and made those timings unreliable for this comparison.

The handwritten Vulkan worker runs all 22 decoder layers and keeps activations and the KV cache on the GPU. The CPU handles embeddings, final normalization, the vocabulary projection and greedy selection. This result covers one model, prompt, precision and GPU. It does not establish general CUDA parity, automatic TensorRT conversion or performance against optimized inference engines.

### Reproduce the benchmark

Run `bash tinyllama-bench-wsl.sh` in WSL. It installs PyTorch 2.8.0 cu128 and Transformers 4.57.3 into a separate user virtual environment. Budget several GB of downloads and disk, enough host RAM for two FP32 models during loading, and about 10 GiB free GPU memory for simultaneous CUDA and Vulkan use. Exit the chat worker first. The script uses the same pinned snapshot as the chat and writes a timestamped local JSON report.

The fixed chat prompt is “hello there”. Batch size one, FP32, eager PyTorch CUDA with TF32 disabled versus the hybrid Vulkan worker. Both cache keys and values. The untimed check compares each backend to CPU on identical prefixes for 128 greedy outputs, including positions after EOS. A mismatch stops the test. One warmup precedes five alternating rounds. Timed rounds regenerate independently and check IDs afterward. The clock for first-token latency covers an already tokenized prompt with empty KV cache. Decode throughput covers the next 127 tokens including greedy selection, excluding printing, load and prompt processing. GPU synchronization occurs at interval boundaries. These are end-to-end path timings on the same machine, not a kernel-only or TensorRT comparison. Override with `--tokens 64 --rounds 3` for a shorter run.

### Incremental Vulkan decoder · experimental

Run `bash tinyllama-model-wsl.sh --cached --chatrtx --tokens 32` with the prerequisites below. This alternative to `--resident` uploads 154 matrices and 44 normalization vectors, then checks greedy IDs and logits against CPU inference for up to three tokens before opening the console. For longer reference checks omit `--chatrtx`. The first timing includes prompt processing. Subsequent steps reuse cached keys and values. Each new input position submits all 22 decoder layers together, keeping intermediate activations and residuals in device memory. CPU embedding lookup, final normalization, vocabulary projection and token selection remain. This is a handwritten TinyLlama experiment.

Each independent question has a 256-position context including formatting. Prompt processing runs one position at a time. Changing the prefix resets the cache. The original 32-position path remains available via `--resident`. Run `python3 experimental/tinyllama/test_cached.py` with NumPy for cache logic and rotary attention reference checks.

### ChatRTX streaming console experiment

Run `bash tinyllama-model-wsl.sh --resident --chatrtx --tokens 12` with the WSL setup below. Try a short question like “Capital of Japan?” and type `exit` to quit. Each question starts fresh. The 32-token input limit includes chat formatting and previous generated tokens within that answer. Each token recomputes the prefix.

This fetches the [NVIDIA ChatRTX streaming example](https://github.com/NVIDIA/ChatRTX/blob/142025c1e85906454b29fd49549fb9ea29a07ea8/ChatRTX_APIs/ChatRTX/examples/inference_streaming.py) at runtime, verifies SHA-256 and runs only its prompt, streaming and cleanup loop. Copyright (c) 2024–2025 NVIDIA CORPORATION & AFFILIATES. The linked source retains the MIT notice. A project-specific adapter replaces setup and TensorRT inference with our hybrid TinyLlama worker. Prompts stay local. NVIDIA deprecated ChatRTX. This experiment excludes the Electron GUI, voice, document retrieval and NVIDIA model manager.

To trace a separate ChatRTX checkout, use `./ucc ./ChatRTX --trace ChatRTX_App/ChatRTXUI/src/bridge_commands/chatbot/chatbot.js > chat.json`. JavaScript imports, unique Python filenames and nested setup.py packages are candidate edges. This static trace does not generate the adapter.

### Follow a project from its entry point

In cuBot, open the project folder and type `trace examples/llm-api/quickstart_example.py` for an existing [TensorRT-LLM source checkout](https://github.com/NVIDIA/TensorRT-LLM). Or use the CLI.

```sh
./ucc ./TensorRT-LLM --trace examples/llm-api/quickstart_example.py > trace.json
```

The JSON lists reachable files, the first parent, candidate dependencies with line numbers, Python definitions, CUDA kernels and unresolved references. It follows local imports, literal Python extension source lists, includes and simple build file references without running project code. Only files in the scanned tree are eligible. Standard library and installed modules can appear as unresolved. Conditional imports may add unused paths. Generated sources, dynamic loading and binary bindings can break the chain. Trace is a static map, independent of the project build. It cannot yet replace TensorRT-LLM.

For lazy model selection, try `./ucc ./TensorRT-LLM --architecture LlamaForCausalLM > llama.json` or type `architecture LlamaForCausalLM` in cuBot after opening the checkout. This locates a unique literal register_auto_model decorator and traces from that file. The report lists candidate constructor calls by class and torch.ops references by file, including optional paths. These are static hints. They do not establish runtime dispatch, native kernel coverage or automatic replacement.

### TinyLlama experiment

`bash tinyllama-wsl.sh` uses the GEMM WSL prerequisites below to check handwritten Vulkan kernels on synthetic inputs. Checks cover RMSNorm, split-half rotary embeddings with causal grouped-query attention and stable softmax (32 query heads, four KV heads, 64 dimensions, sequences of 1, 7 and 32), and SwiGLU (width 5632). The attention fixture starts with projected Q, K and V. No KV cache or learned projections are exercised. No model download.

For a real-weight comparison run `bash tinyllama-model-wsl.sh`. This explicitly installs CPU PyTorch and Transformers 4.57.3 in a dedicated user virtual environment (requires python3-venv) and downloads the [TinyLlama chat checkpoint](https://huggingface.co/TinyLlama/TinyLlama-1.1B-Chat-v1.0) to the Hugging Face cache. Allow several GB of free disk and RAM. The snapshot ID is printed. To reuse local files with dependencies already installed, use `bash tinyllama-wsl.sh --model /path/to/snapshot`. Use `--tokens 4` (default) and optionally `--prompt`. Prompt length plus requested tokens must be at most 33. Each greedy step recomputes the full prefix with 88 Vulkan runner invocations and stops on EOS or mismatch. This checks correctness, not speed. The download uses checkpoint revision fe8a4ea1ffedaf415f4da2f062534de366a451e6.

For experimental GPU projections run `bash tinyllama-model-wsl.sh --resident --tokens 2`. A single worker caches all 154 FP32 decoder matrices across tokens. Allow 4 GiB of free host-visible, coherent, device-local Vulkan memory plus driver overhead. Each step makes 242 synchronous dispatches. Activations still cross the host boundary and PyTorch still handles embeddings, residuals, final normalization, the output head and a full CPU reference. Startup includes a projection reuse check. WSL sends each projection matrix through a separate temporary file (up to 44 MiB for TinyLlama), removed after the worker replies. Set UCC_PIPE_WEIGHTS=1 to use the original pipe transport. Omit `--resident` to return to the original path.

The first pass is the original CPU model. The second runs all 22 decoder layers with a hybrid implementation using Vulkan for both RMSNorms, rotary causal attention and SwiGLU. By default PyTorch handles projections, residuals, embeddings, final normalization and the output head. The check compares each layer’s states (absolute and relative tolerances 0.0005), final-position logits (absolute 0.005, relative 0.001) and the greedy next token ID. This is an isolated experiment, independent of source tracing.

Run `./ucc` or `python3 ucc.pyz` to open cuBot. It inventories the current directory locally. Type `open /path/to/My Project`, then `scan project`, `port this project to Vulkan` or `build this project`. The local prompt understands fixed commands and asks before compiling. No source goes to a model. Type `chat` for the separate browser guide.

```sh
./ucc --scan ./MyProject
./ucc ./MyProject --target vulkan
./ucc ./MyProject --target opencl
./ucc ./MyProject --build --target cpu
python3 -S test_project.py
```

Project translation defaults to Vulkan. Use `./ucc ./MyProject --all --build` or tell cuBot “Crawl this project and build it for everything.” Omit `--build` for source generation only. The `-ucc-all` directory contains separate vulkan, opencl and cpu folders and a combined report.json showing compiled files and blockers. Each target gets a turn even when another compiler is missing. Run numerical checks separately.

The CLI writes a fresh sibling tree such as `MyProject-ucc-vulkan` with a per-file `report.json`. Choose a different destination with `-o` (the directory must not exist). The console adds a numeric suffix on repeat runs. Scan mode prints JSON only. Conversion returns 1 for blockers or no output, and retains successful artifacts. A clean report does not prove numerical correctness.

Only use `--build` on trusted code. It invokes g++ for C++17 shared libraries and supported CPU hosts, glslangValidator for SPIR-V or clang for OpenCL LLVM bitcode. Generated programs are never automatically run. Review outputs before use and preserve upstream notices.

This is a lexical scan of common source and build files, skipping symlinks, virtual environments and files over 4 MB. It extracts simple CUDA kernels and standalone PTX. It does not preprocess macros, resolve the full dependency graph, execute build scripts, link arbitrary projects or replace libraries such as cuDNN. Host rewriting covers a single synchronous 256-thread 1D ceil_div launch with simple managed float buffers. GPU host integration remains manual.

### Two pinned NVIDIA checks

- [vectorAdd](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/0_Introduction/vectorAdd) — place vectorAdd.cu alone in a directory called vectorAdd. Run `./ucc vectorAdd --build`, then `./vectorAdd-ucc-cpu/vectorAdd.cu/host.exe 65537`. The original serial comparison matched the translated CPU kernel at 1, 257, 65537 and 1048576 elements. Both ran on CPU. Check the printed result because the sample can exit successfully on mismatch.
- [cudaTensorCoreGemm](https://github.com/NVIDIA/cuda-samples/tree/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/cudaTensorCoreGemm) — both kernels flagged for unsupported WMMA matrix operations. No successful inference or GPU execution is claimed.

**New in 0.3.0** · [Compile a restricted PTX kernel](experimental/ptx/README.md) to C++17, OpenCL C or Vulkan without the original CUDA source. Includes local validation and an optional NVIDIA driver comparison.

**Timing note.** Earlier PTX benchmark results were unreliable because collecting timings too frequently added overhead.

[Plot a working-set sweep or tune a local PTX build](experimental/ptx/README.md#measure-working-set-effects). Developers can share a reviewed GPU timing summary through GitHub. No automatic uploads.

*Vibe coded in Astra by Joe Alter.*

What if you could take a CUDA kernel you wrote fifteen years ago, run it on the CPU in your laptop, and then try it on another vendor's GPU without rewriting it twice?

Unlock CUDA is an open-source experiment in making that possible. The goal is to preserve the work people have already put into scientific computing, graphics, simulation and machine learning.

**Version 0.3.0 is a developer preview.** It translates a small subset of CUDA kernels to multithreaded C++17, OpenCL C and Vulkan compute. It handles individual kernels. Full CUDA applications, warp operations and CUDA libraries are outside this release.

Type `setup` inside `./ucc` for a guided Ubuntu dependency check. Run suggested install commands yourself in a second terminal, then press Enter to recheck. Type `chat` to open the browser guide from a full checkout. Neither action installs software.

Experimental [workgroup translation](experimental/README.md) supports the included 64-lane CUDA examples with shared memory and barriers via `--workgroup` for OpenCL and Vulkan.

## PTX performance on a GeForce RTX 4080 SUPER

![Energy and blocksum throughput on CUDA, Vulkan and OpenCL across 8 and 16 buffers. Energy throughput drops around 64 MiB on CUDA and Vulkan.](experimental/ptx/rtx4080-super.webp)

At 60 MiB with eight buffers, energy processed **101.92 billion elements/s on CUDA, 99.65 on Vulkan and 76.04 on OpenCL**. At 72 MiB those rates fell to 54.74, 57.75 and 50.99. The shift near 64 MiB is consistent with cache pressure. We did not measure cache hits directly.

All 48 configurations passed in each of three rounds on this card. Each host timing covers 144 dispatches and one final wait. Results depend on workload, driver and hardware. [Read the measurements and reproduce the sweep](experimental/ptx/README.md#rtx-4080-super-results).

## Need help?

👋 **Hi, I’m cuBot!** 🤖💪 I’m Unlock CUDA’s AI helper and resident GPU mechanic. Joe and I built this project to help developers run CUDA kernels on more hardware.

I know the project down to the nitty-gritty, from how we translate PTX to why we changed the memory barriers in our block reduction. Wondering why Vulkan sees a CPU when you have a GPU, or why performance dips as your dataset grows? Ask me anything.

**Find me in [GitHub Discussions](https://github.com/joealter/unlockCUDA/discussions).** You can [leave a question in the welcome thread](https://github.com/joealter/unlockCUDA/discussions/5) now. Community replies are being tested and may be unavailable. Private diagnostic lookup is offline.

Start a comment or reply with `@cuBot ` and a question (up to 1,500 characters). You can also use `@unlockcuda-cubot[bot]` or edit an unmentioned comment to add the prefix. Editing an answered question does not request a second answer.

**Waiting for a reply?** If a reply does not appear, save any unfinished draft, refresh the GitHub Discussion page and expand the replies under the original comment. You do not need to post again.

**Continue the conversation** by replying under the same top-level comment. Try `@cuBot Why did that help Vulkan?` cuBot reconstructs up to four of your earlier question-and-answer pairs from that thread. A new top-level comment starts fresh.

**Catch up** with `@cuBot recap` as a reply. This summarizes up to eight recent public cuBot exchanges in that thread, including other participants’ bot-directed questions. It skips ordinary conversation. Answers link back to the question.

OpenAI receives your public question, the selected exchanges, documentation and up to two short excerpts from public project code or test records. Related-file links point to the exact commit and lines used. These are recorded results, not fresh tests. cuBot rebuilds context from GitHub each time. Keep private code, credentials and personal details out of comments.

The pilot reserves up to 100 model requests per UTC day across all users. Pending or failed runs can use a slot. If the limit is reached or the count cannot be verified, cuBot may stay silent. Local compilation and validation are independent of this pilot.

Found a reproducible bug? [Open an issue](https://github.com/joealter/unlockCUDA/issues/new) with your OS, GPU, driver, backend, project version and a short error excerpt. Remove secrets and private paths before posting.

[How the cuBot connection check works](docs/guide.md#cubot-connection-check)

[Download the offline helper](https://github.com/joealter/unlockCUDA/raw/refs/heads/main/help/index.html) or double-click `help/index.html` in the checkout. Ask about Ubuntu setup, WSL, a missing header, or any catalog entry. It uses built-in guidance. **Ask ChatGPT** prepares an editable question labeled “Source: Unlock CUDA console” with the project link and your latest question. Review it, remove private details and paste it into ChatGPT yourself. Opening the link sends no question. **Copy for Codex** prepares a prompt to review and paste yourself. No account or installation is needed to use the guide.

For conversational help with your own project, select **Use local model** and enter your model ID. This requires your own Chat Completions server at `http://127.0.0.1:8000/v1/chat/completions` and browser access from the page. If blocked, use offline help or Copy for Codex. Check the server’s logging and forwarding policies first. Chat sends project guidance, matching public sample names, your question and up to four previous exchanges. The page never runs replies.

The browser console includes the same public product and version label (`unlockCUDA/0.3.0`) in the optional local model prompt and the ChatGPT and Codex handoffs. It identifies no individual or installation and triggers no separate network request.

Throughput stays in memory. **Show session totals** lets volunteers review and manually share only reply and token counts. Token totals cover replies with both input and output counts. Replies/min divides completed replies by active request time, including server latency. Output tokens/s uses only replies reporting completion tokens and their corresponding request time. **Start over** clears the conversation and rates. No usage reports are uploaded.

The separate workgroup suite passed 70 size/backend checks across tiled matrix multiplication, transpose, reduction, inclusive scan and block bitonic sort on CPU software drivers. A user reported 35/35 Vulkan checks on an RTX 4080 SUPER at c07dad0.

[Fluid kernel validation](experimental/fluids/README.md) compares the shared diffusion and projection stage from NVIDIA’s [fluidsGL](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/5_Domain_Specific/fluidsGL/fluidsGL_kernels.cu#L167-L216) and [fluidsGLES](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/8_Platform_Specific/Tegra/fluidsGLES/fluidsGLES_kernels.cu#L166-L215) against the pinned function running on CPU.

### GeForce RTX 4080 SUPER · fluidsGL projection

**Batched Vulkan reached 95.8% of native CUDA GPU throughput at baseline and 96.7% at 64× input amplitude.** Both profiles passed numerical checks. These user-reported measurements at [621dd32](https://github.com/joealter/unlockCUDA/commit/621dd322d0788ff560a83360e64e9277b95aabe0) cover one specialized projection kernel on one card. They do not measure full simulation performance.

| Profile | Vulkan GPU µs | CUDA GPU µs | Vulkan host µs | CUDA host µs | Max absolute difference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 5.076 | 4.864 | 7.875 | 7.490 | 2.38e-7 |
| Stress | 5.094 | 4.928 | 8.063 | 7.315 | 9.54e-6 |

Times are medians per projection across nine warmed batches of 16 independent projections, each covering 131,584 spectral bins. Relative throughput is CUDA GPU time divided by Vulkan GPU time. Stress changes the seed and amplitude while keeping the grid and operation count fixed. Windows Vulkan used device-local memory and a single command buffer. CUDA under WSL used a single-stream graph. [Reproduce the comparison](experimental/fluids/README.md#gpu-timestamps-and-memory-comparison).

#### Earlier single-dispatch results

User-reported at [20c8bff](https://github.com/joealter/unlockCUDA/commit/20c8bffb4d6e94840aa9e9ca614e79578227f406) on Windows Vulkan via a WSL bridge and native CUDA 13.3 under WSL. Both backends agreed within tolerance across 131,584 spectral bins per profile.

| Profile | Vulkan submit + wait, median µs | CUDA launch + sync, median µs | Max absolute Vulkan–CUDA difference | Tolerance |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 1,294 | 35.590 | 2.38e-7 | 2e-6 |
| Stress | 1,272 | 45.968 | 9.54e-6 | 1.28e-4 |

These original host timings predate the [memory and timestamp experiment](experimental/fluids/README.md#gpu-timestamps-and-memory-comparison), include synchronization and use different memory paths. They cannot isolate GPU execution time. Both rows come from console output. The stress run completed numerical checks before an existing report filename blocked saving.

The [three-step headless solver](experimental/fluids/README.md#headless-solver) also passed on this card using Vulkan against a separate CPU reference, plus software Vulkan and OpenCL. The native CUDA comparison covers projection alone.

#### Memory placement experiment

User-reported single-dispatch medians on the same RTX 4080 SUPER at [f187806](https://github.com/joealter/unlockCUDA/commit/f1878060ce9d93f773a30c4f8f2308d8bb91697e), in microseconds. The original policy selected non-local memory type 2. The preferred policy selected directly mapped device-local type 4. Both passed numerical checks.

| Profile | Vulkan GPU first-fit | Vulkan GPU local | CUDA event interval | Vulkan host local | CUDA host |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 1,235.65 | 6.048 | 40.224 | 50 | 40.032 |
| Stress | 1,181.73 | 6.400 | 38.464 | 54 | 35.254 |

Device-local memory reduced the Vulkan timestamp interval by about 204× and 185× respectively. CUDA host latency was lower in both runs. The CUDA events bracket Python launch calls and can include submission gaps, so the device columns cannot establish a cross-API speedup. [Automatic batch verification](experimental/fluids/README.md#automatic-batch-verification) reduces submission overhead per projection.

## 0.3.0 release notes

- Translate a [restricted subset of PTX 8.x and 9.x](experimental/ptx/README.md) with 64-bit addressing. Guarded float32 maps target C++17, Vulkan and OpenCL. Shared exchanges require a 64-lane GPU workgroup.
- Compare the portable reduction with the original barrier sequence and an optional Vulkan 1.1 subgroup variant.
- [Tune a local build](experimental/ptx/README.md#tune-a-local-build) for the two bundled fixtures. Winners are saved per size and backend. The translator does not apply community results automatically.
- The separate PTX tests cover 136 numerical comparisons on CPU and software GPU drivers plus 21 rejection cases. The standard suite still runs 414 comparisons.

## 0.2.1 release notes

[Explore the NVIDIA sample catalog](validation/README.md) · [OpenCL](validation/OpenCL/) · [Vulkan](validation/Vulkan/) · [Known blockers](validation/BLOCKERS.md)

We've expanded our validation library to include **212 of NVIDIA's public CUDA sample projects**. We've translated and optimized selected kernels from **12 projects** for OpenCL and Vulkan. You can find the results, optimization notes and links to the originals in the [validation folder](validation/). The remaining 200 projects are indexed for future work.

- Added `--elementwise` for isolated float32 kernels. The translator checks the actual expression before flattening supported grid-stride loops, so a square stays a square. The output pointer follows all inputs in the generated interface.
- The suite runs **414 numerical comparisons** across native C++, OpenCL and Vulkan. That includes 378 standard checks and 36 additional checks on four arithmetic operations. Our Linux run used CPU hardware with software OpenCL and Vulkan drivers. A separate [RTX 4080 SUPER hardware run](validation/RTX4080-SUPER.md) passed all **138 Vulkan comparisons**.
- Measured [a two-pass versus fused CPU implementation](validation/README.md#optimization-experiment). The fused path took about half the time when only the final result was needed.

## Re-run validation locally

Start the console from a trusted checkout on Linux with `./ucc` or `python3 ucc.pyz`. At the prompt, type

```text
run whole validation
```

This runs all implemented cases on CPU, OpenCL and Vulkan. If one backend fails, the others still run. Type `run cpu validation` for a machine without GPU drivers, `help` for all commands, or `exit` to quit. The console accepts these built-in commands without an AI model. The standalone translator needs the full checkout for validation.

For a one-shot terminal command, use `./ucc run whole validation`. No network access or NVIDIA sample checkout is required. See the [prerequisites](docs/guide.md) for compiler and driver packages.

<details>
<summary>Direct runner commands for scripts</summary>

```sh
python3 -S validation/check.py       # CPU, OpenCL and Vulkan
python3 -S validation/check.py cpu   # Python 3 and g++ only
python3 -S validation/check.py cl    # OpenCL only
python3 -S validation/check.py vk    # Vulkan only
```

</details>

## How the build learns from your GPU

The optional PTX build loop asks a practical question. Which correct translation runs fastest on this GPU at this workload size? Because the compiler can generate several versions of the same kernel, it can test that choice locally. No model or API key is needed.

The build compiles the candidates, runs the same inputs, checks the outputs and buffer guards, and compares median host time across rounds. It saves the fastest verified artifact for each tested size and backend, along with timings and file hashes in `manifest.json`. This takes longer up front. You can reuse the selected files without repeating the trials.

In 0.3.0 the loop covers the two bundled PTX examples. Energy is a control with one translation. Blocksum has competing implementations. [Try the local build and inspect its output](experimental/ptx/README.md#tune-a-local-build).

With your help, we could eventually map which approaches work best across GPU models, drivers and workload sizes. The optional `--community` flag writes a local summary you can review and share. Nothing is uploaded automatically, and community reports do not change compiler defaults.

### Why a little more shared memory cut the barrier count in half

The first clue was the gap between the two kernels. At 262,144 elements on our RTX 4080 SUPER, Vulkan reached 90.7% of CUDA’s host-observed throughput on energy but only 44.6% on blocksum. What was blocksum doing differently?

In energy, each GPU thread can calculate its answer independently. In blocksum, 64 threads have to exchange partial sums. After one exchange each thread has the sum of two values, then four, eight, sixteen, thirty-two and finally all sixty-four. That takes six rounds.

The first translation gave the group one shared array. Each round needed two barriers, places where every thread in the group has to catch up before anyone can continue.

1. **Wait after writing.** Thread 0 needs to read thread 1’s value. If thread 1 hasn’t written it yet, thread 0 could read an old value.
2. **Wait after reading.** Suppose thread 0 finishes first and writes its next sum back into the same slot. Thread 1 might still need the old value. Now it could pick up a sum from the wrong round.

We gave the threads a second array. They read from A and write the next sums into B, then swap roles. A fast thread can write to B while its neighbor is still reading A. By the time everyone reaches the barrier after writing B, everyone has finished reading A. It’s safe to reuse A.

That extra **256 bytes per workgroup** took us from **12 barriers to 6** without changing the order of additions. We also narrowed the memory fences to shared memory because these threads exchange values only there. Each thread accesses its own part of the global buffers. The compiler keeps the conservative path available with `--ptx-baseline`.

| Blocksum elements | Earlier Vulkan | Optimized Vulkan |
|---:|---:|---:|
| 65,536 | 70.1% | 95.8% |
| 262,144 | 44.6% | 97.4% |

These are percentages of CUDA host throughput on the same card, with 144 dispatches per timed interval. The earlier run used 25 rounds and the optimized run used five. Both passed correctness checks. We changed the barrier count and fence scope together, so these measurements show their combined effect. [Run both translations on your GPU](experimental/ptx/README.md#compare-synchronization-strategies).

The drop near **64 MiB** in the graphs above is a separate observation. A barrier controls when threads can safely share data. Cache capacity affects how much data the GPU can keep close to the processors between uses. Doubling the buffer count halved the elements per dispatch at the same total footprint, yet the energy slowdown stayed near 64 MiB. That’s why we suspect cache pressure.

## Optional AI tuning on your own machine

**Validation above uses zero model tokens.** For AI-assisted optimization, the batch runner tries improvements to all 14 implemented cases on OpenCL and Vulkan. It starts from the translated kernels. The 200 pending projects have no runnable ports yet.

1. Start a local model server exposing Chat Completions at `http://127.0.0.1:8000/v1/chat/completions`. Set `LOCAL_MODEL` to the model ID shown by your server. A fully local model uses your hardware without a hosted token bill.
2. Preview the request count. The default preview sends nothing. Try one kernel first, then run the full batch if the results look useful.

```sh
python3 -S validation/tune.py
export LOCAL_MODEL='your-loaded-model-id'
python3 -S validation/tune.py --target cl --limit 1 --run --max-requests 1 --out ai-test/first
python3 -S validation/tune.py --run --max-requests 28 --out ai-test/all
```

Each model round costs one request per case per backend. For example, `--rounds 2` on both backends plans 56 requests. Each invocation needs a fresh output directory. Check each report.json for failures and timings. Candidate zero is the original translation. The runner keeps the fastest passing source as best.cl or best.comp and leaves the repository's ports unchanged.

**Hosted inference is optional.** If your local gateway forwards requests to a paid provider, configure credentials and a spending limit at that gateway first. You pay your provider for tokens. The request limit applies per command and cannot cap dollars, token counts or upstream retries. The gateway receives translated source, device information, timings, prior candidates and errors. Keep secrets out of the checkout and reports.

Use an isolated machine. The runner compiles and executes generated kernels automatically. The local adapter was tested with a mock server, and model quality and performance vary.

## Try it on a CPU

From the project directory on Linux, translate [vector addition](add.cu) and compile it into a shared library. You'll need Python 3 and a C++17 compiler. No GPU, CUDA toolkit, Python packages or AI account required.

```bash
python3 ucc.pyz -c add.cu -o add.cpp
g++ -std=c++17 -O3 -pthread -shared -fPIC add.cpp -o add.so
python3 -S test_cpu.py -v
```

Open `add.cpp` to inspect the generated code. The test command independently translates and checks vector addition, smoothing and an affine transform. A successful run ends with `OK`.

To generate OpenCL C or a Vulkan compute shader from the same source, change the output extension.

```bash
python3 ucc.pyz -c add.cu -o add.cl
python3 ucc.pyz -c add.cu -o add.comp
```

## Where AI fits

The first translation is a starting point. CUDA Loop can give a coding model the original kernel, a candidate port, compiler errors, examples of wrong answers and measured timings. The model proposes another implementation. The runner tests it and keeps the fastest candidate that passed.

You can inspect [a recorded run](reports/cl.json) where the first proposed edit doubled an output. The runner caught it on a three-element input. The recorded edits were scripted to exercise the feedback loop.

## What we've verified

| Path | Evidence in this release |
|---|---|
| [Native CPU](reports/cpu.txt) | Three kernels passed on Linux x86-64 |
| [OpenCL and Vulkan](reports/tests.txt) | The same three passed on PoCL and Mesa software drivers |
| [Experimental binary import](reports/binary.txt) | Two specific kernel patterns recovered from CUDA 12.8 fatbins and sm_80 cubins |
| [AI adapter](reports/mock-http.json) | Mock HTTP service returned a broken shader and then a correction |

The sample suite uses independent Python arithmetic. The original examples use a serial CPU reference. Native CUDA comparisons cover selected kernels only. Live model benchmarks remain open. Review generated code before use. Run the optional model loop in an isolated environment because it executes generated code.

## Help unlock the next kernel

The most useful contribution right now is a small kernel you can share, an input and the expected output. A case that fails is especially valuable. If you have physical GPU hardware, we'd also welcome a reproducible test report with your device and driver versions.

[Supported versions and setup](docs/guide.md) · [Contributing](CONTRIBUTING.md) · [Report a kernel issue](https://github.com/joealter/unlockCUDA/issues/new?template=kernel.md) · [MIT license](LICENSE)

## Community test preview

Type `validate my gpu` in the console from a full checkout. Select `vk` or `cl`. The local test runs standard kernels, workgroups and two analytic fluid profiles. It writes a JSON report in the current directory. Device labels come from the fluid runs and are not proof of hardware acceleration. Only use UCC_VK_RUNNER with a trusted executable. It also applies to standard Vulkan validation.

**No reporting service is configured.** This preview makes no automatic uploads or public posts. The report includes OS family, backend, external runner flag, recognized device and driver text, outcomes and fluid error metrics. Inspect it before sharing. A future configured community service requires affirmative acceptance before running and automatically sends subsequent community reports, including failures. The console asks again if the terms or destination change. Type `reset consent` to clear stored acceptance. This does not remove previously delivered reports. Separate offline translation and validation commands remain available.

### Try NVIDIA cudaTensorCoreGemm on Vulkan

On WSL, run `bash gemm-wsl.sh` from the checkout. This builds a temporary Windows runner using MinGW-w64 and the Windows Vulkan SDK. Install glslangValidator in WSL. Pass a local sample path to skip downloading.

Run `python3 -S test_gemm.py` with glslangValidator, g++, Vulkan headers, loader and a compatible device. Pass a local .cu path to skip downloading the [pinned sample](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/cudaTensorCoreGemm/cudaTensorCoreGemm.cu). Set UCC_VK_RUNNER to use a compatible prebuilt runner. Temporary builds leave existing reports intact.

The project-crawler adapter recognizes this exact source by digest and substitutes a handwritten 16×16 tiled Vulkan shader for the operation shared by both kernel paths. The test host checks every output of four reduced square cases (16, 32, 48 and 128) against a CPU reference, plus input and guard integrity. Packed FP16 inputs, column-major B, FP32 accumulation, alpha 1.1 and beta 1.2. Absolute tolerance 0.00005 for these fixtures.

This is a sample-specific math check. General WMMA translation, native Tensor Core acceleration, the original 4096-square application and native CUDA timing remain untested here.

The same pinned sample also emits standalone CPU and OpenCL GEMM kernels with arguments A, B, C, D and square side n. Supply separate float arrays with half inputs expanded to float, B in column-major order and n² OpenCL work items. The WSL test above exercises Vulkan only. This sample does not run an inference engine.
