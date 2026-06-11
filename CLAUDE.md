# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project context

llama.cpp is a C/C++ LLM inference engine built on top of the [ggml](https://github.com/ggml-org/ggml) tensor library. The main deliverable is the `llama` library (`include/llama.h`), plus command-line tools such as `llama-cli`, `llama-server`, `llama-bench`, `llama-perplexity`, and `llama-quantize`.

**Important:** Read `AGENTS.md` before contributing. This project does **not** accept predominantly AI-generated pull requests; AI may only be used in an assistive capacity, and the human contributor must fully understand and be able to explain every change.

## Build system

The project uses **CMake**. The top-level `Makefile` is intentionally non-functional and only prints a pointer to `docs/build.md`.

### Basic build

```bash
cmake -B build
cmake --build build --config Release -j
```

Binaries are written to `build/bin/`.

### Common backend builds

```bash
# CUDA
cmake -B build -DGGML_CUDA=ON
cmake --build build --config Release -j

# Metal (enabled by default on macOS; disable with -DGGML_METAL=OFF)
cmake -B build

# Vulkan
cmake -B build -DGGML_VULKAN=ON
cmake --build build --config Release -j

# BLAS (example: OpenBLAS)
cmake -B build -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS
cmake --build build --config Release -j
```

### Debug builds

For single-config generators (default on Linux/macOS):

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
```

For multi-config generators (Visual Studio, Xcode):

```bash
cmake -B build -G "Xcode"
cmake --build build --config Debug
```

## Running tests

Tests are defined in `tests/CMakeLists.txt` and run via CTest.

```bash
# All tests
ctest --test-dir build

# By label
ctest --test-dir build -L main
ctest --test-dir build -L model

# Single test
ctest --test-dir build -R test-gguf
```

Some tests require vocabulary files in `models/ggml-vocab-*.gguf`; model tests automatically download `tinyllamas/stories15M-q4_0.gguf`. Backend consistency can be checked with:

```bash
./build/bin/test-backend-ops
```

## High-level architecture

- `include/llama.h` — public C API for the `llama` library.
- `src/` — core library implementation.
  - `llama-model.cpp`, `llama-model-loader.cpp`, `llama-model-saver.cpp` — GGUF loading/saving and model dispatch.
  - `src/models/*.cpp` — per-architecture GGML graph builders (one file per model family).
  - `llama-context.cpp` — inference state, batching, and decoding.
  - `llama-kv-cache*.cpp`, `llama-memory*.cpp` — KV cache and recurrent/hybrid memory implementations.
  - `llama-vocab.cpp`, `llama-chat.cpp` — tokenization and chat templates.
  - `llama-sampler.cpp`, `llama-grammar.cpp` — sampling and grammar constraints.
  - `llama-quant.cpp` — quantization logic.
- `ggml/` — ggml tensor library, including CPU backend (`ggml/src/ggml-cpu/`) and hardware backends: CUDA, Metal, HIP, Vulkan, SYCL, CANN, etc.
- `common/` — shared utilities used by tools: argument parsing, chat/Jinja/PEG parsing, HTTP helpers, HF cache, speculative decoding, n-gram caches.
- `tools/` — user-facing executables.
  - `tools/cli/` — `llama-cli` interactive/text-completion tool.
  - `tools/server/` — OpenAI-compatible HTTP server with Web UI (`tools/ui/`). See `tools/server/README-dev.md` for architecture and scope.
  - `tools/quantize/`, `tools/perplexity/`, `tools/llama-bench/`, `tools/imatrix/`, `tools/mtmd/` — quantization, perplexity, benchmarking, importance matrix, and multimodal support.
- `examples/` — minimal example programs for developers.
- `gguf-py/` — Python tooling for GGUF conversion and metadata.
- `tests/` — unit and integration tests.

### Adding a new model architecture

The canonical flow is documented in `docs/development/HOWTO-add-model.md`:

1. Convert the model with `convert_hf_to_gguf.py`; define the tensor layout in `gguf-py/gguf/constants.py` and `tensor_mapping.py`.
2. Add a new `llm_arch` entry in `src/llama-arch.h` and mappings in `src/llama-arch.cpp`.
3. Implement the GGML graph in a new `src/models/<arch>.cpp` file by inheriting from `llama_model_base` and overriding `build_arch_graph`.
4. Register the architecture in `src/llama-model.cpp` (`llama_model_mapping`).

## Code conventions

- 4-space indentation; brackets on the same line; `void * ptr`, `int & a`.
- Use `snake_case` for functions, variables, and types.
- Prefer sized integer types (`int32_t`) in the public API.
- Avoid Unicode symbols such as `—`, `→`, `×`, `…`; use ASCII equivalents (`-`, `->`, `x`, `...`).
- Keep comments concise; explain non-obvious invariants, not what the code already says.
- Prefer reusing existing infrastructure over adding new subsystems.
- Public API naming follows `<class>_<action>_<noun>` (e.g., `llama_model_init()`, `llama_sampler_chain_remove()`).
- Tensors are row-major; dimension 0 is columns, 1 is rows, 2 is matrices. `ggml_mul_mat(ctx, A, B)` means `C^T = A B^T`.

## Commit and PR norms

- Do not write PR descriptions, commit messages, reviewer responses, or GitHub comments on the user's behalf.
- Do not run `git push` or create PRs without explicit human approval for each action.
- Commit message format: `<module> : <title> (#<issue>)`, e.g., `llama : fix KV cache shift (#1234)`.
- If the user explicitly asks you to commit, use `Assisted-by: Claude` in the message, not `Co-authored-by:`.
- Squash-merge is the project norm; maintainers may add `[no release]` to the squashed commit when a release is unnecessary.

## Useful pointers

- `docs/build.md` — detailed backend-specific build instructions.
- `tools/server/README-dev.md` — server architecture, in-scope/out-of-scope features, and threading model.
- `docs/development/HOWTO-add-model.md` — adding a new model architecture.
- `docs/development/parsing.md` — PEG parser used for output parsing.
- `common/jinja/README.md` — Jinja template engine used for chat templates.
- `CONTRIBUTING.md` — full contributor and coding guidelines.
- `AGENTS.md` — AI usage policy and prohibited actions.
