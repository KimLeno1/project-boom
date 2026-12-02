# Goose AI

An independent AI ecosystem written in [Goose](https://github.com/aardappel/goose)
(aardappel) — the memory-safe systems language with no heap, no GC and a C
backend — with Goose as the public interface and native code supplying the
computation.

The goal is to own the stack: tensor math, autograd, network layers, training,
inference and the models themselves, rather than gluing together existing
frameworks.

## Status

Verified today on this machine unless marked otherwise.

| Component | State |
|---|---|
| Goose compiler | **working** — v2026.4, runtime `dce889723a23` |
| Toolchain | **working** — gcc 14.2.0, cmake 4.5.1, ninja, git 2.47.3 |
| `libraries/goose-tensor` | **working** — f32 CPU kernels, tested |
| `goose-grad` | **working** — reverse-mode automatic differentiation, tested |
| `goose-neural` | **working** — linear layers, activations and sequential composition |
| `goose-data` | **working** — datasets, seeded shuffling, batches, splits |
| `goose-train` | **working** — MSE/BCE/CCE losses plus SGD, momentum and Adam optimizers |
| `goose-infer`, `goose-memory`, `goose-eval` | not started |
| JEV Decision AI | not started |
| General LLM | not started |

No model has been trained. Nothing above is described as working unless a test
in `tests/` exercises it.

## Quick start

```bash
export PATH="$HOME/tools/goose:$PATH"     # goose v2026.4 lives here

goose version                             # goose v2026.4 (runtime dce889723a23)
goose toolchain                           # gcc 14.2.0, cmake 4.5.1

# Run the whole test suite: check, build and run each test (32 today).
./tests/run_tests.sh

# Worked example.
goose build examples/tensor_demo.goose && ./examples/tensor_demo

# Benchmarks.
goose build benchmarks/tensor_bench.goose && ./benchmarks/tensor_bench
goose build benchmarks/optimizer_bench.goose && ./benchmarks/optimizer_bench
```

## Layout

```
core/            runtime, memory manager, storage, scheduler, ffi, hardware
libraries/       reusable Goose libraries; goose-tensor is the first one
backends/        native compute backends behind the GooseTensor C ABI
models/          jev-ai (decision model) and general-llm
datasets/        data loading and preprocessing
experiments/     training runs and configurations
checkpoints/     model packages (manifest.json + weights.safetensors)
documentation/   architecture, API, FFI, memory, backends
tests/           integration tests, run by tests/run_tests.sh
examples/        runnable examples
benchmarks/      measured CPU numbers
```

## Design rules

1. **Goose owns the interface, native code owns the data.** No tensor payload,
   model weight or large buffer ever becomes an ordinary Goose value.
2. **Opaque handles, never pointers.** `u64` tokens, validated on every call.
3. **Stable status codes, never exceptions.** The backend is C; a C++ backend
   must catch at its boundary.
4. **One ABI, swappable backends.** The backend is chosen in one sidecar file,
   not in the API and not in any program.
5. **Measured, not claimed.** Every performance figure here was produced by
   `benchmarks/tensor_bench.goose` on this machine.

## Environment

- Parrot Security 7.4, x86_64, glibc 2.41
- gcc/g++ 14.2.0, cmake 4.5.1 (`/snap/bin/cmake`), ninja, git 2.47.3
- CPU only. No CUDA. No LibTorch installed (see `documentation/BACKENDS.md`).
- Training, when it happens, runs on Google Colab as a backend; the model
  formats and configs stay in this repo so Colab is replaceable.
