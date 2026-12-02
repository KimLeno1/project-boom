# Backends

## The contract

A backend is a set of C symbols defined in `include/goose_tensor.h`. Nothing
else. It may be written in C, C++, Rust or assembly, and may use any library,
provided every symbol keeps the documented signature and status behaviour.

The backend is selected in exactly one place:

```goose
// libraries/goose-tensor/goose_tensor.build
c_sources = ["native/goose_tensor_cpu.c"];
c_include = ["include"];
main_thread_only = true;
```

Changing which backend is active never touches the Goose API and never touches
a calling program. That is the whole point of the design.

## Required behaviour for any backend

1. `0` and unknown handles return `INVALID_HANDLE`; nothing dereferences them.
2. Handle ids never repeat (no ABA), so a stale handle cannot alias a new
   tensor.
3. Every operation returns a new handle; inputs are never mutated.
4. Shape and size validation happens before any allocation or write.
5. On any failure the out-handle is `0` and no memory is leaked.
6. `ga_tensor_live_stats` reaches `0, 0` when all tensors are released.
7. No exception, error or destructor may unwind through the C boundary.

## The current backend: `goose_tensor_cpu.c`

Pure C11, `malloc`/`free`, row-major f32, fixed 1024-slot registry, naive but
cache-friendly loops. Because it is C there is no exception risk at all; a C++
backend must wrap every entry point in `try { ... } catch (c10::Error&)`,
`catch (std::bad_alloc&)` and `catch (...)` and translate each into a status.

Matmul uses `ikj` order (finish one output row, walk B contiguously) rather than
`ijk`. The accumulation over the inner dimension is still ascending, so results
are bit-identical to the naive form; it is purely a locality change. Measured
effect on this machine at 128x128x128: 1.56 -> 2.03 GFLOP/s.

## LibTorch: detected absent

Checked on this machine, and not installed:

- no `/usr/local/lib/libtorch`, `/opt/libtorch` or `~/libtorch`
- `python3 -c "import torch"` fails with `ModuleNotFoundError`
- `CMAKE_PREFIX_PATH` is unset

The CMake route fails at configure time, verbatim:

```
CMake Error at .../CMakeLists.txt:4 (find_package):
  Could not find a package configuration file provided by "Torch" with any of
  the following names: Torch.cps  torch.cps  TorchConfig.cmake  torch-config.cmake
```

That is why the first backend is our own C. Nothing is blocked by this: the CPU
backend is complete and tested without LibTorch.

### Adding LibTorch later

1. Download the **cxx11-abi** CPU build (matches gcc 14.2.0; the pre-cxx11
   build will not link).
2. Unpack to `~/libtorch` and export `CMAKE_PREFIX_PATH=$HOME/libtorch`.
3. Write `backends/libtorch/goose_tensor_libtorch.cpp` implementing the same
   header; include `<torch/torch.h>`.
4. Wrap every entry point:

```c
try {
    /* ... */
} catch (const c10::Error& e) {
    return GA_BACKEND_ERROR;
} catch (const std::bad_alloc&) {
    return GA_OUT_OF_MEMORY;
} catch (...) {
    return GA_BACKEND_ERROR;
}
```

5. Point the sidecar at it and re-run `tests/run_tests.sh` unchanged.

Memory on this box is the practical constraint: ~1.2 GB free with no swap, so
build with `-j1` and expect the link step to be the peak.

## Verifying a backend

The test suite is backend-agnostic and is the acceptance criterion:

```bash
./tests/run_tests.sh
```

It covers exact numerical results (19 22 / 43 50 for the reference matmul),
every error code, stale-handle rejection, registry exhaustion, dataset and
loss ownership, and leak accounting.

### Under AddressSanitizer and UndefinedBehaviorSanitizer

`goose build` links with the project's own C flags, so the reliable way to run
the *generated* program plus the backend under sanitizers is to emit the
standalone C and compile it directly:

```bash
goose -o /tmp/out.c --standalone --stack-reserve 64M tests/loss_gradient_test.goose

gcc -fsanitize=address,undefined -fno-sanitize-recover=undefined \
    -g -O1 -fno-omit-frame-pointer /tmp/out.c \
    libraries/goose-tensor/native/goose_tensor_cpu.c \
    libraries/goose-grad/native/goose_grad_core.c \
    libraries/goose-neural/native/goose_neural_core.c \
    -I libraries/goose-tensor/include \
    -I libraries/goose-grad/include \
    -I libraries/goose-neural/include \
    -o /tmp/asan_loss -lm -pthread -ldl

ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1 /tmp/asan_loss
```

Add `libraries/goose-data/native/goose_data_core.c` when the test imports
GooseData, and `libraries/goose-train/native/goose_train_optimizers.c` plus
`-I libraries/goose-train/include` when the test references the optimizer
externs. Verified for the six loss tests, the four GooseGrad tests and
`neural_gradient_test`: exit 0, no ASan errors, no leaks, no UBSan reports.
The six optimizer tests were also run this way (with the optimizer sidecar
linked): exit 0, no ASan/UBSan reports, and LeakSanitizer reported no leaks —
LeakSanitizer was first confirmed active in this toolchain with a deliberate
leak. The earlier tensor and data suites were ASan-clean.

## Performance

Measured with `benchmarks/tensor_bench.goose` on this machine (Parrot OS,
x86_64, gcc 14.2.0 `-O2`, single-threaded):

| Operation | Size | Time | Throughput |
|---|---|---|---|
| create (copy in) | 128x128 f32 | 0.0037 ms/op | 16384 floats copied |
| elementwise add | 256x256 f32 | 0.057 ms/op | ~1154 Melem/s |
| matmul | 128x128x128 | 2.07 ms/op | 2.03 GFLOP/s |

These are naive loops, not BLAS. Reproduce with:

```bash
goose build benchmarks/tensor_bench.goose && ./benchmarks/tensor_bench
```

Do not quote GFLOP/s without re-running it: the number depends on the CPU, the
compiler and the build flags.

Optimizer update timings (SGD, momentum, Adam; two layer sizes) are measured by
`benchmarks/optimizer_bench.goose` and recorded in
[GOOSETRAIN_OPTIMIZERS.md](GOOSETRAIN_OPTIMIZERS.md#benchmark). They include
graph creation, forward, backward and destruction per step.

```bash
goose build benchmarks/optimizer_bench.goose && ./benchmarks/optimizer_bench
```
