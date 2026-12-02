# goose-tensor 0.1.0

The tensor foundation: Goose-facing API, native C backend, opaque handles.

```
goose_tensor.goose                  public API: constants + extern fn declarations
goose_tensor.build                  selects the backend; nothing else does
include/goose_tensor.h              the ABI every backend implements
native/goose_tensor_cpu.c           CPU reference backend (C11, malloc/free)
```

## Use

```goose
import goose_tensor from "../libraries/goose-tensor";
```

Then create, operate, copy out, and release:

```goose
var a: u64 = 0;
assert(goose_tensor::ga_tensor_create_f32(data[..], shape[..], goose_tensor::DEVICE_CPU, a) == goose_tensor::SUCCESS);
/* ... */
assert(goose_tensor::ga_tensor_release(a) == goose_tensor::SUCCESS);
```

Full reference: `documentation/API.md`. Ownership rules:
`documentation/MEMORY.md`. ABI details: `documentation/FFI.md`.

## Implemented (tested)

- creation from an f32 slice with a 1-D to 4-D shape, with validation
- rank, element count and shape inspection
- data copy-out into a caller buffer
- elementwise add, sub, mul, scalar multiply
- rank-2 matmul and transpose
- sum and mean reductions
- explicit release, double-release rejection, no-ABA handle ids
- registry exhaustion reported and recoverable
- live tensor/byte accounting for leak tests

## Not implemented

No broadcasting, strided views, reshape, f16/bf16/f64/integer dtypes, rank above
4, batched matmul, CUDA, or in-place operations. None of these should be
described as working.

## Test

```bash
./tests/run_tests.sh                    # from the repository root
goose build examples/tensor_demo.goose && ./examples/tensor_demo
```

The package's native part is built lazily: it is compiled and linked only when
a program actually references one of these functions. See
`documentation/FFI.md` §7.
