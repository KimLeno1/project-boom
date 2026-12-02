# Architecture

## The four layers

```
Goose application            your program; creates tensors, requests ops
        |
GooseTensor API              libraries/goose-tensor/goose_tensor.goose
        |                    status constants, extern fn declarations
Goose FFI                    extern fn -> C symbol, verified in documentation/FFI.md
        |
Native backend               libraries/goose-tensor/native/goose_tensor_cpu.c
        |                    allocation, arithmetic, handle registry
CPU memory and operations    malloc/free, row-major f32 loops
```

Each boundary has one job and one direction of ownership.

| Layer | Owns | Must not |
|---|---|---|
| Goose application | its variables and slices | hold tensor storage or handles across threads |
| GooseTensor API | the contract only | allocate, compute, or cache handles |
| FFI | type mapping | let a C++ type, exception or STL container cross |
| Backend | all tensor memory | expose a pointer to Goose |

## Why the split is where it is

Goose has no general-purpose heap: memory lives in compiler-assigned data
stacks, and a program is compiled as a whole. A 4096-element tensor would
technically fit on a data stack, but weights and activations do not, and every
copy would be a memcpy. So the payload always lives in native memory and Goose
holds a `u64` token. That is also what makes the backend replaceable: the
token means the same thing to every backend.

## Components

### `libraries/goose-tensor` — implemented

Tensor creation and inspection, elementwise add/sub/mul/scalar-mul, rank-2
matmul and transpose, sum/mean reductions, explicit release, and a handle
registry with no-ABA semantics. f32 and CPU only in 0.2.0 (reshape and
reference counting were added after 0.1.0).

### `libraries/goose-grad` — implemented

Reverse-mode autodiff over tensor handles: a native graph, an analytic backward
rule per operation, gradient accumulation, and two fused cross-entropy nodes
whose stable form needs `exp`/`log`. See
[GOOSEGRAD_ARCHITECTURE.md](GOOSEGRAD_ARCHITECTURE.md).

### `libraries/goose-neural` — implemented

Linear layers with Xavier/He initialisation, relu/sigmoid/tanh/softmax
activations, sequential composition, and parameter gradients queried from the
last graph.

### `libraries/goose-data` — implemented

Retained rank-2 datasets, seeded shuffling, batches, and disjoint train /
validation splits. Samples and batches are independent copies.

### `libraries/goose-train` — losses and optimizers implemented

`mse`, `binary_cross_entropy_with_logits` and
`categorical_cross_entropy_with_logits`, all reduced by the mean and returning
one-element GooseGrad nodes. `sgd_create`, `momentum_create` and `adam_create`
build persistent optimizers that update GooseNeural parameters in place through
a native sidecar; state survives graph destruction, and a step is validated as
a whole before any write. Training loops and checkpointing are not started; see
[GOOSETRAIN_LOSSES.md](GOOSETRAIN_LOSSES.md) and
[GOOSETRAIN_OPTIMIZERS.md](GOOSETRAIN_OPTIMIZERS.md).

### `core/` — reserved

- `goose-runtime` — process startup, error reporting, logging helpers
- `goose-memory-manager` — allocation arenas and reuse policies above malloc
- `goose-storage` — checkpoint and dataset file formats
- `goose-scheduler` — work partitioning; note Goose workers are separate
  programs, so this coordinates processes, not threads with shared memory
- `goose-ffi` — shared ABI helpers and generated bindings
- `goose-hardware` — device discovery and capability reporting

No file exists in `core/` yet. It stays reserved until a component needs a
process-wide service that cannot live in a library package.

### `backends/` — reserved

Native implementations behind the GooseTensor C ABI. Today the CPU reference
backend ships inside the package at `native/goose_tensor_cpu.c`; this directory
is where LibTorch, GPU and custom-kernel backends will live once they exist.

### `libraries/` — implemented and planned

Implemented: `goose-tensor` (tensor math), `goose-grad` (autograd),
`goose-neural` (layers), `goose-data` (datasets) and `goose-train` (losses and
optimizers). Planned: training loops and checkpointing in `goose-train`,
`goose-memory` (context and weight paging), `goose-infer` (deployment) and
`goose-eval` (metrics).

### `models/` — planned

`jev-ai` is the decision model: Choice (probabilities over predefined options),
Score (ordered levels), Noul (binary outcome), and abstention when the input
does not support a reliable decision. `general-llm` is a conventional language
model built on the same libraries. Neither is started.

## Invariants a future component must not break

1. A handle is created only by `ga_tensor_create_*`-style calls and destroyed
   only by `ga_tensor_release`. There is no other way to free a tensor.
2. Every operation returns a new handle; inputs are never mutated.
3. Shape errors are reported before allocation, never after a partial write.
4. No function returns a pointer into tensor storage.
5. The backend is selected in `goose_tensor.build` alone.

## Verified environment facts this architecture depends on

- Goose compiles a whole program to one C file and links it with the runtime.
- A Goose slice crosses as one by-value `{ data, len }` struct; lengths are
  signed 64-bit. See `documentation/FFI.md`.
- A package's native part is built **lazily**: a program that never references
  an `extern fn` never builds or links it, which can make a broken package
  appear to build.
- Goose worker threads are separate programs with their own globals, so
  process-global native state is never shared between them.
