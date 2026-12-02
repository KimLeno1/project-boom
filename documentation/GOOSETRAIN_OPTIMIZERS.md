# GooseTrain optimizers

GooseTrain 0.2.0 adds three first-order optimizers over persistent GooseNeural
parameters:

```
SGD       p <- p - lr * g
Momentum  v <- momentum * v + g;          p <- p - lr * v
Adam      m <- b1 * m + (1 - b1) * g
          v <- b2 * v + (1 - b2) * g^2
          p <- p - lr * (m / (1 - b1^t)) / (sqrt(v / (1 - b2^t)) + eps)
```

`gt_optimizer_step` is the only operation that writes a parameter. It reads
gradients through `gn_linear_weight_grad` / `gn_linear_bias_grad`, so the graph
passed to it must be the one that produced the most recent forward pass and
must already have been run through `gg_backward`.

This phase is optimizers only. Training loops, epoch/batch scheduling,
checkpointing, loss scaling, LR schedules and weight decay are not implemented.

## Why this half is native

The loss half of GooseTrain is pure Goose, but optimizer state does not belong
to a computation graph. It must survive graph destruction, be keyed by a stable
parameter identity rather than a graph-local handle, and hold moment tensors
whose lifetime is the optimizer's. A whole step must also be validated before
the first write, because a half-updated model is worse than a rejected step.

That is exactly the shape of the existing native registries (GooseTensor,
GooseGrad, GooseNeural), so the optimizer core is a GooseTrain sidecar:

```
libraries/goose-train/
  goose_train.goose                    losses (Goose) + optimizer wrappers
  goose_train.build                    native sidecar declaration
  include/goose_train_optimizers.h     C ABI and contract
  native/goose_train_optimizers.c      registry, state, validation, update
```

The sidecar declares `main_thread_only = true`: the registry is process-global
and unlocked, and Goose workers are separate programs with their own globals.

## Parameter identity

Optimizer state is keyed by `goose_neural::Parameter`, a tagged 64-bit value:

```
bits 63..48  tag 0x474E ("GN")
bits 47..1   layer id (monotonic, never reused) << 1
bit  0       role: 0 weight, 1 bias
```

A raw tensor handle is not accepted: `gt_optimizer_add_parameter` resolves the
identity through GooseNeural, so a stale identity from a destroyed layer fails
with `INVALID_HANDLE` instead of aliasing a later layer. Layer ownership does
not move: `gn_parameter_value` returns the layer-owned tensor **borrowed**, and
the optimizer never releases it.

`gn_parameter_trainable` is re-read on every step, so freezing and unfreezing a
layer takes effect on the next graph without re-registering it.

## Lifecycle

```goose
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";

var optimizer: u64 = 0;
assert(goose_train::adam_create(0.001, 0.9, 0.999, 1e-8, optimizer) == goose_train::SUCCESS);
assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::SUCCESS);

// One iteration:
assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
//   ... forward, loss ...
assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);
assert(goose_train::gt_optimizer_step(optimizer, graph) == goose_train::SUCCESS);
assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
```

A graph may be stepped at most once (`GRAPH_ALREADY_STEPPED`). The next
iteration builds a new graph; that is what makes the update observable to the
next forward pass. Graphs are short-lived, optimizer state is not.

## Hand-computed reference values

These are the values the tests assert, starting from `p = 1`, `lr = 0.1`.

| Optimizer | Gradient | State after | Parameter after |
|---|---|---|---|
| SGD | 0.5 | — | `1 - 0.1*0.5 = 0.95` |
| Momentum, `mu=0.9`, step 1 | 0.5 | `v = 0.5` | `0.95` |
| Momentum, step 2 | 0.25 | `v = 0.9*0.5 + 0.25 = 0.7` | `0.95 - 0.1*0.7 = 0.88` |
| Adam, `b1=0.9, b2=0.999, eps=1e-8`, step 1 | 0.5 | `m = 0.05`, `v = 0.00025`, `t = 1` | `0.900000002` |
| Adam, step 2 | 0.25 | `m = 0.07`, `v = 0.00031225`, `t = 2` | `0.8067820155` |

Adam step 1 without bias correction would be `0.683772...`; the test asserts
the corrected value, which proves the `1 - b^t` denominators are applied. The
moments are stored as f32, so the test tolerances are set from the reference
calculation with f32 state, not from exact real arithmetic.

Long-run checks in `optimizer_stress_test`:

| Case | Expected |
|---|---|
| SGD, 50 steps of `g = 0.5` | `p = -1.5` |
| Momentum, 50 steps, `mu = 0.9` | `v = g(1-mu^50)/(1-mu) = 4.9742311`, `p = -19.523193` |
| Adam, 30 steps of `g = 0.5` | `p = -2.0`, `m = 0.4788044`, `v = 0.0073922593` |
| MSE training, 60 steps | `W -> 2`, `b -> 1`, loss -> 0 |

## API

All functions are in the `goose_train` namespace and return an `i32` status.

| Function | Purpose |
|---|---|
| `sgd_create(lr, out)` | create SGD |
| `momentum_create(lr, momentum, out)` | create classical momentum |
| `adam_create(lr, beta1, beta2, epsilon, out)` | create Adam |
| `adam_create_default(out)` | create Adam with defaults (`lr=0.001, b1=0.9, b2=0.999, eps=1e-8`) |
| `gt_optimizer_destroy(optimizer)` | free moments and records; parameters untouched |
| `gt_optimizer_add_parameter(optimizer, parameter)` | register one identity |
| `gt_optimizer_add_layer(optimizer, layer)` | register weight and bias atomically |
| `gt_optimizer_add_sequential(optimizer, model)` | register all linear layers of a `Sequential` model atomically in forward order |
| `gt_optimizer_parameter_count(optimizer, out)` | registered count |
| `gt_optimizer_step_count(optimizer, out)` | successful step calls |
| `gt_optimizer_step(optimizer, graph)` | validate, stage, commit one update |
| `gt_optimizer_parameter_state(optimizer, parameter, first, second, out_steps, out_numel)` | inspect moments and per-parameter `t` |
| `gt_optimizer_live_stats(out_optimizers, out_parameters, out_state_bytes)` | leak accounting |
| `weight_parameter(layer, out)` | convenience for the weight identity |
| `bias_parameter(layer, out)` | convenience for the bias identity |

Default Adam constants in `goose_train` (and C macros in `goose_train_optimizers.h`):
- `ADAM_DEFAULT_LR` / `GT_ADAM_DEFAULT_LR`: `0.001`
- `ADAM_DEFAULT_BETA1` / `GT_ADAM_DEFAULT_BETA1`: `0.9`
- `ADAM_DEFAULT_BETA2` / `GT_ADAM_DEFAULT_BETA2`: `0.999`
- `ADAM_DEFAULT_EPSILON` / `GT_ADAM_DEFAULT_EPSILON`: `1e-8`

`gt_optimizer_parameter_state` writes velocity into `first` for momentum, `m`
into `first` and `v` into `second` for Adam. SGD has no state. Either buffer may
be empty (`.len == 0`) to skip it; a non-empty buffer shorter than the
parameter returns `SHAPE_MISMATCH`. `out_steps` is the per-parameter update
count, which is Adam's `t`.

## Step semantics

1. The optimizer handle and graph are validated; a repeated step on the same
   graph returns `GRAPH_ALREADY_STEPPED` before any state is touched.
2. Every registered parameter identity is resolved and every trainable one must
   fit the staging buffer and step counter.
3. For each trainable parameter: fetch the borrowed gradient, check both shapes,
   copy parameter/gradient/state into scratch, reject non-finite values, and
   compute the new parameter and moments **into scratch only**.
4. Only after every parameter has staged successfully does the commit loop call
   `ga_tensor_set_f32` and advance the per-parameter step count.

Consequences:

- A failed step changes no parameter and no moment, and does not advance any
  step counter. A retry after a fix (for example, running `gg_backward`) works.
- Passing a graph from a different model, or a graph that only ran a subset of
  registered layers, fails during Pass 1 (`INVALID_ARGUMENT`) before the first
  write, leaving every parameter and moment unchanged.
- Frozen parameters are skipped and keep their state while trainable parameters
  in the same layer/model continue to update. A step where every parameter is
  frozen still consumes the graph and counts as a successful step.
- Adam bias correction uses the per-parameter step count, so a frozen interval
  cannot make the next real update over-correct. Both per-parameter `steps` and
  optimizer-level `updates` are guarded against `UINT64_MAX` (`STEP_OVERFLOW`).

### Numerical limitations

- Hyperparameters (`learning_rate`, `momentum`, `beta1`, `beta2`, `epsilon`)
  are validated and held in `double` (`f64`), and per-element updates are
  computed in `f64`, then stored back into `f32` parameters and `f32` moment
  tensors. Long runs and tight assertions must account for `f32` state
  rounding.
- Parameter shapes are fixed at layer creation (`ga_tensor_reshape` returns a
  separate copy, never mutating a layer parameter); any mismatch on gradient or
  inspection buffer size returns `SHAPE_MISMATCH`.
- Non-finite parameters, gradients, moments, or computed updates return
  `NON_FINITE` before any parameter is committed.

### Validation rules

| Input | Rule |
|---|---|
| `learning_rate` | finite and `> 0` |
| `momentum` | finite and in `[0, 1)` |
| `beta1`, `beta2` | finite and in `[0, 1)` |
| `epsilon` | finite and `> 0` |
| parameter | resolves to live layer, rank in `[1, 4]`, non-empty |
| gradient | present, same shape as the parameter |
| parameter, gradient, moments | all elements finite, and the computed result finite |

`momentum = 0` is valid and reduces exactly to SGD. `beta1 = 0` and `beta2 = 0`
are valid.

### Status codes

Values `0`–`8` mirror GooseGrad; `9`–`12` are optimizer-specific:

| Constant | Value | Meaning |
|---|---|---|
| `SUCCESS` | 0 | step committed |
| `INVALID_ARGUMENT` | 1 | bad hyperparameter or argument |
| `OUT_OF_MEMORY` | 2 | allocation or registry exhaustion |
| `INTERNAL_ERROR` | 3 | broken internal invariant |
| `INVALID_HANDLE` | 4 | unknown optimizer, parameter, layer or graph |
| `SHAPE_MISMATCH` | 5 | gradient/state buffer shape mismatch |
| `UNSUPPORTED` | 6 | reserved |
| `NOT_SCALAR` | 7 | reserved (loss half) |
| `NO_GRADIENT` | 8 | trainable parameter has no gradient (backward not run) |
| `NON_FINITE` | 9 | parameter, gradient, moment or result is NaN/infinity |
| `DUPLICATE_PARAMETER` | 10 | identity already registered |
| `GRAPH_ALREADY_STEPPED` | 11 | this graph was already used for a step |
| `STEP_OVERFLOW` | 12 | per-parameter step counter would overflow |

## Ownership and failure behavior

- The optimizer owns its record and its moment tensors. `destroy` releases
  both and returns `INVALID_HANDLE` on any subsequent call. When the last live
  optimizer is destroyed (`g_live_optimizers == 0`), the global optimizer slot
  table (`g_optimizers`) is also freed and reset to `NULL`, returning all
  optimizer-owned heap memory to baseline while keeping `g_next_optimizer`
  strictly monotonic so destroyed handles never alias future optimizers.
- GooseNeural owns the parameter tensors and their storage. The optimizer only
  writes their payload through `ga_tensor_set_f32`.
- `add_layer` and `add_sequential` are atomic: if registering any layer or
  bias fails (duplicate parameter, stale child layer, or OOM), all parameters
  added during that call are rolled back, leaving the optimizer unchanged.
- Momentum/Adam allocate moment tensors at registration time, so memory
  exhaustion is reported then, not halfway through training.
- A live borrowed parameter handle with the right shape cannot fail the commit
  in this single-threaded registry. If it somehow did, the call reports the
  error; it does not silently skip a parameter.
- Recommended destruction order: destroy temporary computation graphs before
  updating or destroying layers, then destroy the optimizer and layers in
  either order. Destroying the model/layers before the optimizer is allowed:
  the optimizer still frees all of its own state on `destroy`, and any later
  `step` returns `INVALID_HANDLE`.

`gt_optimizer_live_stats` reports optimizer records, registered parameters and
optimizer record bytes. Moment tensors are included in
`ga_tensor_live_stats`. Both sets return to zero after the last destroy; the
tests assert that.

## Threading

The registry is process-global and unsynchronized, and the package sidecar is
declared `main_thread_only = true`. Do not call these functions concurrently.
Separate Goose worker processes have separate registries.

## Verification

`tests/run_tests.sh` — **32 passed, 0 failed** on this machine (26 before this
phase, 6 new optimizer tests).

| Test | Covers |
|---|---|
| `sgd_optimizer_test` | single and multi-parameter updates, fresh-graph visibility, zero gradient, frozen layer and mixed frozen/trainable `Sequential` layers, invalid LR (`0`, negative, `NaN`, `+Inf`, `-Inf`), graph without the layer, step before backward then retry |
| `momentum_optimizer_test` | the two-step hand calculation, weights+biases, `momentum = 0`, frozen interval and mixed `Sequential` partial freeze, hyperparameter validation (`+/-Inf`, `NaN`, `[0,1)` bounds), state inspection |
| `adam_optimizer_test` | bias-corrected values vs double-precision reference, `adam_create_default` (`0.001, 0.9, 0.999, 1e-8`), moments, per-parameter `t`, mixed `Sequential` frozen interval + unfreeze, zero gradient, validation, multi-element state |
| `optimizer_integration_test` | real `linear -> mse -> backward -> step -> fresh forward` for all three optimizers with exact losses and gradients, plus 2-layer `Sequential` (`Linear -> ReLU -> Linear`) with BCE and CCE losses across fresh graphs |
| `optimizer_error_test` | invalid handles, stale identities, duplicates, `gt_optimizer_add_sequential` atomic rollback, mismatched/partial model graphs, repeated steps, destroyed optimizer/model, `NaN`/`+Inf`/`-Inf` gradient and parameter atomicity (preserving prior Adam moments), state/tensor shape mismatch, registry exhaustion and recovery |
| `optimizer_stress_test` | 3,000 full lifecycles (1,000 SGD, 1,000 Momentum, 1,000 Adam `Sequential`), 50-step closed forms, MSE convergence, 200-step two-layer chain, final live stats (`0, 0`) |

Sanitizers: `neural_sequential_test` and all six optimizer tests were compiled
from `goose --standalone` output with gcc and run under
`-fsanitize=address,undefined -fno-sanitize-recover=undefined` with
`ASAN_OPTIONS=detect_leaks=1 UBSAN_OPTIONS=print_stacktrace=1`. All seven exited
0 with no ASan error, no UBSan report and no LeakSanitizer report. LeakSanitizer
was confirmed active in this exact execution environment with a deliberate
64-byte leak probe (`/tmp/lsan_probe`, exit 1) before running the tests.

The native neural and optimizer cores also compile clean under
`gcc -std=c11 -Wall -Wextra -Werror -pedantic -O2`.

## Benchmark

`benchmarks/optimizer_bench.goose`, measured on this machine (Parrot Security
7.4, x86_64, gcc 14.2.0). Each step includes graph create, forward, sum,
backward, update and graph destroy, so these are full-iteration numbers, not a
microbenchmark of the arithmetic loop alone. Run-to-run variation on this
machine is roughly 10%.

Wide layer `1 -> 65536` (131072 parameters), 50 steps, `lr = 0.001`; forward
and backward are linear scans, so the update dominates:

| Optimizer | ms/step | Mparam-updates/s | ns/parameter | State |
|---|---|---|---|---|
| SGD | 1.915 | 68.44 | 14.61 | 2 tensors, 512 KiB (4 B/param) |
| Momentum | 3.267 | 40.12 | 24.92 | 4 tensors, 1 MiB (8 B/param) |
| Adam | 6.131 | 21.38 | 46.77 | 6 tensors, 1.5 MiB (12 B/param) |

Relative to SGD: momentum 1.71x, Adam 3.20x.

Square layer `128 -> 128` (16512 parameters), where the matmul forward and
backward are included:

| Optimizer | ms/step | Mparam-updates/s | ns/parameter |
|---|---|---|---|
| SGD | 0.276 | 59.84 | 16.71 |
| Momentum | 0.411 | 40.13 | 24.92 |
| Adam | 0.843 | 19.59 | 51.06 |

Relative to SGD: momentum 1.49x, Adam 3.06x.

The state figures are the weight and bias tensors plus the optimizer's moment
tensors, counted by `ga_tensor_live_stats`; SGD keeps 4 bytes per parameter,
Momentum adds one velocity tensor (8 bytes/parameter) and Adam adds two moment
tensors (12 bytes/parameter). The optimizer record itself is 256 bytes per
optimizer regardless of parameter count. These are reported measurements, not
guarantees; rerun the benchmark to reproduce them.

## Not implemented

- Training/epoch loops and batch scheduling.
- Learning-rate schedules, weight decay, gradient clipping, gradient
  accumulation.
- Checkpointing optimizer state.
- JEV or any model training.
- Second-order optimizers, per-parameter learning rates (for example AdamW
  parameter groups).

None of these are present in the current code, and none should be described as
working.
