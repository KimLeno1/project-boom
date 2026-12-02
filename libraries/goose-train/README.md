# GooseTrain 0.2.0

Loss functions and first-order optimizers for Goose AI, built on GooseGrad and
GooseNeural.

```goose
import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";
```

This release contains losses and SGD/momentum/Adam. It does not contain a
training loop, checkpointing, LR schedules or weight decay.

## Losses

| Function | Result | Gradient |
|---|---|---|
| `mse(graph, prediction, target, out)` | `mean((p - t)^2)` | `2*(p - t)/N` |
| `binary_cross_entropy_with_logits(graph, logits, target, out)` | `mean(max(z,0) - z*y + log1p(exp(-|z|)))` | `(sigmoid(z) - y)/N` |
| `categorical_cross_entropy_with_logits(graph, logits, target, out)` | `mean_i(logsumexp(z_i) - y_i·z_i)` | `(softmax(z_i) - y_i)/rows` |

Each function writes a one-element GooseGrad node:

```goose
var loss: u64 = 0;
assert(goose_train::mse(graph, prediction_node, target_node, loss) == goose_train::SUCCESS);
assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);

var value: f32 = 0.0;
goose_grad::gg_node_scalar(graph, loss, value);
```

The node is owned by the graph, like every other GooseGrad node. Intermediate
nodes created by `mse` (`sub`, `mul`, `mean`) are owned by the graph too. The
caller's tensor handles are only borrowed, and loss calls never retain or
release them.

### Loss contract

- Both inputs must be rank-2 f32 `[rows, features]` and have the same shape.
- The reduction is the mean over every element.
- BCE targets are soft labels in `[0, 1]`.
- CCE targets are per-row distributions summing to 1 within `1e-3`.
- Targets are constants and never receive gradients.
- The return value is a status; on failure the output handle is `0` and no node
  is added to the graph.

## Optimizers

```
SGD       p <- p - lr * g
Momentum  v <- momentum * v + g;  p <- p - lr * v
Adam      m <- b1*m + (1-b1)*g;  v <- b2*v + (1-b2)*g^2
          p <- p - lr * (m/(1-b1^t)) / (sqrt(v/(1-b2^t)) + eps)
```

```goose
var optimizer: u64 = 0;
assert(goose_train::adam_create(0.001, 0.9, 0.999, 1e-8, optimizer) == goose_train::SUCCESS);
assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::SUCCESS);

// One iteration on a fresh graph:
assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
// forward -> loss -> backward
assert(goose_train::gt_optimizer_step(optimizer, graph) == goose_train::SUCCESS);
assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
```

| Function | Purpose |
|---|---|
| `sgd_create(lr, out)` | `p -= lr * g` |
| `momentum_create(lr, momentum, out)` | classical momentum, `momentum` in `[0, 1)` |
| `adam_create(lr, beta1, beta2, epsilon, out)` | Adam with bias correction |
| `adam_create_default(out)` | Adam with `ADAM_DEFAULT_LR=0.001, ADAM_DEFAULT_BETA1=0.9, ADAM_DEFAULT_BETA2=0.999, ADAM_DEFAULT_EPSILON=1e-8` |
| `gt_optimizer_add_parameter(optimizer, parameter)` | register one parameter identity |
| `gt_optimizer_add_layer(optimizer, layer)` | register weight and bias atomically |
| `gt_optimizer_add_sequential(optimizer, model)` | register all linear layers of a `Sequential` model atomically |
| `gt_optimizer_step(optimizer, graph)` | validate, stage and commit one update |
| `gt_optimizer_parameter_state(...)` | copy velocity or Adam moments, per-parameter `t`, size |
| `gt_optimizer_parameter_count` / `gt_optimizer_step_count` | inspection |
| `gt_optimizer_live_stats` | leak accounting |
| `weight_parameter(layer, out)` / `bias_parameter(layer, out)` | identity convenience |

### Optimizer contract

- State is keyed by `goose_neural::Parameter`, a tagged identity. A raw tensor
  handle is rejected; a stale identity from a destroyed layer fails instead of
  aliasing a new layer.
- GooseNeural keeps ownership of parameters. The optimizer writes their values
  in place through `ga_tensor_set_f32` and never releases them.
- A step validates every parameter, gradient and moment before the first write.
  A rejected step changes nothing, and step counters do not advance.
- A graph may be stepped at most once. Build a new graph for the next update.
- Frozen parameters are skipped and keep their state. Adam's `t` is
  per-parameter, so a frozen interval does not corrupt bias correction.
- Hyperparameters are validated as `double`: `lr > 0`, `momentum`/`beta1`/
  `beta2` in `[0, 1)`, `epsilon > 0`, all finite. Default Adam constants are
  exposed as `ADAM_DEFAULT_LR`, `ADAM_DEFAULT_BETA1`, `ADAM_DEFAULT_BETA2`,
  and `ADAM_DEFAULT_EPSILON` (and `GT_ADAM_DEFAULT_*` in C).
- The native registry is process-global and single-threaded
  (`main_thread_only = true`). When the last optimizer is destroyed, the global
  slot array is freed while handle ids remain monotonic.

See [documentation/GOOSETRAIN_OPTIMIZERS.md](../../documentation/GOOSETRAIN_OPTIMIZERS.md)
for the full contract, status codes, hand-computed reference values, sanitizer
results and benchmark numbers.

## Why two losses are native and one is not

MSE is composed from GooseGrad's `sub`, `mul` and `mean`, so its gradient comes
from the standard backward rules.

BCE and CCE need `exp` and `log` in their stable form, and GooseTensor has no
such operation. Rather than add unstable primitives or compute a disconnected
gradient in GooseTrain, GooseGrad owns two fused operations — forward value and
analytic backward in one node — that participate in normal graph traversal.
See `documentation/GOOSETRAIN_LOSSES.md`.

The optimizers are native for a different reason: their state must outlive
computation graphs and a whole step must be validated before any parameter is
written. See `documentation/GOOSETRAIN_OPTIMIZERS.md`.

## Package layout

```
goose_train.goose                    losses, optimizer wrappers, status codes
goose_train.build                    native sidecar declaration
include/goose_train_optimizers.h     optimizer C ABI and contract
native/goose_train_optimizers.c      optimizer registry and update core
README.md                            this file
```

## Tests

```bash
./tests/run_tests.sh
```

Losses are covered by `mse_loss`, `bce_loss`, `cce_loss`, `loss_gradient`,
`loss_error` and `loss_stress`, including finite-difference gradient checks and
composition through `gn_linear_forward` / `gn_linear_weight_grad`.

Optimizers are covered by `sgd_optimizer`, `momentum_optimizer`,
`adam_optimizer`, `optimizer_integration`, `optimizer_error` and
`optimizer_stress`: hand-computed updates, persistent state across graphs,
frozen parameters, atomic rejection, registry exhaustion, long-run closed forms
and a 200-step two-layer chain.

## Not implemented

Training loops, epoch/batch scheduling, checkpointing, loss scaling, LR
schedules, weight decay, gradient clipping/accumulation, class weights,
masking, `sum`/`none` reductions, and non-mean reductions. Rank 1 and rank 3+
inputs are rejected by the losses.
