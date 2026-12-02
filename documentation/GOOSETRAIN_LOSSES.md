# GooseTrain losses

GooseTrain 0.1.0 provides three scalar losses over GooseGrad nodes. All of them
are differentiable through the ordinary `gg_backward` traversal; GooseTrain
contains no hand-written gradient.

```goose
import goose_train from "../libraries/goose-train";

goose_train::mse(graph, prediction, target, loss);
goose_train::binary_cross_entropy_with_logits(graph, logits, target, loss);
goose_train::categorical_cross_entropy_with_logits(graph, logits, target, loss);
```

Each call returns a status code and writes a GooseGrad node handle. The node
holds exactly one element, so `gg_backward(graph, loss)` accepts it directly and
`gg_node_scalar(graph, loss, value)` reads it without copying a tensor out.

## Shape contract

| Item | Requirement |
|---|---|
| prediction / logits | rank 2, `[rows, features]`, f32 |
| target | rank 2, same shape as the prediction or logits |
| result | rank 1, `[1]`, one element |
| reduction | mean over **all** elements |

A different rank returns `UNSUPPORTED`; equal ranks with different dimensions
return `SHAPE_MISMATCH`. The rank check is performed explicitly in GooseTrain
against the tensor behind each node. GooseTensor cannot represent a tensor with
a zero-length dimension, so empty inputs are rejected at creation
(`ga_tensor_create_f32` returns `INVALID_ARGUMENT`).

## Mean squared error

```
L = mean((prediction - target)^2) = (1/N) * sum_i (prediction_i - target_i)^2
```

with `N = rows * columns`.

```
dL/dprediction_i = 2 * (prediction_i - target_i) / N
```

MSE is composed from `gg_sub`, `gg_mul` and `gg_mean`, so the derivative above
is produced by GooseGrad's existing rules: subtraction passes the upstream
gradient and its negation, multiplication multiplies by the other operand, and
mean divides by the element count. Nothing about MSE is special-cased in C.

Because it is ordinary composition, MSE differentiates through *both* operands.
The usual pattern is a tracked prediction and a constant target
(`requires_grad = 0`); if the target is marked tracked it receives its own
mathematically correct gradient.

## Binary cross-entropy with logits

For one element, with `z` the logit and `y` the target:

```
loss = max(z, 0) - z*y + log1p(exp(-|z|))
     = -[ y*log(sigmoid(z)) + (1-y)*log(1-sigmoid(z)) ]
```

Reduced by the mean over all elements:

```
L = (1/N) * sum_i ( max(z_i, 0) - z_i*y_i + log1p(exp(-|z_i|)) )
dL/dz_i = (sigmoid(z_i) - y_i) / N
```

Targets are soft labels in `[0, 1]`; `0` and `1` are ordinary binary labels.
The target is a constant: it never receives a gradient, even if it is wrapped
as a tracked leaf.

### Why this form

The naive `-y*log(sigmoid(z)) - (1-y)*log(1-sigmoid(z))` evaluates
`log(0)` once `sigmoid(z)` rounds to `0` or `1`. The identity above uses only
`exp` of a non-positive number, so it cannot overflow, and `log1p` is accurate
when its argument is tiny. At `z = 80, y = 0` the loss is exactly `80`; at
`z = -80, y = 1` it is also `80`. Both are finite and both gradients are finite.

`sigmoid(z)` is evaluated as
`1/(1+exp(-z))` for `z >= 0` and `exp(z)/(1+exp(z))` for `z < 0`, so the
exponential always has a non-positive argument.

## Categorical cross-entropy with logits

For one row of `C` classes:

```
loss_row = logsumexp(logits_row) - sum_c target_c * logits_c
dL/dlogits_row = (softmax(logits_row) - target_row) / rows
```

Targets are per-row distributions: one-hot initially, or soft labels whose row
sum is `1` within `1e-3`. Each row is checked independently.

### Why this form

`logsumexp` is evaluated after subtracting the row maximum:

```
logsumexp(z) = max + log( sum_c exp(z_c - max) )
```

and the whole row loss is rearranged so that no two huge numbers are
subtracted:

```
loss_row = log( sum_c exp(z_c - max) )
         + max * (1 - sum_c y_c)
         + sum_c y_c * (max - z_c)
```

The first term is in `[0, log C]`; the second vanishes for a properly normalised
target row; the third is bounded by the spread of the row. Logits of `1000` and
`1000` therefore give exactly `log 2`, where the direct expression
`1000.693 - 1000` loses precision in f32.

The backward pass computes `softmax` row by row and never forms a
`classes x classes` Jacobian.

## Autograd integration

The two cross-entropy losses are fused GooseGrad operations
(`gg_bce_with_logits`, `gg_cce_with_logits`), not a separate training-time
shortcut. GooseTensor exposes no `exp` or `log` operation, so a stable forward
value cannot be composed from existing ops without either adding unstable
primitives or guessing a gradient in GooseTrain.

A fused operation is an ordinary graph node:

- it validates and computes its value when the node is created, like every
  other GooseGrad op;
- it requires a gradient exactly when its logits do;
- it appears in the same node array, so descending index order is still a
  valid reverse traversal;
- it pushes an analytic gradient into the logits parent, which means several
  downstream losses accumulate into one leaf exactly as `mul` or `sum` would;
- the scalar it creates is owned by the graph and released at destroy;
- its backward pass allocates one gradient tensor and hands it to the normal
  `push_owned` path, so ownership is identical to every other node.

`gg_node_scalar` was added so a loss value can be read without borrowing a
tensor handle and copying it out.

## Error conditions

| Condition | Status |
|---|---|
| unknown graph, node, or a node from another graph | `INVALID_HANDLE` |
| rank other than 2 | `UNSUPPORTED` |
| equal ranks, different dimensions | `SHAPE_MISMATCH` |
| non-finite logit or target | `INVALID_ARGUMENT` |
| BCE target outside `[0, 1]` | `INVALID_ARGUMENT` |
| CCE target outside `[0, 1]` | `INVALID_ARGUMENT` |
| CCE target row sum differs from 1 by more than `1e-3` | `INVALID_ARGUMENT` |
| constant logits (no tracked path) at `gg_backward` | `NO_GRADIENT` |

On every failure the output node handle is zero and the graph gains no nodes:
validation happens before anything is appended.

## Verification

`tests/loss_gradient_test.goose` checks every input element against a central
difference

```
numerical = (loss(z + eps) - loss(z - eps)) / (2 * eps)
```

with `eps = 1e-3`. Each numerical evaluation runs on a fresh graph. An element
passes when

```
|analytic - numerical| <= absolute + 1e-3 * |analytic|
```

The absolute term matters near zero, where a relative bound is meaningless in
f32; the relative term keeps large gradients honest. After the sweep the graph
under test is differentiated again and the gradient must be bit-identical, so
the checks cannot contaminate the graph and `gg_backward` provably recomputes
from scratch.

Measured worst absolute errors on this machine:

| Loss | Test inputs | Worst `|analytic - numerical|` | Absolute term |
|---|---|---|---|
| MSE | `[1 -2 3 0.5]` vs `[0 1 -1 2]` | `1.74e-4` | `1e-3` |
| BCE | logits `[-3 -1.5 -0.5 0 0.5 1.5 3]`, mixed soft labels | `2.96e-5` | `5e-4` |
| CCE | 2x3 logits `[0.5 -1 2; 3 0.2 -0.5]`, one-hot targets | `5.15e-5` | `5e-4` |

The error is consistent with f32 roundoff: `ulp(loss) / (2*eps)` is roughly
`3e-5` for losses near one, which is why `eps = 1e-3` is the right scale for
f32 rather than the `1e-6` usually quoted for f64.

Known values are independently hand-computed in each test, for example
`MSE([1 2; 3 4], 0) = 7.5`, `BCE(0, 1) = log 2 = 0.6931472`, and
`CCE([1 2 3], one-hot at 3) = 0.4076060`.

## Composition with GooseNeural

`tests/loss_gradient_test.goose` also runs each loss on the output of
`gn_linear_forward` and checks the parameter gradients:

| Model | Loss | Expected |
|---|---|---|
| `x=[2 3]`, `W=[1; 2]`, `b=0.5`, `y=5` | MSE `12.25` | `dW=[14; 21]`, `db=7` |
| `x=[2]`, `W=[0]`, `b=0` | BCE | `dW=-1`, `db=-0.5` |
| `x=[1 1]`, `W=I`, `b=0` | CCE | `dW=[[-0.5 0.5] [-0.5 0.5]]`, `db=[-0.5 0.5]` |

These exercise the real path used by a future optimizer:
`gn_linear_forward -> loss -> gg_backward -> gn_linear_weight_grad`.

## Limitations

- Rank 2 only, f32 only, CPU only.
- Mean reduction only. `sum` and `none` reductions are not implemented.
- Targets must have the same shape as the prediction; there is no label-index
  form for CCE, so one-hot or soft-label matrices are required.
- CCE accepts any per-row distribution within `1e-3`; it does not distinguish
  one-hot from soft labels, and it does not support label smoothing implicitly.
- No class weights, masking, or sequence losses.
- Both cross-entropies copy the logits and target tensors twice per call (once
  for the forward value, once for the backward gradient). That is O(N) memory
  and fine at current sizes; a fused in-place kernel is the next step if it
  matters.
- The fused forward value is rounded to f32 once, after double-precision
  accumulation. The gradient is likewise accumulated in double and stored as
  f32.
- Losses are values, not modules: no `train()`/`eval()` distinction and no
  parameters of their own.

## Tests

| File | Covers |
|---|---|
| `tests/mse_loss_test.goose` | known losses and gradients, accumulation, constant graph |
| `tests/bce_loss_test.goose` | known values, soft labels, extreme logits, finiteness |
| `tests/cce_loss_test.goose` | known multiclass values, row-sum invariant, large logits |
| `tests/loss_gradient_test.goose` | finite differences and GooseNeural composition |
| `tests/loss_error_test.goose` | every rejection path, no partial nodes, recovery |
| `tests/loss_stress_test.goose` | 3,100 build/backward/destroy cycles, per-cycle leak checks |

All six pass under AddressSanitizer and UndefinedBehaviorSanitizer with leak
detection enabled; see `documentation/BACKENDS.md` for the standalone C recipe.
