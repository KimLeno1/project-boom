# GooseGrad 0.2.0

GooseGrad is Goose AI's reverse-mode automatic differentiation library. It builds a native-managed computational graph over GooseTensor handles and delegates numerical operations to GooseTensor's CPU backend.

## Supported operations

Tracked values and constants can participate in `add`, `sub`, element-wise `mul`, scalar multiplication, rank-2 `matmul`, rank-2 `add_row_bias`, rank-2 `transpose`, `relu`, `sigmoid`, `tanh`, `softmax_last`, `sum`, and `mean`. `gg_backward` accepts a loss with exactly one element.

Two fused loss operations, `gg_bce_with_logits` and `gg_cce_with_logits`, compute a stable cross-entropy in one node. They are last in the traversal like any other node, the target is constant, and their gradient accumulates normally. They exist because GooseTensor has no `exp`/`log` primitive from which the stable forms could be composed. `gg_node_scalar` reads a scalar node's value.

Version 0.2.0 adds those three functions and keeps the 0.1.0 API unchanged. The ABI minor version is now 2.

The release is CPU-only, f32-only, single-threaded, and has no broadcasting, in-place operations, higher-order derivatives, serialization, optimizers, or neural-network layers.

## Ownership

`gg_leaf` retains its input tensor. The caller can release its own reference immediately after the call. The graph owns every intermediate tensor and gradient tensor and releases them when `gg_zero_grad`, the next `gg_backward`, or `gg_graph_destroy` disposes of them.

`gg_node_tensor` and `gg_node_grad` return borrowed handles. They remain valid until the graph is changed by `gg_zero_grad`, `gg_backward`, or destroyed. Callers must not release borrowed handles.

## Example

The linear-regression program in [`../../examples/linear_regression.goose`](../../examples/linear_regression.goose) learns `y = 2x` with `prediction = X @ W` and gradient descent. Run it with:

```bash
GOOSE_HOME="$PWD/.goose" /home/a4venom/tools/goose/goose build examples/linear_regression.goose
./examples/linear_regression
```

## Tests

From the repository root:

```bash
GOOSE_HOME="$PWD/.goose" PATH=/home/a4venom/tools/goose:$PATH ./tests/run_tests.sh
```

The Goose compiler uses `GOOSE_HOME` for generated C and native build artifacts. A workspace-local value keeps the build cache within the project.
