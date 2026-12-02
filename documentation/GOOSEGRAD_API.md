# GooseGrad API reference

`gg_graph_create(out)` creates a graph and `gg_graph_destroy(graph)` releases every graph-owned tensor, gradient, and node record.

`gg_leaf(graph, tensor, requires_grad, out)` wraps a caller tensor. `requires_grad` accepts only `0` or `1`. The graph retains the tensor.

`gg_add`, `gg_sub`, `gg_mul`, `gg_mul_scalar`, `gg_matmul`, `gg_add_row_bias`, `gg_transpose`, `gg_sum`, `gg_mean`, `gg_relu`, `gg_sigmoid`, `gg_tanh` and `gg_softmax_last` create forward-operation nodes. Inputs must belong to the supplied graph.

`gg_bce_with_logits(graph, logits, target, out)` and
`gg_cce_with_logits(graph, logits, target, out)` are fused cross-entropy nodes.
Both take rank-2 tensors of the same shape and reduce by the mean over all
elements. The target is a constant. They are ordinary nodes: `gg_backward`
traverses them and accumulates their gradient into the logits like any other
operation. Their stable forms and derivatives are in
[GOOSETRAIN_LOSSES.md](GOOSETRAIN_LOSSES.md).

`gg_backward(graph, loss)` recomputes gradients from scratch. It returns `GG_NOT_SCALAR` for a non-scalar loss and `GG_NO_GRADIENT` when the loss has no tracked path.

`gg_zero_grad(graph)` releases stored gradients. `gg_node_tensor` and `gg_node_grad` expose borrowed handles for inspection. A zero gradient handle means that the node does not require a gradient or has not yet participated in backward propagation.

`gg_node_scalar(graph, node, out)` copies out the single element of a scalar node and returns `GG_NOT_SCALAR` otherwise.

Status values are declared in [`libraries/goose-grad/goose_grad.goose`](../libraries/goose-grad/goose_grad.goose) and [`libraries/goose-grad/include/goose_grad.h`](../libraries/goose-grad/include/goose_grad.h).
