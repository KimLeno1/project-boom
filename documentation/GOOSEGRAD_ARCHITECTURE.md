# GooseGrad architecture

Each graph lives in a native registry slot and owns a growable array of nodes. A node stores a GooseTensor handle, its operation kind, indices of up to two parents, an optional scalar, a gradient handle, and whether gradients are required.

Forward operations append nodes after their parents. Node order is therefore topological. Backward traversal iterates this array from the last node to the first, which is reverse topological order.

```text
Goose program -> GooseGrad graph metadata -> GooseTensor C ABI -> CPU tensor backend
```

GooseGrad performs graph bookkeeping, and delegates arithmetic to GooseTensor
wherever an operation exists. The two exceptions are the fused cross-entropy
losses: their stable form needs `exp`/`log`, which GooseTensor does not expose,
so the native core computes their scalar and analytic gradient directly. They
are still ordinary nodes in the same array, with the same ownership and
accumulation rules. All other forward and gradient values still come from
GooseTensor APIs, so tensor allocation, validation, shapes, and arithmetic have
one implementation.

Graph and node handles are opaque integer tokens. Node handles encode the graph identifier and node index. A node from another graph, a destroyed graph, or a stale graph identifier is rejected.
