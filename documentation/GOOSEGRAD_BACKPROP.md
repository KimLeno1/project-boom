# GooseGrad backpropagation

`gg_backward(graph, loss)` first requires a scalar loss and a path that requires gradients. It clears prior gradients, seeds the loss with scalar one, then visits graph nodes in reverse creation order.

For every edge, the engine creates a GooseTensor contribution and adds it to the parent gradient. Repeated uses of a node therefore sum contributions. For example, `sum(x * x)` adds two contributions to `x`, producing `2x`.

Implemented derivatives are:

| Forward operation | Parent gradients |
| --- | --- |
| `A + B` | `dA = dC`, `dB = dC` |
| `A - B` | `dA = dC`, `dB = -dC` |
| `A * B` | `dA = dC * B`, `dB = dC * A` |
| `A * k` | `dA = dC * k` |
| `A @ B` | `dA = dC @ transpose(B)`, `dB = transpose(A) @ dC` |
| `transpose(A)` | `dA = transpose(dC)` |
| `sum(A)` | fill A's shape with the upstream scalar |
| `mean(A)` | fill A's shape with upstream scalar divided by A's element count |
| `bce_with_logits(Z, Y)` | `dZ = dL * (sigmoid(Z) - Y) / N`; target constant |
| `cce_with_logits(Z, Y)` | `dZ_i = dL * (softmax(Z_i) - Y_i) / rows`; target constant |

The two cross-entropy nodes are fused: their forward value and their analytic
gradient are computed together in C, because GooseTensor has no `exp`/`log`
operation from which a stable form could be composed. They still push a gradient
through the normal accumulation path, so sharing logits between several losses
sums their contributions. All work is accumulated in double and rounded to f32
once, and neither forms a `classes x classes` Jacobian.

The implementation intentionally relies on exact-shape GooseTensor operations. It has no broadcasting or reduction-axis behavior.
