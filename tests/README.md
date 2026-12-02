# Tests

```bash
./tests/run_tests.sh
```

For each `*_test.goose`: `goose check`, `goose build`, then run the executable.
Any non-zero exit fails the suite. Requires `goose` and `flock` on `PATH`.
The suite is 32 tests: 6 tensor, 4 grad, 4 neural, 6 data, 6 loss and 6
optimizer.

Each test is safe to run on its own (`./tests/data_split_test`), but do not
launch one while the suite is rebuilding the same file. The runner itself is
protected against that:

- it takes an exclusive lock (`.test-runner.lock`), so two suites cannot
  compile over each other;
- it copies each executable out and runs the copy, so `goose build` rewriting
  `tests/<name>` cannot fail with `ETXTBSY` ("Text file busy") when a binary is
  being executed.

That `Text file busy` was a runner coordination symptom, never a numerical
failure.

| File | Covers |
|---|---|
| `tensor_smoke_test` | create, inspect, matmul, copy, release, double release, live stats |
| `tensor_ops_test` | add, sub, mul, scalar mul, transpose, sum, mean, 1-D/2-D/3-D shapes |
| `tensor_reshape_test` | reshape as a copy, element order, invalid shapes, outliving the source |
| `tensor_refcount_test` | retain/release, ref counts, last release frees, no ABA |
| `tensor_error_test` | every status code, stale handles, too-small buffers, shape errors |
| `tensor_stress_test` | 20,000 cycles, reverse release, 1024-tensor exhaustion and recovery |
| `grad_smoke_test` | y = x*x, loss = sum(y), dy/dx = 2x |
| `grad_ops_test` | hand-checked gradients for add, sub, mul, scalar mul, matmul, transpose, sum, mean, shared paths |
| `grad_error_test` | invalid graphs/nodes, constant backward, non-scalar loss, cross-graph nodes, zero_grad |
| `grad_stress_test` | 2,000 forward/backward/destroy cycles, 500 deep chains |
| `neural_smoke_test` | layer construction and forward pass |
| `neural_sequential_test` | stacked layers |
| `neural_gradient_test` | analytic gradients through the layers |
| `neural_stress_test` | repeated build/forward/backward/destroy |
| `data_smoke_test` | create, info, batch, split, destroy |
| `data_coverage_test` | shuffled epoch coverage, determinism, split completeness |
| `data_shuffle_test` | full-dataset and per-size epoch coverage, seed determinism, seed 0/1 normalization, pairing |
| `data_split_test` | non-overlap, completeness, rounding rule, seed determinism, small datasets, invalid fractions |
| `data_batch_test` | sizes 1/size/N, drop_last, epoch coverage, alignment, independent ownership, bounds |
| `data_lifecycle_test` | caller-release contract, dead handles, 500 create/destroy cycles, split outliving parent, 64-dataset exhaustion |
| `mse_loss_test` | known losses and gradients, gradient accumulation, constant graph |
| `bce_loss_test` | known values, soft labels, extreme logits, finite loss and gradient |
| `cce_loss_test` | known multiclass values, per-row gradient sum, large logits |
| `loss_gradient_test` | central differences element by element, graph non-contamination, linear-layer composition |
| `loss_error_test` | bad handles, shapes, ranks, target values, non-finite inputs, no partial nodes |
| `loss_stress_test` | 3,100 build/backward/destroy cycles, per-cycle live-tensor check |
| `sgd_optimizer_test` | hand-computed SGD update, multi-parameter layer, frozen layer, invalid LR, graph that never saw the layer, step-before-backward retry |
| `momentum_optimizer_test` | two-step hand calculation across separate graphs, persistent velocity, `momentum = 0`, frozen interval, validation, state inspection |
| `adam_optimizer_test` | bias-corrected first and second steps, persistent moments, per-parameter `t`, frozen interval, zero gradient, validation |
| `optimizer_integration_test` | real `linear -> mse -> backward -> step -> fresh forward` for all three optimizers with exact losses and gradients |
| `optimizer_error_test` | invalid handles, stale identities, duplicates, repeated steps, destroyed model/optimizer, non-finite gradient/parameter atomicity, registry exhaustion and recovery |
| `optimizer_stress_test` | 1,000 full lifecycles, 50-step closed forms, MSE convergence, 200-step two-layer chain, final tensor/graph/node/optimizer counters |

Tensor results are hand-computed, not produced by the library:

```
A = [1 2; 3 4]   B = [5 6; 7 8]   A*B = [19 22; 43 50]
A + B = [6 8; 10 12]      A - B = [-4 -4; -4 -4]
A .* B = [5 12; 21 32]    A^T = [1 3; 2 4]
sum(A) = 10   mean(A) = 2.5
```

Loss results are hand-computed the same way, for example
`MSE([1 2; 3 4], 0) = 7.5`, `BCE(0, 1) = log 2 = 0.6931472`, and
`CCE([1 2 3], one-hot at class 3) = 0.4076060`. The gradient test then compares
each analytical gradient with a central difference taken on a throwaway graph.

Optimizer expectations are hand-computed from the update equations, not taken
from the optimizer: `1.0 - 0.1*0.5 = 0.95` for SGD; velocity `0.5` then `0.7`
and parameter `0.95` then `0.88` for momentum; and Adam `0.900000002` on the
first step (not `0.683772`, which is what omitting bias correction would give)
and `0.8067820155` on the second.

GooseData samples are identifiable by construction (`row i = [id, id*10]`,
`target i = 100+id`), so shuffle and split tests verify sample *identities*
rather than comparing two opaque arrays.

Every test ends by asserting `ga_tensor_live_stats` returns `0, 0`; graph,
dataset and optimizer tests also assert their own live counters are zero, so a
leak fails the suite.

Sanitizer runs are described in `documentation/BACKENDS.md`.
