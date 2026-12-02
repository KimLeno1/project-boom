# libraries/ — reusable Goose libraries

| Library | State |
|---|---|
| `goose-tensor` | **working** — CPU f32 tensor operations, tested |
| `goose-grad` | **working** — reverse-mode autograd, tested |
| `goose-neural` | **working** — linear, activations and sequential composition |
| `goose-train` | **working** — MSE, BCE-with-logits, CCE-with-logits, SGD, momentum and Adam |
| `goose-data` | **working** — datasets, seeded shuffling, batches, splits |
| `goose-memory` | not started — weight and context paging |
| `goose-infer` | not started — deployment and inference |
| `goose-eval` | not started — metrics and evaluation |

Every library is a Goose package: a directory with an entry `.goose` file
declaring its namespace, an optional `.build` sidecar for native code, and a
README. Libraries must be usable by both models in `models/`.
