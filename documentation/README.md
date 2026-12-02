# Documentation

| File | Contents |
|---|---|
| [ARCHITECTURE.md](ARCHITECTURE.md) | the four layers, component responsibilities, invariants |
| [API.md](API.md) | every GooseTensor function, its parameters, statuses and example |
| [FFI.md](FFI.md) | verified Goose-to-C rules: slices, out-parameters, sidecar, and lazy native builds |
| [MEMORY.md](MEMORY.md) | ownership, handle lifecycle, limits, threading, and leak detection |
| [BACKENDS.md](BACKENDS.md) | backend contract, LibTorch status, sanitizer procedure, and benchmarks |
| [GOOSEGRAD_ARCHITECTURE.md](GOOSEGRAD_ARCHITECTURE.md) | graph representation, handle validation, and tensor delegation |
| [GOOSEGRAD_BACKPROP.md](GOOSEGRAD_BACKPROP.md) | implemented backward rules and gradient accumulation |
| [GOOSEGRAD_API.md](GOOSEGRAD_API.md) | public graph, operation, and gradient API |
| [GOOSENEURAL_ARCHITECTURE.md](GOOSENEURAL_ARCHITECTURE.md) | layer representation and forward/backward composition |
| [GOOSETRAIN_LOSSES.md](GOOSETRAIN_LOSSES.md) | loss definitions, stable forms, gradients, finite-difference results |
| [GOOSETRAIN_OPTIMIZERS.md](GOOSETRAIN_OPTIMIZERS.md) | SGD/momentum/Adam contract, parameter identity, atomic steps, verification, benchmarks |
| [../libraries/goose-data/README.md](../libraries/goose-data/README.md) | dataset ownership, seeded epochs, split rounding |

Read `FFI.md` before adding a native function. It records the Goose-to-C ABI
details that native code must preserve.
