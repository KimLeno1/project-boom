# backends/ — native compute backends (reserved)

Native implementations behind `libraries/goose-tensor/include/goose_tensor.h`.

The active backend is chosen in `libraries/goose-tensor/goose_tensor.build` and
nowhere else. The CPU reference backend currently ships inside the package at
`libraries/goose-tensor/native/goose_tensor_cpu.c`; it will move here if it
grows large enough to justify it.

Planned for this directory, none implemented:

- `libtorch/` — LibTorch CPU/CUDA backend (LibTorch is not installed on this
  machine; see `documentation/BACKENDS.md` for the exact blocker and steps)
- `cuda/` — custom kernels
- `cpu-simd/` — vectorised CPU kernels for the hot loops

A backend must implement every symbol in the header, keep the status semantics,
never mutate its inputs, and never let an exception cross the C boundary.
