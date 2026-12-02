# Memory and ownership

## The one rule

**A handle owns memory that Goose cannot see, and only `ga_tensor_release`
frees it.**

Goose has no heap, no destructors and no reference counting, so nothing frees a
tensor implicitly. There is no scope-exit hook; if a program drops a handle
without releasing it, the payload stays alive until the process exits.

## Where memory lives

| Thing | Lives in | Freed by |
|---|---|---|
| tensor payload (`float*`) | native heap (`malloc`) | `ga_tensor_release` |
| handle token (`u64`) | a Goose variable | nothing; it is a value |
| registry slot | backend static storage | reused after release |
| the Goose program's own arrays | Goose data stacks | scope exit |

Payload size is `numel * 4` bytes for f32, allocated once at creation and never
resized in 0.1.0. Operations allocate a fresh payload and return a new handle;
operands are read-only.

## Handle lifecycle

```
create --> live --> release --> invalid forever
             |                       ^
             +--- double release ----+   (returns INVALID_HANDLE)
```

- `0` is never a valid handle; every entry point rejects it with
  `INVALID_HANDLE` rather than dereferencing anything.
- Handles are **monotonically increasing ids**, not slot indices. A released
  slot is reused, but the id is not, so a stale handle can never be mistaken
  for a newer tensor in the same slot (no ABA). Verified in
  `tests/tensor_error_test.goose`: after releasing handle `1`, a fresh
  allocation gets `5`, and `ga_tensor_ndim(1, ...)` still returns
  `INVALID_HANDLE`.
- Releasing twice returns `INVALID_HANDLE` and changes nothing.

## Failure atomicity

A failing call must not consume or corrupt state:

- Creation validates rank, dimensions, overflow and data length **before**
  allocating, so a rejected create leaks nothing.
- If installation into the registry fails (registry full), the just-allocated
  buffer is freed before returning `OUT_OF_MEMORY`.
- `ga_tensor_copy_f32` and `ga_tensor_shape` check the destination size before
  writing, so a too-small buffer is left untouched.

## Limits

| Limit | Value | Behaviour at the limit |
|---|---|---|
| rank | 4 | `INVALID_ARGUMENT` |
| live tensors | 1024 | `OUT_OF_MEMORY`; recoverable after releases |
| dtype | f32 only | no other dtype accepted yet |
| device | CPU only | `DEVICE_ERROR` for CUDA |

The 1024-slot registry is a deliberate 0.1.0 simplification: fixed storage, no
allocation in the handle path, and exhaustion that is reported rather than
guessed at. `tests/tensor_stress_test.goose` fills it, confirms the 1025th
create returns `OUT_OF_MEMORY`, releases everything and confirms allocation
works again.

## Threading

The registry and the live counters are process-global and unlocked. Goose
compiles each `thread_fn` as a **separate program with its own copy of every
global**, so two workers could never share a handle anyway — but to make the
mistake impossible at compile time the package declares:

```goose
// goose_tensor.build
main_thread_only = true;
```

Calling GooseTensor from a `thread_fn` is then a compile error. A
multi-threaded backend must add its own synchronisation and remove that
declaration only once it has been tested under contention.

## Detecting leaks

`ga_tensor_live_stats(out_tensors, out_bytes)` reports the live tensor count
and live payload bytes. A correct program ends with both at `0`.

The test suite asserts this at the end of every test, and the churn test
verifies it after 20,000 create/release cycles, after 100 concurrent tensors
released in reverse order, and after registry exhaustion and recovery.

Under AddressSanitizer the same tests report no leaks and no invalid accesses;
see `documentation/BACKENDS.md` for the exact commands.

## Rules for future components

1. Never store a handle in a long-lived Goose global and forget it; there is no
   cleanup hook.
2. Never release a handle the caller still holds — ownership is single and
   explicit, exactly as in the API.
3. Never pass a handle to a worker. Pass the *data* through a typed queue if a
   worker needs it.
4. A new backend must implement the same registry semantics: monotonic ids,
   `INVALID_HANDLE` on stale handles, and a live-stats call that reaches zero.
