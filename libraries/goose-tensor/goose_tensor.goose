// GooseTensor 0.3.0 — the Goose-facing API.
//
// This file is a thin, declarative layer. It owns no storage and performs no
// arithmetic: every call lands in a native backend through the C ABI in
// include/goose_tensor.h. That keeps the API backend-independent — CPU now,
// LibTorch or a GPU kernel later, without touching this file.
//
// Memory rule: a handle owns native memory that Goose cannot see. Handles are
// process-local and must be released explicitly with ga_tensor_release. They
// must never cross a thread_fn boundary.

namespace goose_tensor;

// ---- status codes (must match enum ga_status_code in the C header) -------

const SUCCESS: i32 = 0;
const INVALID_ARGUMENT: i32 = 1;
const OUT_OF_MEMORY: i32 = 2;
const BACKEND_ERROR: i32 = 3;
const DEVICE_ERROR: i32 = 4;
const INVALID_HANDLE: i32 = 5;
const BUFFER_TOO_SMALL: i32 = 6;
const SHAPE_MISMATCH: i32 = 7;
const UNSUPPORTED: i32 = 8;
const REFCOUNT_OVERFLOW: i32 = 9;

// ---- devices and limits -------------------------------------------------

const DEVICE_CPU: u32 = 0;
const DEVICE_CUDA: u32 = 1;
const MAX_RANK: i64 = 4;

// A handle is an opaque token, never a pointer. 0 is never valid.
type TensorHandle = u64;

// ---- identity -----------------------------------------------------------

extern fn ga_tensor_abi_version(out_major: u32&, out_minor: u32&) -> i32;

// ---- creation and inspection --------------------------------------------

extern fn ga_tensor_create_f32(
    data: const f32[:],
    shape: const i64[:],
    device: u32,
    out_handle: u64&
) -> i32;

extern fn ga_tensor_ndim(handle: u64, out_ndim: u64&) -> i32;

extern fn ga_tensor_numel(handle: u64, out_numel: u64&) -> i32;

extern fn ga_tensor_shape(
    handle: u64,
    dst: i64[:],
    out_written: u64&
) -> i32;

extern fn ga_tensor_copy_f32(
    handle: u64,
    dst: f32[:],
    out_written: u64&
) -> i32;

// Overwrites every element in place; the handle and shape stay the same.
// This is the only in-place operation, used by parameter owners and
// optimizers to change persistent values without replacing the tensor.
extern fn ga_tensor_set_f32(
    handle: u64,
    data: const f32[:]
) -> i32;

// Returns a new tensor with a new shape and a copy of the same elements.
extern fn ga_tensor_reshape(
    handle: u64,
    shape: const i64[:],
    out_handle: u64&
) -> i32;

// ---- elementwise --------------------------------------------------------

extern fn ga_tensor_add(a: u64, b: u64, out_handle: u64&) -> i32;

extern fn ga_tensor_sub(a: u64, b: u64, out_handle: u64&) -> i32;

extern fn ga_tensor_mul(a: u64, b: u64, out_handle: u64&) -> i32;

extern fn ga_tensor_mul_scalar(a: u64, scalar: f32, out_handle: u64&) -> i32;

// Rank-2 only: [rows, columns] + [1, columns].
extern fn ga_tensor_add_row_bias(a: u64, bias: u64, out_handle: u64&) -> i32;

extern fn ga_tensor_relu(a: u64, out_handle: u64&) -> i32;
extern fn ga_tensor_sigmoid(a: u64, out_handle: u64&) -> i32;
extern fn ga_tensor_tanh(a: u64, out_handle: u64&) -> i32;
extern fn ga_tensor_relu_backward(input: u64, upstream: u64, out_handle: u64&) -> i32;
extern fn ga_tensor_sigmoid_backward(output: u64, upstream: u64, out_handle: u64&) -> i32;
extern fn ga_tensor_tanh_backward(output: u64, upstream: u64, out_handle: u64&) -> i32;

// ---- linear algebra and reductions --------------------------------------

extern fn ga_tensor_matmul(a: u64, b: u64, out_handle: u64&) -> i32;

extern fn ga_tensor_transpose(a: u64, out_handle: u64&) -> i32;

extern fn ga_tensor_sum(a: u64, out_sum: f32&) -> i32;

extern fn ga_tensor_mean(a: u64, out_mean: f32&) -> i32;

extern fn ga_tensor_sum_axis(a: u64, axis: i32, out_handle: u64&) -> i32;
extern fn ga_tensor_max_axis(a: u64, axis: i32, out_handle: u64&) -> i32;
extern fn ga_tensor_softmax_last(a: u64, out_handle: u64&) -> i32;
extern fn ga_tensor_softmax_backward(output: u64, upstream: u64, out_handle: u64&) -> i32;

// ---- lifetime -----------------------------------------------------------

// Adds a reference; the payload survives the caller's release.
extern fn ga_tensor_retain(handle: u64) -> i32;

// Drops a reference; the payload is freed when the count reaches zero.
extern fn ga_tensor_release(handle: u64) -> i32;

// Current reference count, for tests and diagnostics.
extern fn ga_tensor_ref_count(handle: u64, out_refs: u64&) -> i32;

extern fn ga_tensor_live_stats(out_tensors: u64&, out_bytes: u64&) -> i32;
