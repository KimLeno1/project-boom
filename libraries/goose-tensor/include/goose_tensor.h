/* GooseTensor 0.3.0 — public C ABI.
 *
 * This header is the contract between the Goose-facing API and every native
 * backend. Backends implement these symbols; Goose calls them through
 * `extern fn`. Nothing here exposes a C++ type, exception, STL container or
 * ownership scheme, so a backend written in any language can satisfy it.
 *
 * ABI facts verified against goose v2026.4 on gcc 14.2.0 (see
 * documentation/FFI.md):
 *   - a Goose slice `T[:]` crosses as ONE by-value struct { data, len };
 *   - slice lengths are SIGNED (int64_t), never uint64_t;
 *   - a Goose `u64&` / `f32&` out-parameter crosses as a plain pointer;
 *   - a Goose `i32` return crosses as int32_t.
 *
 * Handles are process-local opaque tokens. A handle is never a pointer and
 * must never be passed between Goose worker threads (workers are separate
 * programs with their own globals).
 */

#ifndef GOOSE_TENSOR_H
#define GOOSE_TENSOR_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Status is int32_t, matching Goose's i32. The constants live in an unnamed
 * enum so they are plain ints in both C and C++. */
typedef int32_t ga_status;

enum {
    GA_SUCCESS          = 0,
    GA_INVALID_ARGUMENT = 1,
    GA_OUT_OF_MEMORY    = 2,
    GA_BACKEND_ERROR    = 3,
    GA_DEVICE_ERROR     = 4,
    GA_INVALID_HANDLE   = 5,
    GA_BUFFER_TOO_SMALL = 6,
    GA_SHAPE_MISMATCH   = 7,
    GA_UNSUPPORTED      = 8,
    GA_REFCOUNT_OVERFLOW = 9
};

/* Opaque tensor token. 0 is never a valid handle. */
typedef uint64_t ga_handle;

enum { GA_DEVICE_CPU = 0, GA_DEVICE_CUDA = 1 };
enum { GA_DTYPE_F32 = 0 };

/* Maximum rank this version accepts. */
#define GA_MAX_RANK 4

/* Slice shapes. Field order and types are fixed by the Goose ABI. */
typedef struct { const float*   data; int64_t len; } ga_f32_in;
typedef struct { float*         data; int64_t len; } ga_f32_out;
typedef struct { const int64_t* data; int64_t len; } ga_i64_in;
typedef struct { int64_t*       data; int64_t len; } ga_i64_out;

/* ---- identity ---------------------------------------------------------- */

/* Writes the ABI version this backend implements. */
ga_status ga_tensor_abi_version(uint32_t* out_major, uint32_t* out_minor);

/* ---- creation and inspection ------------------------------------------- */

/* Copies `data` into backend-owned storage shaped as `shape` (row-major).
 * Requires 1 <= shape.len <= GA_MAX_RANK, every dimension > 0, and
 * data.len == product(shape). On success writes a live handle to *out. */
ga_status ga_tensor_create_f32(ga_f32_in data, ga_i64_in shape,
                               uint32_t device, ga_handle* out);

/* Number of dimensions. */
ga_status ga_tensor_ndim(ga_handle h, uint64_t* out_ndim);

/* Number of elements. */
ga_status ga_tensor_numel(ga_handle h, uint64_t* out_numel);

/* Copies the shape into dst. Writes the element count copied to *out_written.
 * dst.len smaller than the rank is GA_BUFFER_TOO_SMALL. */
ga_status ga_tensor_shape(ga_handle h, ga_i64_out dst, uint64_t* out_written);

/* Copies the flattened values into dst. dst.len smaller than numel is
 * GA_BUFFER_TOO_SMALL; *out_written reports the element count needed. */
ga_status ga_tensor_copy_f32(ga_handle h, ga_f32_out dst, uint64_t* out_written);

/* Overwrites every element of a live tensor in place. data.len must equal
 * numel exactly (GA_SHAPE_MISMATCH otherwise). The shape, handle and reference
 * count do not change, so every holder of the handle sees the new values.
 * Values are copied bit for bit; finiteness is a caller policy, not a tensor
 * policy (ga_tensor_create_f32 accepts the same float payloads).
 *
 * This is the one intentionally in-place operation. It exists so a parameter
 * owner (GooseNeural) and an optimizer (GooseTrain) can update persistent
 * weights without replacing them with a detached copy. While another holder
 * such as a live GooseGrad graph shares the tensor, that holder observes the
 * write too; finish backward before stepping an optimizer. */
ga_status ga_tensor_set_f32(ga_handle h, ga_f32_in data);

/* Returns a NEW tensor with the new shape, holding a copy of the data in the
 * same row-major element order. The new shape must have 1..GA_MAX_RANK
 * dimensions, all > 0, whose product equals the source element count
 * (GA_SHAPE_MISMATCH otherwise). This is a copy, not a view: the result has
 * its own storage and stays valid after the source is released. */
ga_status ga_tensor_reshape(ga_handle h, ga_i64_in shape, ga_handle* out);

/* ---- elementwise operations -------------------------------------------- */

/* add/sub/mul require identical shapes (no broadcasting).
 * Results are new handles the caller must release. */
ga_status ga_tensor_add(ga_handle a, ga_handle b, ga_handle* out);
ga_status ga_tensor_sub(ga_handle a, ga_handle b, ga_handle* out);
ga_status ga_tensor_mul(ga_handle a, ga_handle b, ga_handle* out);

/* Multiplies every element by a scalar. */
ga_status ga_tensor_mul_scalar(ga_handle a, float scalar, ga_handle* out);

/* Rank-2 bias add only. `a` is [rows, columns] and `bias` is [1, columns]. */
ga_status ga_tensor_add_row_bias(ga_handle a, ga_handle bias, ga_handle* out);

/* Elementwise activations and their backward kernels. Backward inputs must
 * match exactly. ReLU treats zero as having derivative zero. */
ga_status ga_tensor_relu(ga_handle a, ga_handle* out);
ga_status ga_tensor_sigmoid(ga_handle a, ga_handle* out);
ga_status ga_tensor_tanh(ga_handle a, ga_handle* out);
ga_status ga_tensor_relu_backward(ga_handle input, ga_handle upstream, ga_handle* out);
ga_status ga_tensor_sigmoid_backward(ga_handle output, ga_handle upstream, ga_handle* out);
ga_status ga_tensor_tanh_backward(ga_handle output, ga_handle upstream, ga_handle* out);

/* ---- linear algebra and reductions ------------------------------------- */

/* Rank-2 only. a.cols must equal b.rows, else GA_SHAPE_MISMATCH. */
ga_status ga_tensor_matmul(ga_handle a, ga_handle b, ga_handle* out);

/* Rank-2 only. Swaps the two dimensions. */
ga_status ga_tensor_transpose(ga_handle a, ga_handle* out);

/* Reductions over all elements. Empty tensors cannot exist. */
ga_status ga_tensor_sum(ga_handle a, float* out_sum);
ga_status ga_tensor_mean(ga_handle a, float* out_mean);

/* Rank-2 reductions. axis 0 produces [1, columns]; axis 1 produces
 * [rows, 1]. The dimension is retained so outputs compose with bias ops. */
ga_status ga_tensor_sum_axis(ga_handle a, int32_t axis, ga_handle* out);
ga_status ga_tensor_max_axis(ga_handle a, int32_t axis, ga_handle* out);

/* Stable row-wise softmax for rank-2 tensors and its Jacobian-vector
 * product. The final dimension is normalized independently for every row. */
ga_status ga_tensor_softmax_last(ga_handle a, ga_handle* out);
ga_status ga_tensor_softmax_backward(ga_handle output, ga_handle upstream, ga_handle* out);

/* ---- lifetime ---------------------------------------------------------- */

/* Reference counting.
 *
 * Every handle starts with one reference, owned by whoever received it. An
 * operation result is a separate tensor with its own single reference; inputs
 * are never shared into a result.
 *
 * ga_tensor_retain adds a reference, for a holder that keeps the tensor alive
 * independently of the caller (an autograd graph, for example).
 * ga_tensor_release drops a reference and frees the payload when the last one
 * goes. Releasing an unknown, zero, or already-freed handle returns
 * GA_INVALID_HANDLE and changes nothing, so a double release is safe and is
 * indistinguishable from releasing garbage.
 *
 * Because the count is decremented rather than the payload freed immediately,
 * a retain/release pair with no other holder leaves the tensor alive, exactly
 * as a caller expects.
 */

/* Adds one reference. Refuses to overflow the counter
 * (GA_REFCOUNT_OVERFLOW) rather than wrapping to zero and freeing a tensor
 * that is still in use. */
ga_status ga_tensor_retain(ga_handle h);

/* Drops one reference; frees the payload at zero. */
ga_status ga_tensor_release(ga_handle h);

/* Current reference count, for tests and diagnostics (>= 1 for a live handle). */
ga_status ga_tensor_ref_count(ga_handle h, uint64_t* out_refs);

/* Live tensor count and live payload bytes, for leak tests. */
ga_status ga_tensor_live_stats(uint64_t* out_tensors, uint64_t* out_bytes);

#ifdef __cplusplus
}
#endif

#endif /* GOOSE_TENSOR_H */
