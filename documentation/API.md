# GooseTensor API (0.3.0)

All functions are called through the `goose_tensor` namespace:

```goose
import goose_tensor from "../libraries/goose-tensor";
```

Every call returns an `i32` status. `SUCCESS` is `0`; anything else is a
failure and, for creation calls, leaves the out-handle at `0`.

## Status codes

| Constant | Value | Meaning |
|---|---|---|
| `SUCCESS` | 0 | the call completed |
| `INVALID_ARGUMENT` | 1 | null/missing out-parameter, bad rank, non-positive dimension, overflowing shape, wrong data length type |
| `OUT_OF_MEMORY` | 2 | allocation failed, or the handle registry is full |
| `BACKEND_ERROR` | 3 | internal inconsistency (should not occur) |
| `DEVICE_ERROR` | 4 | device is not supported by this backend |
| `INVALID_HANDLE` | 5 | handle is `0`, was released, or never existed |
| `BUFFER_TOO_SMALL` | 6 | caller buffer smaller than required; the `out_written` value reports the requirement |
| `SHAPE_MISMATCH` | 7 | shapes disagree (data length vs shape, or two operands) |
| `UNSUPPORTED` | 8 | operation not defined for this rank/type in this release |
| `REFCOUNT_OVERFLOW` | 9 | `retain` would overflow the reference counter |

## Constants

| Name | Type | Value |
|---|---|---|
| `DEVICE_CPU` | `u32` | 0 |
| `DEVICE_CUDA` | `u32` | 1 (declared, not supported by the CPU backend) |
| `MAX_RANK` | `i64` | 4 |

`type TensorHandle = u64;` — an opaque token. `0` is never valid.

## Identity

### `ga_tensor_abi_version(out_major: u32&, out_minor: u32&) -> i32`

Writes the ABI version the loaded backend implements. 0.3.0 returns
`0, 3`. Use it to reject a mismatched shared library at startup.

## Creation and inspection

### `ga_tensor_create_f32(data: const f32[:], shape: const i64[:], device: u32, out_handle: u64&) -> i32`

Copies `data` into backend-owned storage with row-major `shape`.

- Requires `1 <= shape.len <= MAX_RANK` (`INVALID_ARGUMENT` otherwise).
- Requires every dimension `> 0` (`INVALID_ARGUMENT` for `0` or negative).
- Requires `data.len == product(shape)` (`SHAPE_MISMATCH` otherwise).
- `device` must be `DEVICE_CPU` (`DEVICE_ERROR` otherwise).
- On success `out_handle` receives a live handle; on failure it is set to `0`.

### `ga_tensor_ndim(handle: u64, out_ndim: u64&) -> i32`

Number of dimensions, e.g. `2` for a matrix.

### `ga_tensor_numel(handle: u64, out_numel: u64&) -> i32`

Total element count, i.e. the product of the dimensions.

### `ga_tensor_shape(handle: u64, dst: i64[:], out_written: u64&) -> i32`

Copies the dimensions into `dst`. `out_written` is always set to the rank, even
when `dst` is too small, so a caller can size a retry.

### `ga_tensor_copy_f32(handle: u64, dst: f32[:], out_written: u64&) -> i32`

Copies all elements, flattened, into `dst`. `out_written` reports the element
count. A shorter `dst` returns `BUFFER_TOO_SMALL` without writing.

### `ga_tensor_set_f32(handle: u64, data: const f32[:]) -> i32`

Overwrites every element in place. `data.len` must equal `numel` exactly
(`SHAPE_MISMATCH` otherwise). Shape, handle and reference count do not change,
so every holder of the handle observes the new values.

This is the one intentionally in-place operation. It exists so GooseTrain can
write updated values into GooseNeural's layer-owned parameters without
replacing them with a detached copy. Because a live GooseGrad graph shares the
same payload, finish `gg_backward` before stepping an optimizer.

Values are copied bit for bit; finiteness is a caller policy, not a tensor
policy (`ga_tensor_create_f32` accepts the same float payloads).

### `ga_tensor_reshape(handle: u64, shape: const i64[:], out_handle: u64&) -> i32`

Returns a **new** tensor holding a copy of the data in the same row-major
element order. The new shape must have `1..MAX_RANK` dimensions, all `> 0`,
whose product equals the source element count (`SHAPE_MISMATCH` otherwise).
This is a copy, not a view: the result has its own storage and stays valid
after the source is released.

## Elementwise

Each returns a **new** handle; operands are never modified. `add`, `sub` and
`mul` require identical shapes — there is no broadcasting in this release
(`SHAPE_MISMATCH`).

### `ga_tensor_add(a: u64, b: u64, out_handle: u64&) -> i32`
### `ga_tensor_sub(a: u64, b: u64, out_handle: u64&) -> i32`
### `ga_tensor_mul(a: u64, b: u64, out_handle: u64&) -> i32`
### `ga_tensor_mul_scalar(a: u64, scalar: f32, out_handle: u64&) -> i32`
### `ga_tensor_add_row_bias(a: u64, bias: u64, out_handle: u64&) -> i32`

Rank-2 bias add only: `a` is `[rows, columns]` and `bias` is `[1, columns]`.

### `ga_tensor_relu(a: u64, out_handle: u64&) -> i32`
### `ga_tensor_sigmoid(a: u64, out_handle: u64&) -> i32`
### `ga_tensor_tanh(a: u64, out_handle: u64&) -> i32`
### `ga_tensor_relu_backward(input: u64, upstream: u64, out_handle: u64&) -> i32`
### `ga_tensor_sigmoid_backward(output: u64, upstream: u64, out_handle: u64&) -> i32`
### `ga_tensor_tanh_backward(output: u64, upstream: u64, out_handle: u64&) -> i32`

Elementwise activations and their backward kernels. Backward inputs must match
exactly. ReLU treats zero as having derivative zero.

## Linear algebra and reductions

### `ga_tensor_matmul(a: u64, b: u64, out_handle: u64&) -> i32`

Rank-2 only (`UNSUPPORTED` otherwise). Requires `a.cols == b.rows`
(`SHAPE_MISMATCH`). Result is `[a.rows, b.cols]`. Accumulation is ascending in
the inner dimension.

### `ga_tensor_transpose(a: u64, out_handle: u64&) -> i32`

Rank-2 only (`UNSUPPORTED`), swapping the two dimensions.

### `ga_tensor_sum(a: u64, out_sum: f32&) -> i32`
### `ga_tensor_mean(a: u64, out_mean: f32&) -> i32`

Reductions over every element. Empty tensors cannot exist, so `mean` never
divides by zero.

### `ga_tensor_sum_axis(a: u64, axis: i32, out_handle: u64&) -> i32`
### `ga_tensor_max_axis(a: u64, axis: i32, out_handle: u64&) -> i32`

Rank-2 reductions. `axis = 0` produces `[1, columns]`; `axis = 1` produces
`[rows, 1]`. The reduced dimension is retained so outputs compose with bias
operations.

### `ga_tensor_softmax_last(a: u64, out_handle: u64&) -> i32`
### `ga_tensor_softmax_backward(output: u64, upstream: u64, out_handle: u64&) -> i32`

Stable row-wise softmax for rank-2 tensors and its Jacobian-vector product. The
final dimension is normalized independently for every row.

## Lifetime

Every handle starts with one reference, owned by whoever received it. An
operation result is a separate tensor with its own single reference; inputs are
never shared into a result.

### `ga_tensor_retain(handle: u64) -> i32`

Adds one reference, for a holder that keeps the tensor alive independently of
the caller (an autograd graph, for example). Refuses to overflow the counter
(`REFCOUNT_OVERFLOW`) rather than wrapping to zero.

### `ga_tensor_release(handle: u64) -> i32`

Drops one reference and frees the payload when the last one goes. Releasing an
unknown, `0`, or already-released handle returns `INVALID_HANDLE` and changes
nothing, so a double release is safe.

### `ga_tensor_ref_count(handle: u64, out_refs: u64&) -> i32`

Current reference count, for tests and diagnostics (`>= 1` for a live handle).

### `ga_tensor_live_stats(out_tensors: u64&, out_bytes: u64&) -> i32`

Live tensor count and live payload bytes. Intended for leak tests: after
releasing everything both must be `0`.

## Example

```goose
import goose_tensor from "../libraries/goose-tensor";

fn main() {
    let a_data: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let b_data: f32[4] = [5.0, 6.0, 7.0, 8.0];
    let shape: i64[2] = [2, 2];

    var a: u64 = 0;
    var b: u64 = 0;
    var c: u64 = 0;

    assert(goose_tensor::ga_tensor_create_f32(a_data[..], shape[..], goose_tensor::DEVICE_CPU, a) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(b_data[..], shape[..], goose_tensor::DEVICE_CPU, b) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_matmul(a, b, c) == goose_tensor::SUCCESS);

    var out: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var written: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(c, out[..], written) == goose_tensor::SUCCESS);
    print(out[0], " ", out[1], " / ", out[2], " ", out[3]);   // 19 22 / 43 50

    assert(goose_tensor::ga_tensor_release(a) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(b) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(c) == goose_tensor::SUCCESS);
}
```

## Not implemented

Deliberately absent from this release, and not to be described as working:
broadcasting, strided/non-contiguous views, zero-size tensors, f16/bf16/f64 or
integer dtypes, rank above 4, batched matmul, and CUDA. `ga_tensor_set_f32` is
the only in-place operation; there is no in-place arithmetic.
