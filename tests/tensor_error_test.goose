// GooseTensor 0.1.0 — error-path and handle-safety tests.
// Every case asserts a specific status code; none may crash the process.

import goose_tensor from "../libraries/goose-tensor";

fn main() {
    let A: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let sh2: i64[2] = [2, 2];
    var h: u64 = 0;
    var st: i32 = 0;

    // Wrong data length for the requested shape.
    let sh3: i64[2] = [3, 3];
    st = goose_tensor::ga_tensor_create_f32(A[..], sh3[..], goose_tensor::DEVICE_CPU, h);
    print("data/shape mismatch -> ", st);
    assert(st == goose_tensor::SHAPE_MISMATCH);
    assert(h == 0);

    // Rank above MAX_RANK.
    let sh5: i64[5] = [1, 1, 1, 1, 4];
    st = goose_tensor::ga_tensor_create_f32(A[..], sh5[..], goose_tensor::DEVICE_CPU, h);
    print("rank 5 -> ", st);
    assert(st == goose_tensor::INVALID_ARGUMENT);

    // Negative and zero dimensions.
    let shneg: i64[2] = [-1, 4];
    st = goose_tensor::ga_tensor_create_f32(A[..], shneg[..], goose_tensor::DEVICE_CPU, h);
    print("negative dim -> ", st);
    assert(st == goose_tensor::INVALID_ARGUMENT);

    let shzero: i64[2] = [0, 2];
    st = goose_tensor::ga_tensor_create_f32(A[..], shzero[..], goose_tensor::DEVICE_CPU, h);
    print("zero dim -> ", st);
    assert(st == goose_tensor::INVALID_ARGUMENT);

    // Unsupported device must be reported, not silently ignored.
    st = goose_tensor::ga_tensor_create_f32(A[..], sh2[..], goose_tensor::DEVICE_CUDA, h);
    print("cuda device -> ", st);
    assert(st == goose_tensor::DEVICE_ERROR);

    // Valid handles for the rest.
    var ha: u64 = 0;
    var hb: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(A[..], sh2[..], goose_tensor::DEVICE_CPU, ha) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(A[..], sh2[..], goose_tensor::DEVICE_CPU, hb) == goose_tensor::SUCCESS);

    // Matmul with incompatible inner dimensions: 2x2 * 3x1.
    let E: f32[3] = [1.0, 2.0, 3.0];
    let sh31: i64[2] = [3, 1];
    var hc: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(E[..], sh31[..], goose_tensor::DEVICE_CPU, hc) == goose_tensor::SUCCESS);
    st = goose_tensor::ga_tensor_matmul(ha, hc, h);
    print("matmul 2x2 * 3x1 -> ", st);
    assert(st == goose_tensor::SHAPE_MISMATCH);
    assert(h == 0);

    // Matmul on a non-rank-2 operand.
    let sh4: i64[1] = [4];
    var h1: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(A[..], sh4[..], goose_tensor::DEVICE_CPU, h1) == goose_tensor::SUCCESS);
    st = goose_tensor::ga_tensor_matmul(h1, h1, h);
    print("matmul rank-1 -> ", st);
    assert(st == goose_tensor::UNSUPPORTED);

    // Transpose of a rank-1 tensor is not defined in 0.1.0.
    st = goose_tensor::ga_tensor_transpose(h1, h);
    print("transpose rank-1 -> ", st);
    assert(st == goose_tensor::UNSUPPORTED);

    // Elementwise op with different shapes: 2x2 + 3x1.
    st = goose_tensor::ga_tensor_add(ha, hc, h);
    print("add 2x2 + 3x1 -> ", st);
    assert(st == goose_tensor::SHAPE_MISMATCH);

    // Copy into a buffer that is too small: must report the needed size.
    var tiny: f32[1] = [0.0];
    var need: u64 = 0;
    st = goose_tensor::ga_tensor_copy_f32(ha, tiny[..], need);
    print("copy into f32[1] -> ", st, " needed=", need);
    assert(st == goose_tensor::BUFFER_TOO_SMALL);
    assert(need == 4);

    // Shape into a buffer that is too small.
    var one: i64[1] = [0];
    var needd: u64 = 0;
    st = goose_tensor::ga_tensor_shape(ha, one[..], needd);
    print("shape into i64[1] -> ", st, " needed=", needd);
    assert(st == goose_tensor::BUFFER_TOO_SMALL);
    assert(needd == 2);

    // Every inspection call rejects an unknown handle.
    var u: u64 = 0;
    var d: i64[4] = [0, 0, 0, 0];
    var w: u64 = 0;
    var f: f32 = 0.0;
    assert(goose_tensor::ga_tensor_release(0) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_ndim(0, u) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_numel(0, u) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_shape(0, d[..], w) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_copy_f32(0, tiny[..], w) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_transpose(0, u) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_sum(0, f) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_mean(0, f) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_mul_scalar(0, 2.0, u) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_matmul(0, ha, u) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_add(ha, 0, u) == goose_tensor::INVALID_HANDLE);
    print("invalid-handle cases rejected");

    // Double release and stale-handle reuse.
    assert(goose_tensor::ga_tensor_release(ha) == goose_tensor::SUCCESS);
    let again = goose_tensor::ga_tensor_release(ha);
    print("second release of same handle -> ", again);
    assert(again == goose_tensor::INVALID_HANDLE);

    assert(goose_tensor::ga_tensor_release(hb) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(hc) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(h1) == goose_tensor::SUCCESS);

    // The handle id must not be revived by a new allocation (no ABA).
    var fresh: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(A[..], sh2[..], goose_tensor::DEVICE_CPU, fresh) == goose_tensor::SUCCESS);
    print("released handle=", ha, " new handle=", fresh);
    assert(fresh != ha);
    assert(goose_tensor::ga_tensor_ndim(ha, u) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_release(fresh) == goose_tensor::SUCCESS);

    var lt: u64 = 5;
    var lb: u64 = 5;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    assert(lt == 0 && lb == 0);

    print("ERROR TEST PASSED");
}
