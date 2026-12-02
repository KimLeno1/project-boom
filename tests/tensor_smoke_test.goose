// GooseTensor 0.1.0 — acceptance test.
//
// Proves the complete path: Goose application -> Goose API -> C ABI ->
// native CPU backend -> verified numbers back in Goose.

import goose_tensor from "../libraries/goose-tensor";

fn close(a: f32, b: f32, eps: f32) -> bool {
    let d = if a > b { a - b } else { b - a };
    return d <= eps;
}

fn main() {
    let eps: f32 = 0.000001;

    // A = [1 2; 3 4]   B = [5 6; 7 8]   A*B = [19 22; 43 50]
    let a_data: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let b_data: f32[4] = [5.0, 6.0, 7.0, 8.0];
    let shape: i64[2] = [2, 2];

    var a: u64 = 0;
    var b: u64 = 0;
    var c: u64 = 0;

    let s1 = goose_tensor::ga_tensor_create_f32(a_data[..], shape[..], goose_tensor::DEVICE_CPU, a);
    let s2 = goose_tensor::ga_tensor_create_f32(b_data[..], shape[..], goose_tensor::DEVICE_CPU, b);
    print("create A, B: ", s1, " ", s2, "  handles ", a, " ", b);
    assert(s1 == goose_tensor::SUCCESS);
    assert(s2 == goose_tensor::SUCCESS);
    assert(a != 0 && b != 0);

    // Inspection.
    var ndim: u64 = 0;
    var numel: u64 = 0;
    assert(goose_tensor::ga_tensor_ndim(a, ndim) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_numel(a, numel) == goose_tensor::SUCCESS);
    print("A: rank=", ndim, " numel=", numel);
    assert(ndim == 2);
    assert(numel == 4);

    var dims: i64[4] = [0, 0, 0, 0];
    var dims_written: u64 = 0;
    assert(goose_tensor::ga_tensor_shape(a, dims[..], dims_written) == goose_tensor::SUCCESS);
    print("A: shape=", dims[0], "x", dims[1], " written=", dims_written);
    assert(dims[0] == 2 && dims[1] == 2);
    assert(dims_written == 2);

    // Matmul.
    let s3 = goose_tensor::ga_tensor_matmul(a, b, c);
    print("matmul status: ", s3, "  handle ", c);
    assert(s3 == goose_tensor::SUCCESS);
    assert(c != 0);

    var out: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var written: u64 = 0;
    let s4 = goose_tensor::ga_tensor_copy_f32(c, out[..], written);
    print("copy status: ", s4, " written=", written);
    assert(s4 == goose_tensor::SUCCESS);
    assert(written == 4);

    print("A*B = [", out[0], " ", out[1], " / ", out[2], " ", out[3], "]");
    assert(close(out[0], 19.0, eps));
    assert(close(out[1], 22.0, eps));
    assert(close(out[2], 43.0, eps));
    assert(close(out[3], 50.0, eps));

    // Release everything, then prove the registry is empty.
    assert(goose_tensor::ga_tensor_release(a) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(b) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(c) == goose_tensor::SUCCESS);

    // Double release and bogus handles must be rejected, not crash.
    let dup = goose_tensor::ga_tensor_release(c);
    let bogus = goose_tensor::ga_tensor_release(999999);
    print("double-release=", dup, " bogus=", bogus);
    assert(dup == goose_tensor::INVALID_HANDLE);
    assert(bogus == goose_tensor::INVALID_HANDLE);

    var live_t: u64 = 99;
    var live_b: u64 = 99;
    assert(goose_tensor::ga_tensor_live_stats(live_t, live_b) == goose_tensor::SUCCESS);
    print("live tensors=", live_t, " live bytes=", live_b);
    assert(live_t == 0 && live_b == 0);

    print("SMOKE TEST PASSED");
}
