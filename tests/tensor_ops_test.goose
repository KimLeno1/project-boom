// GooseTensor 0.1.0 — elementwise, scalar, transpose and reduction tests.
// Every expected value is computed by hand, not by the library under test.

import goose_tensor from "../libraries/goose-tensor";

fn close(a: f32, b: f32, eps: f32) -> bool {
    let d = if a > b { a - b } else { b - a };
    return d <= eps;
}

fn close4(v: f32[4], e0: f32, e1: f32, e2: f32, e3: f32, eps: f32) -> bool {
    return close(v[0], e0, eps) && close(v[1], e1, eps) && close(v[2], e2, eps) && close(v[3], e3, eps);
}

fn fetch(h: u64, out: f32[4]&) -> i32 {
    var w: u64 = 0;
    return goose_tensor::ga_tensor_copy_f32(h, out[..], w);
}

fn main() {
    let eps: f32 = 0.000001;
    let A: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let B: f32[4] = [5.0, 6.0, 7.0, 8.0];
    let sh2: i64[2] = [2, 2];

    var ha: u64 = 0;
    var hb: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(A[..], sh2[..], goose_tensor::DEVICE_CPU, ha) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(B[..], sh2[..], goose_tensor::DEVICE_CPU, hb) == goose_tensor::SUCCESS);

    var r: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var h: u64 = 0;

    // Addition: [1 2; 3 4] + [5 6; 7 8] = [6 8; 10 12]
    assert(goose_tensor::ga_tensor_add(ha, hb, h) == goose_tensor::SUCCESS);
    assert(fetch(h, r) == goose_tensor::SUCCESS);
    print("add        = [", r[0], " ", r[1], " / ", r[2], " ", r[3], "]");
    assert(close4(r, 6.0, 8.0, 10.0, 12.0, eps));
    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);

    // Subtraction: A - B = [-4 -4; -4 -4]
    assert(goose_tensor::ga_tensor_sub(ha, hb, h) == goose_tensor::SUCCESS);
    assert(fetch(h, r) == goose_tensor::SUCCESS);
    print("sub        = [", r[0], " ", r[1], " / ", r[2], " ", r[3], "]");
    assert(close4(r, -4.0, -4.0, -4.0, -4.0, eps));
    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);

    // Elementwise multiply: [5 12; 21 32]
    assert(goose_tensor::ga_tensor_mul(ha, hb, h) == goose_tensor::SUCCESS);
    assert(fetch(h, r) == goose_tensor::SUCCESS);
    print("mul        = [", r[0], " ", r[1], " / ", r[2], " ", r[3], "]");
    assert(close4(r, 5.0, 12.0, 21.0, 32.0, eps));
    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);

    // Scalar multiply: A * 2.5 = [2.5 5; 7.5 10]
    assert(goose_tensor::ga_tensor_mul_scalar(ha, 2.5, h) == goose_tensor::SUCCESS);
    assert(fetch(h, r) == goose_tensor::SUCCESS);
    print("mul_scalar = [", r[0], " ", r[1], " / ", r[2], " ", r[3], "]");
    assert(close4(r, 2.5, 5.0, 7.5, 10.0, eps));
    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);

    // Transpose: [1 2; 3 4]^T = [1 3; 2 4]
    assert(goose_tensor::ga_tensor_transpose(ha, h) == goose_tensor::SUCCESS);
    assert(fetch(h, r) == goose_tensor::SUCCESS);
    print("transpose  = [", r[0], " ", r[1], " / ", r[2], " ", r[3], "]");
    assert(close4(r, 1.0, 3.0, 2.0, 4.0, eps));

    // The transpose must report the swapped shape.
    var td: i64[4] = [0, 0, 0, 0];
    var tw: u64 = 0;
    assert(goose_tensor::ga_tensor_shape(h, td[..], tw) == goose_tensor::SUCCESS);
    assert(td[0] == 2 && td[1] == 2 && tw == 2);
    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);

    // Non-square transpose: 2x3 -> 3x2
    let C: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let sh23: i64[2] = [2, 3];
    var hc: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(C[..], sh23[..], goose_tensor::DEVICE_CPU, hc) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_transpose(hc, h) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_shape(h, td[..], tw) == goose_tensor::SUCCESS);
    print("2x3 -> ", td[0], "x", td[1]);
    assert(td[0] == 3 && td[1] == 2);
    var c6: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var w6: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(h, c6[..], w6) == goose_tensor::SUCCESS);
    print("transpose6 = [", c6[0], " ", c6[1], " / ", c6[2], " ", c6[3], " / ", c6[4], " ", c6[5], "]");
    assert(close(c6[0], 1.0, eps) && close(c6[1], 4.0, eps));
    assert(close(c6[2], 2.0, eps) && close(c6[3], 5.0, eps));
    assert(close(c6[4], 3.0, eps) && close(c6[5], 6.0, eps));
    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(hc) == goose_tensor::SUCCESS);

    // Reductions: sum(A) = 10, mean(A) = 2.5
    var s: f32 = 0.0;
    var m: f32 = 0.0;
    assert(goose_tensor::ga_tensor_sum(ha, s) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_mean(ha, m) == goose_tensor::SUCCESS);
    print("sum=", s, " mean=", m);
    assert(close(s, 10.0, eps));
    assert(close(m, 2.5, eps));

    // 3-D shape round trip and elementwise op on it.
    let D: f32[8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let sh222: i64[3] = [2, 2, 2];
    var hd: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(D[..], sh222[..], goose_tensor::DEVICE_CPU, hd) == goose_tensor::SUCCESS);
    var nd: u64 = 0;
    var nn: u64 = 0;
    assert(goose_tensor::ga_tensor_ndim(hd, nd) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_numel(hd, nn) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_shape(hd, td[..], tw) == goose_tensor::SUCCESS);
    print("3-D: rank=", nd, " numel=", nn, " shape=", td[0], "x", td[1], "x", td[2]);
    assert(nd == 3 && nn == 8 && td[0] == 2 && td[1] == 2 && td[2] == 2);
    assert(goose_tensor::ga_tensor_add(hd, hd, h) == goose_tensor::SUCCESS);
    var d8: f32[8] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var w8: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(h, d8[..], w8) == goose_tensor::SUCCESS);
    assert(close(d8[0], 2.0, eps) && close(d8[7], 16.0, eps));
    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(hd) == goose_tensor::SUCCESS);

    // 1-D tensor.
    let sh4: i64[1] = [4];
    var h1: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(A[..], sh4[..], goose_tensor::DEVICE_CPU, h1) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_ndim(h1, nd) == goose_tensor::SUCCESS);
    assert(nd == 1);
    assert(goose_tensor::ga_tensor_release(h1) == goose_tensor::SUCCESS);

    assert(goose_tensor::ga_tensor_release(ha) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(hb) == goose_tensor::SUCCESS);

    var lt: u64 = 7;
    var lb: u64 = 7;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("live tensors=", lt, " live bytes=", lb);
    assert(lt == 0 && lb == 0);

    print("OPS TEST PASSED");
}
