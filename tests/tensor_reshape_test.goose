// GooseTensor 0.2.0 — reshape tests.
// Reshape is a copy, not a view: the result must outlive the source.

import goose_tensor from "../libraries/goose-tensor";

fn main() {
    let eps: f32 = 0.000001;

    // Original 2x3 [1 2 3; 4 5 6] -> 3x2 must keep element order.
    let data: f32[6] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let sh23: i64[2] = [2, 3];
    let sh32: i64[2] = [3, 2];

    var src: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data[..], sh23[..], goose_tensor::DEVICE_CPU, src) == goose_tensor::SUCCESS);

    var dst: u64 = 0;
    let st = goose_tensor::ga_tensor_reshape(src, sh32[..], dst);
    print("reshape 2x3 -> 3x2 status: ", st, " handle ", dst);
    assert(st == goose_tensor::SUCCESS);
    assert(dst != 0 && dst != src);

    var d: i64[4] = [0, 0, 0, 0];
    var w: u64 = 0;
    assert(goose_tensor::ga_tensor_shape(dst, d[..], w) == goose_tensor::SUCCESS);
    print("new shape ", d[0], "x", d[1]);
    assert(d[0] == 3 && d[1] == 2 && w == 2);

    var out: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert(goose_tensor::ga_tensor_copy_f32(dst, out[..], w) == goose_tensor::SUCCESS);
    print("data ", out[0], " ", out[1], " ", out[2], " ", out[3], " ", out[4], " ", out[5]);
    for i in 6 {
        let expect = (i + 1) as f32;
        let diff = if out[i] > expect { out[i] - expect } else { expect - out[i] };
        assert(diff <= eps);
    }

    // The original is unchanged in shape and contents.
    assert(goose_tensor::ga_tensor_shape(src, d[..], w) == goose_tensor::SUCCESS);
    assert(d[0] == 2 && d[1] == 3);

    // Reshape to 1-D and to 3-D.
    let sh1: i64[1] = [6];
    let sh1123: i64[3] = [1, 2, 3];
    var r1: u64 = 0;
    var r3: u64 = 0;
    assert(goose_tensor::ga_tensor_reshape(src, sh1[..], r1) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_reshape(src, sh1123[..], r3) == goose_tensor::SUCCESS);
    var nd: u64 = 0;
    assert(goose_tensor::ga_tensor_ndim(r1, nd) == goose_tensor::SUCCESS);
    assert(nd == 1);
    assert(goose_tensor::ga_tensor_ndim(r3, nd) == goose_tensor::SUCCESS);
    assert(nd == 3);
    assert(goose_tensor::ga_tensor_release(r1) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(r3) == goose_tensor::SUCCESS);

    // The reshaped tensor must survive releasing the source.
    assert(goose_tensor::ga_tensor_release(src) == goose_tensor::SUCCESS);
    var again: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let st2 = goose_tensor::ga_tensor_copy_f32(dst, again[..], w);
    print("copy after source release: ", st2);
    assert(st2 == goose_tensor::SUCCESS);
    assert(again[5] == 6.0);

    // Invalid shapes.
    var bad: u64 = 99;
    let sh24: i64[2] = [2, 4];                 // 8 != 6
    let stm = goose_tensor::ga_tensor_reshape(dst, sh24[..], bad);
    print("wrong element count -> ", stm);
    assert(stm == goose_tensor::SHAPE_MISMATCH);
    assert(bad == 0);

    let shneg: i64[2] = [-2, -3];              // negative dims
    assert(goose_tensor::ga_tensor_reshape(dst, shneg[..], bad) == goose_tensor::INVALID_ARGUMENT);

    let shzero: i64[2] = [0, 6];
    assert(goose_tensor::ga_tensor_reshape(dst, shzero[..], bad) == goose_tensor::INVALID_ARGUMENT);

    let sh5: i64[5] = [1, 1, 1, 1, 6];         // rank too high
    assert(goose_tensor::ga_tensor_reshape(dst, sh5[..], bad) == goose_tensor::INVALID_ARGUMENT);

    // Invalid handles.
    assert(goose_tensor::ga_tensor_reshape(0, sh23[..], bad) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_reshape(987654, sh23[..], bad) == goose_tensor::INVALID_HANDLE);

    assert(goose_tensor::ga_tensor_release(dst) == goose_tensor::SUCCESS);

    var lt: u64 = 1;
    var lb: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("live tensors=", lt, " live bytes=", lb);
    assert(lt == 0 && lb == 0);

    print("RESHAPE TEST PASSED");
}
