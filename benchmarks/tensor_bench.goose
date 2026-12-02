// GooseTensor 0.1.0 — CPU benchmark.
// Measures real wall-clock time on this machine. Numbers are reported, not
// claimed; run it yourself to reproduce them.

import std;
import os;
import goose_tensor from "../libraries/goose-tensor";

fn main() {
    print("GooseTensor CPU benchmark");

    // ---- creation: 128x128 (16384 floats) -------------------------------
    let N: i64 = 128;
    var big: f32[>..] = [];
    for i in N * N { big.push(1.0); }
    let shN: i64[2] = [N, N];

    let CREATE_ITERS: i64 = 500;
    var h: u64 = 0;
    let t0 = clock();
    for i in CREATE_ITERS {
        assert(goose_tensor::ga_tensor_create_f32(big[..], shN[..], goose_tensor::DEVICE_CPU, h) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);
    }
    let t1 = clock();
    let create_ms = (t1 - t0) * 1000.0 / CREATE_ITERS;
    let create_mb = (N * N * 4) as f64 / 1048576.0;
    print("create  128x128 (", create_mb, " MB/op): ", create_ms, " ms/op");

    // ---- elementwise add: 256x256 ---------------------------------------
    let M: i64 = 256;
    var med: f32[>..] = [];
    for i in M * M { med.push(0.5); }
    let shM: i64[2] = [M, M];
    var ha: u64 = 0;
    var hb: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(med[..], shM[..], goose_tensor::DEVICE_CPU, ha) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(med[..], shM[..], goose_tensor::DEVICE_CPU, hb) == goose_tensor::SUCCESS);

    let ADD_ITERS: i64 = 500;
    let a0 = clock();
    for i in ADD_ITERS {
        var hc: u64 = 0;
        assert(goose_tensor::ga_tensor_add(ha, hb, hc) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(hc) == goose_tensor::SUCCESS);
    }
    let a1 = clock();
    let add_ms = (a1 - a0) * 1000.0 / ADD_ITERS;
    let add_melem = (M * M) / add_ms / 1000.0;   // million elements per second
    print("add     256x256: ", add_ms, " ms/op  (", add_melem, " Melem/s)");

    // ---- matmul: 128x128 * 128x128 --------------------------------------
    var hx: u64 = 0;
    var hy: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(big[..], shN[..], goose_tensor::DEVICE_CPU, hx) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(big[..], shN[..], goose_tensor::DEVICE_CPU, hy) == goose_tensor::SUCCESS);

    let MM_ITERS: i64 = 100;
    let m0 = clock();
    for i in MM_ITERS {
        var hz: u64 = 0;
        assert(goose_tensor::ga_tensor_matmul(hx, hy, hz) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(hz) == goose_tensor::SUCCESS);
    }
    let m1 = clock();
    let mm_ms = (m1 - m0) * 1000.0 / MM_ITERS;
    // One multiply-add counts as 2 floating-point operations.
    let flops = (2.0 * N * N * N);
    let gflops = flops / (mm_ms * 1000000.0);
    print("matmul  128x128x128: ", mm_ms, " ms/op  (", gflops, " GFLOP/s)");

    assert(goose_tensor::ga_tensor_release(hx) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(hy) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(ha) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(hb) == goose_tensor::SUCCESS);

    var lt: u64 = 3;
    var lb: u64 = 3;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("live tensors=", lt, " live bytes=", lb);
    assert(lt == 0 && lb == 0);
}
