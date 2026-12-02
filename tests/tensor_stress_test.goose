// GooseTensor 0.1.0 — allocation churn, leak detection and registry limits.
// A leak shows up as live_bytes drifting away from 0, or as live tensors
// surviving the final release.

import goose_tensor from "../libraries/goose-tensor";

fn main() {
    let A: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let sh2: i64[2] = [2, 2];

    // 1. Twenty thousand create/inspect/release cycles.
    let CYCLES: i64 = 20000;
    for i in CYCLES {
        var h: u64 = 0;
        assert(goose_tensor::ga_tensor_create_f32(A[..], sh2[..], goose_tensor::DEVICE_CPU, h) == goose_tensor::SUCCESS);
        var n: u64 = 0;
        assert(goose_tensor::ga_tensor_numel(h, n) == goose_tensor::SUCCESS);
        assert(n == 4);
        assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);
    }
    var lt: u64 = 1;
    var lb: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("after ", CYCLES, " cycles: live=", lt, " bytes=", lb);
    assert(lt == 0 && lb == 0);

    // 2. 100 tensors alive at once, released in reverse order.
    var hs: u64[>..] = [];
    for i in 100 {
        var h: u64 = 0;
        assert(goose_tensor::ga_tensor_create_f32(A[..], sh2[..], goose_tensor::DEVICE_CPU, h) == goose_tensor::SUCCESS);
        hs.push(h);
    }
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("100 alive: live=", lt, " bytes=", lb);
    assert(lt == 100 && lb == 1600);
    for i in 100 {
        let j = 99 - i;
        assert(goose_tensor::ga_tensor_release(hs[j]) == goose_tensor::SUCCESS);
    }
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("after reverse release: live=", lt, " bytes=", lb);
    assert(lt == 0 && lb == 0);

    // 3. Registry exhaustion must be reported, never crash, and be recoverable.
    var held: u64[>..] = [];
    var exhausted_at: i64 = -1;
    for i in 2000 {
        var h: u64 = 0;
        let st = goose_tensor::ga_tensor_create_f32(A[..], sh2[..], goose_tensor::DEVICE_CPU, h);
        if st == goose_tensor::SUCCESS {
            held.push(h);
        } else {
            print("exhausted at ", i, " with status ", st, " (held ", held.len, ")");
            assert(st == goose_tensor::OUT_OF_MEMORY);
            exhausted_at = i;
            break;
        }
    }
    assert(exhausted_at > 0);
    // Recovery: release everything, then allocation works again.
    for i in held.len {
        assert(goose_tensor::ga_tensor_release(held[i]) == goose_tensor::SUCCESS);
    }
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    assert(lt == 0 && lb == 0);
    var h2: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(A[..], sh2[..], goose_tensor::DEVICE_CPU, h2) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(h2) == goose_tensor::SUCCESS);
    print("recovered after exhaustion");

    // 4. Matmul churn: 500 results created and destroyed.
    let sh8: i64[2] = [8, 8];
    var d64: f32[>..] = [];
    for i in 64 { d64.push(1.0); }
    var ha: u64 = 0;
    var hb: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(d64[..], sh8[..], goose_tensor::DEVICE_CPU, ha) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(d64[..], sh8[..], goose_tensor::DEVICE_CPU, hb) == goose_tensor::SUCCESS);
    for i in 500 {
        var hc: u64 = 0;
        assert(goose_tensor::ga_tensor_matmul(ha, hb, hc) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(hc) == goose_tensor::SUCCESS);
    }
    assert(goose_tensor::ga_tensor_release(ha) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(hb) == goose_tensor::SUCCESS);

    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("final: live=", lt, " bytes=", lb);
    assert(lt == 0 && lb == 0);

    print("STRESS TEST PASSED");
}
