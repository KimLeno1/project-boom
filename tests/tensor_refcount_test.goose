// GooseTensor 0.2.0 — reference counting tests.
// A retained tensor outlives the caller's release; the last release frees it.

import goose_tensor from "../libraries/goose-tensor";

fn main() {
    let data: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let sh2: i64[2] = [2, 2];

    var h: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data[..], sh2[..], goose_tensor::DEVICE_CPU, h) == goose_tensor::SUCCESS);

    var refs: u64 = 0;
    assert(goose_tensor::ga_tensor_ref_count(h, refs) == goose_tensor::SUCCESS);
    print("initial refs=", refs);
    assert(refs == 1);

    // A second holder (an autograd graph, in practice).
    assert(goose_tensor::ga_tensor_retain(h) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_ref_count(h, refs) == goose_tensor::SUCCESS);
    assert(refs == 2);

    assert(goose_tensor::ga_tensor_retain(h) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_ref_count(h, refs) == goose_tensor::SUCCESS);
    assert(refs == 3);

    // The caller releases its own reference: data must remain readable.
    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_ref_count(h, refs) == goose_tensor::SUCCESS);
    print("after caller release refs=", refs);
    assert(refs == 2);

    var out: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var w: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(h, out[..], w) == goose_tensor::SUCCESS);
    print("still readable: ", out[0], " ", out[3]);
    assert(out[0] == 1.0 && out[3] == 4.0);

    // Live stats count the tensor until the last reference goes.
    var lt: u64 = 0;
    var lb: u64 = 0;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("live while retained: ", lt, " tensors ", lb, " bytes");
    assert(lt == 1 && lb == 16);

    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_ref_count(h, refs) == goose_tensor::SUCCESS);
    assert(refs == 1);

    // Last reference: this frees it.
    assert(goose_tensor::ga_tensor_release(h) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_ref_count(h, refs) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    print("after final release: live=", lt, " bytes=", lb);
    assert(lt == 0 && lb == 0);

    // Double release stays a safe error, not a crash.
    let again = goose_tensor::ga_tensor_release(h);
    print("release after free -> ", again);
    assert(again == goose_tensor::INVALID_HANDLE);

    // Retain on a dead handle is rejected too.
    assert(goose_tensor::ga_tensor_retain(h) == goose_tensor::INVALID_HANDLE);
    assert(goose_tensor::ga_tensor_retain(0) == goose_tensor::INVALID_HANDLE);

    // The handle is never reused, so an old id cannot alias a new tensor.
    var fresh: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data[..], sh2[..], goose_tensor::DEVICE_CPU, fresh) == goose_tensor::SUCCESS);
    print("old handle ", h, " new handle ", fresh);
    assert(fresh != h);
    assert(goose_tensor::ga_tensor_release(fresh) == goose_tensor::SUCCESS);

    print("REFCOUNT TEST PASSED");
}
