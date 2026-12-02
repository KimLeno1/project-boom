// GooseTensor 0.1.0 — worked example.
//
//   goose build examples/tensor_demo.goose && ./examples/tensor_demo
//
// Shows the full path: Goose allocates nothing, the native backend owns the
// payload, and every handle is released explicitly.

import std;
import goose_tensor from "../libraries/goose-tensor";

// Prints a tensor as a flat row of values.
fn dump(label: u8[:], h: u64) {
    var n: u64 = 0;
    assert(goose_tensor::ga_tensor_numel(h, n) == goose_tensor::SUCCESS);

    var buf: f32[>..] = [];
    for i in n { buf.push(0.0); }

    var written: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(h, buf[..], written) == goose_tensor::SUCCESS);

    var line: u8[>..] = [];
    for i in n {
        if i > 0 { line.push(32); }
        format(line, buf[i]);
    }
    print(label, " [", line, "]");
}

fn main() {
    let sh2: i64[2] = [2, 2];
    let a_data: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let b_data: f32[4] = [5.0, 6.0, 7.0, 8.0];

    var a: u64 = 0;
    var b: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(a_data[..], sh2[..], goose_tensor::DEVICE_CPU, a) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(b_data[..], sh2[..], goose_tensor::DEVICE_CPU, b) == goose_tensor::SUCCESS);

    dump("A          =", a);
    dump("B          =", b);

    var c: u64 = 0;
    assert(goose_tensor::ga_tensor_matmul(a, b, c) == goose_tensor::SUCCESS);
    dump("A * B      =", c);

    var t: u64 = 0;
    assert(goose_tensor::ga_tensor_transpose(a, t) == goose_tensor::SUCCESS);
    dump("A^T        =", t);

    var s: f32 = 0.0;
    var m: f32 = 0.0;
    assert(goose_tensor::ga_tensor_sum(a, s) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_mean(a, m) == goose_tensor::SUCCESS);
    print("sum(A)=", s, " mean(A)=", m);

    assert(goose_tensor::ga_tensor_release(a) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(b) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(c) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(t) == goose_tensor::SUCCESS);

    var lt: u64 = 1;
    var lb: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    assert(lt == 0 && lb == 0);
    print("all tensors released");
}
