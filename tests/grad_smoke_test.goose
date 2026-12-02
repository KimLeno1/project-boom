// GooseGrad 0.1.0 — smoke test.
// The smallest proof that the graph, forward ops and backward pass work:
// y = x * x, loss = sum(y), dy/dx = 2x = [2, 4, 6].

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";

fn close(a: f32, b: f32, eps: f32) -> bool {
    let d = if a > b { a - b } else { b - a };
    return d <= eps;
}

fn main() {
    let eps: f32 = 0.000001;

    // x = [1, 2, 3]
    let xv: f32[3] = [1.0, 2.0, 3.0];
    let sh3: i64[1] = [3];
    var x: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(xv[..], sh3[..], goose_tensor::DEVICE_CPU, x) == goose_tensor::SUCCESS);

    var g: u64 = 0;
    assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
    assert(g != 0);

    var xn: u64 = 0;
    assert(goose_grad::gg_leaf(g, x, 1, xn) == goose_grad::SUCCESS);

    var yn: u64 = 0;
    assert(goose_grad::gg_mul(g, xn, xn, yn) == goose_grad::SUCCESS);

    var loss: u64 = 0;
    assert(goose_grad::gg_sum(g, yn, loss) == goose_grad::SUCCESS);

    let n: u64 = 0;
    var count: u64 = 0;
    assert(goose_grad::gg_graph_node_count(g, count) == goose_grad::SUCCESS);
    print("graph nodes: ", count, " (expect 3: x, x*x, sum)");
    assert(count == 3);

    let st = goose_grad::gg_backward(g, loss);
    print("backward status: ", st);
    assert(st == goose_grad::SUCCESS);

    var grad: u64 = 0;
    assert(goose_grad::gg_node_grad(g, xn, grad) == goose_grad::SUCCESS);
    print("gradient handle: ", grad);
    assert(grad != 0);

    var out: f32[3] = [0.0, 0.0, 0.0];
    var w: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(grad, out[..], w) == goose_tensor::SUCCESS);
    print("dy/dx = [", out[0], " ", out[1], " ", out[2], "]");
    assert(close(out[0], 2.0, eps));
    assert(close(out[1], 4.0, eps));
    assert(close(out[2], 6.0, eps));

    // Destroying the graph must release its reference to x, but not ours.
    assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
    var refs: u64 = 0;
    assert(goose_tensor::ga_tensor_ref_count(x, refs) == goose_tensor::SUCCESS);
    print("x refs after graph destroy: ", refs);
    assert(refs == 1);

    var probe: f32[3] = [0.0, 0.0, 0.0];
    assert(goose_tensor::ga_tensor_copy_f32(x, probe[..], w) == goose_tensor::SUCCESS);
    assert(close(probe[2], 3.0, eps));

    assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);

    var lt: u64 = 1;
    var lb: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    var lg: u64 = 1;
    var ln: u64 = 1;
    assert(goose_grad::gg_graph_live_stats(lg, ln) == goose_grad::SUCCESS);
    print("live tensors=", lt, " bytes=", lb, " graphs=", lg, " nodes=", ln);
    assert(lt == 0 && lb == 0 && lg == 0 && ln == 0);

    print("GRAD SMOKE TEST PASSED");
}
