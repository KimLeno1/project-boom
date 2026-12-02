// GooseGrad 0.1.0 — error paths and handle validation.
// Nothing here may crash; every case must return a specific status.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";

fn mk(data: const f32[:], shape: const i64[:]) -> u64 {
    var h: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, h) == goose_tensor::SUCCESS);
    return h;
}

fn main() {
    let xv: f32[3] = [1.0, 2.0, 3.0];
    let sh3: i64[1] = [3];
    var x: u64 = mk(xv[..], sh3[..]);

    // Invalid graph handles.
    var node: u64 = 0;
    assert(goose_grad::gg_graph_destroy(0) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_graph_destroy(99999) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_leaf(0, x, 1, node) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_leaf(4242, x, 1, node) == goose_grad::INVALID_HANDLE);

    var g: u64 = 0;
    assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);

    // Invalid source tensors.
    assert(goose_grad::gg_leaf(g, 0, 1, node) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_leaf(g, 777777, 1, node) == goose_grad::INVALID_HANDLE);

    // requires_grad must be 0 or 1.
    assert(goose_grad::gg_leaf(g, x, 2, node) == goose_grad::INVALID_ARGUMENT);
    assert(goose_grad::gg_leaf(g, x, -1, node) == goose_grad::INVALID_ARGUMENT);

    var xn: u64 = 0;
    assert(goose_grad::gg_leaf(g, x, 1, xn) == goose_grad::SUCCESS);

    // Invalid node handles.
    var out: u64 = 0;
    assert(goose_grad::gg_add(g, xn, 0, out) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_add(g, 0, xn, out) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_sum(g, 12345, out) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_backward(g, 0) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_node_grad(g, 999, out) == goose_grad::INVALID_HANDLE);

    // A node from one graph is not valid in another.
    var g2: u64 = 0;
    assert(goose_grad::gg_graph_create(g2) == goose_grad::SUCCESS);
    var x2n: u64 = 0;
    assert(goose_grad::gg_leaf(g2, x, 1, x2n) == goose_grad::SUCCESS);
    assert(goose_grad::gg_add(g, xn, x2n, out) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_backward(g2, xn) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_graph_destroy(g2) == goose_grad::SUCCESS);

    // Backward on a non-scalar.
    let st_ns = goose_grad::gg_backward(g, xn);
    print("backward on 3-element node -> ", st_ns);
    assert(st_ns == goose_grad::NOT_SCALAR);

    // Backward on a constant.
    var cn: u64 = 0;
    assert(goose_grad::gg_leaf(g, x, 0, cn) == goose_grad::SUCCESS);
    var csum: u64 = 0;
    assert(goose_grad::gg_sum(g, cn, csum) == goose_grad::SUCCESS);
    let st_ng = goose_grad::gg_backward(g, csum);
    print("backward on constant -> ", st_ng);
    assert(st_ng == goose_grad::NO_GRADIENT);

    // Shape mismatch reaches the caller through GooseTensor.
    let bv: f32[3] = [1.0, 2.0, 3.0];
    let sh31: i64[2] = [3, 1];
    var b: u64 = mk(bv[..], sh31[..]);
    var bn: u64 = 0;
    assert(goose_grad::gg_leaf(g, b, 0, bn) == goose_grad::SUCCESS);
    var mm: u64 = 0;
    let st_mm = goose_grad::gg_matmul(g, xn, bn, mm);
    print("matmul 1-D x 2-D -> ", st_mm);
    assert(st_mm == goose_grad::UNSUPPORTED);

    // Unsupported transpose of a rank-1 tensor.
    var tr: u64 = 0;
    let st_tr = goose_grad::gg_transpose(g, xn, tr);
    print("transpose rank-1 -> ", st_tr);
    assert(st_tr == goose_grad::UNSUPPORTED);

    // zero_grad clears stored gradients.
    var sq: u64 = 0; var ln: u64 = 0;
    assert(goose_grad::gg_mul(g, xn, xn, sq) == goose_grad::SUCCESS);
    assert(goose_grad::gg_sum(g, sq, ln) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
    var gr: u64 = 0;
    assert(goose_grad::gg_node_grad(g, xn, gr) == goose_grad::SUCCESS);
    assert(gr != 0);
    assert(goose_grad::gg_zero_grad(g) == goose_grad::SUCCESS);
    assert(goose_grad::gg_node_grad(g, xn, gr) == goose_grad::SUCCESS);
    print("grad handle after zero_grad -> ", gr);
    assert(gr == 0);

    // Re-running backward recomputes, it does not double.
    assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);
    var gr2: u64 = 0;
    assert(goose_grad::gg_node_grad(g, xn, gr2) == goose_grad::SUCCESS);
    var r: f32[3] = [0.0, 0.0, 0.0];
    var w: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(gr2, r[..], w) == goose_grad::SUCCESS);
    print("second backward grad -> [", r[0], " ", r[1], " ", r[2], "]  expect [2 4 6]");
    assert(r[0] == 2.0 && r[1] == 4.0 && r[2] == 6.0);

    // Destroying the graph releases its references but not the caller's.
    assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
    var refs: u64 = 0;
    assert(goose_tensor::ga_tensor_ref_count(x, refs) == goose_tensor::SUCCESS);
    assert(refs == 1);
    assert(goose_tensor::ga_tensor_ref_count(b, refs) == goose_tensor::SUCCESS);
    assert(refs == 1);

    // Old handles are dead: no ABA into a new graph.
    let st_dead_graph = goose_grad::gg_graph_destroy(g);
    print("destroy twice -> ", st_dead_graph);
    assert(st_dead_graph == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_node_tensor(g, xn, out) == goose_grad::INVALID_HANDLE);

    var g3: u64 = 0;
    assert(goose_grad::gg_graph_create(g3) == goose_grad::SUCCESS);
    var g3n: u64 = 0;
    assert(goose_grad::gg_leaf(g3, x, 1, g3n) == goose_grad::SUCCESS);
    print("old graph=", g, " new graph=", g3, " old node=", xn, " new node=", g3n);
    assert(g3 != g);
    assert(g3n != xn);
    assert(goose_grad::gg_node_tensor(g3, xn, out) == goose_grad::INVALID_HANDLE);
    assert(goose_grad::gg_graph_destroy(g3) == goose_grad::SUCCESS);

    assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(b) == goose_tensor::SUCCESS);

    var lt: u64 = 1;
    var lb: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    var lg: u64 = 1;
    var lnc: u64 = 1;
    assert(goose_grad::gg_graph_live_stats(lg, lnc) == goose_grad::SUCCESS);
    print("live tensors=", lt, " bytes=", lb, " graphs=", lg, " nodes=", lnc);
    assert(lt == 0 && lb == 0 && lg == 0 && lnc == 0);

    print("GRAD ERROR TEST PASSED");
}
