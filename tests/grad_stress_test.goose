// GooseGrad 0.1.0 — create/forward/backward/destroy churn.
// After thousands of cycles, no graph, node or tensor may remain.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";

fn main() {
    let xv: f32[3] = [1.0, 2.0, 3.0];
    let sh3: i64[1] = [3];
    var x: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(xv[..], sh3[..], goose_tensor::DEVICE_CPU, x) == goose_tensor::SUCCESS);

    let CYCLES: i64 = 2000;
    for i in CYCLES {
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);

        var xn: u64 = 0; var sq: u64 = 0; var ln: u64 = 0;
        assert(goose_grad::gg_leaf(g, x, 1, xn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mul(g, xn, xn, sq) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(g, sq, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);

        var gr: u64 = 0;
        assert(goose_grad::gg_node_grad(g, xn, gr) == goose_grad::SUCCESS);
        assert(gr != 0);

        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
    }

    var lg: u64 = 9;
    var ln: u64 = 9;
    assert(goose_grad::gg_graph_live_stats(lg, ln) == goose_grad::SUCCESS);
    print("after ", CYCLES, " cycles: graphs=", lg, " nodes=", ln);
    assert(lg == 0 && ln == 0);

    // The caller's tensor must still be alive and intact.
    var refs: u64 = 0;
    assert(goose_tensor::ga_tensor_ref_count(x, refs) == goose_tensor::SUCCESS);
    print("x refs=", refs);
    assert(refs == 1);

    // Deeper graph: a 12-node chain, repeated.
    for i in 500 {
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
        var xn: u64 = 0;
        assert(goose_grad::gg_leaf(g, x, 1, xn) == goose_grad::SUCCESS);

        var acc: u64 = xn;
        for k in 10 {
            var next: u64 = 0;
            assert(goose_grad::gg_add(g, acc, xn, next) == goose_grad::SUCCESS);
            acc = next;
        }
        var ln: u64 = 0;
        assert(goose_grad::gg_sum(g, acc, ln) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(g, ln) == goose_grad::SUCCESS);

        var gr: u64 = 0;
        assert(goose_grad::gg_node_grad(g, xn, gr) == goose_grad::SUCCESS);
        var r: f32[3] = [0.0, 0.0, 0.0];
        var w: u64 = 0;
        assert(goose_tensor::ga_tensor_copy_f32(gr, r[..], w) == goose_grad::SUCCESS);
        // x + x + ... = 11x, so d/dx = 11
        assert(r[0] == 11.0 && r[1] == 11.0 && r[2] == 11.0);

        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
    }
    print("deep chains ok");

    assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);

    var lt: u64 = 1;
    var lb: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    assert(goose_grad::gg_graph_live_stats(lg, ln) == goose_grad::SUCCESS);
    print("final: tensors=", lt, " bytes=", lb, " graphs=", lg, " nodes=", ln);
    assert(lt == 0 && lb == 0 && lg == 0 && ln == 0);

    print("GRAD STRESS TEST PASSED");
}
