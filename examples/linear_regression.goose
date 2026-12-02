// GooseGrad 0.1.0 — learn y = 2x by gradient descent.
//
// X = [[1],[2],[3],[4]]   Y = [[2],[4],[6],[8]]   W = [[w]]
// pred = X @ W
// diff = pred - Y
// loss = mean(diff * diff)
//
// dLoss/dW comes from GooseGrad's backward pass; nothing here is hardcoded.
// W is updated as W = W - lr * dLoss/dW.
//
// The exact optimum is w = 2. The starting value is deliberately wrong.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";

fn main() {
    // ---- data (fixed for the whole run) ---------------------------------
    let xv: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let yv: f32[4] = [2.0, 4.0, 6.0, 8.0];
    let sh41: i64[2] = [4, 1];
    let sh11: i64[2] = [1, 1];

    var X: u64 = 0;
    var Y: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(xv[..], sh41[..], goose_tensor::DEVICE_CPU, X) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(yv[..], sh41[..], goose_tensor::DEVICE_CPU, Y) == goose_tensor::SUCCESS);

    // ---- the parameter, starting at a wrong value -----------------------
    var w: f32 = 0.0;
    let lr: f32 = 0.05;
    let ITERS: i64 = 100;

    var w_data: f32[1] = [w];
    var W: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(w_data[..], sh11[..], goose_tensor::DEVICE_CPU, W) == goose_tensor::SUCCESS);

    var first_loss: f32 = 0.0;
    var last_loss: f32 = 0.0;
    var g_data: f32[1] = [0.0];

    for iter in ITERS {
        // ---- forward ----------------------------------------------------
        var g: u64 = 0;
        assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);

        var Wn: u64 = 0;
        var Xn: u64 = 0;
        var Yn: u64 = 0;
        assert(goose_grad::gg_leaf(g, W, 1, Wn) == goose_grad::SUCCESS);  // trained
        assert(goose_grad::gg_leaf(g, X, 0, Xn) == goose_grad::SUCCESS);  // constant
        assert(goose_grad::gg_leaf(g, Y, 0, Yn) == goose_grad::SUCCESS);  // constant

        var pred: u64 = 0;
        var diff: u64 = 0;
        var sq: u64 = 0;
        var loss: u64 = 0;
        assert(goose_grad::gg_matmul(g, Xn, Wn, pred) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sub(g, pred, Yn, diff) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mul(g, diff, diff, sq) == goose_grad::SUCCESS);
        assert(goose_grad::gg_mean(g, sq, loss) == goose_grad::SUCCESS);

        // Read the loss value for reporting.
        var loss_t: u64 = 0;
        assert(goose_grad::gg_node_tensor(g, loss, loss_t) == goose_grad::SUCCESS);
        var lv: f32[1] = [0.0];
        var written: u64 = 0;
        assert(goose_tensor::ga_tensor_copy_f32(loss_t, lv[..], written) == goose_grad::SUCCESS);
        last_loss = lv[0];
        if iter == 0 { first_loss = lv[0]; }

        // ---- backward ---------------------------------------------------
        assert(goose_grad::gg_backward(g, loss) == goose_grad::SUCCESS);

        var grad: u64 = 0;
        assert(goose_grad::gg_node_grad(g, Wn, grad) == goose_grad::SUCCESS);
        assert(grad != 0);
        assert(goose_tensor::ga_tensor_copy_f32(grad, g_data[..], written) == goose_grad::SUCCESS);

        // Report the first and last few steps only.
        if iter == 0 || iter == 1 || iter == 2 || iter == ITERS - 1 {
            print("iter ", iter, "  loss=", lv[0], "  w=", w_data[0], "  dLoss/dW=", g_data[0]);
        }

        // ---- the graph and this iteration's W tensor are finished -------
        assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(W) == goose_tensor::SUCCESS);

        // ---- parameter update: W = W - lr * grad ------------------------
        w = w_data[0] - lr * g_data[0];
        w_data[0] = w;

        // Rebuild the tensor for the next iteration (no in-place ops yet).
        assert(goose_tensor::ga_tensor_create_f32(w_data[..], sh11[..], goose_tensor::DEVICE_CPU, W) == goose_tensor::SUCCESS);
    }

    print("");
    print("initial loss = ", first_loss);
    print("final   loss = ", last_loss);
    print("initial w    = 0.0");
    print("final   w    = ", w_data[0], "   (true value 2.0)");
    print("iterations   = ", ITERS, "   learning rate = ", lr);

    // ---- final predictions with the learned parameter -------------------
    var g2: u64 = 0;
    assert(goose_grad::gg_graph_create(g2) == goose_grad::SUCCESS);
    var Wn2: u64 = 0;
    var Xn2: u64 = 0;
    assert(goose_grad::gg_leaf(g2, W, 0, Wn2) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(g2, X, 0, Xn2) == goose_grad::SUCCESS);
    var pred2: u64 = 0;
    assert(goose_grad::gg_matmul(g2, Xn2, Wn2, pred2) == goose_grad::SUCCESS);
    var pred_t: u64 = 0;
    assert(goose_grad::gg_node_tensor(g2, pred2, pred_t) == goose_grad::SUCCESS);
    var pv: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var wr: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(pred_t, pv[..], wr) == goose_grad::SUCCESS);
    print("predictions  = [", pv[0], " ", pv[1], " ", pv[2], " ", pv[3], "]   (expect [2 4 6 8])");
    assert(goose_grad::gg_graph_destroy(g2) == goose_grad::SUCCESS);

    // ---- assertions -----------------------------------------------------
    let eps: f32 = 0.0005;
    assert(last_loss < first_loss);
    assert(last_loss < 0.000001);
    let dw = if w_data[0] > 2.0 { w_data[0] - 2.0 } else { 2.0 - w_data[0] };
    assert(dw < eps);
    for i in 4 {
        let e = (2 * (i + 1)) as f32;
        let d = if pv[i] > e { pv[i] - e } else { e - pv[i] };
        assert(d < 0.01);
    }

    // ---- everything must be released -----------------------------------
    assert(goose_tensor::ga_tensor_release(W) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(X) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(Y) == goose_tensor::SUCCESS);

    var lt: u64 = 1;
    var lb: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(lt, lb) == goose_tensor::SUCCESS);
    var lg: u64 = 1;
    var ln: u64 = 1;
    assert(goose_grad::gg_graph_live_stats(lg, ln) == goose_grad::SUCCESS);
    print("live: tensors=", lt, " bytes=", lb, " graphs=", lg, " nodes=", ln);
    assert(lt == 0 && lb == 0 && lg == 0 && ln == 0);

    print("LINEAR REGRESSION PASSED");
}
