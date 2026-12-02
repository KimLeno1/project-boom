// GooseTrain — binary cross-entropy with logits.
//
// L = mean( max(z, 0) - z*y + log1p(exp(-|z|)) ) over every element, with
// dL/dz = (sigmoid(z) - y) / N. The log1p form never overflows and never takes
// a logarithm of zero, so |z| = 80 stays finite where log(sigmoid(z)) would be
// -inf.
//
// Hand-computed cases (log 2 = 0.6931472):
//   z = [0 0; 0 0], y = [1 0; 0 1] -> L = log 2, grad [-1/8 1/8; 1/8 -1/8]
//   z = [0], y = [1]               -> L = log 2, grad [-0.5]
//   z = [0 0], y = [0.25 0.75]     -> L = log 2, grad [0.125 -0.125]
//   z = [1 -1; 2 -2], y = [1 0; 0 1] -> L = 1.2200948,
//                                     grad [-0.0672354 0.0672354; 0.2201993 -0.2201993]
//   z = [-80 -10 -1 0 1 10 80], y = 1 -> L = 13.188537, every gradient finite

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_train from "../libraries/goose-train";
import goose_neural from "../libraries/goose-neural";
import math;

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var result: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, result) == goose_tensor::SUCCESS);
    return result;
}

fn release(tensor: u64) {
    assert(goose_tensor::ga_tensor_release(tensor) == goose_tensor::SUCCESS);
}

fn close(actual: f32, expected: f32, tolerance: f32) -> bool {
    let difference = if actual > expected { actual - expected } else { expected - actual };
    return difference <= tolerance;
}

// Builds a graph with tracked logits and a constant target, runs the loss,
// forwards and backwards, and copies the logit gradient into `grad`.
// Returns the scalar loss.
fn bce_case(logits: f32[:], target: f32[:], shape: const i64[:], grad: f32[:]) -> f32 {
    var logits_tensor = make(logits, shape);
    var target_tensor = make(target, shape);
    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);

    var logits_node: u64 = 0;
    var target_node: u64 = 0;
    var loss: u64 = 0;
    assert(goose_grad::gg_leaf(graph, logits_tensor, 1, logits_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
    assert(goose_train::binary_cross_entropy_with_logits(graph, logits_node, target_node, loss) == goose_train::SUCCESS);

    var value: f32 = 0.0;
    assert(goose_grad::gg_node_scalar(graph, loss, value) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);

    var gradient: u64 = 0;
    var written: u64 = 0;
    assert(goose_grad::gg_node_grad(graph, logits_node, gradient) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(gradient, grad, written) == goose_tensor::SUCCESS);

    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    release(logits_tensor);
    release(target_tensor);
    return value;
}

fn main() {
    let shape22: i64[2] = [2, 2];
    let shape12: i64[2] = [1, 2];
    let shape17: i64[2] = [1, 7];
    let shape11: i64[2] = [1, 1];
    let log_two: f32 = 0.6931472;

    // ---- balanced binary table -----------------------------------------
    let zeros22: f32[4] = [0.0, 0.0, 0.0, 0.0];
    let checker: f32[4] = [1.0, 0.0, 0.0, 1.0];
    var grad_a: f32[4] = [0.0, 0.0, 0.0, 0.0];
    let loss_a = bce_case(zeros22[..], checker[..], shape22[..], grad_a[..]);
    print("checkerboard: loss=", loss_a, " grad=[", grad_a[0], grad_a[1], grad_a[2], grad_a[3], "]");
    assert(close(loss_a, log_two, 0.000001));
    assert(close(grad_a[0], -0.125, 0.000001) && close(grad_a[1], 0.125, 0.000001));
    assert(close(grad_a[2], 0.125, 0.000001) && close(grad_a[3], -0.125, 0.000001));

    // ---- single element ------------------------------------------------
    let zero11: f32[1] = [0.0];
    let one11: f32[1] = [1.0];
    var grad_b: f32[1] = [0.0];
    let loss_b = bce_case(zero11[..], one11[..], shape11[..], grad_b[..]);
    print("single: loss=", loss_b, " grad=", grad_b[0]);
    assert(close(loss_b, log_two, 0.000001));
    assert(close(grad_b[0], -0.5, 0.000001));

    // ---- soft labels ---------------------------------------------------
    let soft: f32[2] = [0.25, 0.75];
    let zeros12: f32[2] = [0.0, 0.0];
    var grad_c: f32[2] = [0.0, 0.0];
    let loss_c = bce_case(zeros12[..], soft[..], shape12[..], grad_c[..]);
    print("soft labels: loss=", loss_c, " grad=[", grad_c[0], grad_c[1], "]");
    assert(close(loss_c, log_two, 0.000001));
    assert(close(grad_c[0], 0.125, 0.000001) && close(grad_c[1], -0.125, 0.000001));

    // ---- mixed magnitudes ----------------------------------------------
    let logits_d: f32[4] = [1.0, -1.0, 2.0, -2.0];
    let target_d: f32[4] = [1.0, 0.0, 0.0, 1.0];
    var grad_d: f32[4] = [0.0, 0.0, 0.0, 0.0];
    let loss_d = bce_case(logits_d[..], target_d[..], shape22[..], grad_d[..]);
    print("mixed: loss=", loss_d, " grad=[", grad_d[0], grad_d[1], grad_d[2], grad_d[3], "]");
    assert(close(loss_d, 1.2200948, 0.000001));
    assert(close(grad_d[0], -0.0672354, 0.000001) && close(grad_d[1], 0.0672354, 0.000001));
    assert(close(grad_d[2], 0.2201993, 0.000001) && close(grad_d[3], -0.2201993, 0.000001));

    // ---- extreme logits: finite loss, finite gradient ------------------
    let extremes: f32[7] = [-80.0, -10.0, -1.0, 0.0, 1.0, 10.0, 80.0];
    let all_positive: f32[7] = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    var grad_e: f32[7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let loss_e = bce_case(extremes[..], all_positive[..], shape17[..], grad_e[..]);
    print("extreme: loss=", loss_e);
    print("extreme grad=[", grad_e[0], grad_e[1], grad_e[2], grad_e[3], grad_e[4], grad_e[5], grad_e[6], "]");
    assert(is_finite(loss_e));
    for i in 7 {
        assert(is_finite(grad_e[i]));
    }
    assert(close(loss_e, 13.188537, 0.00001));
    assert(close(grad_e[0], -1.0 / 7.0, 0.000001));
    assert(close(grad_e[1], -0.1428507, 0.000001));
    assert(close(grad_e[2], -0.1044369, 0.000001));
    assert(close(grad_e[3], -0.0714286, 0.000001));
    assert(close(grad_e[4], -0.0384202, 0.000001));
    assert(close(grad_e[5], -0.0000065, 0.000001));
    assert(close(grad_e[6], 0.0, 0.000001));

    // ---- a confidently wrong logit must not overflow -------------------
    let confidently_wrong: f32[1] = [80.0];
    let label_zero: f32[1] = [0.0];
    var grad_f: f32[1] = [0.0];
    let loss_f = bce_case(confidently_wrong[..], label_zero[..], shape11[..], grad_f[..]);
    print("wrong at +80: loss=", loss_f, " grad=", grad_f[0]);
    assert(is_finite(loss_f));
    assert(close(loss_f, 80.0, 0.00001));
    assert(close(grad_f[0], 1.0, 0.000001));

    // ---- a constant logit yields no gradient ---------------------------
    var constant_tensor = make(zero11[..], shape11[..]);
    var target_tensor = make(one11[..], shape11[..]);
    var constant_graph: u64 = 0;
    assert(goose_grad::gg_graph_create(constant_graph) == goose_grad::SUCCESS);
    var constant_node: u64 = 0;
    var constant_target: u64 = 0;
    var constant_loss: u64 = 0;
    assert(goose_grad::gg_leaf(constant_graph, constant_tensor, 0, constant_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(constant_graph, target_tensor, 0, constant_target) == goose_grad::SUCCESS);
    assert(goose_train::binary_cross_entropy_with_logits(constant_graph, constant_node, constant_target, constant_loss) == goose_train::SUCCESS);
    assert(goose_grad::gg_backward(constant_graph, constant_loss) == goose_grad::NO_GRADIENT);
    assert(goose_grad::gg_graph_destroy(constant_graph) == goose_grad::SUCCESS);
    release(constant_tensor);
    release(target_tensor);

    var live: u64 = 1;
    var bytes: u64 = 1;
    var graphs: u64 = 1;
    var nodes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(goose_grad::gg_graph_live_stats(graphs, nodes) == goose_grad::SUCCESS);
    assert(live == 0 && bytes == 0 && graphs == 0 && nodes == 0);
    print("BCE LOSS TEST PASSED");
}
