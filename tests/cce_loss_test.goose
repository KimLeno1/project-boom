// GooseTrain — categorical cross-entropy with logits.
//
// Per row: loss_i = logsumexp(logits_i) - sum_j y_ij * logits_ij, reduced by
// the mean over rows. With p = softmax(logits), dL/dlogits = (p - y) / rows.
// The forward form subtracts the row maximum before exponentiating, so logits
// of 1000 keep their exact small loss instead of cancelling two huge numbers.
//
// Hand-computed cases (log 2 = 0.6931472):
//   z = [0 0], y = [1 0]           -> L = log 2, grad [-0.5 0.5]
//   z = [1 2 3; 0 0 0], y = [0 0 1; 1 0 0]
//                                  -> L = 0.7531091,
//                                     grad [0.0450153 0.1223642 -0.1673795;
//                                           -0.3333333 0.1666667 0.1666667]
//   z = [1000 1000], y = [1 0]     -> L = log 2 exactly, grad [-0.5 0.5]
//   z = [-1000 1000], y = [0 1]    -> L = 0, grad [0 0]
//   z = [0 0], y = [0.7 0.3]       -> L = log 2, grad [-0.2 0.2]
//   z = [10 0 0], y = [0 1 0]      -> L = 10.0000908,
//                                     grad [0.9999092 -0.9999546 0.0000454]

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
fn cce_case(logits: f32[:], target: f32[:], shape: const i64[:], grad: f32[:]) -> f32 {
    var logits_tensor = make(logits, shape);
    var target_tensor = make(target, shape);
    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);

    var logits_node: u64 = 0;
    var target_node: u64 = 0;
    var loss: u64 = 0;
    assert(goose_grad::gg_leaf(graph, logits_tensor, 1, logits_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
    assert(goose_train::categorical_cross_entropy_with_logits(graph, logits_node, target_node, loss) == goose_train::SUCCESS);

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

fn close_row(grad: f32[:], start: i64, expected: f32[:]) {
    assert(grad.len >= start + expected.len);
    for c in expected.len as i64 {
        assert(close(grad[start + c], expected[c], 0.000001));
    }
}

fn main() {
    let shape12: i64[2] = [1, 2];
    let shape23: i64[2] = [2, 3];
    let shape13: i64[2] = [1, 3];
    let log_two: f32 = 0.6931472;

    // ---- one row, two classes ------------------------------------------
    let zeros12: f32[2] = [0.0, 0.0];
    let target_10: f32[2] = [1.0, 0.0];
    var grad_a: f32[2] = [0.0, 0.0];
    let loss_a = cce_case(zeros12[..], target_10[..], shape12[..], grad_a[..]);
    print("two classes: loss=", loss_a, " grad=[", grad_a[0], grad_a[1], "]");
    assert(close(loss_a, log_two, 0.000001));
    assert(close(grad_a[0], -0.5, 0.000001) && close(grad_a[1], 0.5, 0.000001));

    // ---- two rows, three classes ---------------------------------------
    let logits_b: f32[6] = [1.0, 2.0, 3.0, 0.0, 0.0, 0.0];
    let target_b: f32[6] = [0.0, 0.0, 1.0, 1.0, 0.0, 0.0];
    var grad_b: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    let loss_b = cce_case(logits_b[..], target_b[..], shape23[..], grad_b[..]);
    print("two rows: loss=", loss_b, " grad=[", grad_b[0], grad_b[1], grad_b[2], grad_b[3], grad_b[4], grad_b[5], "]");
    assert(close(loss_b, 0.7531091, 0.000001));
    let expected_row1: f32[3] = [0.0450153, 0.1223642, -0.1673795];
    let expected_row2: f32[3] = [-0.3333333, 0.1666667, 0.1666667];
    close_row(grad_b[..], 0, expected_row1[..]);
    close_row(grad_b[..], 3, expected_row2[..]);

    // (softmax - target) sums to zero in every row when the target row sums
    // to one, so no gradient leaks outside the class probabilities.
    var row1_sum: f32 = 0.0;
    var row2_sum: f32 = 0.0;
    for c in 3 { row1_sum += grad_b[c]; }
    for c in 3 { row2_sum += grad_b[3 + c]; }
    print("gradient row sums=", row1_sum, ",", row2_sum);
    assert(close(row1_sum, 0.0, 0.000001) && close(row2_sum, 0.0, 0.000001));

    // ---- large logits: the stable form keeps the exact small loss -------
    let large_equal: f32[2] = [1000.0, 1000.0];
    var grad_c: f32[2] = [0.0, 0.0];
    let loss_c = cce_case(large_equal[..], target_10[..], shape12[..], grad_c[..]);
    print("two large equal logits: loss=", loss_c, " grad=[", grad_c[0], grad_c[1], "]");
    assert(close(loss_c, log_two, 0.000001));
    assert(close(grad_c[0], -0.5, 0.000001) && close(grad_c[1], 0.5, 0.000001));

    let large_split: f32[2] = [-1000.0, 1000.0];
    let target_01: f32[2] = [0.0, 1.0];
    var grad_d: f32[2] = [9.0, 9.0];
    let loss_d = cce_case(large_split[..], target_01[..], shape12[..], grad_d[..]);
    print("large split logits: loss=", loss_d, " grad=[", grad_d[0], grad_d[1], "]");
    assert(close(loss_d, 0.0, 0.000001));
    assert(close(grad_d[0], 0.0, 0.000001) && close(grad_d[1], 0.0, 0.000001));

    // ---- soft labels ---------------------------------------------------
    let soft: f32[2] = [0.7, 0.3];
    var grad_e: f32[2] = [0.0, 0.0];
    let loss_e = cce_case(zeros12[..], soft[..], shape12[..], grad_e[..]);
    print("soft labels: loss=", loss_e, " grad=[", grad_e[0], grad_e[1], "]");
    assert(close(loss_e, log_two, 0.000001));
    assert(close(grad_e[0], -0.2, 0.000001) && close(grad_e[1], 0.2, 0.000001));

    // ---- confidently wrong, still finite -------------------------------
    let confident: f32[3] = [10.0, 0.0, 0.0];
    let target_middle: f32[3] = [0.0, 1.0, 0.0];
    var grad_f: f32[3] = [0.0, 0.0, 0.0];
    let loss_f = cce_case(confident[..], target_middle[..], shape13[..], grad_f[..]);
    print("confidently wrong: loss=", loss_f, " grad=[", grad_f[0], grad_f[1], grad_f[2], "]");
    assert(is_finite(loss_f));
    assert(close(loss_f, 10.0000908, 0.00001));
    assert(close(grad_f[0], 0.9999092, 0.000001));
    assert(close(grad_f[1], -0.9999546, 0.000001));
    assert(close(grad_f[2], 0.0000454, 0.000001));

    // ---- a constant logit yields no gradient ---------------------------
    var constant_tensor = make(zeros12[..], shape12[..]);
    var target_tensor = make(target_10[..], shape12[..]);
    var constant_graph: u64 = 0;
    assert(goose_grad::gg_graph_create(constant_graph) == goose_grad::SUCCESS);
    var constant_node: u64 = 0;
    var constant_target: u64 = 0;
    var constant_loss: u64 = 0;
    assert(goose_grad::gg_leaf(constant_graph, constant_tensor, 0, constant_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(constant_graph, target_tensor, 0, constant_target) == goose_grad::SUCCESS);
    assert(goose_train::categorical_cross_entropy_with_logits(constant_graph, constant_node, constant_target, constant_loss) == goose_train::SUCCESS);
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
    print("CCE LOSS TEST PASSED");
}
