// GooseTrain — analytical gradients against central finite differences.
//
// For every element z of the tracked input:
//
//   numerical = (loss(z + eps) - loss(z - eps)) / (2 * eps)
//
// Each numerical evaluation uses a fresh graph, so nothing can contaminate the
// graph under test. After the sweep the original graph is differentiated a
// second time and the gradient must be bit-identical, proving backward
// recomputes from scratch rather than accumulating across calls.
//
// float32 tolerances: eps = 1e-3. Central differences have O(eps^2) truncation
// error (about 1e-7 here) and O(ulp(loss)/eps) roundoff error (about 3e-5 for
// losses near 1). Each element is accepted when
//
//   |analytic - numerical| <= absolute + 1e-3 * |analytic|
//
// The absolute term is essential near zero, where a relative bound is
// meaningless in f32; the relative term keeps large gradients honest. MSE's
// larger losses justify a looser absolute term (1e-3) than the cross-entropies
// (5e-4).
//
// Composition: the same losses are then run through a GooseNeural linear layer
// and the parameter gradients are checked against hand-derived values.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";
import math;

const LOSS_MSE: i32 = 0;
const LOSS_BCE: i32 = 1;
const LOSS_CCE: i32 = 2;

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

fn distance(a: f32, b: f32) -> f32 {
    return if a > b { a - b } else { b - a };
}

// The three losses behind one dispatch point, so the finite-difference driver
// is written once.
fn loss_node(kind: i32, graph: u64, tracked: u64, target: u64, out_loss: u64&) -> i32 {
    if kind == LOSS_MSE { return goose_train::mse(graph, tracked, target, out_loss); }
    if kind == LOSS_BCE { return goose_train::binary_cross_entropy_with_logits(graph, tracked, target, out_loss); }
    return goose_train::categorical_cross_entropy_with_logits(graph, tracked, target, out_loss);
}

// One fresh graph, one scalar loss, destroyed immediately.
fn loss_value(kind: i32, data: f32[:], target: f32[:], shape: const i64[:]) -> f32 {
    var data_tensor = make(data, shape);
    var target_tensor = make(target, shape);
    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var data_node: u64 = 0;
    var target_node: u64 = 0;
    var loss: u64 = 0;
    assert(goose_grad::gg_leaf(graph, data_tensor, 1, data_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
    assert(loss_node(kind, graph, data_node, target_node, loss) == goose_grad::SUCCESS);
    var value: f32 = 0.0;
    assert(goose_grad::gg_node_scalar(graph, loss, value) == goose_grad::SUCCESS);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    release(data_tensor);
    release(target_tensor);
    return value;
}

// Builds a persistent graph, compares each analytical gradient element with a
// central difference taken on throwaway graphs, then re-differentiates the
// persistent graph to show the sweep left no trace.
fn finite_difference_check(kind: i32, data: f32[:], target: f32[:], shape: const i64[:], eps: f32, tolerance: f32) {
    assert(data.len <= 16 && data.len == target.len);

    var data_tensor = make(data, shape);
    var target_tensor = make(target, shape);
    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var data_node: u64 = 0;
    var target_node: u64 = 0;
    var loss: u64 = 0;
    assert(goose_grad::gg_leaf(graph, data_tensor, 1, data_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
    assert(loss_node(kind, graph, data_node, target_node, loss) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);

    var gradient: u64 = 0;
    var written: u64 = 0;
    var analytic: f32[16] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                             0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert(goose_grad::gg_node_grad(graph, data_node, gradient) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(gradient, analytic[..], written) == goose_tensor::SUCCESS);

    var worst: f32 = 0.0;
    let relative_tolerance: f32 = 0.001;
    for i in data.len as i64 {
        let original = data[i];
        data[i] = original + eps;
        let plus = loss_value(kind, data, target, shape);
        data[i] = original - eps;
        let minus = loss_value(kind, data, target, shape);
        data[i] = original;
        let numerical = (plus - minus) / (2.0 * eps);
        let difference = distance(analytic[i], numerical);
        let allowed = tolerance + relative_tolerance * distance(analytic[i], 0.0);
        print("  element ", i, ": analytic=", analytic[i], " numerical=", numerical, " error=", difference, " allowed=", allowed);
        assert(is_finite(analytic[i]) && is_finite(numerical));
        if difference > worst { worst = difference; }
        assert(difference <= allowed);
    }
    print("  worst absolute difference: ", worst);

    // The graph under test was not touched by the throwaway evaluations.
    assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);
    var repeated: u64 = 0;
    var after: f32[16] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                          0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    assert(goose_grad::gg_node_grad(graph, data_node, repeated) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(repeated, after[..], written) == goose_tensor::SUCCESS);
    for i in data.len as i64 { assert(after[i] == analytic[i]); }

    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    release(data_tensor);
    release(target_tensor);
}

fn main() {
    let eps: f32 = 0.001;

    // ---- mean squared error --------------------------------------------
    // dL/dprediction = 2 * (prediction - target) / 4 = [0.5 -1.5 2 -0.75]
    print("MSE finite differences");
    let prediction: f32[4] = [1.0, -2.0, 3.0, 0.5];
    let target_mse: f32[4] = [0.0, 1.0, -1.0, 2.0];
    let shape22: i64[2] = [2, 2];
    finite_difference_check(LOSS_MSE, prediction[..], target_mse[..], shape22[..], eps, 0.001);

    // ---- binary cross-entropy with logits ------------------------------
    print("BCE finite differences");
    let logits_bce: f32[7] = [-3.0, -1.5, -0.5, 0.0, 0.5, 1.5, 3.0];
    let target_bce: f32[7] = [0.1, 0.9, 0.0, 1.0, 0.5, 1.0, 0.0];
    let shape17: i64[2] = [1, 7];
    finite_difference_check(LOSS_BCE, logits_bce[..], target_bce[..], shape17[..], eps, 0.0005);

    // ---- categorical cross-entropy with logits -------------------------
    print("CCE finite differences");
    let logits_cce: f32[6] = [0.5, -1.0, 2.0, 3.0, 0.2, -0.5];
    let target_cce: f32[6] = [0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
    let shape23: i64[2] = [2, 3];
    finite_difference_check(LOSS_CCE, logits_cce[..], target_cce[..], shape23[..], eps, 0.0005);

    // ---- composition through a linear layer ----------------------------
    // logits = x * W + b, so dL/dW = x^T * dL/dlogits and dL/db = dL/dlogits
    // (summed over rows; one row here).

    // MSE: x = [2 3], W = [1; 2], b = 0.5 -> logits 8.5, target 5.
    // L = 3.5^2 = 12.25, dL/dlogits = 7, dL/dW = [14; 21], dL/db = 7.
    let x1: f32[2] = [2.0, 3.0];
    let w1: f32[2] = [1.0, 2.0];
    let b1: f32[1] = [0.5];
    let t1: f32[1] = [5.0];
    let shape12: i64[2] = [1, 2];
    let shape11: i64[2] = [1, 1];
    let shape21: i64[2] = [2, 1];

    var x1_tensor = make(x1[..], shape12[..]);
    var w1_tensor = make(w1[..], shape21[..]);
    var b1_tensor = make(b1[..], shape11[..]);
    var t1_tensor = make(t1[..], shape11[..]);
    var layer1: u64 = 0;
    assert(goose_neural::gn_linear_create_from_tensors(w1_tensor, b1_tensor, layer1) == goose_neural::SUCCESS);
    var graph1: u64 = 0;
    assert(goose_grad::gg_graph_create(graph1) == goose_grad::SUCCESS);
    var x1_node: u64 = 0;
    var t1_node: u64 = 0;
    var logits1: u64 = 0;
    var loss1: u64 = 0;
    assert(goose_grad::gg_leaf(graph1, x1_tensor, 0, x1_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph1, t1_tensor, 0, t1_node) == goose_grad::SUCCESS);
    assert(goose_neural::gn_linear_forward(graph1, layer1, x1_node, logits1) == goose_neural::SUCCESS);
    assert(goose_train::mse(graph1, logits1, t1_node, loss1) == goose_train::SUCCESS);
    var loss1_value: f32 = 0.0;
    assert(goose_grad::gg_node_scalar(graph1, loss1, loss1_value) == goose_grad::SUCCESS);
    print("linear + MSE: loss=", loss1_value, " (expect 12.25)");
    assert(close(loss1_value, 12.25, 0.000001));
    assert(goose_grad::gg_backward(graph1, loss1) == goose_grad::SUCCESS);

    var weight1_grad: u64 = 0;
    var bias1_grad: u64 = 0;
    var written: u64 = 0;
    var weight1_values: f32[2] = [0.0, 0.0];
    var bias1_values: f32[1] = [0.0];
    assert(goose_neural::gn_linear_weight_grad(graph1, layer1, weight1_grad) == goose_neural::SUCCESS);
    assert(goose_neural::gn_linear_bias_grad(graph1, layer1, bias1_grad) == goose_neural::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(weight1_grad, weight1_values[..], written) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(bias1_grad, bias1_values[..], written) == goose_tensor::SUCCESS);
    print("linear + MSE: dW=[", weight1_values[0], weight1_values[1], "] db=", bias1_values[0]);
    assert(close(weight1_values[0], 14.0, 0.000001) && close(weight1_values[1], 21.0, 0.000001));
    assert(close(bias1_values[0], 7.0, 0.000001));
    assert(goose_grad::gg_graph_destroy(graph1) == goose_grad::SUCCESS);
    assert(goose_neural::gn_linear_destroy(layer1) == goose_neural::SUCCESS);
    release(x1_tensor); release(w1_tensor); release(b1_tensor); release(t1_tensor);

    // BCE: x = [2], W = [0], b = 0 -> logits 0, target 1.
    // L = log 2, dL/dlogits = -0.5, dL/dW = -1, dL/db = -0.5.
    let x2: f32[1] = [2.0];
    let w2: f32[1] = [0.0];
    let b2: f32[1] = [0.0];
    let t2: f32[1] = [1.0];
    var x2_tensor = make(x2[..], shape11[..]);
    var w2_tensor = make(w2[..], shape11[..]);
    var b2_tensor = make(b2[..], shape11[..]);
    var t2_tensor = make(t2[..], shape11[..]);
    var layer2: u64 = 0;
    assert(goose_neural::gn_linear_create_from_tensors(w2_tensor, b2_tensor, layer2) == goose_neural::SUCCESS);
    var graph2: u64 = 0;
    assert(goose_grad::gg_graph_create(graph2) == goose_grad::SUCCESS);
    var x2_node: u64 = 0;
    var t2_node: u64 = 0;
    var logits2: u64 = 0;
    var loss2: u64 = 0;
    assert(goose_grad::gg_leaf(graph2, x2_tensor, 0, x2_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph2, t2_tensor, 0, t2_node) == goose_grad::SUCCESS);
    assert(goose_neural::gn_linear_forward(graph2, layer2, x2_node, logits2) == goose_neural::SUCCESS);
    assert(goose_train::binary_cross_entropy_with_logits(graph2, logits2, t2_node, loss2) == goose_train::SUCCESS);
    var loss2_value: f32 = 0.0;
    assert(goose_grad::gg_node_scalar(graph2, loss2, loss2_value) == goose_grad::SUCCESS);
    print("linear + BCE: loss=", loss2_value, " (expect 0.6931472)");
    assert(close(loss2_value, 0.6931472, 0.000001));
    assert(goose_grad::gg_backward(graph2, loss2) == goose_grad::SUCCESS);
    var weight2_grad: u64 = 0;
    var bias2_grad: u64 = 0;
    var weight2_values: f32[1] = [0.0];
    var bias2_values: f32[1] = [0.0];
    assert(goose_neural::gn_linear_weight_grad(graph2, layer2, weight2_grad) == goose_neural::SUCCESS);
    assert(goose_neural::gn_linear_bias_grad(graph2, layer2, bias2_grad) == goose_neural::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(weight2_grad, weight2_values[..], written) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(bias2_grad, bias2_values[..], written) == goose_tensor::SUCCESS);
    print("linear + BCE: dW=", weight2_values[0], " db=", bias2_values[0], " (expect -1, -0.5)");
    assert(close(weight2_values[0], -1.0, 0.000001) && close(bias2_values[0], -0.5, 0.000001));
    assert(goose_grad::gg_graph_destroy(graph2) == goose_grad::SUCCESS);
    assert(goose_neural::gn_linear_destroy(layer2) == goose_neural::SUCCESS);
    release(x2_tensor); release(w2_tensor); release(b2_tensor); release(t2_tensor);

    // CCE: x = [1 1], W = identity, b = 0 -> logits [1 1], target [1 0].
    // L = log 2, dL/dlogits = [-0.5 0.5],
    // dL/dW = [[-0.5 0.5] [-0.5 0.5]], dL/db = [-0.5 0.5].
    let x3: f32[2] = [1.0, 1.0];
    let w3: f32[4] = [1.0, 0.0, 0.0, 1.0];
    let b3: f32[2] = [0.0, 0.0];
    let t3: f32[2] = [1.0, 0.0];
    var x3_tensor = make(x3[..], shape12[..]);
    var w3_tensor = make(w3[..], shape22[..]);
    var b3_tensor = make(b3[..], shape12[..]);
    var t3_tensor = make(t3[..], shape12[..]);
    var layer3: u64 = 0;
    assert(goose_neural::gn_linear_create_from_tensors(w3_tensor, b3_tensor, layer3) == goose_neural::SUCCESS);
    var graph3: u64 = 0;
    assert(goose_grad::gg_graph_create(graph3) == goose_grad::SUCCESS);
    var x3_node: u64 = 0;
    var t3_node: u64 = 0;
    var logits3: u64 = 0;
    var loss3: u64 = 0;
    assert(goose_grad::gg_leaf(graph3, x3_tensor, 0, x3_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph3, t3_tensor, 0, t3_node) == goose_grad::SUCCESS);
    assert(goose_neural::gn_linear_forward(graph3, layer3, x3_node, logits3) == goose_neural::SUCCESS);
    assert(goose_train::categorical_cross_entropy_with_logits(graph3, logits3, t3_node, loss3) == goose_train::SUCCESS);
    var loss3_value: f32 = 0.0;
    assert(goose_grad::gg_node_scalar(graph3, loss3, loss3_value) == goose_grad::SUCCESS);
    print("linear + CCE: loss=", loss3_value, " (expect 0.6931472)");
    assert(close(loss3_value, 0.6931472, 0.000001));
    assert(goose_grad::gg_backward(graph3, loss3) == goose_grad::SUCCESS);
    var weight3_grad: u64 = 0;
    var bias3_grad: u64 = 0;
    var weight3_values: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var bias3_values: f32[2] = [0.0, 0.0];
    assert(goose_neural::gn_linear_weight_grad(graph3, layer3, weight3_grad) == goose_neural::SUCCESS);
    assert(goose_neural::gn_linear_bias_grad(graph3, layer3, bias3_grad) == goose_neural::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(weight3_grad, weight3_values[..], written) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(bias3_grad, bias3_values[..], written) == goose_tensor::SUCCESS);
    print("linear + CCE: dW=[", weight3_values[0], weight3_values[1], weight3_values[2], weight3_values[3], "] db=[", bias3_values[0], bias3_values[1], "]");
    assert(close(weight3_values[0], -0.5, 0.000001) && close(weight3_values[1], 0.5, 0.000001));
    assert(close(weight3_values[2], -0.5, 0.000001) && close(weight3_values[3], 0.5, 0.000001));
    assert(close(bias3_values[0], -0.5, 0.000001) && close(bias3_values[1], 0.5, 0.000001));
    assert(goose_grad::gg_graph_destroy(graph3) == goose_grad::SUCCESS);
    assert(goose_neural::gn_linear_destroy(layer3) == goose_neural::SUCCESS);
    release(x3_tensor); release(w3_tensor); release(b3_tensor); release(t3_tensor);

    var live: u64 = 1;
    var bytes: u64 = 1;
    var graphs: u64 = 1;
    var nodes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(goose_grad::gg_graph_live_stats(graphs, nodes) == goose_grad::SUCCESS);
    assert(live == 0 && bytes == 0 && graphs == 0 && nodes == 0);
    print("LOSS GRADIENT TEST PASSED");
}
