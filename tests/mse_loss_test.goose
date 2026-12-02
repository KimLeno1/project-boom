// GooseTrain — mean squared error.
//
// L = mean((prediction - target)^2) over every element, so for N elements
// dL/dprediction = 2 * (prediction - target) / N. MSE is composed from
// GooseGrad's sub, mul and mean, so the gradient below is produced by the
// ordinary backward pass, not by GooseTrain.
//
// Hand-computed cases:
//   pred [1 2; 3 4], target [0 0; 0 0]  -> L = 30/4 = 7.5,  grad [0.5 1 1.5 2]
//   pred [3], target [1]                -> L = 4,           grad [4]
//   pred = target                       -> L = 0,           grad [0 0 0 0]
//   pred [1 2; 3 4], target [2 1; 0 4]  -> L = 11/4 = 2.75, grad [-0.5 0.5 1.5 0]
//   pred [1 2 3], target [0 0 0]        -> L = 14/3,        grad [2/3 4/3 2]

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_train from "../libraries/goose-train";
import goose_neural from "../libraries/goose-neural";

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var result: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, result) == goose_tensor::SUCCESS);
    return result;
}

fn release(tensor: u64) {
    assert(goose_tensor::ga_tensor_release(tensor) == goose_tensor::SUCCESS);
}

fn close(actual: f32, expected: f32) -> bool {
    let difference = if actual > expected { actual - expected } else { expected - actual };
    return difference <= 0.000001;
}

// Builds a graph with a tracked prediction and a constant target, runs MSE,
// forwards and backwards, and copies the prediction gradient into `grad`.
// Returns the scalar loss.
fn mse_case(prediction: f32[:], target: f32[:], shape: const i64[:], grad: f32[:]) -> f32 {
    var prediction_tensor = make(prediction, shape);
    var target_tensor = make(target, shape);
    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);

    var prediction_node: u64 = 0;
    var target_node: u64 = 0;
    var loss: u64 = 0;
    assert(goose_grad::gg_leaf(graph, prediction_tensor, 1, prediction_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
    assert(goose_train::mse(graph, prediction_node, target_node, loss) == goose_train::SUCCESS);

    var value: f32 = 0.0;
    assert(goose_grad::gg_node_scalar(graph, loss, value) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);

    var gradient: u64 = 0;
    var written: u64 = 0;
    assert(goose_grad::gg_node_grad(graph, prediction_node, gradient) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(gradient, grad, written) == goose_tensor::SUCCESS);

    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    release(prediction_tensor);
    release(target_tensor);
    return value;
}

fn main() {
    // ---- known values and analytical gradients --------------------------
    let shape22: i64[2] = [2, 2];
    let shape13: i64[2] = [1, 3];
    let shape11: i64[2] = [1, 1];

    let pred_a: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let zeros: f32[4] = [0.0, 0.0, 0.0, 0.0];
    let ones: f32[4] = [1.0, 1.0, 1.0, 1.0];
    let target_d: f32[4] = [2.0, 1.0, 0.0, 4.0];

    var grad_a: f32[4] = [0.0, 0.0, 0.0, 0.0];
    let loss_a = mse_case(pred_a[..], zeros[..], shape22[..], grad_a[..]);
    print("zero target: loss=", loss_a, " grad=[", grad_a[0], grad_a[1], grad_a[2], grad_a[3], "]");
    assert(close(loss_a, 7.5));
    assert(close(grad_a[0], 0.5) && close(grad_a[1], 1.0) && close(grad_a[2], 1.5) && close(grad_a[3], 2.0));

    let pred_b: f32[1] = [3.0];
    let target_b: f32[1] = [1.0];
    var grad_b: f32[1] = [0.0];
    let loss_b = mse_case(pred_b[..], target_b[..], shape11[..], grad_b[..]);
    print("single element: loss=", loss_b, " grad=", grad_b[0]);
    assert(close(loss_b, 4.0));
    assert(close(grad_b[0], 4.0));

    var grad_c: f32[4] = [1.0, 1.0, 1.0, 1.0];
    let loss_c = mse_case(pred_a[..], pred_a[..], shape22[..], grad_c[..]);
    print("perfect prediction: loss=", loss_c);
    assert(close(loss_c, 0.0));
    assert(close(grad_c[0], 0.0) && close(grad_c[1], 0.0) && close(grad_c[2], 0.0) && close(grad_c[3], 0.0));

    var grad_d: f32[4] = [0.0, 0.0, 0.0, 0.0];
    let loss_d = mse_case(pred_a[..], target_d[..], shape22[..], grad_d[..]);
    print("mixed signs: loss=", loss_d, " grad=[", grad_d[0], grad_d[1], grad_d[2], grad_d[3], "]");
    assert(close(loss_d, 2.75));
    assert(close(grad_d[0], -0.5) && close(grad_d[1], 0.5) && close(grad_d[2], 1.5) && close(grad_d[3], 0.0));

    let pred_e: f32[3] = [1.0, 2.0, 3.0];
    let zeros_e: f32[3] = [0.0, 0.0, 0.0];
    var grad_e: f32[3] = [0.0, 0.0, 0.0];
    let loss_e = mse_case(pred_e[..], zeros_e[..], shape13[..], grad_e[..]);
    print("row vector: loss=", loss_e, " grad=[", grad_e[0], grad_e[1], grad_e[2], "]");
    assert(close(loss_e, 14.0 / 3.0));
    assert(close(grad_e[0], 2.0 / 3.0) && close(grad_e[1], 4.0 / 3.0) && close(grad_e[2], 2.0));

    // ---- gradient accumulation through a shared leaf --------------------
    // loss = mse(pred, 0) + mse(pred, 1), so dL/dpred = pred/2 + (pred-1)/2
    // = pred - 0.5. Both paths must accumulate into the one leaf gradient.
    var prediction_tensor = make(pred_a[..], shape22[..]);
    var zeros_tensor = make(zeros[..], shape22[..]);
    var ones_tensor = make(ones[..], shape22[..]);
    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var prediction_node: u64 = 0;
    var zeros_node: u64 = 0;
    var ones_node: u64 = 0;
    assert(goose_grad::gg_leaf(graph, prediction_tensor, 1, prediction_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, zeros_tensor, 0, zeros_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, ones_tensor, 0, ones_node) == goose_grad::SUCCESS);

    var first_loss: u64 = 0;
    var second_loss: u64 = 0;
    var total_loss: u64 = 0;
    assert(goose_train::mse(graph, prediction_node, zeros_node, first_loss) == goose_train::SUCCESS);
    assert(goose_train::mse(graph, prediction_node, ones_node, second_loss) == goose_train::SUCCESS);
    assert(goose_grad::gg_add(graph, first_loss, second_loss, total_loss) == goose_grad::SUCCESS);

    var total_value: f32 = 0.0;
    assert(goose_grad::gg_node_scalar(graph, total_loss, total_value) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, total_loss) == goose_grad::SUCCESS);
    var accumulated: u64 = 0;
    let accumulated_values: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var written: u64 = 0;
    assert(goose_grad::gg_node_grad(graph, prediction_node, accumulated) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(accumulated, accumulated_values[..], written) == goose_tensor::SUCCESS);
    print("accumulated: loss=", total_value, " grad=[", accumulated_values[0], accumulated_values[1], accumulated_values[2], accumulated_values[3], "]");
    assert(close(total_value, 11.0));
    assert(close(accumulated_values[0], 0.5) && close(accumulated_values[1], 1.5));
    assert(close(accumulated_values[2], 2.5) && close(accumulated_values[3], 3.5));

    // A second backward on one branch alone must recompute, not accumulate:
    // the leaf gradient is the branch's own gradient again.
    assert(goose_grad::gg_backward(graph, first_loss) == goose_grad::SUCCESS);
    var recomputed: u64 = 0;
    let recomputed_values: f32[4] = [0.0, 0.0, 0.0, 0.0];
    assert(goose_grad::gg_node_grad(graph, prediction_node, recomputed) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(recomputed, recomputed_values[..], written) == goose_tensor::SUCCESS);
    assert(close(recomputed_values[0], 0.5) && close(recomputed_values[1], 1.0));
    assert(close(recomputed_values[2], 1.5) && close(recomputed_values[3], 2.0));

    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    release(prediction_tensor);
    release(zeros_tensor);
    release(ones_tensor);

    // ---- a constant prediction has nothing to differentiate -------------
    var constant_tensor = make(pred_b[..], shape11[..]);
    var target_tensor = make(target_b[..], shape11[..]);
    var constant_graph: u64 = 0;
    assert(goose_grad::gg_graph_create(constant_graph) == goose_grad::SUCCESS);
    var constant_node: u64 = 0;
    var constant_target: u64 = 0;
    var constant_loss: u64 = 0;
    assert(goose_grad::gg_leaf(constant_graph, constant_tensor, 0, constant_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(constant_graph, target_tensor, 0, constant_target) == goose_grad::SUCCESS);
    assert(goose_train::mse(constant_graph, constant_node, constant_target, constant_loss) == goose_train::SUCCESS);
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
    print("MSE LOSS TEST PASSED");
}
