// GooseTrain 0.2.0 — real integration: GooseNeural -> GooseTrain loss ->
// GooseGrad backward -> optimizer step -> a fresh forward pass.
//
// Model: one linear unit with W = 1, b = 0. Input x = 1, target y = 3.
//   prediction = 1
//   MSE = (1 - 3)^2 = 4
//   dL/dprediction = 2*(1 - 3) = -4
//   dL/dW = -4 * x = -4, dL/db = -4
//
// SGD, lr=0.1: W = 1.4, b = 0.4, next prediction = 1.8, next loss = 1.44.
// Momentum, lr=0.1, mu=0.9:
//   step 1: v=-4,   W=1.4, b=0.4
//   step 2: g=-2.4, v=-6.0, W=2.0, b=1.0, prediction=3, loss=0
// Adam, lr=0.1, b1=0.9, b2=0.999, eps=1e-8:
//   step 1: W=1.1, b=0.1
//   step 2: W=1.19958782..., b=0.19958778...
// The Adam values were computed independently with f32 moment storage.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";
import optimizer_support from "./support/optimizer_support";

fn mse_step(graph: u64&, layer: u64, optimizer: u64, input: f32, target: f32,
            out_loss: f32&, out_gradient: f32&, out_before: f32&, out_after: f32&) -> i32 {
    graph = 0;
    out_loss = 0.0;
    out_gradient = 0.0;
    out_before = 0.0;
    out_after = 0.0;
    let x: f32[1] = [input];
    let y: f32[1] = [target];
    var loss: u64 = 0;
    let graph_status = optimizer_support::mse_loss_graph(graph, layer, x[..], 1, 1, y[..], 1, 1, loss);
    if graph_status != goose_grad::SUCCESS { return graph_status; }
    let backward_status = goose_grad::gg_backward(graph, loss);
    if backward_status != goose_grad::SUCCESS { return backward_status; }
    var loss_value: f32 = 0.0;
    let scalar_status = goose_grad::gg_node_scalar(graph, loss, loss_value);
    if scalar_status != goose_grad::SUCCESS { return scalar_status; }
    out_loss = loss_value;

    var gradient_handle: u64 = 0;
    let gradient_status = goose_neural::gn_linear_weight_grad(graph, layer, gradient_handle);
    if gradient_status != goose_neural::SUCCESS { return gradient_status; }
    var gradient_value: f32[1] = [0.0];
    var written: u64 = 0;
    let copy_status = goose_tensor::ga_tensor_copy_f32(gradient_handle, gradient_value[..], written);
    if copy_status != goose_tensor::SUCCESS { return copy_status; }
    out_gradient = gradient_value[0];

    var before: f32[1] = [0.0];
    let before_status = optimizer_support::weight_values(layer, before[..]);
    if before_status != goose_tensor::SUCCESS { return before_status; }
    out_before = before[0];

    let step_status = goose_train::gt_optimizer_step(optimizer, graph);
    if step_status != goose_train::SUCCESS { return step_status; }

    var after: f32[1] = [0.0];
    let after_status = optimizer_support::weight_values(layer, after[..]);
    if after_status != goose_tensor::SUCCESS { return after_status; }
    out_after = after[0];
    return goose_grad::gg_graph_destroy(graph);
}

fn main() {
    print("OPTIMIZER INTEGRATION TEST");

    let weight_one: f32[1] = [1.0];
    let bias_zero: f32[1] = [0.0];

    // ---- 1. SGD --------------------------------------------------------
    var layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);
    var optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::SUCCESS);

    var graph: u64 = 0;
    var loss: f32 = 0.0;
    var gradient: f32 = 0.0;
    var before: f32 = 0.0;
    var after: f32 = 0.0;
    assert(mse_step(graph, layer, optimizer, 1.0, 3.0, loss, gradient, before, after) == goose_grad::SUCCESS);
    print("  SGD step 1: loss=", loss, " grad=", gradient, " W ", before, " -> ", after);
    assert(optimizer_support::close(loss, 4.0, 0.000001));
    assert(optimizer_support::close(gradient, -4.0, 0.000001));
    assert(optimizer_support::close(before, 1.0, 0.000001));
    assert(optimizer_support::close(after, 1.4, 0.000001));
    // The change is exactly -lr * gradient.
    assert(optimizer_support::close(after, before - 0.1 * gradient, 0.000001));

    var bias: f32[1] = [0.0];
    assert(optimizer_support::bias_values(layer, bias[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::close(bias[0], 0.4, 0.000001));
    var prediction: f32 = 0.0;
    assert(optimizer_support::forward_scalar(layer, 1.0, prediction) == goose_grad::SUCCESS);
    print("  SGD fresh forward: ", prediction);
    assert(optimizer_support::close(prediction, 1.8, 0.000001));

    // Second step: prediction 1.8, loss 1.44, gradient -2.4, W 1.64, b 0.64.
    assert(mse_step(graph, layer, optimizer, 1.0, 3.0, loss, gradient, before, after) == goose_grad::SUCCESS);
    print("  SGD step 2: loss=", loss, " grad=", gradient, " W ", before, " -> ", after);
    assert(optimizer_support::close(loss, 1.44, 0.000001));
    assert(optimizer_support::close(gradient, -2.4, 0.000001));
    assert(optimizer_support::close(after, 1.64, 0.000001));
    assert(optimizer_support::bias_values(layer, bias[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::close(bias[0], 0.64, 0.000001));
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

    // ---- 2. momentum ---------------------------------------------------
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);
    assert(goose_train::momentum_create(0.1, 0.9, optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::SUCCESS);
    assert(mse_step(graph, layer, optimizer, 1.0, 3.0, loss, gradient, before, after) == goose_grad::SUCCESS);
    print("  momentum step 1: loss=", loss, " grad=", gradient, " W ", before, " -> ", after);
    assert(optimizer_support::close(after, 1.4, 0.000001));
    assert(mse_step(graph, layer, optimizer, 1.0, 3.0, loss, gradient, before, after) == goose_grad::SUCCESS);
    print("  momentum step 2: loss=", loss, " grad=", gradient, " W ", before, " -> ", after);
    assert(optimizer_support::close(loss, 1.44, 0.000001));
    assert(optimizer_support::close(gradient, -2.4, 0.000001));
    assert(optimizer_support::close(after, 2.0, 0.000001));
    assert(optimizer_support::bias_values(layer, bias[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::close(bias[0], 1.0, 0.000001));
    assert(optimizer_support::forward_scalar(layer, 1.0, prediction) == goose_grad::SUCCESS);
    print("  momentum fresh forward: ", prediction);
    assert(optimizer_support::close(prediction, 3.0, 0.000001));
    // Velocity = 0.9 * (-4) + (-2.4) = -6.
    var velocity: f32[1] = [0.0];
    var second: f32[1] = [0.0];
    var steps: u64 = 0;
    var numel: u64 = 0;
    var weight_parameter: u64 = 0;
    assert(goose_train::weight_parameter(layer, weight_parameter) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_parameter_state(optimizer, weight_parameter, velocity[..], second[..], steps, numel) == goose_train::SUCCESS);
    print("  momentum velocity after step 2: ", velocity[0]);
    assert(optimizer_support::close(velocity[0], -6.0, 0.000001));
    assert(steps == 2);
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

    // ---- 3. Adam -------------------------------------------------------
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::SUCCESS);
    assert(mse_step(graph, layer, optimizer, 1.0, 3.0, loss, gradient, before, after) == goose_grad::SUCCESS);
    print("  adam step 1: loss=", loss, " grad=", gradient, " W ", before, " -> ", after);
    assert(optimizer_support::close(after, 1.1, 0.000001));
    assert(optimizer_support::bias_values(layer, bias[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::close(bias[0], 0.1, 0.000001));
    assert(optimizer_support::forward_scalar(layer, 1.0, prediction) == goose_grad::SUCCESS);
    print("  adam fresh forward after step 1: ", prediction);
    assert(optimizer_support::close(prediction, 1.2, 0.000001));

    assert(mse_step(graph, layer, optimizer, 1.0, 3.0, loss, gradient, before, after) == goose_grad::SUCCESS);
    print("  adam step 2: loss=", loss, " grad=", gradient, " W ", before, " -> ", after);
    assert(optimizer_support::close(loss, 3.24, 0.000001));
    assert(optimizer_support::close(gradient, -3.6, 0.000001));
    assert(optimizer_support::close(after, 1.19958782, 0.000001));
    assert(optimizer_support::bias_values(layer, bias[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::close(bias[0], 0.19958778, 0.000001));

    var first_moment: f32[1] = [0.0];
    var second_moment: f32[1] = [0.0];
    assert(goose_train::weight_parameter(layer, weight_parameter) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_parameter_state(optimizer, weight_parameter, first_moment[..], second_moment[..], steps, numel) == goose_train::SUCCESS);
    print("  adam state: m=", first_moment[0], " v=", second_moment[0], " t=", steps);
    assert(optimizer_support::close(first_moment[0], -0.72, 0.000001));
    assert(optimizer_support::close(second_moment[0], 0.028944, 1e-8));
    assert(steps == 2);
    var updates: u64 = 0;
    assert(goose_train::gt_optimizer_step_count(optimizer, updates) == goose_train::SUCCESS);
    assert(updates == 2);
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

    // ---- 4. 2-layer Sequential + ReLU with BCE and CCE losses ----------
    // BCE: 2 -> 2 -> ReLU -> 1 over 5 Adam steps across fresh graphs.
    let bce_w1: f32[4] = [1.0, -1.0, 0.5, 0.5];
    let bce_b1: f32[2] = [0.1, 0.2];
    let bce_w2: f32[2] = [1.0, -0.5];
    let bce_b2: f32[1] = [0.0];
    var bce_l1: u64 = 0;
    var bce_l2: u64 = 0;
    assert(optimizer_support::linear(bce_w1[..], bce_b1[..], 2, 2, bce_l1) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(bce_w2[..], bce_b2[..], 2, 1, bce_l2) == goose_tensor::SUCCESS);
    var bce_model: u64 = 0;
    assert(goose_neural::gn_sequential_create(bce_model) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(bce_model, bce_l1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_relu(bce_model) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(bce_model, bce_l2) == goose_neural::SUCCESS);

    var bce_opt: u64 = 0;
    assert(goose_train::adam_create(0.05, 0.9, 0.999, 1e-8, bce_opt) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_sequential(bce_opt, bce_model) == goose_train::SUCCESS);
    var bce_first_loss: f32 = 0.0;
    var bce_last_loss: f32 = 0.0;
    let bce_x: f32[2] = [1.0, 2.0];
    let bce_y: f32[1] = [1.0];
    for s in 5 {
        assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
        var xt: u64 = 0;
        var yt: u64 = 0;
        assert(optimizer_support::tensor2(bce_x[..], 1, 2, xt) == goose_tensor::SUCCESS);
        assert(optimizer_support::tensor2(bce_y[..], 1, 1, yt) == goose_tensor::SUCCESS);
        var xn: u64 = 0;
        var yn: u64 = 0;
        assert(goose_grad::gg_leaf(graph, xt, 0, xn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_leaf(graph, yt, 0, yn) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(xt) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(yt) == goose_tensor::SUCCESS);

        var logits: u64 = 0;
        assert(goose_neural::gn_sequential_forward(graph, bce_model, xn, logits) == goose_neural::SUCCESS);
        var bce_loss: u64 = 0;
        assert(goose_train::binary_cross_entropy_with_logits(graph, logits, yn, bce_loss) == goose_train::SUCCESS);
        assert(goose_grad::gg_backward(graph, bce_loss) == goose_grad::SUCCESS);
        var loss_val: f32 = 0.0;
        assert(goose_grad::gg_node_scalar(graph, bce_loss, loss_val) == goose_grad::SUCCESS);
        if s == 0 { bce_first_loss = loss_val; }
        bce_last_loss = loss_val;

        var gw1: u64 = 0;
        var gb2: u64 = 0;
        assert(goose_neural::gn_linear_weight_grad(graph, bce_l1, gw1) == goose_neural::SUCCESS);
        assert(goose_neural::gn_linear_bias_grad(graph, bce_l2, gb2) == goose_neural::SUCCESS);
        assert(gw1 != 0 && gb2 != 0);
        assert(goose_train::gt_optimizer_step(bce_opt, graph) == goose_train::SUCCESS);
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    }

    // Fresh forward pass after 5 steps must yield strictly lower BCE loss.
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var xt_f: u64 = 0;
    var yt_f: u64 = 0;
    assert(optimizer_support::tensor2(bce_x[..], 1, 2, xt_f) == goose_tensor::SUCCESS);
    assert(optimizer_support::tensor2(bce_y[..], 1, 1, yt_f) == goose_tensor::SUCCESS);
    var xn_f: u64 = 0;
    var yn_f: u64 = 0;
    assert(goose_grad::gg_leaf(graph, xt_f, 0, xn_f) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, yt_f, 0, yn_f) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_release(xt_f) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(yt_f) == goose_tensor::SUCCESS);
    var logits_f: u64 = 0;
    assert(goose_neural::gn_sequential_forward(graph, bce_model, xn_f, logits_f) == goose_neural::SUCCESS);
    var bce_loss_f: u64 = 0;
    assert(goose_train::binary_cross_entropy_with_logits(graph, logits_f, yn_f, bce_loss_f) == goose_train::SUCCESS);
    var bce_final_loss: f32 = 0.0;
    assert(goose_grad::gg_node_scalar(graph, bce_loss_f, bce_final_loss) == goose_grad::SUCCESS);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    var bce_w1_now: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var bce_w2_now: f32[2] = [0.0, 0.0];
    assert(optimizer_support::weight_values(bce_l1, bce_w1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::weight_values(bce_l2, bce_w2_now[..]) == goose_tensor::SUCCESS);
    assert(bce_w1_now[0] != bce_w1[0] && bce_w2_now[0] != bce_w2[0]);
    assert(bce_final_loss < bce_first_loss && bce_last_loss < bce_first_loss);
    print("  Sequential BCE: loss ", bce_first_loss, " -> ", bce_final_loss);
    assert(goose_train::gt_optimizer_destroy(bce_opt) == goose_train::SUCCESS);
    assert(goose_neural::gn_sequential_destroy(bce_model) == goose_neural::SUCCESS);
    assert(optimizer_support::destroy_layer(bce_l2) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(bce_l1) == goose_grad::SUCCESS);

    // CCE: 2 -> 2 -> ReLU -> 2 over 5 Adam steps across fresh graphs.
    let cce_w1: f32[4] = [0.5, -0.5, 1.0, 0.5];
    let cce_b1: f32[2] = [0.0, 0.1];
    let cce_w2: f32[4] = [1.0, -1.0, 0.5, 0.5];
    let cce_b2: f32[2] = [0.0, 0.0];
    var cce_l1: u64 = 0;
    var cce_l2: u64 = 0;
    assert(optimizer_support::linear(cce_w1[..], cce_b1[..], 2, 2, cce_l1) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(cce_w2[..], cce_b2[..], 2, 2, cce_l2) == goose_tensor::SUCCESS);
    var cce_model: u64 = 0;
    assert(goose_neural::gn_sequential_create(cce_model) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(cce_model, cce_l1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_relu(cce_model) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(cce_model, cce_l2) == goose_neural::SUCCESS);

    var cce_opt: u64 = 0;
    assert(goose_train::adam_create(0.05, 0.9, 0.999, 1e-8, cce_opt) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_sequential(cce_opt, cce_model) == goose_train::SUCCESS);
    var cce_first_loss: f32 = 0.0;
    let cce_x: f32[2] = [1.0, 1.0];
    let cce_y: f32[2] = [1.0, 0.0];
    for s in 5 {
        assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
        var xt: u64 = 0;
        var yt: u64 = 0;
        assert(optimizer_support::tensor2(cce_x[..], 1, 2, xt) == goose_tensor::SUCCESS);
        assert(optimizer_support::tensor2(cce_y[..], 1, 2, yt) == goose_tensor::SUCCESS);
        var xn: u64 = 0;
        var yn: u64 = 0;
        assert(goose_grad::gg_leaf(graph, xt, 0, xn) == goose_grad::SUCCESS);
        assert(goose_grad::gg_leaf(graph, yt, 0, yn) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(xt) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(yt) == goose_tensor::SUCCESS);

        var logits: u64 = 0;
        assert(goose_neural::gn_sequential_forward(graph, cce_model, xn, logits) == goose_neural::SUCCESS);
        var cce_loss: u64 = 0;
        assert(goose_train::categorical_cross_entropy_with_logits(graph, logits, yn, cce_loss) == goose_train::SUCCESS);
        assert(goose_grad::gg_backward(graph, cce_loss) == goose_grad::SUCCESS);
        var loss_val: f32 = 0.0;
        assert(goose_grad::gg_node_scalar(graph, cce_loss, loss_val) == goose_grad::SUCCESS);
        if s == 0 { cce_first_loss = loss_val; }
        assert(goose_train::gt_optimizer_step(cce_opt, graph) == goose_train::SUCCESS);
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    }

    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    assert(optimizer_support::tensor2(cce_x[..], 1, 2, xt_f) == goose_tensor::SUCCESS);
    assert(optimizer_support::tensor2(cce_y[..], 1, 2, yt_f) == goose_tensor::SUCCESS);
    assert(goose_grad::gg_leaf(graph, xt_f, 0, xn_f) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, yt_f, 0, yn_f) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_release(xt_f) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(yt_f) == goose_tensor::SUCCESS);
    assert(goose_neural::gn_sequential_forward(graph, cce_model, xn_f, logits_f) == goose_neural::SUCCESS);
    var cce_loss_f: u64 = 0;
    assert(goose_train::categorical_cross_entropy_with_logits(graph, logits_f, yn_f, cce_loss_f) == goose_train::SUCCESS);
    var cce_final_loss: f32 = 0.0;
    assert(goose_grad::gg_node_scalar(graph, cce_loss_f, cce_final_loss) == goose_grad::SUCCESS);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    var cce_w1_now: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var cce_w2_now: f32[4] = [0.0, 0.0, 0.0, 0.0];
    assert(optimizer_support::weight_values(cce_l1, cce_w1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::weight_values(cce_l2, cce_w2_now[..]) == goose_tensor::SUCCESS);
    assert(cce_w1_now[0] != cce_w1[0] && cce_w2_now[0] != cce_w2[0]);
    assert(cce_final_loss < cce_first_loss);
    print("  Sequential CCE: loss ", cce_first_loss, " -> ", cce_final_loss);
    assert(goose_train::gt_optimizer_destroy(cce_opt) == goose_train::SUCCESS);
    assert(goose_neural::gn_sequential_destroy(cce_model) == goose_neural::SUCCESS);
    assert(optimizer_support::destroy_layer(cce_l2) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(cce_l1) == goose_grad::SUCCESS);

    var live: u64 = 1;
    var live_parameters: u64 = 1;
    var live_bytes: u64 = 1;
    assert(goose_train::gt_optimizer_live_stats(live, live_parameters, live_bytes) == goose_train::SUCCESS);
    assert(live == 0 && live_parameters == 0 && live_bytes == 0);
    var tensors: u64 = 1;
    var bytes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(tensors, bytes) == goose_tensor::SUCCESS);
    print("  final live tensors=", tensors, " bytes=", bytes);
    assert(tensors == 0 && bytes == 0);

    print("OPTIMIZER INTEGRATION TEST PASSED");
}
