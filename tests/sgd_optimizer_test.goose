// GooseTrain 0.2.0 — SGD.
//
// Every expected value below is calculated by hand. The objective is
// loss = scale * sum(layer(x)), so with x = [1] and scale = 0.5 the gradient
// of the weight and bias is exactly 0.5 and an SGD step changes 1.0 to 0.95.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";
import optimizer_support from "./support/optimizer_support";

fn step_once(graph: u64&, layer: u64, optimizer: u64, input_data: f32[:], rows: i64, cols: i64, scale: f32) -> i32 {
    graph = 0;
    let graph_status = goose_grad::gg_graph_create(graph);
    if graph_status != goose_grad::SUCCESS { return graph_status; }
    var input: u64 = 0;
    var loss: u64 = 0;
    let forward_status = optimizer_support::forward_scaled_sum(graph, layer, input_data, rows, cols, scale, input, loss);
    if forward_status != goose_grad::SUCCESS { return forward_status; }
    let backward_status = goose_grad::gg_backward(graph, loss);
    if backward_status != goose_grad::SUCCESS { return backward_status; }
    return goose_train::gt_optimizer_step(optimizer, graph);
}

fn input_scalar(graph: u64, layer: u64, value: f32, out_value: f32&) -> i32 {
    out_value = 0.0;
    let data: f32[1] = [value];
    var input: u64 = 0;
    var loss: u64 = 0;
    let status = optimizer_support::forward_scaled_sum(graph, layer, data[..], 1, 1, 1.0, input, loss);
    if status != goose_grad::SUCCESS { return status; }
    return goose_grad::gg_node_scalar(graph, loss, out_value);
}

fn main() {
    print("SGD OPTIMIZER TEST");

    // ---- 1. one parameter: p=1, g=0.5, lr=0.1 -> 0.95 -------------------
    let weight_one: f32[1] = [1.0];
    let bias_zero: f32[1] = [0.0];
    var layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);

    var optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, optimizer) == goose_train::SUCCESS);
    var weight_identity: u64 = 0;
    assert(goose_train::weight_parameter(layer, weight_identity) == goose_train::SUCCESS);
    assert(weight_identity != 0);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, weight_identity) == goose_train::SUCCESS);

    var graph: u64 = 0;
    let one: f32[1] = [1.0];
    assert(step_once(graph, layer, optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);

    var weight: f32[1] = [0.0];
    var bias: f32[1] = [0.0];
    assert(optimizer_support::weight_values(layer, weight[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(layer, bias[..]) == goose_tensor::SUCCESS);
    print("  after one SGD step: weight=", weight[0], " bias=", bias[0]);
    assert(optimizer_support::close(weight[0], 0.95, 0.000001));
    assert(bias[0] == 0.0);                      // bias was not registered
    var steps: u64 = 0;
    assert(goose_train::gt_optimizer_step_count(optimizer, steps) == goose_train::SUCCESS);
    assert(steps == 1);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    // A fresh graph must see the updated parameter: 1 * 0.95 + 0 = 0.95.
    var fresh: u64 = 0;
    assert(goose_grad::gg_graph_create(fresh) == goose_grad::SUCCESS);
    var output: f32 = 0.0;
    assert(input_scalar(fresh, layer, 1.0, output) == goose_grad::SUCCESS);
    print("  fresh forward output: ", output);
    assert(optimizer_support::close(output, 0.95, 0.000001));
    assert(goose_grad::gg_graph_destroy(fresh) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

    // ---- 2. multiple parameters: weights and biases together -----------
    // W = [[1, 2], [3, 4]], b = [0.5, -0.5], x = [1, 1], scale = 0.5.
    // dL/dW = 0.5 * x^T * ones = [[0.5, 0.5], [0.5, 0.5]], dL/db = [0.5, 0.5].
    // With lr = 0.1: W' = [[0.95, 1.95], [2.95, 3.95]], b' = [0.45, -0.55].
    let weight_two: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let bias_two: f32[2] = [0.5, -0.5];
    var pair_layer: u64 = 0;
    assert(optimizer_support::linear(weight_two[..], bias_two[..], 2, 2, pair_layer) == goose_tensor::SUCCESS);
    var pair_optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, pair_optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(pair_optimizer, pair_layer) == goose_train::SUCCESS);
    var parameter_count: u64 = 0;
    assert(goose_train::gt_optimizer_parameter_count(pair_optimizer, parameter_count) == goose_train::SUCCESS);
    assert(parameter_count == 2);

    let pair_input: f32[2] = [1.0, 1.0];
    assert(step_once(graph, pair_layer, pair_optimizer, pair_input[..], 1, 2, 0.5) == goose_train::SUCCESS);
    var pair_weight: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var pair_bias: f32[2] = [0.0, 0.0];
    assert(optimizer_support::weight_values(pair_layer, pair_weight[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(pair_layer, pair_bias[..]) == goose_tensor::SUCCESS);
    let expected_weight: f32[4] = [0.95, 1.95, 2.95, 3.95];
    let expected_bias: f32[2] = [0.45, -0.55];
    print("  weight after step: ", pair_weight[0], " ", pair_weight[1], " ", pair_weight[2], " ", pair_weight[3]);
    print("  bias after step:   ", pair_bias[0], " ", pair_bias[1]);
    assert(optimizer_support::values_close(pair_weight[..], expected_weight[..], 0.000001));
    assert(optimizer_support::values_close(pair_bias[..], expected_bias[..], 0.000001));
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(pair_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(pair_layer) == goose_grad::SUCCESS);

    // ---- 3. weight and bias are distinct identities --------------------
    var identity_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, identity_layer) == goose_tensor::SUCCESS);
    var weight_id: u64 = 0;
    var bias_id: u64 = 0;
    assert(goose_train::weight_parameter(identity_layer, weight_id) == goose_train::SUCCESS);
    assert(goose_train::bias_parameter(identity_layer, bias_id) == goose_train::SUCCESS);
    print("  weight identity=", weight_id, " bias identity=", bias_id);
    assert(weight_id != bias_id);
    assert(weight_id != 1 && bias_id != 1);      // not a small registry handle
    assert(optimizer_support::destroy_layer(identity_layer) == goose_grad::SUCCESS);

    // ---- 4. three separate graphs accumulate three SGD steps -----------
    // p starts at 1, every step has g = 0.5, so p = 1 - 3 * 0.1 * 0.5 = 0.85.
    var repeated_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, repeated_layer) == goose_tensor::SUCCESS);
    var repeated_optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, repeated_optimizer) == goose_train::SUCCESS);
    var repeated_weight: u64 = 0;
    assert(goose_train::weight_parameter(repeated_layer, repeated_weight) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(repeated_optimizer, repeated_weight) == goose_train::SUCCESS);
    for iteration in 3 {
        assert(step_once(graph, repeated_layer, repeated_optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    }
    assert(optimizer_support::weight_values(repeated_layer, weight[..]) == goose_tensor::SUCCESS);
    print("  after three graphs: weight=", weight[0]);
    assert(optimizer_support::close(weight[0], 0.85, 0.000001));
    assert(goose_train::gt_optimizer_step_count(repeated_optimizer, steps) == goose_train::SUCCESS);
    assert(steps == 3);
    assert(goose_train::gt_optimizer_destroy(repeated_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(repeated_layer) == goose_grad::SUCCESS);

    // ---- 5. a zero gradient leaves the parameter unchanged -------------
    var zero_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, zero_layer) == goose_tensor::SUCCESS);
    var zero_optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, zero_optimizer) == goose_train::SUCCESS);
    var zero_weight: u64 = 0;
    assert(goose_train::weight_parameter(zero_layer, zero_weight) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(zero_optimizer, zero_weight) == goose_train::SUCCESS);
    assert(step_once(graph, zero_layer, zero_optimizer, one[..], 1, 1, 0.0) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(zero_layer, weight[..]) == goose_tensor::SUCCESS);
    print("  zero gradient: weight=", weight[0]);
    assert(weight[0] == 1.0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(zero_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(zero_layer) == goose_grad::SUCCESS);

    // ---- 6. a frozen layer is skipped and stays unchanged --------------
    var frozen_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, frozen_layer) == goose_tensor::SUCCESS);
    var frozen_optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, frozen_optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(frozen_optimizer, frozen_layer) == goose_train::SUCCESS);
    assert(goose_neural::gn_linear_set_trainable(frozen_layer, 0) == goose_neural::SUCCESS);
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var frozen_input: u64 = 0;
    var frozen_loss: u64 = 0;
    assert(optimizer_support::forward_scaled_sum(graph, frozen_layer, one[..], 1, 1, 0.5, frozen_input, frozen_loss) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(frozen_optimizer, graph) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(frozen_layer, weight[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(frozen_layer, bias[..]) == goose_tensor::SUCCESS);
    print("  frozen: weight=", weight[0], " bias=", bias[0]);
    assert(weight[0] == 1.0 && bias[0] == 0.0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    // Unfreezing restores updates on the next graph: weight 0.95, bias -0.05.
    assert(goose_neural::gn_linear_set_trainable(frozen_layer, 1) == goose_neural::SUCCESS);
    assert(step_once(graph, frozen_layer, frozen_optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(frozen_layer, weight[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(frozen_layer, bias[..]) == goose_tensor::SUCCESS);
    print("  unfrozen: weight=", weight[0], " bias=", bias[0]);
    assert(optimizer_support::close(weight[0], 0.95, 0.000001));
    assert(optimizer_support::close(bias[0], -0.05, 0.000001));
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(frozen_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(frozen_layer) == goose_grad::SUCCESS);

    // ---- 7. learning-rate validation -----------------------------------
    let zero_f: f64 = 0.0;
    let one_f: f64 = 1.0;
    let nan: f64 = zero_f / zero_f;
    let inf: f64 = one_f / zero_f;
    let neg_inf: f64 = -one_f / zero_f;
    var invalid: u64 = 123;
    assert(goose_train::sgd_create(0.0, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::sgd_create(-0.1, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::sgd_create(nan, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::sgd_create(inf, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::sgd_create(neg_inf, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    print("  invalid learning rates rejected");

    // ---- 7b. partial freeze in a 2-layer Sequential model --------------
    // L1: W1=2.0, b1=0.5; L2: W2=3.0, b2=-1.0. x=[1.0], scale=0.5, lr=0.1.
    // Forward: h = 2.5, y = 6.5, loss = 3.25. dL/dy = 0.5.
    // dL/dW2 = 1.25, dL/db2 = 0.5 -> W2' = 2.875, b2' = -1.05.
    let w1_init: f32[1] = [2.0];
    let b1_init: f32[1] = [0.5];
    let w2_init: f32[1] = [3.0];
    let b2_init: f32[1] = [-1.0];
    var l1: u64 = 0;
    var l2: u64 = 0;
    assert(optimizer_support::linear(w1_init[..], b1_init[..], 1, 1, l1) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(w2_init[..], b2_init[..], 1, 1, l2) == goose_tensor::SUCCESS);
    var model: u64 = 0;
    assert(goose_neural::gn_sequential_create(model) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(model, l1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(model, l2) == goose_neural::SUCCESS);
    var seq_count: u64 = 0;
    var seq_l0: u64 = 0;
    var seq_l1: u64 = 0;
    assert(goose_neural::gn_sequential_linear_count(model, seq_count) == goose_neural::SUCCESS);
    assert(seq_count == 2);
    assert(goose_neural::gn_sequential_linear_at(model, 0, seq_l0) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_linear_at(model, 1, seq_l1) == goose_neural::SUCCESS);
    assert(seq_l0 == l1 && seq_l1 == l2);

    var seq_opt: u64 = 0;
    assert(goose_train::sgd_create(0.1, seq_opt) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_sequential(seq_opt, model) == goose_train::SUCCESS);
    var seq_pcount: u64 = 0;
    assert(goose_train::gt_optimizer_parameter_count(seq_opt, seq_pcount) == goose_train::SUCCESS);
    assert(seq_pcount == 4);

    // Freeze L1, train L2.
    assert(goose_neural::gn_linear_set_trainable(l1, 0) == goose_neural::SUCCESS);
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var xt: u64 = 0;
    assert(optimizer_support::tensor2(one[..], 1, 1, xt) == goose_tensor::SUCCESS);
    var xnode: u64 = 0;
    assert(goose_grad::gg_leaf(graph, xt, 0, xnode) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_release(xt) == goose_tensor::SUCCESS);
    var yout: u64 = 0;
    assert(goose_neural::gn_sequential_forward(graph, model, xnode, yout) == goose_neural::SUCCESS);
    var yscaled: u64 = 0;
    assert(goose_grad::gg_mul_scalar(graph, yout, 0.5, yscaled) == goose_grad::SUCCESS);
    var yloss: u64 = 0;
    assert(goose_grad::gg_sum(graph, yscaled, yloss) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, yloss) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(seq_opt, graph) == goose_train::SUCCESS);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    var w1_now: f32[1] = [0.0];
    var b1_now: f32[1] = [0.0];
    var w2_now: f32[1] = [0.0];
    var b2_now: f32[1] = [0.0];
    assert(optimizer_support::weight_values(l1, w1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(l1, b1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::weight_values(l2, w2_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(l2, b2_now[..]) == goose_tensor::SUCCESS);
    assert(w1_now[0] == 2.0 && b1_now[0] == 0.5);
    assert(optimizer_support::close(w2_now[0], 2.875, 0.000001));
    assert(optimizer_support::close(b2_now[0], -1.05, 0.000001));

    // Unfreeze L1, freeze L2. Backward passes through frozen L2:
    // dL/dh = 0.5 * W2 = 0.5 * 2.875 = 1.4375 -> W1' = 1.85625, b1' = 0.35625.
    let w2_frozen = w2_now[0];
    let b2_frozen = b2_now[0];
    assert(goose_neural::gn_linear_set_trainable(l1, 1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_linear_set_trainable(l2, 0) == goose_neural::SUCCESS);
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    assert(optimizer_support::tensor2(one[..], 1, 1, xt) == goose_tensor::SUCCESS);
    assert(goose_grad::gg_leaf(graph, xt, 0, xnode) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_release(xt) == goose_tensor::SUCCESS);
    assert(goose_neural::gn_sequential_forward(graph, model, xnode, yout) == goose_neural::SUCCESS);
    assert(goose_grad::gg_mul_scalar(graph, yout, 0.5, yscaled) == goose_grad::SUCCESS);
    assert(goose_grad::gg_sum(graph, yscaled, yloss) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, yloss) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(seq_opt, graph) == goose_train::SUCCESS);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    assert(optimizer_support::weight_values(l1, w1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(l1, b1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::weight_values(l2, w2_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(l2, b2_now[..]) == goose_tensor::SUCCESS);
    assert(w2_now[0] == w2_frozen && b2_now[0] == b2_frozen);
    assert(optimizer_support::close(w1_now[0], 1.85625, 0.000001));
    assert(optimizer_support::close(b1_now[0], 0.35625, 0.000001));
    print("  partial freeze sequential: W1=", w1_now[0], " b1=", b1_now[0], " W2=", w2_now[0], " b2=", b2_now[0]);

    assert(goose_train::gt_optimizer_destroy(seq_opt) == goose_train::SUCCESS);
    assert(goose_neural::gn_sequential_destroy(model) == goose_neural::SUCCESS);
    assert(optimizer_support::destroy_layer(l2) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(l1) == goose_grad::SUCCESS);

    // ---- 8. a graph that never saw the layer is rejected ----------------
    // Layer A is registered; the graph forwards layer B. A has no last_graph,
    // so the step must fail before writing anything.
    var layer_a: u64 = 0;
    var layer_b: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer_a) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer_b) == goose_tensor::SUCCESS);
    var mismatch_optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, mismatch_optimizer) == goose_train::SUCCESS);
    var parameter_a: u64 = 0;
    assert(goose_train::weight_parameter(layer_a, parameter_a) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(mismatch_optimizer, parameter_a) == goose_train::SUCCESS);
    assert(step_once(graph, layer_b, mismatch_optimizer, one[..], 1, 1, 0.5) != goose_train::SUCCESS);
    assert(optimizer_support::weight_values(layer_a, weight[..]) == goose_tensor::SUCCESS);
    assert(weight[0] == 1.0);
    assert(goose_train::gt_optimizer_step_count(mismatch_optimizer, steps) == goose_train::SUCCESS);
    assert(steps == 0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(mismatch_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer_b) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(layer_a) == goose_grad::SUCCESS);

    // ---- 9. step before backward is NO_GRADIENT, and retry works -------
    var pending_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, pending_layer) == goose_tensor::SUCCESS);
    var pending_optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, pending_optimizer) == goose_train::SUCCESS);
    var pending_weight: u64 = 0;
    assert(goose_train::weight_parameter(pending_layer, pending_weight) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(pending_optimizer, pending_weight) == goose_train::SUCCESS);
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var pending_input: u64 = 0;
    var pending_loss: u64 = 0;
    assert(optimizer_support::forward_scaled_sum(graph, pending_layer, one[..], 1, 1, 0.5, pending_input, pending_loss) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(pending_optimizer, graph) == goose_train::NO_GRADIENT);
    assert(optimizer_support::weight_values(pending_layer, weight[..]) == goose_tensor::SUCCESS);
    assert(weight[0] == 1.0);
    assert(goose_grad::gg_backward(graph, pending_loss) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(pending_optimizer, graph) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(pending_layer, weight[..]) == goose_tensor::SUCCESS);
    print("  after backward retry: weight=", weight[0]);
    assert(optimizer_support::close(weight[0], 0.95, 0.000001));
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(pending_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(pending_layer) == goose_grad::SUCCESS);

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

    print("SGD OPTIMIZER TEST PASSED");
}
