// GooseTrain 0.2.0 — Adam.
//
//   m = b1*m + (1-b1)*g
//   v = b2*v + (1-b2)*g^2
//   m_hat = m / (1 - b1^t)
//   v_hat = v / (1 - b2^t)
//   p = p - lr * m_hat / (sqrt(v_hat) + eps)
//
// Reference calculation for p=1, lr=0.1, b1=0.9, b2=0.999, eps=1e-8:
//
//   step 1, g=0.5:
//     m = 0.05, v = 0.00025, t = 1
//     m_hat = 0.05 / 0.1 = 0.5
//     v_hat = 0.00025 / 0.001 = 0.25
//     p = 1 - 0.1 * 0.5 / (0.5 + 1e-8) = 0.900000002
//
//   step 2, g=0.25:
//     m = 0.9*0.05 + 0.1*0.25 = 0.07
//     v = 0.999*0.00025 + 0.001*0.0625 = 0.00031225
//     m_hat = 0.07 / (1-0.9^2) = 0.36842105263
//     v_hat = 0.00031225 / (1-0.999^2) = 0.15620310748
//     p = 0.900000002 - 0.1 * 0.36842105263 / (0.395225... + 1e-8)
//       = 0.80678201551
//
// Without bias correction, step 1 would instead be 0.683772..., which is the
// check that the denominators are actually doing their job.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";
import optimizer_support from "./support/optimizer_support";
import math;

fn moments(optimizer: u64, parameter: u64, first: f32[:], second: f32[:], out_steps: u64&, out_numel: u64&) -> i32 {
    return goose_train::gt_optimizer_parameter_state(optimizer, parameter, first, second, out_steps, out_numel);
}

fn parameter_steps(optimizer: u64, parameter: u64) -> i64 {
    var steps: u64 = 0;
    var numel: u64 = 0;
    var empty: f32[>..] = [];
    assert(goose_train::gt_optimizer_parameter_state(optimizer, parameter, empty[..], empty[..], steps, numel) == goose_train::SUCCESS);
    return steps as i64;
}

fn main() {
    print("ADAM OPTIMIZER TEST");

    // ---- 1. one parameter, two graphs ----------------------------------
    let weight_one: f32[1] = [1.0];
    let bias_zero: f32[1] = [0.0];
    var layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);
    var optimizer: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, optimizer) == goose_train::SUCCESS);
    var weight_parameter: u64 = 0;
    assert(goose_train::weight_parameter(layer, weight_parameter) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, weight_parameter) == goose_train::SUCCESS);

    let one: f32[1] = [1.0];
    var graph: u64 = 0;
    assert(optimizer_support::step_scaled_sum(graph, layer, optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
    var weight: f32[1] = [0.0];
    var first: f32[1] = [0.0];
    var second: f32[1] = [0.0];
    var steps: u64 = 0;
    var numel: u64 = 0;
    assert(optimizer_support::weight_values(layer, weight[..]) == goose_tensor::SUCCESS);
    assert(moments(optimizer, weight_parameter, first[..], second[..], steps, numel) == goose_train::SUCCESS);
    print("  step 1: p=", weight[0], " m=", first[0], " v=", second[0], " t=", steps);
    assert(optimizer_support::close(weight[0], 0.900000002, 0.000001));
    assert(optimizer_support::close(first[0], 0.05, 0.000001));
    assert(optimizer_support::close(second[0], 0.00025, 1e-9));
    assert(steps == 1 && numel == 1);

    // Double-precision reference calculations verifying step 1 and step 2.
    let ref_m1: f64 = 0.9 * 0.0 + 0.1 * 0.5;
    let ref_v1: f64 = 0.999 * 0.0 + 0.001 * 0.25;
    let ref_p1: f64 = 1.0 - 0.1 * (ref_m1 / (1.0 - 0.9)) / (sqrt(ref_v1 / (1.0 - 0.999)) + 1e-8);
    assert(optimizer_support::close(weight[0], ref_p1, 0.000001));
    assert(optimizer_support::close(first[0], ref_m1, 0.000001));
    assert(optimizer_support::close(second[0], ref_v1, 1e-9));

    // The uncorrected first step would be 1 - 0.1*0.05/(sqrt(0.00025)+1e-8),
    // i.e. about 0.683772. The observed 0.9 proves bias correction ran.
    let uncorrected_step = 0.1 * 0.05 / (sqrt(0.00025) + 1e-8);
    print("  uncorrected first step would be: ", 1.0 - uncorrected_step);
    assert(optimizer_support::close((1.0 - uncorrected_step) as f32, 0.683772, 0.00001));

    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(optimizer_support::step_scaled_sum(graph, layer, optimizer, one[..], 1, 1, 0.25) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(layer, weight[..]) == goose_tensor::SUCCESS);
    assert(moments(optimizer, weight_parameter, first[..], second[..], steps, numel) == goose_train::SUCCESS);
    print("  step 2: p=", weight[0], " m=", first[0], " v=", second[0], " t=", steps);
    let ref_m2: f64 = 0.9 * ref_m1 + 0.1 * 0.25;
    let ref_v2: f64 = 0.999 * ref_v1 + 0.001 * 0.0625;
    let ref_p2: f64 = ref_p1 - 0.1 * (ref_m2 / (1.0 - 0.9 * 0.9)) / (sqrt(ref_v2 / (1.0 - 0.999 * 0.999)) + 1e-8);
    assert(optimizer_support::close(weight[0], ref_p2, 0.000001));
    assert(optimizer_support::close(first[0], ref_m2, 0.000001));
    assert(optimizer_support::close(second[0], ref_v2, 1e-8));
    assert(optimizer_support::close(weight[0], 0.80678201551, 0.000001));
    assert(optimizer_support::close(first[0], 0.07000000067, 0.000001));
    assert(optimizer_support::close(second[0], 0.00031225, 1e-8));
    assert(steps == 2 && numel == 1);
    var updates: u64 = 0;
    assert(goose_train::gt_optimizer_step_count(optimizer, updates) == goose_train::SUCCESS);
    assert(updates == 2);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

    // ---- 2. weight and bias share the step counter correctly -----------
    // Both start with gradient 0.5, so both take the step-1 update:
    // weight 1 -> 0.900000002, bias 0 -> -0.099999998.
    // Their moments must be identical, and both must report t=1.
    var pair_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, pair_layer) == goose_tensor::SUCCESS);
    var pair_optimizer: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, pair_optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(pair_optimizer, pair_layer) == goose_train::SUCCESS);
    var weight_id: u64 = 0;
    var bias_id: u64 = 0;
    assert(goose_train::weight_parameter(pair_layer, weight_id) == goose_train::SUCCESS);
    assert(goose_train::bias_parameter(pair_layer, bias_id) == goose_train::SUCCESS);
    assert(optimizer_support::step_scaled_sum(graph, pair_layer, pair_optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
    var pair_weight: f32[1] = [0.0];
    var pair_bias: f32[1] = [0.0];
    var weight_first: f32[1] = [0.0];
    var weight_second: f32[1] = [0.0];
    var bias_first: f32[1] = [0.0];
    var bias_second: f32[1] = [0.0];
    assert(optimizer_support::weight_values(pair_layer, pair_weight[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(pair_layer, pair_bias[..]) == goose_tensor::SUCCESS);
    assert(moments(pair_optimizer, weight_id, weight_first[..], weight_second[..], steps, numel) == goose_train::SUCCESS);
    assert(moments(pair_optimizer, bias_id, bias_first[..], bias_second[..], steps, numel) == goose_train::SUCCESS);
    print("  pair: weight=", pair_weight[0], " bias=", pair_bias[0]);
    print("  pair: weight m=", weight_first[0], " v=", weight_second[0], " bias m=", bias_first[0], " v=", bias_second[0]);
    assert(optimizer_support::close(pair_weight[0], 0.900000002, 0.000001));
    assert(optimizer_support::close(pair_bias[0], -0.099999998, 0.000001));
    assert(optimizer_support::close(weight_first[0], bias_first[0], 1e-8));
    assert(optimizer_support::close(weight_second[0], bias_second[0], 1e-12));
    assert(parameter_steps(pair_optimizer, weight_id) == 1);
    assert(parameter_steps(pair_optimizer, bias_id) == 1);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(pair_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(pair_layer) == goose_grad::SUCCESS);

    // ---- 3. a frozen interval does not advance t -----------------------
    // Freeze before the first update, then unfreeze. The first real update
    // must still be t=1 (p=0.9, m=0.05, v=0.00025); a global counter that
    // advanced during the frozen step would over-correct here.
    var frozen_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, frozen_layer) == goose_tensor::SUCCESS);
    var frozen_optimizer: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, frozen_optimizer) == goose_train::SUCCESS);
    var frozen_parameter: u64 = 0;
    assert(goose_train::weight_parameter(frozen_layer, frozen_parameter) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(frozen_optimizer, frozen_parameter) == goose_train::SUCCESS);
    assert(goose_neural::gn_linear_set_trainable(frozen_layer, 0) == goose_neural::SUCCESS);
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var frozen_input: u64 = 0;
    var frozen_loss: u64 = 0;
    assert(optimizer_support::forward_scaled_sum(graph, frozen_layer, one[..], 1, 1, 0.5, frozen_input, frozen_loss) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(frozen_optimizer, graph) == goose_train::SUCCESS);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(parameter_steps(frozen_optimizer, frozen_parameter) == 0);
    assert(goose_neural::gn_linear_set_trainable(frozen_layer, 1) == goose_neural::SUCCESS);
    assert(optimizer_support::step_scaled_sum(graph, frozen_layer, frozen_optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(frozen_layer, weight[..]) == goose_tensor::SUCCESS);
    assert(moments(frozen_optimizer, frozen_parameter, first[..], second[..], steps, numel) == goose_train::SUCCESS);
    print("  after frozen interval: p=", weight[0], " m=", first[0], " v=", second[0], " t=", steps);
    assert(optimizer_support::close(weight[0], 0.900000002, 0.000001));
    assert(optimizer_support::close(first[0], 0.05, 0.000001));
    assert(optimizer_support::close(second[0], 0.00025, 1e-9));
    assert(steps == 1);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(frozen_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(frozen_layer) == goose_grad::SUCCESS);

    // ---- 4. a zero gradient leaves p alone and decays the moments ------
    // Step 1 with g=0: m=0, v=0, m_hat=0, so p stays 1. No 0/0 appears.
    var zero_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, zero_layer) == goose_tensor::SUCCESS);
    var zero_optimizer: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, zero_optimizer) == goose_train::SUCCESS);
    var zero_parameter: u64 = 0;
    assert(goose_train::weight_parameter(zero_layer, zero_parameter) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(zero_optimizer, zero_parameter) == goose_train::SUCCESS);
    assert(optimizer_support::step_scaled_sum(graph, zero_layer, zero_optimizer, one[..], 1, 1, 0.0) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(zero_layer, weight[..]) == goose_tensor::SUCCESS);
    assert(moments(zero_optimizer, zero_parameter, first[..], second[..], steps, numel) == goose_train::SUCCESS);
    print("  zero gradient: p=", weight[0], " m=", first[0], " v=", second[0], " t=", steps);
    assert(weight[0] == 1.0 && first[0] == 0.0 && second[0] == 0.0 && steps == 1);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(zero_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(zero_layer) == goose_grad::SUCCESS);

    // ---- 5. hyperparameter validation ----------------------------------
    let zero_f: f64 = 0.0;
    let one_f: f64 = 1.0;
    let nan: f64 = zero_f / zero_f;
    let inf: f64 = one_f / zero_f;
    let neg_inf: f64 = -one_f / zero_f;
    var invalid: u64 = 77;
    assert(goose_train::adam_create(0.1, 1.0, 0.999, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, -0.1, 0.999, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, 1.0, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, -0.1, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, nan, 0.999, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, neg_inf, 0.999, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, inf, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, neg_inf, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 0.0, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, 0.999, -1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, 0.999, nan, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, 0.999, inf, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, 0.999, neg_inf, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(0.0, 0.9, 0.999, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    assert(goose_train::adam_create(neg_inf, 0.9, 0.999, 1e-8, invalid) == goose_train::INVALID_ARGUMENT);
    assert(invalid == 0);
    print("  invalid beta, epsilon and learning rate rejected");

    // ---- 5b. default Adam constructor and constants --------------------
    assert(goose_train::ADAM_DEFAULT_LR == 0.001);
    assert(goose_train::ADAM_DEFAULT_BETA1 == 0.9);
    assert(goose_train::ADAM_DEFAULT_BETA2 == 0.999);
    assert(goose_train::ADAM_DEFAULT_EPSILON == 1e-8);
    var def_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, def_layer) == goose_tensor::SUCCESS);
    var def_opt: u64 = 0;
    assert(goose_train::adam_create_default(def_opt) == goose_train::SUCCESS);
    var def_wp: u64 = 0;
    assert(goose_train::weight_parameter(def_layer, def_wp) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(def_opt, def_wp) == goose_train::SUCCESS);
    assert(optimizer_support::step_scaled_sum(graph, def_layer, def_opt, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(def_layer, weight[..]) == goose_tensor::SUCCESS);
    assert(moments(def_opt, def_wp, first[..], second[..], steps, numel) == goose_train::SUCCESS);
    // p = 1.0 - 0.001 * 0.5 / (0.5 + 1e-8) = 0.99900000002
    assert(optimizer_support::close(weight[0], 0.99900000002, 0.000001));
    assert(optimizer_support::close(first[0], 0.05, 0.000001));
    assert(optimizer_support::close(second[0], 0.00025, 1e-9));
    assert(steps == 1);
    print("  adam_create_default step 1: p=", weight[0]);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(def_opt) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(def_layer) == goose_grad::SUCCESS);

    // ---- 5c. partial freeze in a 2-layer Sequential model --------------
    // L1: W1=2.0, b1=0.5 (initially frozen); L2: W2=3.0, b2=-1.0 (trainable).
    // Step 1-2 (x=1, scale=0.5): dL/dW2=1.25, dL/db2=0.5 -> W2: 3->2.9->2.8, b2: -1->-1.1->-1.2.
    // L1 stays untouched with t=0, m=0, v=0.
    // Step 3 (unfreeze L1): dL/dW1=0.5*2.8=1.4 -> W1 takes t=1 step to 1.9, b1 to 0.4;
    // while L2 takes t=3 step to W2=2.7, b2=-1.3.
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
    var seq_opt: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, seq_opt) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_sequential(seq_opt, model) == goose_train::SUCCESS);
    assert(goose_neural::gn_linear_set_trainable(l1, 0) == goose_neural::SUCCESS);

    for step in 2 {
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
    }

    var w1_now: f32[1] = [0.0];
    var b1_now: f32[1] = [0.0];
    var w2_now: f32[1] = [0.0];
    var b2_now: f32[1] = [0.0];
    assert(optimizer_support::weight_values(l1, w1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(l1, b1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::weight_values(l2, w2_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(l2, b2_now[..]) == goose_tensor::SUCCESS);
    assert(w1_now[0] == 2.0 && b1_now[0] == 0.5);
    assert(optimizer_support::close(w2_now[0], 2.8, 0.000005));
    assert(optimizer_support::close(b2_now[0], -1.2, 0.000005));

    var l1_w_id: u64 = 0;
    var l2_w_id: u64 = 0;
    assert(goose_train::weight_parameter(l1, l1_w_id) == goose_train::SUCCESS);
    assert(goose_train::weight_parameter(l2, l2_w_id) == goose_train::SUCCESS);
    assert(moments(seq_opt, l1_w_id, first[..], second[..], steps, numel) == goose_train::SUCCESS);
    assert(first[0] == 0.0 && second[0] == 0.0 && steps == 0);
    assert(moments(seq_opt, l2_w_id, first[..], second[..], steps, numel) == goose_train::SUCCESS);
    assert(steps == 2);
    assert(optimizer_support::close(first[0], 0.2375, 0.000001));
    assert(optimizer_support::close(second[0], 0.0031234375, 1e-8));

    // Unfreeze L1 and run step 3.
    assert(goose_neural::gn_linear_set_trainable(l1, 1) == goose_neural::SUCCESS);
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

    assert(optimizer_support::weight_values(l1, w1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(l1, b1_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::weight_values(l2, w2_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(l2, b2_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::close(w1_now[0], 1.9, 0.000005));
    assert(optimizer_support::close(b1_now[0], 0.4, 0.000005));
    assert(optimizer_support::close(w2_now[0], 2.7, 0.000005));
    assert(optimizer_support::close(b2_now[0], -1.3, 0.000005));
    assert(parameter_steps(seq_opt, l1_w_id) == 1);
    assert(parameter_steps(seq_opt, l2_w_id) == 3);
    print("  partial freeze sequential after unfreeze: W1=", w1_now[0], " W2=", w2_now[0]);

    assert(goose_train::gt_optimizer_destroy(seq_opt) == goose_train::SUCCESS);
    assert(goose_neural::gn_sequential_destroy(model) == goose_neural::SUCCESS);
    assert(optimizer_support::destroy_layer(l2) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(l1) == goose_grad::SUCCESS);

    // ---- 6. inspection of a multi-element parameter --------------------
    let weight_two: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let bias_two: f32[2] = [0.5, -0.5];
    var inspect_layer: u64 = 0;
    assert(optimizer_support::linear(weight_two[..], bias_two[..], 2, 2, inspect_layer) == goose_tensor::SUCCESS);
    var inspect_optimizer: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, inspect_optimizer) == goose_train::SUCCESS);
    var inspect_weight: u64 = 0;
    assert(goose_train::weight_parameter(inspect_layer, inspect_weight) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(inspect_optimizer, inspect_weight) == goose_train::SUCCESS);
    var four: f32[4] = [0.0, 0.0, 0.0, 0.0];
    assert(moments(inspect_optimizer, inspect_weight, four[..], four[..], steps, numel) == goose_train::SUCCESS);
    print("  multi-element state: numel=", numel, " t=", steps, " m[0]=", four[0], " v[0]=", four[0]);
    assert(numel == 4 && steps == 0);
    assert(four[0] == 0.0 && four[1] == 0.0 && four[2] == 0.0 && four[3] == 0.0);
    assert(goose_train::gt_optimizer_destroy(inspect_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(inspect_layer) == goose_grad::SUCCESS);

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

    print("ADAM OPTIMIZER TEST PASSED");
}
