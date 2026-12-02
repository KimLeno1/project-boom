// GooseTrain 0.2.0 — optimizer stress and long-run state checks.
//
// Every cycle is a complete lifecycle: create layer, create optimizer,
// register parameters, train over fresh graphs, destroy both. A leak of an
// optimizer record or a moment tensor would show up in the live statistics at
// the end of the run.
//
// The long-run sections also check closed forms that only hold if the
// optimizer state really persists from one graph to the next:
//
//   SGD, 50 steps of g = 0.5, lr = 0.1:   p = 1 - 50 * 0.05 = -1.5
//   momentum, 50 steps, mu = 0.9:         v = g * (1 - mu^50) / (1 - mu)
//                                           = 4.9742311...
//                                         p = -19.523193...
//   Adam, 30 steps of g = 0.5, lr = 0.1:  p = -2.0
//   MSE training, 60 steps:               W -> 2, b -> 1, loss -> 0
//
// The last section chains two layers and checks invariants rather than a
// hand-derived value: 200 steps, every parameter finite, no leaks.
import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";
import optimizer_support from "./support/optimizer_support";
import math;

// One MSE step: build the graph, backward, read the loss, step, destroy.
fn mse_training_step(layer: u64, optimizer: u64, input_value: f32, target_value: f32,
                     out_loss: f32&) -> i32 {
    out_loss = 0.0;
    let x: f32[1] = [input_value];
    let y: f32[1] = [target_value];
    var graph: u64 = 0;
    var loss_node: u64 = 0;
    let graph_status = optimizer_support::mse_loss_graph(graph, layer, x[..], 1, 1, y[..], 1, 1, loss_node);
    if graph_status != goose_grad::SUCCESS { return graph_status; }
    let backward_status = goose_grad::gg_backward(graph, loss_node);
    if backward_status != goose_grad::SUCCESS { goose_grad::gg_graph_destroy(graph); return backward_status; }
    let scalar_status = goose_grad::gg_node_scalar(graph, loss_node, out_loss);
    if scalar_status != goose_grad::SUCCESS { goose_grad::gg_graph_destroy(graph); return scalar_status; }
    let step_status = goose_train::gt_optimizer_step(optimizer, graph);
    if step_status != goose_train::SUCCESS { goose_grad::gg_graph_destroy(graph); return step_status; }
    return goose_grad::gg_graph_destroy(graph);
}

fn all_finite(values: f32[:]) -> bool {
    for i in values.len {
        if !is_finite(values[i]) { return false; }
    }
    return true;
}

fn chain_step(layer_one: u64, layer_two: u64, optimizer: u64) -> i32 {
    let input_data: f32[2] = [0.5, -1.0];
    let input_shape: i64[2] = [1, 2];
    var input_tensor: u64 = 0;
    let tensor_status = goose_tensor::ga_tensor_create_f32(input_data[..], input_shape[..], goose_tensor::DEVICE_CPU, input_tensor);
    if tensor_status != goose_tensor::SUCCESS { return tensor_status; }

    var graph: u64 = 0;
    let graph_status = goose_grad::gg_graph_create(graph);
    if graph_status != goose_grad::SUCCESS {
        goose_tensor::ga_tensor_release(input_tensor);
        return graph_status;
    }
    var input: u64 = 0;
    let leaf_status = goose_grad::gg_leaf(graph, input_tensor, 0, input);
    goose_tensor::ga_tensor_release(input_tensor);
    if leaf_status != goose_grad::SUCCESS { goose_grad::gg_graph_destroy(graph); return leaf_status; }

    var hidden: u64 = 0;
    let first_status = goose_neural::gn_linear_forward(graph, layer_one, input, hidden);
    if first_status != goose_neural::SUCCESS { goose_grad::gg_graph_destroy(graph); return first_status; }
    var output: u64 = 0;
    let second_status = goose_neural::gn_linear_forward(graph, layer_two, hidden, output);
    if second_status != goose_neural::SUCCESS { goose_grad::gg_graph_destroy(graph); return second_status; }
    var loss: u64 = 0;
    let sum_status = goose_grad::gg_sum(graph, output, loss);
    if sum_status != goose_grad::SUCCESS { goose_grad::gg_graph_destroy(graph); return sum_status; }
    let backward_status = goose_grad::gg_backward(graph, loss);
    if backward_status != goose_grad::SUCCESS { goose_grad::gg_graph_destroy(graph); return backward_status; }
    let step_status = goose_train::gt_optimizer_step(optimizer, graph);
    if step_status != goose_train::SUCCESS { goose_grad::gg_graph_destroy(graph); return step_status; }
    return goose_grad::gg_graph_destroy(graph);
}

fn main() {
    print("OPTIMIZER STRESS TEST");

    let weight_one: f32[1] = [1.0];
    let bias_zero: f32[1] = [0.0];
    let one: f32[1] = [1.0];

    // ---- 1. 3000 complete lifecycles (1000 SGD, 1000 Momentum, 1000 Adam Sequential)
    // W = [[1,2],[3,4]], b = [0.5,-0.5], g = 0.5, lr = 0.1.
    // SGD two steps subtract 0.1 from every parameter.
    var cycles_seen: i64 = 0;
    for cycle in 1000 {
        let weight_data: f32[4] = [1.0, 2.0, 3.0, 4.0];
        let bias_data: f32[2] = [0.5, -0.5];
        var layer: u64 = 0;
        assert(optimizer_support::linear(weight_data[..], bias_data[..], 2, 2, layer) == goose_tensor::SUCCESS);
        var optimizer: u64 = 0;
        assert(goose_train::sgd_create(0.1, optimizer) == goose_train::SUCCESS);
        assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::SUCCESS);
        var registered: u64 = 0;
        assert(goose_train::gt_optimizer_parameter_count(optimizer, registered) == goose_train::SUCCESS);
        assert(registered == 2);

        let input_data: f32[2] = [1.0, 1.0];
        var graph: u64 = 0;
        for step in 2 {
            assert(optimizer_support::step_scaled_sum(graph, layer, optimizer, input_data[..], 1, 2, 0.5) == goose_train::SUCCESS);
            assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
        }

        var weight: f32[4] = [0.0, 0.0, 0.0, 0.0];
        var bias: f32[2] = [0.0, 0.0];
        assert(optimizer_support::weight_values(layer, weight[..]) == goose_tensor::SUCCESS);
        assert(optimizer_support::bias_values(layer, bias[..]) == goose_tensor::SUCCESS);
        let expected_weight: f32[4] = [0.9, 1.9, 2.9, 3.9];
        let expected_bias: f32[2] = [0.4, -0.6];
        assert(optimizer_support::values_close(weight[..], expected_weight[..], 0.000001));
        assert(optimizer_support::values_close(bias[..], expected_bias[..], 0.000001));

        var steps: u64 = 0;
        assert(goose_train::gt_optimizer_step_count(optimizer, steps) == goose_train::SUCCESS);
        assert(steps == 2);
        assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
        assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

        if cycle == 0 {
            var live: u64 = 1;
            var parameters: u64 = 1;
            var bytes: u64 = 1;
            assert(goose_train::gt_optimizer_live_stats(live, parameters, bytes) == goose_train::SUCCESS);
            assert(live == 0 && parameters == 0 && bytes == 0);
        }
        cycles_seen++;
    }
    var check_live: u64 = 1;
    var check_params: u64 = 1;
    var check_bytes: u64 = 1;
    var check_tensors: u64 = 1;
    var check_tbytes: u64 = 1;
    assert(goose_train::gt_optimizer_live_stats(check_live, check_params, check_bytes) == goose_train::SUCCESS);
    assert(check_live == 0 && check_params == 0 && check_bytes == 0);
    assert(goose_tensor::ga_tensor_live_stats(check_tensors, check_tbytes) == goose_tensor::SUCCESS);
    assert(check_tensors == 0 && check_tbytes == 0);

    for cycle in 1000 {
        let weight_data: f32[4] = [1.0, 2.0, 3.0, 4.0];
        let bias_data: f32[2] = [0.5, -0.5];
        var layer: u64 = 0;
        assert(optimizer_support::linear(weight_data[..], bias_data[..], 2, 2, layer) == goose_tensor::SUCCESS);
        var optimizer: u64 = 0;
        assert(goose_train::momentum_create(0.1, 0.9, optimizer) == goose_train::SUCCESS);
        assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::SUCCESS);

        let input_data: f32[2] = [1.0, 1.0];
        var graph: u64 = 0;
        for step in 2 {
            assert(optimizer_support::step_scaled_sum(graph, layer, optimizer, input_data[..], 1, 2, 0.5) == goose_train::SUCCESS);
            assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
        }
        var weight: f32[4] = [0.0, 0.0, 0.0, 0.0];
        assert(optimizer_support::weight_values(layer, weight[..]) == goose_tensor::SUCCESS);
        let expected_weight: f32[4] = [0.855, 1.855, 2.855, 3.855];
        assert(optimizer_support::values_close(weight[..], expected_weight[..], 0.000001));
        var w_id: u64 = 0;
        assert(goose_train::weight_parameter(layer, w_id) == goose_train::SUCCESS);
        var vel: f32[4] = [0.0, 0.0, 0.0, 0.0];
        var empty_s: f32[>..] = [];
        var st_steps: u64 = 0;
        var st_numel: u64 = 0;
        assert(goose_train::gt_optimizer_parameter_state(optimizer, w_id, vel[..], empty_s[..], st_steps, st_numel) == goose_train::SUCCESS);
        assert(optimizer_support::close(vel[0], 0.95, 0.000001) && st_steps == 2);
        assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
        assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);
        cycles_seen++;
    }
    assert(goose_train::gt_optimizer_live_stats(check_live, check_params, check_bytes) == goose_train::SUCCESS);
    assert(check_live == 0 && check_params == 0 && check_bytes == 0);
    assert(goose_tensor::ga_tensor_live_stats(check_tensors, check_tbytes) == goose_tensor::SUCCESS);
    assert(check_tensors == 0 && check_tbytes == 0);

    for cycle in 1000 {
        let w1_data: f32[4] = [1.0, 0.5, -0.5, 1.0];
        let b1_data: f32[2] = [0.1, -0.1];
        let w2_data: f32[2] = [0.5, -0.5];
        let b2_data: f32[1] = [0.0];
        var l1: u64 = 0;
        var l2: u64 = 0;
        assert(optimizer_support::linear(w1_data[..], b1_data[..], 2, 2, l1) == goose_tensor::SUCCESS);
        assert(optimizer_support::linear(w2_data[..], b2_data[..], 2, 1, l2) == goose_tensor::SUCCESS);
        var model: u64 = 0;
        assert(goose_neural::gn_sequential_create(model) == goose_neural::SUCCESS);
        assert(goose_neural::gn_sequential_add_linear(model, l1) == goose_neural::SUCCESS);
        assert(goose_neural::gn_sequential_add_linear(model, l2) == goose_neural::SUCCESS);
        var optimizer: u64 = 0;
        assert(goose_train::adam_create(0.01, 0.9, 0.999, 1e-8, optimizer) == goose_train::SUCCESS);
        assert(goose_train::gt_optimizer_add_sequential(optimizer, model) == goose_train::SUCCESS);

        let input_data: f32[2] = [0.5, -1.0];
        let input_shape: i64[2] = [1, 2];
        for step in 2 {
            var it: u64 = 0;
            assert(goose_tensor::ga_tensor_create_f32(input_data[..], input_shape[..], goose_tensor::DEVICE_CPU, it) == goose_tensor::SUCCESS);
            var g: u64 = 0;
            assert(goose_grad::gg_graph_create(g) == goose_grad::SUCCESS);
            var inp: u64 = 0;
            assert(goose_grad::gg_leaf(g, it, 0, inp) == goose_grad::SUCCESS);
            assert(goose_tensor::ga_tensor_release(it) == goose_tensor::SUCCESS);
            var out_n: u64 = 0;
            assert(goose_neural::gn_sequential_forward(g, model, inp, out_n) == goose_neural::SUCCESS);
            var loss_n: u64 = 0;
            assert(goose_grad::gg_sum(g, out_n, loss_n) == goose_grad::SUCCESS);
            assert(goose_grad::gg_backward(g, loss_n) == goose_grad::SUCCESS);
            assert(goose_train::gt_optimizer_step(optimizer, g) == goose_train::SUCCESS);
            assert(goose_grad::gg_graph_destroy(g) == goose_grad::SUCCESS);
        }

        var steps_opt: u64 = 0;
        assert(goose_train::gt_optimizer_step_count(optimizer, steps_opt) == goose_train::SUCCESS && steps_opt == 2);
        var w1_now: f32[4] = [0.0, 0.0, 0.0, 0.0];
        assert(optimizer_support::weight_values(l1, w1_now[..]) == goose_tensor::SUCCESS);
        assert(all_finite(w1_now[..]));
        var w1_id: u64 = 0;
        assert(goose_train::weight_parameter(l1, w1_id) == goose_train::SUCCESS);
        var m_now: f32[4] = [0.0, 0.0, 0.0, 0.0];
        var v_now: f32[4] = [0.0, 0.0, 0.0, 0.0];
        var st_steps: u64 = 0;
        var st_numel: u64 = 0;
        assert(goose_train::gt_optimizer_parameter_state(optimizer, w1_id, m_now[..], v_now[..], st_steps, st_numel) == goose_train::SUCCESS);
        assert(st_steps == 2 && st_numel == 4 && all_finite(m_now[..]) && all_finite(v_now[..]));

        assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
        assert(goose_neural::gn_sequential_destroy(model) == goose_neural::SUCCESS);
        assert(optimizer_support::destroy_layer(l2) == goose_grad::SUCCESS);
        assert(optimizer_support::destroy_layer(l1) == goose_grad::SUCCESS);
        cycles_seen++;
    }
    assert(goose_train::gt_optimizer_live_stats(check_live, check_params, check_bytes) == goose_train::SUCCESS);
    assert(check_live == 0 && check_params == 0 && check_bytes == 0);
    assert(goose_tensor::ga_tensor_live_stats(check_tensors, check_tbytes) == goose_tensor::SUCCESS);
    assert(check_tensors == 0 && check_tbytes == 0);
    print("  ", cycles_seen, " lifecycle cycles completed");

    // ---- 2. SGD accumulation across 50 graphs -------------------------
    var layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);
    var optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, optimizer) == goose_train::SUCCESS);
    var weight_parameter: u64 = 0;
    assert(goose_train::weight_parameter(layer, weight_parameter) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, weight_parameter) == goose_train::SUCCESS);
    for step in 50 {
        var graph: u64 = 0;
        assert(optimizer_support::step_scaled_sum(graph, layer, optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    }
    var weight: f32[1] = [0.0];
    assert(optimizer_support::weight_values(layer, weight[..]) == goose_tensor::SUCCESS);
    print("  SGD after 50 steps: p=", weight[0]);
    assert(optimizer_support::close(weight[0], -1.5, 0.00001));
    var steps: u64 = 0;
    assert(goose_train::gt_optimizer_step_count(optimizer, steps) == goose_train::SUCCESS);
    assert(steps == 50);
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

    // ---- 3. momentum velocity closed form after 50 graphs -------------
    // v_n = g * (1 - mu^n) / (1 - mu) = 0.5 * (1 - 0.9^50) / 0.1
    //     = 4.9742311...
    // p_n = 1 - lr * sum(v_t) = -19.523193...
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);
    assert(goose_train::momentum_create(0.1, 0.9, optimizer) == goose_train::SUCCESS);
    assert(goose_train::weight_parameter(layer, weight_parameter) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, weight_parameter) == goose_train::SUCCESS);
    for step in 50 {
        var graph: u64 = 0;
        assert(optimizer_support::step_scaled_sum(graph, layer, optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    }
    var velocity: f32[1] = [0.0];
    var empty: f32[>..] = [];
    var velocity_numel: u64 = 0;
    assert(goose_train::gt_optimizer_parameter_state(optimizer, weight_parameter, velocity[..], empty[..], steps, velocity_numel) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(layer, weight[..]) == goose_tensor::SUCCESS);
    print("  momentum after 50 steps: v=", velocity[0], " p=", weight[0]);
    assert(optimizer_support::close(velocity[0], 4.9742311, 0.00001));
    assert(optimizer_support::close(weight[0], -19.523193, 0.0001));
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

    // ---- 4. Adam converges to lr-scaled steps under a constant gradient
    // After 30 steps of g = 0.5 the update is almost exactly -lr = -0.1,
    // so p = 1 - 30 * 0.1 = -2. Reference moments (f32 storage):
    //   m = 0.47880441, v = 0.0073922593
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, optimizer) == goose_train::SUCCESS);
    assert(goose_train::weight_parameter(layer, weight_parameter) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, weight_parameter) == goose_train::SUCCESS);
    for step in 30 {
        var graph: u64 = 0;
        assert(optimizer_support::step_scaled_sum(graph, layer, optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    }
    var first_moment: f32[1] = [0.0];
    var second_moment: f32[1] = [0.0];
    var parameter_steps: u64 = 0;
    var parameter_numel: u64 = 0;
    assert(goose_train::gt_optimizer_parameter_state(optimizer, weight_parameter, first_moment[..], second_moment[..], parameter_steps, parameter_numel) == goose_train::SUCCESS);
    assert(optimizer_support::weight_values(layer, weight[..]) == goose_tensor::SUCCESS);
    print("  Adam after 30 steps: p=", weight[0], " m=", first_moment[0], " v=", second_moment[0], " t=", parameter_steps);
    assert(optimizer_support::close(weight[0], -2.0, 0.00001));
    assert(optimizer_support::close(first_moment[0], 0.47880441, 0.000001));
    assert(optimizer_support::close(second_moment[0], 0.0073922593, 1e-9));
    assert(parameter_steps == 30);
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

    // ---- 5. real MSE training converges over 60 graphs -----------------
    // W=1, b=0, x=1, y=3, lr=0.1. Each step halves the error:
    // pred_{n+1} - 3 = 0.8 * (pred_n - 3), because
    // pred' = pred + 0.1 * 2 * (3 - pred) for both W and b.
    // 0.8^60 * 2 = 3.1e-6, so the loss is below 1e-11 in exact arithmetic.
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);
    assert(goose_train::sgd_create(0.1, optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::SUCCESS);
    var previous_loss: f32 = 0.0;
    var current_loss: f32 = 0.0;
    for step in 60 {
        assert(mse_training_step(layer, optimizer, 1.0, 3.0, current_loss) == goose_train::SUCCESS);
        if step > 0 {
            assert(current_loss <= previous_loss);
        }
        previous_loss = current_loss;
    }
    var final_weight: f32[1] = [0.0];
    var final_bias: f32[1] = [0.0];
    assert(optimizer_support::weight_values(layer, final_weight[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(layer, final_bias[..]) == goose_tensor::SUCCESS);
    print("  MSE after 60 steps: W=", final_weight[0], " b=", final_bias[0], " loss=", current_loss);
    assert(optimizer_support::close(final_weight[0], 2.0, 0.00001));
    assert(optimizer_support::close(final_bias[0], 1.0, 0.00001));
    assert(current_loss <= previous_loss);
    assert(current_loss < 0.000001);
    var prediction: f32 = 0.0;
    assert(optimizer_support::forward_scalar(layer, 1.0, prediction) == goose_train::SUCCESS);
    print("  MSE final prediction: ", prediction);
    assert(optimizer_support::close(prediction, 3.0, 0.00001));
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);

    // ---- 6. two chained layers, 200 Adam updates ----------------------
    // Structural invariants only: every parameter stays finite, the optimizer
    // counts 200 steps, and nothing leaks.
    let first_weight: f32[6] = [0.1, -0.2, 0.3, 0.4, 0.5, -0.6];
    let first_bias: f32[3] = [0.01, 0.02, -0.03];
    let second_weight: f32[6] = [0.2, -0.1, 0.3, 0.4, -0.5, 0.6];
    let second_bias: f32[2] = [0.05, -0.05];
    var layer_one: u64 = 0;
    var layer_two: u64 = 0;
    assert(optimizer_support::linear(first_weight[..], first_bias[..], 2, 3, layer_one) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(second_weight[..], second_bias[..], 3, 2, layer_two) == goose_tensor::SUCCESS);
    assert(goose_train::adam_create(0.01, 0.9, 0.999, 1e-8, optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(optimizer, layer_one) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(optimizer, layer_two) == goose_train::SUCCESS);
    for step in 200 {
        assert(chain_step(layer_one, layer_two, optimizer) == goose_train::SUCCESS);
    }
    var first_weight_now: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var first_bias_now: f32[3] = [0.0, 0.0, 0.0];
    var second_weight_now: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var second_bias_now: f32[2] = [0.0, 0.0];
    assert(optimizer_support::weight_values(layer_one, first_weight_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(layer_one, first_bias_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::weight_values(layer_two, second_weight_now[..]) == goose_tensor::SUCCESS);
    assert(optimizer_support::bias_values(layer_two, second_bias_now[..]) == goose_tensor::SUCCESS);
    assert(all_finite(first_weight_now[..]));
    assert(all_finite(first_bias_now[..]));
    assert(all_finite(second_weight_now[..]));
    assert(all_finite(second_bias_now[..]));
    assert(first_weight_now[0] != first_weight[0]);
    assert(goose_train::gt_optimizer_step_count(optimizer, steps) == goose_train::SUCCESS);
    print("  chain after 200 steps: steps=", steps, " W1[0]=", first_weight_now[0], " W2[0]=", second_weight_now[0]);
    assert(steps == 200);
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer_two) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(layer_one) == goose_grad::SUCCESS);

    var live: u64 = 1;
    var live_parameters: u64 = 1;
    var live_bytes: u64 = 1;
    assert(goose_train::gt_optimizer_live_stats(live, live_parameters, live_bytes) == goose_train::SUCCESS);
    var tensors: u64 = 1;
    var bytes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(tensors, bytes) == goose_tensor::SUCCESS);
    var graphs: u64 = 1;
    var nodes: u64 = 1;
    assert(goose_grad::gg_graph_live_stats(graphs, nodes) == goose_grad::SUCCESS);
    print("  final: optimizers=", live, " parameters=", live_parameters,
          " tensors=", tensors, " bytes=", bytes, " graphs=", graphs, " nodes=", nodes);
    assert(live == 0 && live_parameters == 0 && live_bytes == 0);
    assert(tensors == 0 && bytes == 0 && graphs == 0 && nodes == 0);

    print("OPTIMIZER STRESS TEST PASSED");
}
