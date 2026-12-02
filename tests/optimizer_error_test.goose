// GooseTrain 0.2.0 — optimizer error handling and atomicity.
//
// The important property is not only that each bad call returns an error, but
// that a rejected step leaves every parameter exactly as it was. The last
// sections build graphs whose gradients are infinite while the parameters are
// finite, and check that neither the earlier nor the later parameter moved.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";
import optimizer_support from "./support/optimizer_support";

fn weight_of(layer: u64, out_value: f32&) -> i32 {
    out_value = 0.0;
    var values: f32[1] = [0.0];
    let status = optimizer_support::weight_values(layer, values[..]);
    out_value = values[0];
    return status;
}

fn main() {
    print("OPTIMIZER ERROR TEST");

    let weight_one: f32[1] = [1.0];
    let bias_zero: f32[1] = [0.0];
    let one: f32[1] = [1.0];
    let zero_f: f64 = 0.0;
    let one_f: f64 = 1.0;
    let nan: f64 = zero_f / zero_f;
    let inf: f64 = one_f / zero_f;

    // ---- 1. invalid optimizer handles ----------------------------------
    var count: u64 = 0;
    var steps: u64 = 0;
    var numel: u64 = 0;
    var state: f32[1] = [0.0];
    assert(goose_train::gt_optimizer_destroy(0) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_destroy(12345) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_parameter_count(0, count) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_step_count(0, steps) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_add_parameter(0, 0) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_add_layer(0, 0) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_step(0, 0) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_parameter_state(0, 0, state[..], state[..], steps, numel) == goose_train::INVALID_HANDLE);
    print("  invalid optimizer handles rejected");

    // ---- 2. hyperparameter validation ----------------------------------
    var invalid: u64 = 5;
    assert(goose_train::sgd_create(0.0, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::sgd_create(-1.0, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::sgd_create(nan, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::sgd_create(inf, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::momentum_create(0.1, 1.0, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::momentum_create(0.1, -0.5, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::momentum_create(0.1, nan, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::adam_create(0.1, 1.0, 0.999, 1e-8, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, 1.0, 1e-8, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 0.0, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::adam_create(0.1, 0.9, 0.999, nan, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    assert(goose_train::adam_create(0.1, nan, 0.999, 1e-8, invalid) == goose_train::INVALID_ARGUMENT && invalid == 0);
    print("  invalid hyperparameters rejected");

    // ---- 3. invalid and stale parameter / layer identities -------------
    var layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer) == goose_tensor::SUCCESS);
    var optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, optimizer) == goose_train::SUCCESS);
    var weight_parameter: u64 = 0;
    var bias_parameter: u64 = 0;
    assert(goose_train::weight_parameter(layer, weight_parameter) == goose_train::SUCCESS);
    assert(goose_train::bias_parameter(layer, bias_parameter) == goose_train::SUCCESS);
    var weight_tensor: u64 = 0;
    assert(goose_neural::gn_linear_weight(layer, weight_tensor) == goose_neural::SUCCESS);

    assert(goose_train::gt_optimizer_add_parameter(optimizer, 0) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, weight_tensor) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, layer) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_add_layer(optimizer, 0) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_parameter_count(optimizer, count) == goose_train::SUCCESS);
    assert(count == 0);

    // A layer destroyed before registration leaves a stale identity.
    var stale_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, stale_layer) == goose_tensor::SUCCESS);
    var stale_parameter: u64 = 0;
    assert(goose_train::weight_parameter(stale_layer, stale_parameter) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(stale_layer) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, stale_parameter) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_parameter_count(optimizer, count) == goose_train::SUCCESS);
    assert(count == 0);
    print("  invalid and stale parameter identities rejected");

    // ---- 4. duplicate registration is atomic ---------------------------
    assert(goose_train::gt_optimizer_add_parameter(optimizer, weight_parameter) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, weight_parameter) == goose_train::DUPLICATE_PARAMETER);
    assert(goose_train::gt_optimizer_parameter_count(optimizer, count) == goose_train::SUCCESS);
    assert(count == 1);
    // Adding the whole layer now must not leave a half-added bias behind.
    assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::DUPLICATE_PARAMETER);
    assert(goose_train::gt_optimizer_parameter_count(optimizer, count) == goose_train::SUCCESS);
    assert(count == 1);
    print("  duplicate registration rejected without partial state");

    // ---- 5. graph validation and repeated steps ------------------------
    var graph: u64 = 0;
    assert(goose_train::gt_optimizer_step(optimizer, 0) == goose_train::INVALID_HANDLE);
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(optimizer, graph) == goose_train::INVALID_HANDLE);
    assert(optimizer_support::step_scaled_sum(graph, layer, optimizer, one[..], 1, 1, 0.5) == goose_train::SUCCESS);
    var weight: f32 = 0.0;
    assert(weight_of(layer, weight) == goose_tensor::SUCCESS);
    print("  after first step: weight=", weight);
    assert(optimizer_support::close(weight, 0.95, 0.000001));
    // The same graph must not be stepped twice.
    assert(goose_train::gt_optimizer_step(optimizer, graph) == goose_train::GRAPH_ALREADY_STEPPED);
    assert(weight_of(layer, weight) == goose_tensor::SUCCESS);
    assert(optimizer_support::close(weight, 0.95, 0.000001));
    assert(goose_train::gt_optimizer_step_count(optimizer, steps) == goose_train::SUCCESS);
    assert(steps == 1);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    print("  repeated step on one graph rejected");

    // ---- 6. destroyed optimizer ----------------------------------------
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_add_parameter(optimizer, bias_parameter) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_parameter_count(optimizer, count) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_step_count(optimizer, steps) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_step(optimizer, graph) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_parameter_state(optimizer, weight_parameter, state[..], state[..], steps, numel) == goose_train::INVALID_HANDLE);
    print("  destroyed optimizer rejected, repeat destroy included");

    // ---- 7. model destroyed before the optimizer -----------------------
    var doomed_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, doomed_layer) == goose_tensor::SUCCESS);
    var doomed_optimizer: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, doomed_optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(doomed_optimizer, doomed_layer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(doomed_layer) == goose_grad::SUCCESS);
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(doomed_optimizer, graph) == goose_train::INVALID_HANDLE);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    // The optimizer still owns and frees its moments; it never owned the layer.
    assert(goose_train::gt_optimizer_destroy(doomed_optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(doomed_optimizer) == goose_train::INVALID_HANDLE);
    assert(optimizer_support::destroy_layer(layer) == goose_grad::SUCCESS);
    print("  model destroyed first: step rejected, optimizer still frees state");

    // ---- 8. non-finite gradient: no earlier parameter moves ------------
    // Layer A and layer B are both in one graph. A sees a normal input, B sees
    // infinity, so B's gradient is infinite. A is registered first; its staged
    // values must be discarded when B fails validation.
    var layer_a: u64 = 0;
    var layer_b: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer_a) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer_b) == goose_tensor::SUCCESS);
    var atomic_optimizer: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, atomic_optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(atomic_optimizer, layer_a) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(atomic_optimizer, layer_b) == goose_train::SUCCESS);

    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    let shape_one: i64[2] = [1, 1];
    let normal: f32[1] = [1.0];
    let infinite: f32[1] = [1.0 / 0.0];
    var normal_tensor: u64 = 0;
    var infinite_tensor: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(normal[..], shape_one[..], goose_tensor::DEVICE_CPU, normal_tensor) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(infinite[..], shape_one[..], goose_tensor::DEVICE_CPU, infinite_tensor) == goose_tensor::SUCCESS);
    var normal_leaf: u64 = 0;
    var infinite_leaf: u64 = 0;
    assert(goose_grad::gg_leaf(graph, normal_tensor, 0, normal_leaf) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, infinite_tensor, 0, infinite_leaf) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_release(normal_tensor) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(infinite_tensor) == goose_tensor::SUCCESS);
    var output_a: u64 = 0;
    var output_b: u64 = 0;
    assert(goose_neural::gn_linear_forward(graph, layer_a, normal_leaf, output_a) == goose_neural::SUCCESS);
    assert(goose_neural::gn_linear_forward(graph, layer_b, infinite_leaf, output_b) == goose_neural::SUCCESS);
    var sum_a: u64 = 0;
    var sum_b: u64 = 0;
    assert(goose_grad::gg_sum(graph, output_a, sum_a) == goose_grad::SUCCESS);
    assert(goose_grad::gg_sum(graph, output_b, sum_b) == goose_grad::SUCCESS);
    var combined: u64 = 0;
    assert(goose_grad::gg_add(graph, sum_a, sum_b, combined) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, combined) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(atomic_optimizer, graph) == goose_train::NON_FINITE);
    assert(weight_of(layer_a, weight) == goose_tensor::SUCCESS);
    assert(weight == 1.0);
    assert(weight_of(layer_b, weight) == goose_tensor::SUCCESS);
    assert(weight == 1.0);
    assert(goose_train::gt_optimizer_step_count(atomic_optimizer, steps) == goose_train::SUCCESS);
    assert(steps == 0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(atomic_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer_b) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(layer_a) == goose_grad::SUCCESS);
    print("  non-finite gradient rejected; no parameter moved");

    // ---- 9. non-finite parameter: no earlier parameter moves -----------
    // Backward runs while A and P are finite, then P's weight is overwritten
    // with infinity through the tensor setter. The step must reject P and
    // discard A's staged update.
    var layer_p: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer_p) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, layer_a) == goose_tensor::SUCCESS);
    var bad_optimizer: u64 = 0;
    assert(goose_train::sgd_create(0.1, bad_optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(bad_optimizer, layer_a) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(bad_optimizer, layer_p) == goose_train::SUCCESS);

    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var p_input: u64 = 0;
    var p_loss: u64 = 0;
    assert(optimizer_support::forward_scaled_sum(graph, layer_p, one[..], 1, 1, 0.5, p_input, p_loss) == goose_grad::SUCCESS);
    // layer_a also needs a forward in this graph to have a gradient.
    var a_input: u64 = 0;
    var a_loss: u64 = 0;
    assert(optimizer_support::forward_scaled_sum(graph, layer_a, one[..], 1, 1, 0.5, a_input, a_loss) == goose_grad::SUCCESS);
    var total_loss: u64 = 0;
    assert(goose_grad::gg_add(graph, p_loss, a_loss, total_loss) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, total_loss) == goose_grad::SUCCESS);

    var p_weight: u64 = 0;
    assert(goose_neural::gn_linear_weight(layer_p, p_weight) == goose_neural::SUCCESS);
    let infinite_weight: f32[1] = [1.0 / 0.0];
    assert(goose_tensor::ga_tensor_set_f32(p_weight, infinite_weight[..]) == goose_tensor::SUCCESS);
    assert(goose_train::gt_optimizer_step(bad_optimizer, graph) == goose_train::NON_FINITE);
    assert(weight_of(layer_a, weight) == goose_tensor::SUCCESS);
    assert(weight == 1.0);
    assert(goose_train::gt_optimizer_step_count(bad_optimizer, steps) == goose_train::SUCCESS);
    assert(steps == 0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(bad_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(layer_p) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(layer_a) == goose_grad::SUCCESS);
    print("  non-finite parameter rejected; no parameter moved");

    // ---- 10. moment tensor exhaustion is reported at registration ------
    // Adam allocates two state tensors per parameter. Holding layers and
    // optimizers until the 1024-slot tensor registry is full must fail
    // cleanly, and destroying everything must recover the registry.
    var held_layers: u64[>..] = [];
    var held_optimizers: u64[>..] = [];
    var exhausted = false;
    for i in 400 {
        var big_layer: u64 = 0;
        let layer_status = optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, big_layer);
        if layer_status != goose_tensor::SUCCESS { exhausted = true; break; }
        held_layers.push(big_layer);
        var big_optimizer: u64 = 0;
        if goose_train::adam_create(0.001, 0.9, 0.999, 1e-8, big_optimizer) != goose_train::SUCCESS {
            exhausted = true;
            break;
        }
        let add_status = goose_train::gt_optimizer_add_layer(big_optimizer, big_layer);
        if add_status != goose_train::SUCCESS {
            assert(add_status == goose_train::OUT_OF_MEMORY);
            assert(goose_train::gt_optimizer_parameter_count(big_optimizer, count) == goose_train::SUCCESS);
            assert(count == 0);                       // registration rolled back
            assert(goose_train::gt_optimizer_destroy(big_optimizer) == goose_train::SUCCESS);
            exhausted = true;
            break;
        }
        held_optimizers.push(big_optimizer);
    }
    assert(exhausted);
    print("  tensor exhaustion observed after ", held_optimizers.len, " Adam optimizers");
    for i in held_optimizers.len {
        assert(goose_train::gt_optimizer_destroy(held_optimizers[i]) == goose_train::SUCCESS);
    }
    for i in held_layers.len {
        assert(optimizer_support::destroy_layer(held_layers[i]) == goose_grad::SUCCESS);
    }
    var live: u64 = 1;
    var live_parameters: u64 = 1;
    var live_bytes: u64 = 1;
    assert(goose_train::gt_optimizer_live_stats(live, live_parameters, live_bytes) == goose_train::SUCCESS);
    assert(live == 0 && live_parameters == 0 && live_bytes == 0);
    var tensors: u64 = 1;
    var bytes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(tensors, bytes) == goose_tensor::SUCCESS);
    assert(tensors == 0 && bytes == 0);
    // Recovery: a fresh Adam optimizer can allocate again.
    var recovery_layer: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, recovery_layer) == goose_tensor::SUCCESS);
    var recovery_optimizer: u64 = 0;
    assert(goose_train::adam_create(0.001, 0.9, 0.999, 1e-8, recovery_optimizer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(recovery_optimizer, recovery_layer) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(recovery_optimizer) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(recovery_layer) == goose_grad::SUCCESS);
    print("  registry recovered after exhaustion");

    // ---- 11. gt_optimizer_add_sequential errors and rollback -----------
    var seq_opt: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, seq_opt) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_sequential(0, 0) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_add_sequential(seq_opt, 0) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_add_sequential(seq_opt, 99999) == goose_train::INVALID_HANDLE);

    var seq_stale: u64 = 0;
    assert(goose_neural::gn_sequential_create(seq_stale) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_destroy(seq_stale) == goose_neural::SUCCESS);
    assert(goose_train::gt_optimizer_add_sequential(seq_opt, seq_stale) == goose_train::INVALID_HANDLE);
    var out_cnt: u64 = 0;
    var out_lyr: u64 = 0;
    assert(goose_neural::gn_sequential_linear_count(seq_stale, out_cnt) == goose_neural::INVALID_HANDLE);
    assert(goose_neural::gn_sequential_linear_at(seq_stale, 0, out_lyr) == goose_neural::INVALID_HANDLE);

    var seq_l1: u64 = 0;
    var seq_l2: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, seq_l1) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, seq_l2) == goose_tensor::SUCCESS);

    // Sequential with duplicate layer rolls back completely (0 tensors leaked).
    var seq_dup: u64 = 0;
    assert(goose_neural::gn_sequential_create(seq_dup) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(seq_dup, seq_l1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(seq_dup, seq_l1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_linear_at(seq_dup, 2, out_lyr) == goose_neural::INVALID_ARGUMENT);
    assert(goose_train::gt_optimizer_add_sequential(seq_opt, seq_dup) == goose_train::DUPLICATE_PARAMETER);
    assert(goose_train::gt_optimizer_parameter_count(seq_opt, count) == goose_train::SUCCESS);
    assert(count == 0);
    assert(goose_tensor::ga_tensor_live_stats(tensors, bytes) == goose_tensor::SUCCESS);
    assert(tensors == 4); // only seq_l1 and seq_l2 weights/biases

    // Sequential with a destroyed child layer rolls back earlier layers.
    var seq_dead: u64 = 0;
    assert(goose_neural::gn_sequential_create(seq_dead) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(seq_dead, seq_l1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(seq_dead, seq_l2) == goose_neural::SUCCESS);
    assert(optimizer_support::destroy_layer(seq_l2) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_add_sequential(seq_opt, seq_dead) == goose_train::INVALID_HANDLE);
    assert(goose_train::gt_optimizer_parameter_count(seq_opt, count) == goose_train::SUCCESS);
    assert(count == 0);
    assert(goose_tensor::ga_tensor_live_stats(tensors, bytes) == goose_tensor::SUCCESS);
    assert(tensors == 2); // only seq_l1 weight/bias

    assert(goose_neural::gn_sequential_destroy(seq_dead) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_destroy(seq_dup) == goose_neural::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(seq_opt) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(seq_l1) == goose_grad::SUCCESS);
    print("  sequential registration errors and atomic rollback verified");

    // ---- 12. mismatched sequential model and partial-graph step --------
    var ma_1: u64 = 0;
    var ma_2: u64 = 0;
    var mb_1: u64 = 0;
    var mb_2: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, ma_1) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, ma_2) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, mb_1) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, mb_2) == goose_tensor::SUCCESS);
    var model_a: u64 = 0;
    var model_b: u64 = 0;
    assert(goose_neural::gn_sequential_create(model_a) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(model_a, ma_1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(model_a, ma_2) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_create(model_b) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(model_b, mb_1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_add_linear(model_b, mb_2) == goose_neural::SUCCESS);

    var opt_a: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, opt_a) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_sequential(opt_a, model_a) == goose_train::SUCCESS);

    // Graph ran model_b instead of model_a.
    let shape_one_mm: i64[2] = [1, 1];
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var xt_mm: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(one[..], shape_one_mm[..], goose_tensor::DEVICE_CPU, xt_mm) == goose_tensor::SUCCESS);
    var xn_mm: u64 = 0;
    assert(goose_grad::gg_leaf(graph, xt_mm, 0, xn_mm) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_release(xt_mm) == goose_tensor::SUCCESS);
    var out_mm: u64 = 0;
    assert(goose_neural::gn_sequential_forward(graph, model_b, xn_mm, out_mm) == goose_neural::SUCCESS);
    var loss_mm: u64 = 0;
    assert(goose_grad::gg_sum(graph, out_mm, loss_mm) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, loss_mm) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(opt_a, graph) == goose_train::INVALID_ARGUMENT);
    assert(weight_of(ma_1, weight) == goose_tensor::SUCCESS && weight == 1.0);
    assert(weight_of(mb_1, weight) == goose_tensor::SUCCESS && weight == 1.0);
    assert(goose_train::gt_optimizer_step_count(opt_a, steps) == goose_train::SUCCESS && steps == 0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    // Graph only ran ma_1 (missing ma_2): step must not commit ma_1.
    assert(optimizer_support::step_scaled_sum(graph, ma_1, opt_a, one[..], 1, 1, 0.5) == goose_train::INVALID_ARGUMENT);
    assert(weight_of(ma_1, weight) == goose_tensor::SUCCESS && weight == 1.0);
    assert(goose_train::gt_optimizer_step_count(opt_a, steps) == goose_train::SUCCESS && steps == 0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    assert(goose_train::gt_optimizer_destroy(opt_a) == goose_train::SUCCESS);
    assert(goose_neural::gn_sequential_destroy(model_b) == goose_neural::SUCCESS);
    assert(goose_neural::gn_sequential_destroy(model_a) == goose_neural::SUCCESS);
    assert(optimizer_support::destroy_layer(mb_2) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(mb_1) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(ma_2) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(ma_1) == goose_grad::SUCCESS);
    print("  model mismatch and partial graph rejected atomically");

    // ---- 13. NaN and -Inf gradients preserve existing Adam state -------
    var nf_a: u64 = 0;
    var nf_b: u64 = 0;
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, nf_a) == goose_tensor::SUCCESS);
    assert(optimizer_support::linear(weight_one[..], bias_zero[..], 1, 1, nf_b) == goose_tensor::SUCCESS);
    var nf_opt: u64 = 0;
    assert(goose_train::adam_create(0.1, 0.9, 0.999, 1e-8, nf_opt) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(nf_opt, nf_a) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_layer(nf_opt, nf_b) == goose_train::SUCCESS);

    // Step 1: valid update on both layers.
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var ta1: u64 = 0;
    var tb1: u64 = 0;
    assert(optimizer_support::tensor2(one[..], 1, 1, ta1) == goose_tensor::SUCCESS);
    assert(optimizer_support::tensor2(one[..], 1, 1, tb1) == goose_tensor::SUCCESS);
    var la1: u64 = 0;
    var lb1: u64 = 0;
    assert(goose_grad::gg_leaf(graph, ta1, 0, la1) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, tb1, 0, lb1) == goose_grad::SUCCESS);
    assert(goose_tensor::ga_tensor_release(ta1) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(tb1) == goose_tensor::SUCCESS);
    var oa1: u64 = 0;
    var ob1: u64 = 0;
    assert(goose_neural::gn_linear_forward(graph, nf_a, la1, oa1) == goose_neural::SUCCESS);
    assert(goose_neural::gn_linear_forward(graph, nf_b, lb1, ob1) == goose_neural::SUCCESS);
    var sa1: u64 = 0;
    var sb1: u64 = 0;
    assert(goose_grad::gg_sum(graph, oa1, sa1) == goose_grad::SUCCESS);
    assert(goose_grad::gg_sum(graph, ob1, sb1) == goose_grad::SUCCESS);
    var comb1: u64 = 0;
    assert(goose_grad::gg_add(graph, sa1, sb1, comb1) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, comb1) == goose_grad::SUCCESS);
    assert(goose_train::gt_optimizer_step(nf_opt, graph) == goose_train::SUCCESS);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    var nf_a_w_id: u64 = 0;
    assert(goose_train::weight_parameter(nf_a, nf_a_w_id) == goose_train::SUCCESS);
    var wa_saved: f32 = 0.0;
    assert(weight_of(nf_a, wa_saved) == goose_tensor::SUCCESS);
    var m_saved: f32[1] = [0.0];
    var v_saved: f32[1] = [0.0];
    var t_saved: u64 = 0;
    assert(goose_train::gt_optimizer_parameter_state(nf_opt, nf_a_w_id, m_saved[..], v_saved[..], t_saved, numel) == goose_train::SUCCESS);
    assert(t_saved == 1);

    // Step 2a (NaN gradient) and Step 2b (-Inf gradient).
    let nan_f32: f32[1] = [(zero_f / zero_f) as f32];
    let ninf_f32: f32[1] = [(-one_f / zero_f) as f32];
    for pass in 2 {
        assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
        assert(optimizer_support::tensor2(one[..], 1, 1, ta1) == goose_tensor::SUCCESS);
        if pass == 0 {
            assert(optimizer_support::tensor2(nan_f32[..], 1, 1, tb1) == goose_tensor::SUCCESS);
        } else {
            assert(optimizer_support::tensor2(ninf_f32[..], 1, 1, tb1) == goose_tensor::SUCCESS);
        }
        assert(goose_grad::gg_leaf(graph, ta1, 0, la1) == goose_grad::SUCCESS);
        assert(goose_grad::gg_leaf(graph, tb1, 0, lb1) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(ta1) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(tb1) == goose_tensor::SUCCESS);
        assert(goose_neural::gn_linear_forward(graph, nf_a, la1, oa1) == goose_neural::SUCCESS);
        assert(goose_neural::gn_linear_forward(graph, nf_b, lb1, ob1) == goose_neural::SUCCESS);
        assert(goose_grad::gg_sum(graph, oa1, sa1) == goose_grad::SUCCESS);
        assert(goose_grad::gg_sum(graph, ob1, sb1) == goose_grad::SUCCESS);
        assert(goose_grad::gg_add(graph, sa1, sb1, comb1) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(graph, comb1) == goose_grad::SUCCESS);
        assert(goose_train::gt_optimizer_step(nf_opt, graph) == goose_train::NON_FINITE);
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

        var wa_now: f32 = 0.0;
        assert(weight_of(nf_a, wa_now) == goose_tensor::SUCCESS);
        assert(wa_now == wa_saved);
        var m_now: f32[1] = [0.0];
        var v_now: f32[1] = [0.0];
        var t_now: u64 = 0;
        assert(goose_train::gt_optimizer_parameter_state(nf_opt, nf_a_w_id, m_now[..], v_now[..], t_now, numel) == goose_train::SUCCESS);
        assert(m_now[0] == m_saved[0] && v_now[0] == v_saved[0] && t_now == 1);
        assert(goose_train::gt_optimizer_step_count(nf_opt, steps) == goose_train::SUCCESS && steps == 1);
    }
    assert(goose_train::gt_optimizer_destroy(nf_opt) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(nf_b) == goose_grad::SUCCESS);
    assert(optimizer_support::destroy_layer(nf_a) == goose_grad::SUCCESS);
    print("  NaN and -Inf gradients preserved Adam weights and moments");

    // ---- 14. shape mismatch and parameter shape immutability ---------
    let w_2x2: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let b_1x2: f32[2] = [0.5, -0.5];
    var sh_layer: u64 = 0;
    assert(optimizer_support::linear(w_2x2[..], b_1x2[..], 2, 2, sh_layer) == goose_tensor::SUCCESS);
    var sh_opt: u64 = 0;
    assert(goose_train::adam_create(0.01, 0.9, 0.999, 1e-8, sh_opt) == goose_train::SUCCESS);
    var sh_wid: u64 = 0;
    assert(goose_train::weight_parameter(sh_layer, sh_wid) == goose_train::SUCCESS);
    assert(goose_train::gt_optimizer_add_parameter(sh_opt, sh_wid) == goose_train::SUCCESS);

    // State query with valid `first` [4] and undersized `second` [1].
    var buf4: f32[4] = [0.0, 0.0, 0.0, 0.0];
    var buf1: f32[1] = [0.0];
    assert(goose_train::gt_optimizer_parameter_state(sh_opt, sh_wid, buf4[..], buf1[..], steps, numel) == goose_train::SHAPE_MISMATCH);
    assert(numel == 4);

    // Wrong-size ga_tensor_set_f32 rejected; reshape does not mutate layer parameter.
    var sh_wt: u64 = 0;
    assert(goose_neural::gn_linear_weight(sh_layer, sh_wt) == goose_neural::SUCCESS);
    let wrong_len: f32[2] = [9.0, 9.0];
    assert(goose_tensor::ga_tensor_set_f32(sh_wt, wrong_len[..]) == goose_tensor::SHAPE_MISMATCH);
    var check4: f32[4] = [0.0, 0.0, 0.0, 0.0];
    assert(optimizer_support::weight_values(sh_layer, check4[..]) == goose_tensor::SUCCESS);
    assert(check4[0] == 1.0 && check4[1] == 2.0 && check4[2] == 3.0 && check4[3] == 4.0);

    let shape14: i64[2] = [1, 4];
    var reshaped: u64 = 0;
    assert(goose_tensor::ga_tensor_reshape(sh_wt, shape14[..], reshaped) == goose_tensor::SUCCESS);
    var wt_shape: i64[2] = [0, 0];
    var shape_written: u64 = 0;
    assert(goose_tensor::ga_tensor_shape(sh_wt, wt_shape[..], shape_written) == goose_tensor::SUCCESS);
    assert(wt_shape[0] == 2 && wt_shape[1] == 2);
    assert(goose_tensor::ga_tensor_release(reshaped) == goose_tensor::SUCCESS);
    assert(goose_train::gt_optimizer_destroy(sh_opt) == goose_train::SUCCESS);
    assert(optimizer_support::destroy_layer(sh_layer) == goose_grad::SUCCESS);

    assert(goose_train::gt_optimizer_live_stats(live, live_parameters, live_bytes) == goose_train::SUCCESS);
    assert(live == 0 && live_parameters == 0 && live_bytes == 0);
    assert(goose_tensor::ga_tensor_live_stats(tensors, bytes) == goose_tensor::SUCCESS);
    assert(tensors == 0 && bytes == 0);
    var graphs_live: u64 = 1;
    var nodes_live: u64 = 1;
    assert(goose_grad::gg_graph_live_stats(graphs_live, nodes_live) == goose_grad::SUCCESS);
    assert(graphs_live == 0 && nodes_live == 0);
    print("  shape mismatch and final leak checks passed");

    print("OPTIMIZER ERROR TEST PASSED");
}
