// GooseTrain 0.2.0 — optimizer benchmark.
//
// Measures real wall-clock time on this machine and reports it. Nothing here
// is a target or a claim; run it to reproduce the numbers.
//
// Each optimizer step is measured end to end, because that is the unit the
// training loop will call:
//
//   graph create -> leaf -> forward -> sum -> backward -> optimizer step
//                -> graph destroy
//
// The layer is wide (1 -> 65536), so forward and backward are cheap linear
// scans and the measured time is dominated by the parameter update itself.
// Parameter counts are weights + biases.

import std;
import os;
import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";

fn bench(kind: i32, label: const u8[:], in_features: i64, out_features: i64,
         iters: i64, learning_rate: f64) -> f64 {
    var weight_values: f32[>..] = [];
    for i in in_features * out_features { weight_values.push(1.0); }
    var bias_values: f32[>..] = [];
    for i in out_features { bias_values.push(0.0); }

    var layer: u64 = 0;
    assert(goose_neural::gn_linear_create(in_features, out_features, goose_neural::INIT_ZERO, 1, layer) == goose_neural::SUCCESS);
    // Overwrite the caller-chosen initialization with a known all-ones weight
    // and zero bias so every optimizer sees the same starting point.
    var weight: u64 = 0;
    var bias: u64 = 0;
    assert(goose_neural::gn_linear_weight(layer, weight) == goose_neural::SUCCESS);
    assert(goose_neural::gn_linear_bias(layer, bias) == goose_neural::SUCCESS);
    assert(goose_tensor::ga_tensor_set_f32(weight, weight_values[..]) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_set_f32(bias, bias_values[..]) == goose_tensor::SUCCESS);

    var optimizer: u64 = 0;
    if kind == goose_train::KIND_SGD {
        assert(goose_train::sgd_create(learning_rate, optimizer) == goose_train::SUCCESS);
    } else if kind == goose_train::KIND_MOMENTUM {
        assert(goose_train::momentum_create(learning_rate, 0.9, optimizer) == goose_train::SUCCESS);
    } else {
        assert(goose_train::adam_create(learning_rate, 0.9, 0.999, 1e-8, optimizer) == goose_train::SUCCESS);
    }
    assert(goose_train::gt_optimizer_add_layer(optimizer, layer) == goose_train::SUCCESS);

    let parameters = in_features * out_features + out_features;

    // State footprint: weight and bias tensors, plus moments for Momentum/Adam.
    var state_tensors: u64 = 0;
    var state_bytes: u64 = 0;
    assert(goose_tensor::ga_tensor_live_stats(state_tensors, state_bytes) == goose_tensor::SUCCESS);
    var records: u64 = 0;
    var registered: u64 = 0;
    var record_bytes: u64 = 0;
    assert(goose_train::gt_optimizer_live_stats(records, registered, record_bytes) == goose_train::SUCCESS);
    print("  state: ", state_tensors, " tensors, ", state_bytes, " bytes (",
          state_bytes / (parameters as u64), " bytes/param), ", record_bytes, " record bytes");

    var input_values: f32[>..] = [];
    for i in in_features { input_values.push(1.0); }
    let input_shape: i64[2] = [1, in_features];

    let start = clock();
    for i in iters {
        var input_tensor: u64 = 0;
        assert(goose_tensor::ga_tensor_create_f32(input_values[..], input_shape[..], goose_tensor::DEVICE_CPU, input_tensor) == goose_tensor::SUCCESS);
        var graph: u64 = 0;
        assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
        var input: u64 = 0;
        assert(goose_grad::gg_leaf(graph, input_tensor, 0, input) == goose_grad::SUCCESS);
        assert(goose_tensor::ga_tensor_release(input_tensor) == goose_tensor::SUCCESS);
        var output: u64 = 0;
        assert(goose_neural::gn_linear_forward(graph, layer, input, output) == goose_neural::SUCCESS);
        var loss: u64 = 0;
        assert(goose_grad::gg_sum(graph, output, loss) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);
        assert(goose_train::gt_optimizer_step(optimizer, graph) == goose_train::SUCCESS);
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    }
    let end = clock();

    let ms_per_step = (end - start) * 1000.0 / iters;
    let parameters_per_second = parameters * iters / (end - start);
    let nanoseconds_per_parameter = (end - start) * 1000000000.0 / (parameters * iters);
    print(label, " ", in_features, "->", out_features, " (", parameters, " params): ",
          ms_per_step, " ms/step  (", parameters_per_second / 1000000.0, " Mparam-updates/s, ",
          nanoseconds_per_parameter, " ns/param)");

    var steps: u64 = 0;
    assert(goose_train::gt_optimizer_step_count(optimizer, steps) == goose_train::SUCCESS);
    assert(steps == iters as u64);
    assert(goose_train::gt_optimizer_destroy(optimizer) == goose_train::SUCCESS);
    assert(goose_neural::gn_linear_destroy(layer) == goose_neural::SUCCESS);
    return ms_per_step;
}

fn main() {
    print("GooseTrain optimizer benchmark");

    // Update-dominated: 1 -> 65536.
    let WIDE_IN: i64 = 1;
    let WIDE_OUT: i64 = 65536;
    let WIDE_ITERS: i64 = 50;
    let LR: f64 = 0.001;

    print("wide layer (forward/backward are linear scans):");
    let wide_sgd = bench(goose_train::KIND_SGD, "  sgd     ", WIDE_IN, WIDE_OUT, WIDE_ITERS, LR);
    let wide_momentum = bench(goose_train::KIND_MOMENTUM, "  momentum", WIDE_IN, WIDE_OUT, WIDE_ITERS, LR);
    let wide_adam = bench(goose_train::KIND_ADAM, "  adam    ", WIDE_IN, WIDE_OUT, WIDE_ITERS, LR);
    print("  relative to sgd: momentum ", wide_momentum / wide_sgd, "x, adam ", wide_adam / wide_sgd, "x");

    // A typical square layer, where the matmul forward/backward is included.
    let SQUARE: i64 = 128;
    let SQUARE_ITERS: i64 = 50;
    print("square layer 128x128 (forward/backward included):");
    let square_sgd = bench(goose_train::KIND_SGD, "  sgd     ", SQUARE, SQUARE, SQUARE_ITERS, LR);
    let square_momentum = bench(goose_train::KIND_MOMENTUM, "  momentum", SQUARE, SQUARE, SQUARE_ITERS, LR);
    let square_adam = bench(goose_train::KIND_ADAM, "  adam    ", SQUARE, SQUARE, SQUARE_ITERS, LR);
    print("  relative to sgd: momentum ", square_momentum / square_sgd, "x, adam ", square_adam / square_sgd, "x");

    var live: u64 = 0;
    var live_parameters: u64 = 0;
    var live_bytes: u64 = 0;
    assert(goose_train::gt_optimizer_live_stats(live, live_parameters, live_bytes) == goose_train::SUCCESS);
    var tensors: u64 = 0;
    var bytes: u64 = 0;
    assert(goose_tensor::ga_tensor_live_stats(tensors, bytes) == goose_tensor::SUCCESS);
    print("final live optimizers=", live, " parameters=", live_parameters,
          " tensors=", tensors, " bytes=", bytes);
    assert(live == 0 && live_parameters == 0 && live_bytes == 0);
    assert(tensors == 0 && bytes == 0);
}
