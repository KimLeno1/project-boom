// Shared setup for the optimizer tests. This is a test package, not part of
// the library: it only removes repeated tensor/layer plumbing so each test can
// state its own hand-calculated expectations.

namespace optimizer_support;

import goose_tensor from "../../../libraries/goose-tensor";
import goose_grad from "../../../libraries/goose-grad";
import goose_neural from "../../../libraries/goose-neural";
import goose_train from "../../../libraries/goose-train";

fn tensor2(data: f32[:], rows: i64, cols: i64, out_tensor: u64&) -> i32 {
    out_tensor = 0;
    let shape: i64[2] = [rows, cols];
    return goose_tensor::ga_tensor_create_f32(data, shape[..], goose_tensor::DEVICE_CPU, out_tensor);
}

// Creates a linear layer from explicit weight [inputs, outputs] and bias
// [1, outputs] data. The locals are released; the layer keeps its own
// references, so the caller never owns the parameter tensors.
fn linear(weight_data: f32[:], bias_data: f32[:], inputs: i64, outputs: i64, out_layer: u64&) -> i32 {
    out_layer = 0;
    var weight: u64 = 0;
    let weight_status = tensor2(weight_data, inputs, outputs, weight);
    if weight_status != goose_tensor::SUCCESS { return weight_status; }
    var bias: u64 = 0;
    let bias_status = tensor2(bias_data, 1, outputs, bias);
    if bias_status != goose_tensor::SUCCESS {
        goose_tensor::ga_tensor_release(weight);
        return bias_status;
    }
    let layer_status = goose_neural::gn_linear_create_from_tensors(weight, bias, out_layer);
    goose_tensor::ga_tensor_release(weight);
    goose_tensor::ga_tensor_release(bias);
    return layer_status;
}

fn weight_values(layer: u64, out_values: f32[:]) -> i32 {
    var weight: u64 = 0;
    let status = goose_neural::gn_linear_weight(layer, weight);
    if status != goose_neural::SUCCESS { return status; }
    var written: u64 = 0;
    return goose_tensor::ga_tensor_copy_f32(weight, out_values, written);
}

fn bias_values(layer: u64, out_values: f32[:]) -> i32 {
    var bias: u64 = 0;
    let status = goose_neural::gn_linear_bias(layer, bias);
    if status != goose_neural::SUCCESS { return status; }
    var written: u64 = 0;
    return goose_tensor::ga_tensor_copy_f32(bias, out_values, written);
}

// Builds, in `graph`:
//
//   x    = constant leaf [rows, cols]
//   out  = layer(x)
//   loss = scale * sum(out)
//
// so dL/dW = scale * x^T * ones and dL/db = scale * rows, independently of
// the parameter values. That makes the expected optimizer update arithmetic
// trivial to compute by hand. The graph owns x and every node; the temporary
// tensor handle is released here.
fn forward_scaled_sum(graph: u64, layer: u64, input_data: f32[:], rows: i64, cols: i64,
                      scale: f32, out_input: u64&, out_loss: u64&) -> i32 {
    out_input = 0;
    out_loss = 0;
    var input_tensor: u64 = 0;
    let tensor_status = tensor2(input_data, rows, cols, input_tensor);
    if tensor_status != goose_tensor::SUCCESS { return tensor_status; }
    var input: u64 = 0;
    let leaf_status = goose_grad::gg_leaf(graph, input_tensor, 0, input);
    goose_tensor::ga_tensor_release(input_tensor);
    if leaf_status != goose_grad::SUCCESS { return leaf_status; }
    out_input = input;
    var output: u64 = 0;
    let forward_status = goose_neural::gn_linear_forward(graph, layer, input, output);
    if forward_status != goose_neural::SUCCESS { return forward_status; }
    var scaled: u64 = 0;
    let scalar_status = goose_grad::gg_mul_scalar(graph, output, scale, scaled);
    if scalar_status != goose_grad::SUCCESS { return scalar_status; }
    return goose_grad::gg_sum(graph, scaled, out_loss);
}

// Builds x and one scalar graph around a supplied loss node builder.
// Kept explicit in each test where the loss matters.

// Creates one graph, runs scaled_sum, backward, then one optimizer step.
// The caller owns the graph and must destroy it after inspecting results.
fn step_scaled_sum(graph: u64&, layer: u64, optimizer: u64,
                   input_data: f32[:], rows: i64, cols: i64, scale: f32) -> i32 {
    graph = 0;
    let graph_status = goose_grad::gg_graph_create(graph);
    if graph_status != goose_grad::SUCCESS { return graph_status; }
    var input: u64 = 0;
    var loss: u64 = 0;
    let forward_status = forward_scaled_sum(graph, layer, input_data, rows, cols, scale, input, loss);
    if forward_status != goose_grad::SUCCESS { return forward_status; }
    let backward_status = goose_grad::gg_backward(graph, loss);
    if backward_status != goose_grad::SUCCESS { return backward_status; }
    return goose_train::gt_optimizer_step(optimizer, graph);
}

// Builds a real MSE graph:
//
//   prediction = layer(input)
//   loss       = mse(prediction, target)
//
// Both inputs become constant leaves; the graph owns them. This is the path
// used by the integration test: gradient retrieval -> optimizer_step ->
// fresh forward.
fn mse_loss_graph(graph: u64&, layer: u64, input_data: f32[:], rows: i64, cols: i64,
                  target_data: f32[:], target_rows: i64, target_cols: i64, out_loss: u64&) -> i32 {
    graph = 0;
    out_loss = 0;
    let graph_status = goose_grad::gg_graph_create(graph);
    if graph_status != goose_grad::SUCCESS { return graph_status; }

    var input_tensor: u64 = 0;
    let input_status = tensor2(input_data, rows, cols, input_tensor);
    if input_status != goose_tensor::SUCCESS { return input_status; }
    var input: u64 = 0;
    let input_leaf = goose_grad::gg_leaf(graph, input_tensor, 0, input);
    goose_tensor::ga_tensor_release(input_tensor);
    if input_leaf != goose_grad::SUCCESS { return input_leaf; }

    var target_tensor: u64 = 0;
    let target_status = tensor2(target_data, target_rows, target_cols, target_tensor);
    if target_status != goose_tensor::SUCCESS { return target_status; }
    var target: u64 = 0;
    let target_leaf = goose_grad::gg_leaf(graph, target_tensor, 0, target);
    goose_tensor::ga_tensor_release(target_tensor);
    if target_leaf != goose_grad::SUCCESS { return target_leaf; }

    var prediction: u64 = 0;
    let forward_status = goose_neural::gn_linear_forward(graph, layer, input, prediction);
    if forward_status != goose_neural::SUCCESS { return forward_status; }
    return goose_train::mse(graph, prediction, target, out_loss);
}

// Runs one forward pass on a scalar input and destroys the graph. This is how
// a test proves that a later forward pass sees an updated parameter.
fn forward_scalar(layer: u64, input_value: f32, out_value: f32&) -> i32 {
    out_value = 0.0;
    let data: f32[1] = [input_value];
    var graph: u64 = 0;
    let graph_status = goose_grad::gg_graph_create(graph);
    if graph_status != goose_grad::SUCCESS { return graph_status; }
    var input_tensor: u64 = 0;
    let tensor_status = tensor2(data[..], 1, 1, input_tensor);
    if tensor_status != goose_tensor::SUCCESS { goose_grad::gg_graph_destroy(graph); return tensor_status; }
    var input: u64 = 0;
    let leaf_status = goose_grad::gg_leaf(graph, input_tensor, 0, input);
    goose_tensor::ga_tensor_release(input_tensor);
    if leaf_status != goose_grad::SUCCESS { goose_grad::gg_graph_destroy(graph); return leaf_status; }
    var prediction: u64 = 0;
    let forward_status = goose_neural::gn_linear_forward(graph, layer, input, prediction);
    if forward_status != goose_neural::SUCCESS { goose_grad::gg_graph_destroy(graph); return forward_status; }
    let scalar_status = goose_grad::gg_node_scalar(graph, prediction, out_value);
    goose_grad::gg_graph_destroy(graph);
    return scalar_status;
}

fn close(actual: f32, expected: f64, tolerance: f64) -> bool {
    let difference = actual - expected;
    if difference < 0.0 { return -difference <= tolerance; }
    return difference <= tolerance;
}

fn values_close(actual: f32[:], expected: f32[:], tolerance: f64) -> bool {
    if actual.len != expected.len { return false; }
    for i in actual.len {
        if !close(actual[i], expected[i], tolerance) { return false; }
    }
    return true;
}

fn destroy_layer(layer: u64) -> i32 {
    return goose_neural::gn_linear_destroy(layer);
}

// Destroys a graph and then a layer. Every test creates both; keeping the
// order in one place documents it. Tensor references are owned by each.
fn teardown(graph: u64, layer: u64) -> i32 {
    let graph_status = goose_grad::gg_graph_destroy(graph);
    if graph_status != goose_grad::SUCCESS { return graph_status; }
    return destroy_layer(layer);
}
