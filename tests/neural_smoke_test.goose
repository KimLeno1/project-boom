import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var tensor: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, tensor) == goose_tensor::SUCCESS);
    return tensor;
}

fn copy(tensor: u64, dst: f32[:]) {
    var written: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(tensor, dst, written) == goose_tensor::SUCCESS);
}

fn close(a: f32, b: f32) -> bool {
    let delta = if a > b { a - b } else { b - a };
    return delta < 0.0002;
}

fn main() {
    let shape22: i64[2] = [2, 2];
    let shape12: i64[2] = [1, 2];
    let x_values: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let w_values: f32[4] = [5.0, 6.0, 7.0, 8.0];
    let b_values: f32[2] = [1.0, -1.0];
    var x: u64 = make(x_values[..], shape22[..]);
    var w: u64 = make(w_values[..], shape22[..]);
    var b: u64 = make(b_values[..], shape12[..]);
    var layer: u64 = 0;
    assert(goose_neural::gn_linear_create_from_tensors(w, b, layer) == goose_neural::SUCCESS);

    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var input: u64 = 0;
    var output: u64 = 0;
    assert(goose_grad::gg_leaf(graph, x, 1, input) == goose_grad::SUCCESS);
    assert(goose_neural::gn_linear_forward(graph, layer, input, output) == goose_neural::SUCCESS);
    var output_tensor: u64 = 0;
    assert(goose_grad::gg_node_tensor(graph, output, output_tensor) == goose_grad::SUCCESS);
    var values: f32[4] = [0.0, 0.0, 0.0, 0.0];
    copy(output_tensor, values[..]);
    print("linear output [", values[0], " ", values[1], " / ", values[2], " ", values[3], "]");
    assert(close(values[0], 20.0) && close(values[1], 21.0) && close(values[2], 44.0) && close(values[3], 49.0));

    var loss: u64 = 0;
    assert(goose_grad::gg_sum(graph, output, loss) == goose_grad::SUCCESS);
    assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);
    var dx: u64 = 0; var dw: u64 = 0; var db: u64 = 0;
    assert(goose_grad::gg_node_grad(graph, input, dx) == goose_grad::SUCCESS);
    assert(goose_neural::gn_linear_weight_grad(graph, layer, dw) == goose_neural::SUCCESS);
    assert(goose_neural::gn_linear_bias_grad(graph, layer, db) == goose_neural::SUCCESS);
    var dx_values: f32[4] = [0.0, 0.0, 0.0, 0.0]; var dw_values: f32[4] = [0.0, 0.0, 0.0, 0.0]; var db_values: f32[2] = [0.0, 0.0];
    copy(dx, dx_values[..]); copy(dw, dw_values[..]); copy(db, db_values[..]);
    assert(close(dx_values[0], 11.0) && close(dx_values[1], 15.0) && close(dw_values[0], 4.0) && close(dw_values[2], 6.0) && close(db_values[0], 2.0) && close(db_values[1], 2.0));
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    let activation_values: f32[3] = [-2.0, 0.0, 3.0]; let shape3: i64[2] = [1, 3];
    var activation_input: u64 = make(activation_values[..], shape3[..]);
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var node: u64 = 0; var relu: u64 = 0; var sigmoid: u64 = 0; var tanh_value: u64 = 0;
    assert(goose_grad::gg_leaf(graph, activation_input, 1, node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_relu(graph, node, relu) == goose_grad::SUCCESS);
    assert(goose_grad::gg_sigmoid(graph, node, sigmoid) == goose_grad::SUCCESS);
    assert(goose_grad::gg_tanh(graph, node, tanh_value) == goose_grad::SUCCESS);
    var relu_tensor: u64 = 0; var sigmoid_tensor: u64 = 0; var tanh_tensor: u64 = 0;
    assert(goose_grad::gg_node_tensor(graph, relu, relu_tensor) == goose_grad::SUCCESS); assert(goose_grad::gg_node_tensor(graph, sigmoid, sigmoid_tensor) == goose_grad::SUCCESS); assert(goose_grad::gg_node_tensor(graph, tanh_value, tanh_tensor) == goose_grad::SUCCESS);
    var relu_values: f32[3] = [0.0, 0.0, 0.0]; var sigmoid_values: f32[3] = [0.0, 0.0, 0.0]; var tanh_values: f32[3] = [0.0, 0.0, 0.0];
    copy(relu_tensor, relu_values[..]); copy(sigmoid_tensor, sigmoid_values[..]); copy(tanh_tensor, tanh_values[..]);
    assert(relu_values[0] == 0.0 && relu_values[1] == 0.0 && relu_values[2] == 3.0); assert(close(sigmoid_values[1], 0.5) && close(tanh_values[1], 0.0));
    var activation_loss: u64 = 0; assert(goose_grad::gg_sum(graph, sigmoid, activation_loss) == goose_grad::SUCCESS); assert(goose_grad::gg_backward(graph, activation_loss) == goose_grad::SUCCESS);
    var sigmoid_grad: u64 = 0; assert(goose_grad::gg_node_grad(graph, node, sigmoid_grad) == goose_grad::SUCCESS); var gradient_values: f32[3] = [0.0, 0.0, 0.0]; copy(sigmoid_grad, gradient_values[..]); assert(close(gradient_values[1], 0.25));
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    let logits: f32[3] = [1.0, 2.0, 3.0]; var logits_tensor: u64 = make(logits[..], shape3[..]);
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS); var logits_node: u64 = 0; var softmax: u64 = 0; assert(goose_grad::gg_leaf(graph, logits_tensor, 1, logits_node) == goose_grad::SUCCESS); assert(goose_grad::gg_softmax_last(graph, logits_node, softmax) == goose_grad::SUCCESS);
    var softmax_tensor: u64 = 0; assert(goose_grad::gg_node_tensor(graph, softmax, softmax_tensor) == goose_grad::SUCCESS); var probabilities: f32[3] = [0.0, 0.0, 0.0]; copy(softmax_tensor, probabilities[..]); print("softmax [", probabilities[0], " ", probabilities[1], " ", probabilities[2], "]"); assert(close(probabilities[0], 0.09003057) && close(probabilities[1], 0.24472847) && close(probabilities[2], 0.66524096)); assert(close(probabilities[0] + probabilities[1] + probabilities[2], 1.0));
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);

    assert(goose_neural::gn_linear_destroy(layer) == goose_neural::SUCCESS);
    assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(w) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(b) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(activation_input) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(logits_tensor) == goose_tensor::SUCCESS);
    var live_tensors: u64 = 1; var bytes: u64 = 1; assert(goose_tensor::ga_tensor_live_stats(live_tensors, bytes) == goose_tensor::SUCCESS); print("live tensors=", live_tensors, " bytes=", bytes); assert(live_tensors == 0 && bytes == 0);
    print("NEURAL SMOKE TEST PASSED");
}
