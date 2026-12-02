import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";

fn tensor(data: const f32[:], shape: const i64[:]) -> u64 {
    var value: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, value) == goose_tensor::SUCCESS);
    return value;
}

fn linear_loss(weight_value: f32) -> f32 {
    let shape11: i64[2] = [1, 1];
    let x_data: f32[1] = [2.0]; let bias_data: f32[1] = [0.0]; let weight_data: f32[1] = [weight_value];
    var x: u64 = tensor(x_data[..], shape11[..]); var weight: u64 = tensor(weight_data[..], shape11[..]); var bias: u64 = tensor(bias_data[..], shape11[..]);
    var layer: u64 = 0; var graph: u64 = 0; var input: u64 = 0; var output: u64 = 0; var loss: u64 = 0; var loss_tensor: u64 = 0;
    assert(goose_neural::gn_linear_create_from_tensors(weight, bias, layer) == goose_neural::SUCCESS); assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS); assert(goose_grad::gg_leaf(graph, x, 0, input) == goose_grad::SUCCESS); assert(goose_neural::gn_linear_forward(graph, layer, input, output) == goose_neural::SUCCESS); assert(goose_grad::gg_sum(graph, output, loss) == goose_grad::SUCCESS); assert(goose_grad::gg_node_tensor(graph, loss, loss_tensor) == goose_grad::SUCCESS);
    var output_value: f32[1] = [0.0]; var written: u64 = 0; assert(goose_tensor::ga_tensor_copy_f32(loss_tensor, output_value[..], written) == goose_tensor::SUCCESS);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS); assert(goose_neural::gn_linear_destroy(layer) == goose_neural::SUCCESS); assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(weight) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(bias) == goose_tensor::SUCCESS);
    return output_value[0];
}

fn main() {
    let shape11: i64[2] = [1, 1]; let x_data: f32[1] = [2.0]; let weight_data: f32[1] = [1.0]; let bias_data: f32[1] = [0.0];
    var x: u64 = tensor(x_data[..], shape11[..]); var weight: u64 = tensor(weight_data[..], shape11[..]); var bias: u64 = tensor(bias_data[..], shape11[..]);
    var layer: u64 = 0; var graph: u64 = 0; var input: u64 = 0; var output: u64 = 0; var loss: u64 = 0; var gradient: u64 = 0;
    assert(goose_neural::gn_linear_create_from_tensors(weight, bias, layer) == goose_neural::SUCCESS); assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS); assert(goose_grad::gg_leaf(graph, x, 0, input) == goose_grad::SUCCESS); assert(goose_neural::gn_linear_forward(graph, layer, input, output) == goose_neural::SUCCESS); assert(goose_grad::gg_sum(graph, output, loss) == goose_grad::SUCCESS); assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS); assert(goose_neural::gn_linear_weight_grad(graph, layer, gradient) == goose_neural::SUCCESS);
    var analytic_data: f32[1] = [0.0]; var written: u64 = 0; assert(goose_tensor::ga_tensor_copy_f32(gradient, analytic_data[..], written) == goose_tensor::SUCCESS);
    let epsilon: f32 = 0.001; let numerical = (linear_loss(1.0 + epsilon) - linear_loss(1.0 - epsilon)) / (2.0 * epsilon); let difference = if analytic_data[0] > numerical { analytic_data[0] - numerical } else { numerical - analytic_data[0] };
    print("linear dW analytical=", analytic_data[0], " numerical=", numerical); assert(difference < 0.002);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS); assert(goose_neural::gn_linear_destroy(layer) == goose_neural::SUCCESS); assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(weight) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(bias) == goose_tensor::SUCCESS);
    var live: u64 = 1; var bytes: u64 = 1; assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS); assert(live == 0 && bytes == 0); print("NEURAL GRADIENT TEST PASSED");
}
