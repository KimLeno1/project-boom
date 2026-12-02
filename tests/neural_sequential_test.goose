import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";

fn main() {
    let shape12: i64[2] = [1, 2]; let data: f32[2] = [1.0, -1.0];
    var input_tensor: u64 = 0; assert(goose_tensor::ga_tensor_create_f32(data[..], shape12[..], goose_tensor::DEVICE_CPU, input_tensor) == goose_tensor::SUCCESS);
    var first: u64 = 0; var second: u64 = 0; assert(goose_neural::gn_linear_create(2, 2, goose_neural::INIT_ZERO, 1, first) == goose_neural::SUCCESS); assert(goose_neural::gn_linear_create(2, 2, goose_neural::INIT_ZERO, 2, second) == goose_neural::SUCCESS);
    var model: u64 = 0; assert(goose_neural::gn_sequential_create(model) == goose_neural::SUCCESS); assert(goose_neural::gn_sequential_add_linear(model, first) == goose_neural::SUCCESS); assert(goose_neural::gn_sequential_add_relu(model) == goose_neural::SUCCESS); assert(goose_neural::gn_sequential_add_linear(model, second) == goose_neural::SUCCESS); assert(goose_neural::gn_sequential_add_softmax(model) == goose_neural::SUCCESS);
    var graph: u64 = 0; var input: u64 = 0; var output: u64 = 0; assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS); assert(goose_grad::gg_leaf(graph, input_tensor, 1, input) == goose_grad::SUCCESS); assert(goose_neural::gn_sequential_forward(graph, model, input, output) == goose_neural::SUCCESS);
    var result_tensor: u64 = 0; assert(goose_grad::gg_node_tensor(graph, output, result_tensor) == goose_grad::SUCCESS); var result: f32[2] = [0.0, 0.0]; var written: u64 = 0; assert(goose_tensor::ga_tensor_copy_f32(result_tensor, result[..], written) == goose_tensor::SUCCESS); print("sequential softmax [", result[0], " ", result[1], "]"); assert(result[0] == 0.5 && result[1] == 0.5);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS); assert(goose_neural::gn_sequential_destroy(model) == goose_neural::SUCCESS); assert(goose_neural::gn_linear_destroy(first) == goose_neural::SUCCESS); assert(goose_neural::gn_linear_destroy(second) == goose_neural::SUCCESS); assert(goose_tensor::ga_tensor_release(input_tensor) == goose_tensor::SUCCESS);
    var live: u64 = 1; var bytes: u64 = 1; assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS); assert(live == 0 && bytes == 0); print("NEURAL SEQUENTIAL TEST PASSED");
}
