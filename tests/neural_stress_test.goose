// GooseNeural lifecycle stress test. A layer owns persistent parameters while
// each forward/backward pass owns only a short-lived GooseGrad graph.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";

fn main() {
    let input_data: f32[2] = [1.0, 2.0];
    let input_shape: i64[2] = [1, 2];
    let cycles: i64 = 2000;

    for cycle in cycles {
        var input_tensor: u64 = 0;
        var layer: u64 = 0;
        var graph: u64 = 0;
        var input_node: u64 = 0;
        var output_node: u64 = 0;
        var loss_node: u64 = 0;
        var weight_gradient: u64 = 0;

        assert(goose_tensor::ga_tensor_create_f32(input_data[..], input_shape[..], goose_tensor::DEVICE_CPU, input_tensor) == goose_tensor::SUCCESS);
        assert(goose_neural::gn_linear_create(2, 1, goose_neural::INIT_XAVIER_UNIFORM, cycle as u64 + 1, layer) == goose_neural::SUCCESS);
        assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
        assert(goose_grad::gg_leaf(graph, input_tensor, 1, input_node) == goose_grad::SUCCESS);
        assert(goose_neural::gn_linear_forward(graph, layer, input_node, output_node) == goose_neural::SUCCESS);
        assert(goose_grad::gg_sum(graph, output_node, loss_node) == goose_grad::SUCCESS);
        assert(goose_grad::gg_backward(graph, loss_node) == goose_grad::SUCCESS);
        assert(goose_neural::gn_linear_weight_grad(graph, layer, weight_gradient) == goose_neural::SUCCESS);
        assert(weight_gradient != 0);

        // Graph destruction must leave the layer's two parameter tensors alive.
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
        var weight: u64 = 0;
        assert(goose_neural::gn_linear_weight(layer, weight) == goose_neural::SUCCESS);
        var references: u64 = 0;
        assert(goose_tensor::ga_tensor_ref_count(weight, references) == goose_tensor::SUCCESS);
        assert(references == 1);

        assert(goose_neural::gn_linear_destroy(layer) == goose_neural::SUCCESS);
        assert(goose_tensor::ga_tensor_release(input_tensor) == goose_tensor::SUCCESS);
    }

    var tensors: u64 = 1;
    var bytes: u64 = 1;
    var graphs: u64 = 1;
    var nodes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(tensors, bytes) == goose_tensor::SUCCESS);
    assert(goose_grad::gg_graph_live_stats(graphs, nodes) == goose_grad::SUCCESS);
    print("after ", cycles, " cycles: tensors=", tensors, " bytes=", bytes, " graphs=", graphs, " nodes=", nodes);
    assert(tensors == 0 && bytes == 0 && graphs == 0 && nodes == 0);
    print("NEURAL STRESS TEST PASSED");
}
