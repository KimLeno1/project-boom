// GooseTrain — resource stress.
//
// Thousands of build/forward/backward/destroy cycles for each loss. After
// every cycle the number of live tensors and bytes must be exactly what the
// test itself holds, so a single leaked intermediate fails immediately rather
// than only in the final total. Graph and node counters must return to zero
// once every graph is destroyed.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_neural from "../libraries/goose-neural";
import goose_train from "../libraries/goose-train";

const MSE_CYCLES: i64 = 2000;
const BCE_CYCLES: i64 = 500;
const CCE_CYCLES: i64 = 500;
const NEURAL_CYCLES: i64 = 100;

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var result: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, result) == goose_tensor::SUCCESS);
    return result;
}

fn release(tensor: u64) {
    assert(goose_tensor::ga_tensor_release(tensor) == goose_tensor::SUCCESS);
}

// Live tensor count and bytes must equal the values the test is holding.
fn assert_live(expected_live: u64, expected_bytes: u64) {
    var live: u64 = 0;
    var bytes: u64 = 0;
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(live == expected_live && bytes == expected_bytes);
}

fn mse_cycle(data_tensor: u64, target_tensor: u64) {
    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var data_node: u64 = 0;
    var target_node: u64 = 0;
    var loss: u64 = 0;
    assert(goose_grad::gg_leaf(graph, data_tensor, 1, data_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
    assert(goose_train::mse(graph, data_node, target_node, loss) == goose_train::SUCCESS);
    assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);
    var gradient: u64 = 0;
    assert(goose_grad::gg_node_grad(graph, data_node, gradient) == goose_grad::SUCCESS);
    assert(gradient != 0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
}

fn bce_cycle(logits_tensor: u64, target_tensor: u64) {
    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var logits_node: u64 = 0;
    var target_node: u64 = 0;
    var loss: u64 = 0;
    assert(goose_grad::gg_leaf(graph, logits_tensor, 1, logits_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
    assert(goose_train::binary_cross_entropy_with_logits(graph, logits_node, target_node, loss) == goose_train::SUCCESS);
    assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);
    var gradient: u64 = 0;
    assert(goose_grad::gg_node_grad(graph, logits_node, gradient) == goose_grad::SUCCESS);
    assert(gradient != 0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
}

fn cce_cycle(logits_tensor: u64, target_tensor: u64) {
    var graph: u64 = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    var logits_node: u64 = 0;
    var target_node: u64 = 0;
    var loss: u64 = 0;
    assert(goose_grad::gg_leaf(graph, logits_tensor, 1, logits_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
    assert(goose_train::categorical_cross_entropy_with_logits(graph, logits_node, target_node, loss) == goose_train::SUCCESS);
    assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);
    var gradient: u64 = 0;
    assert(goose_grad::gg_node_grad(graph, logits_node, gradient) == goose_grad::SUCCESS);
    assert(gradient != 0);
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
}

fn main() {
    let shape22: i64[2] = [2, 2];
    let shape44: i64[2] = [4, 4];
    let shape12: i64[2] = [1, 2];
    let shape21: i64[2] = [2, 1];
    let shape11: i64[2] = [1, 1];

    // MSE: 2x2 prediction and target.
    let mse_data: f32[4] = [1.0, -2.0, 3.0, 0.5];
    let mse_target: f32[4] = [0.0, 1.0, -1.0, 2.0];
    var mse_data_tensor = make(mse_data[..], shape22[..]);
    var mse_target_tensor = make(mse_target[..], shape22[..]);
    let mse_bytes: u64 = 32;

    for cycle in MSE_CYCLES {
        mse_cycle(mse_data_tensor, mse_target_tensor);
        assert_live(2, mse_bytes);
        if cycle % 500 == 0 { print("mse cycle ", cycle); }
    }
    release(mse_data_tensor);
    release(mse_target_tensor);
    assert_live(0, 0);

    // BCE and CCE: 4x4 tables. Targets are 0/1 for both.
    let binary_targets: f32[16] = [1.0, 0.0, 1.0, 0.0,
                                   0.0, 1.0, 0.0, 1.0,
                                   1.0, 1.0, 0.0, 0.0,
                                   0.0, 0.0, 1.0, 1.0];
    let class_targets: f32[16] = [1.0, 0.0, 0.0, 0.0,
                                  0.0, 1.0, 0.0, 0.0,
                                  0.0, 0.0, 1.0, 0.0,
                                  0.0, 0.0, 0.0, 1.0];
    let logits: f32[16] = [0.5, -0.5, 1.0, -1.0,
                           1.5, 0.0, -0.5, 0.5,
                           -1.0, 1.0, 0.0, 0.5,
                           0.25, -0.25, 2.0, -2.0];
    var logits_tensor = make(logits[..], shape44[..]);
    var binary_tensor = make(binary_targets[..], shape44[..]);
    var class_tensor = make(class_targets[..], shape44[..]);
    let table_bytes: u64 = 192;

    for cycle in BCE_CYCLES {
        bce_cycle(logits_tensor, binary_tensor);
        assert_live(3, table_bytes);
        if cycle % 250 == 0 { print("bce cycle ", cycle); }
        cce_cycle(logits_tensor, class_tensor);
        assert_live(3, table_bytes);
        if cycle % 250 == 0 { print("cce cycle ", cycle); }
    }
    release(logits_tensor);
    release(binary_tensor);
    release(class_tensor);
    assert_live(0, 0);

    // Neural composition: a linear layer feeding each loss every cycle.
    let x_values: f32[2] = [1.0, -1.0];
    let w_values: f32[2] = [0.5, -0.5];
    let b_values: f32[1] = [0.0];
    let target_values: f32[1] = [1.0];
    var x_tensor = make(x_values[..], shape12[..]);
    var w_tensor = make(w_values[..], shape21[..]);
    var b_tensor = make(b_values[..], shape11[..]);
    var target_tensor = make(target_values[..], shape11[..]);
    var layer: u64 = 0;
    assert(goose_neural::gn_linear_create_from_tensors(w_tensor, b_tensor, layer) == goose_neural::SUCCESS);

    for cycle in NEURAL_CYCLES {
        var graph: u64 = 0;
        assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
        var x_node: u64 = 0;
        var target_node: u64 = 0;
        var output: u64 = 0;
        var loss: u64 = 0;
        assert(goose_grad::gg_leaf(graph, x_tensor, 0, x_node) == goose_grad::SUCCESS);
        assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
        assert(goose_neural::gn_linear_forward(graph, layer, x_node, output) == goose_neural::SUCCESS);
        assert(goose_train::mse(graph, output, target_node, loss) == goose_train::SUCCESS);
        assert(goose_grad::gg_backward(graph, loss) == goose_grad::SUCCESS);
        var weight_grad: u64 = 0;
        assert(goose_neural::gn_linear_weight_grad(graph, layer, weight_grad) == goose_neural::SUCCESS);
        assert(weight_grad != 0);
        assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
        assert_live(4, 24);
    }
    print("neural cycles: ", NEURAL_CYCLES);

    assert(goose_neural::gn_linear_destroy(layer) == goose_neural::SUCCESS);
    release(x_tensor);
    release(w_tensor);
    release(b_tensor);
    release(target_tensor);

    var live: u64 = 1;
    var bytes: u64 = 1;
    var graphs: u64 = 1;
    var nodes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(goose_grad::gg_graph_live_stats(graphs, nodes) == goose_grad::SUCCESS);
    print("final live tensors=", live, " bytes=", bytes, " graphs=", graphs, " nodes=", nodes);
    assert(live == 0 && bytes == 0 && graphs == 0 && nodes == 0);
    print("LOSS STRESS TEST PASSED");
}
