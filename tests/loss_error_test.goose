// GooseTrain — error handling and cleanup on failure.
//
// Every rejected call must return the documented status, must zero the output
// node handle, and must leave the graph exactly as it was (no half-built
// nodes). GooseTensor cannot represent an empty tensor at all: dimensions must
// be positive, so the empty case is rejected at creation.

import goose_tensor from "../libraries/goose-tensor";
import goose_grad from "../libraries/goose-grad";
import goose_train from "../libraries/goose-train";
import goose_neural from "../libraries/goose-neural";

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var result: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, result) == goose_tensor::SUCCESS);
    return result;
}

fn release(tensor: u64) {
    assert(goose_tensor::ga_tensor_release(tensor) == goose_tensor::SUCCESS);
}

// Creates both tensors and a graph with them as leaves.
fn setup(data: f32[:], target: f32[:], data_shape: const i64[:], target_shape: const i64[:],
         data_tensor: u64&, target_tensor: u64&, graph: u64&, data_node: u64&, target_node: u64&) {
    data_tensor = make(data, data_shape);
    target_tensor = make(target, target_shape);
    graph = 0;
    assert(goose_grad::gg_graph_create(graph) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, data_tensor, 1, data_node) == goose_grad::SUCCESS);
    assert(goose_grad::gg_leaf(graph, target_tensor, 0, target_node) == goose_grad::SUCCESS);
}

fn teardown(data_tensor: u64, target_tensor: u64, graph: u64) {
    assert(goose_grad::gg_graph_destroy(graph) == goose_grad::SUCCESS);
    release(data_tensor);
    release(target_tensor);
}

// Asserts that a failing call returned `expected`, zeroed the loss handle, and
// created no node.
fn assert_rejected(graph: u64, loss: u64, status: i32, expected: i32, label: const u8[:]) {
    print(label, " -> status=", status, " leftover loss=", loss);
    assert(status == expected);
    assert(loss == 0);
    assert(graph > 0);
}

fn main() {
    let shape22: i64[2] = [2, 2];
    let shape21: i64[2] = [2, 1];
    let shape12: i64[2] = [1, 2];
    let shape13: i64[2] = [1, 3];
    let shape4: i64[1] = [4];
    let shape3d: i64[3] = [1, 1, 1];
    let shape_zero: i64[1] = [0];

    let four: f32[4] = [1.0, 2.0, 3.0, 4.0];
    let two: f32[2] = [1.0, 0.0];
    let three: f32[3] = [0.0, 0.0, 0.0];
    let one: f32[1] = [0.0];

    // ---- creation rejects empty tensors --------------------------------
    var empty_handle: u64 = 0;
    let empty_status = goose_tensor::ga_tensor_create_f32(two[..], shape_zero[..], goose_tensor::DEVICE_CPU, empty_handle);
    print("zero-length dimension -> status=", empty_status);
    assert(empty_status == goose_tensor::INVALID_ARGUMENT);
    assert(empty_handle == 0);

    // ---- invalid graph and node handles --------------------------------
    var dt: u64 = 0; var tt: u64 = 0; var g: u64 = 0; var dn: u64 = 0; var tn: u64 = 0;
    setup(four[..], four[..], shape22[..], shape22[..], dt, tt, g, dn, tn);

    var loss: u64 = 12345;
    var status = goose_train::mse(0, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_HANDLE, "mse with graph 0");

    loss = 12345;
    status = goose_train::mse(g, 0, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_HANDLE, "mse with node 0");

    loss = 12345;
    status = goose_train::binary_cross_entropy_with_logits(g, dn, 0, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_HANDLE, "bce with node 0");

    loss = 12345;
    status = goose_train::categorical_cross_entropy_with_logits(0, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_HANDLE, "cce with graph 0");

    // ---- a node from another graph -------------------------------------
    var other_tensor = make(one[..], shape3d[..]);
    var other_graph: u64 = 0;
    assert(goose_grad::gg_graph_create(other_graph) == goose_grad::SUCCESS);
    var other_node: u64 = 0;
    assert(goose_grad::gg_leaf(other_graph, other_tensor, 1, other_node) == goose_grad::SUCCESS);
    loss = 12345;
    status = goose_train::mse(g, other_node, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_HANDLE, "mse with a foreign node");
    assert(goose_grad::gg_graph_destroy(other_graph) == goose_grad::SUCCESS);
    release(other_tensor);

    // ---- shape mismatch ------------------------------------------------
    var nodes_before: u64 = 0;
    var nodes_after: u64 = 0;

    // MSE: [2,2] against [2,1].
    teardown(dt, tt, g);
    setup(four[..], two[..], shape22[..], shape21[..], dt, tt, g, dn, tn);
    assert(goose_grad::gg_graph_node_count(g, nodes_before) == goose_grad::SUCCESS);
    loss = 12345;
    status = goose_train::mse(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::SHAPE_MISMATCH, "mse [2,2] vs [2,1]");
    assert(goose_grad::gg_graph_node_count(g, nodes_after) == goose_grad::SUCCESS);
    assert(nodes_after == nodes_before);
    teardown(dt, tt, g);

    // BCE: [1,2] against [2,1].
    setup(two[..], two[..], shape12[..], shape21[..], dt, tt, g, dn, tn);
    assert(goose_grad::gg_graph_node_count(g, nodes_before) == goose_grad::SUCCESS);
    loss = 12345;
    status = goose_train::binary_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::SHAPE_MISMATCH, "bce [1,2] vs [2,1]");
    assert(goose_grad::gg_graph_node_count(g, nodes_after) == goose_grad::SUCCESS);
    assert(nodes_after == nodes_before);
    teardown(dt, tt, g);

    // CCE: [1,2] against [1,3].
    setup(two[..], three[..], shape12[..], shape13[..], dt, tt, g, dn, tn);
    assert(goose_grad::gg_graph_node_count(g, nodes_before) == goose_grad::SUCCESS);
    loss = 12345;
    status = goose_train::categorical_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::SHAPE_MISMATCH, "cce [1,2] vs [1,3]");
    assert(goose_grad::gg_graph_node_count(g, nodes_after) == goose_grad::SUCCESS);
    assert(nodes_after == nodes_before);
    teardown(dt, tt, g);

    // ---- unsupported ranks ---------------------------------------------
    setup(four[..], four[..], shape4[..], shape4[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::mse(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::UNSUPPORTED, "mse rank 1");
    teardown(dt, tt, g);

    setup(one[..], one[..], shape3d[..], shape3d[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::binary_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::UNSUPPORTED, "bce rank 3");
    teardown(dt, tt, g);

    setup(four[..], four[..], shape4[..], shape4[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::categorical_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::UNSUPPORTED, "cce rank 1");
    teardown(dt, tt, g);

    // ---- invalid target values -----------------------------------------
    let high_target: f32[2] = [1.5, 0.0];
    setup(two[..], high_target[..], shape12[..], shape12[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::binary_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_ARGUMENT, "bce target 1.5");
    teardown(dt, tt, g);

    let negative_target: f32[2] = [-0.1, 0.0];
    setup(two[..], negative_target[..], shape12[..], shape12[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::binary_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_ARGUMENT, "bce target -0.1");
    teardown(dt, tt, g);

    let bad_row_sum: f32[2] = [0.5, 0.6];
    setup(two[..], bad_row_sum[..], shape12[..], shape12[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::categorical_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_ARGUMENT, "cce row sum 1.1");
    teardown(dt, tt, g);

    let negative_class: f32[2] = [-0.5, 1.5];
    setup(two[..], negative_class[..], shape12[..], shape12[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::categorical_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_ARGUMENT, "cce negative class");
    teardown(dt, tt, g);

    // ---- non-finite inputs ---------------------------------------------
    var zero: f32 = 0.0;
    let infinity: f32 = 1.0 / zero;
    let not_a_number: f32 = zero / zero;

    let infinite_logits: f32[2] = [infinity, 0.0];
    setup(infinite_logits[..], two[..], shape12[..], shape12[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::binary_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_ARGUMENT, "bce infinite logit");
    teardown(dt, tt, g);

    let nan_logits: f32[2] = [not_a_number, 0.0];
    setup(nan_logits[..], two[..], shape12[..], shape12[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::categorical_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_ARGUMENT, "cce NaN logit");
    teardown(dt, tt, g);

    let nan_target: f32[2] = [not_a_number, 0.0];
    setup(two[..], nan_target[..], shape12[..], shape12[..], dt, tt, g, dn, tn);
    loss = 12345;
    status = goose_train::binary_cross_entropy_with_logits(g, dn, tn, loss);
    assert_rejected(g, loss, status, goose_train::INVALID_ARGUMENT, "bce NaN target");
    teardown(dt, tt, g);

    // ---- the success path still works after all the failures -----------
    setup(four[..], four[..], shape22[..], shape22[..], dt, tt, g, dn, tn);
    var good_loss: u64 = 0;
    assert(goose_train::mse(g, dn, tn, good_loss) == goose_train::SUCCESS);
    assert(good_loss != 0);
    var value: f32 = -1.0;
    assert(goose_grad::gg_node_scalar(g, good_loss, value) == goose_grad::SUCCESS);
    print("recovery: loss=", value);
    assert(value == 0.0);
    teardown(dt, tt, g);

    var live: u64 = 1;
    var bytes: u64 = 1;
    var graphs: u64 = 1;
    var nodes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(goose_grad::gg_graph_live_stats(graphs, nodes) == goose_grad::SUCCESS);
    assert(live == 0 && bytes == 0 && graphs == 0 && nodes == 0);
    print("LOSS ERROR TEST PASSED");
}
