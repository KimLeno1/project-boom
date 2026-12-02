namespace goose_neural;

import goose_tensor from "../goose-tensor";
import goose_grad from "../goose-grad";

const SUCCESS: i32 = 0;
const INVALID_ARGUMENT: i32 = 1;
const OUT_OF_MEMORY: i32 = 2;
const INVALID_HANDLE: i32 = 3;
const SHAPE_MISMATCH: i32 = 4;
const BACKEND_ERROR: i32 = 5;
const FROZEN: i32 = 6;

const INIT_ZERO: i32 = 0;
const INIT_XAVIER_UNIFORM: i32 = 1;
const INIT_HE_UNIFORM: i32 = 2;

const ROLE_WEIGHT: i32 = 0;
const ROLE_BIAS: i32 = 1;

type Linear = u64;
type Sequential = u64;

// A stable, tagged identity for one layer-owned parameter. It is not a tensor
// handle: 0x474E in the top 16 bits, then layer id << 1 | role. Layer ids are
// never reused, so a destroyed layer's identity never resolves to a new layer.
type Parameter = u64;

extern fn gn_linear_create(input_features: i64, output_features: i64, initializer: i32, seed: u64, out_layer: u64&) -> i32;
extern fn gn_linear_create_from_tensors(weight: u64, bias: u64, out_layer: u64&) -> i32;
extern fn gn_linear_destroy(layer: u64) -> i32;
extern fn gn_linear_set_trainable(layer: u64, trainable: i32) -> i32;
extern fn gn_linear_weight(layer: u64, out_tensor: u64&) -> i32;
extern fn gn_linear_bias(layer: u64, out_tensor: u64&) -> i32;
extern fn gn_linear_forward(graph: u64, layer: u64, input: u64, out_node: u64&) -> i32;
extern fn gn_linear_weight_grad(graph: u64, layer: u64, out_tensor: u64&) -> i32;
extern fn gn_linear_bias_grad(graph: u64, layer: u64, out_tensor: u64&) -> i32;

// ---- parameter identity -------------------------------------------------
//
// The returned parameter value is the layer-owned tensor, borrowed. Do not
// release it. The identity is what an optimizer should key persistent state
// on; it cannot be confused with a tensor handle from another registry.

extern fn gn_linear_parameter(layer: u64, role: i32, out_parameter: u64&) -> i32;
extern fn gn_parameter_layer(parameter: u64, out_layer: u64&) -> i32;
extern fn gn_parameter_role(parameter: u64, out_role: i32&) -> i32;
extern fn gn_parameter_value(parameter: u64, out_tensor: u64&) -> i32;
extern fn gn_parameter_trainable(parameter: u64, out_trainable: i32&) -> i32;

extern fn gn_sequential_create(out_model: u64&) -> i32;
extern fn gn_sequential_destroy(model: u64) -> i32;
extern fn gn_sequential_add_linear(model: u64, layer: u64) -> i32;
extern fn gn_sequential_add_relu(model: u64) -> i32;
extern fn gn_sequential_add_sigmoid(model: u64) -> i32;
extern fn gn_sequential_add_tanh(model: u64) -> i32;
extern fn gn_sequential_add_softmax(model: u64) -> i32;
extern fn gn_sequential_linear_count(model: u64, out_count: u64&) -> i32;
extern fn gn_sequential_linear_at(model: u64, index: u64, out_layer: u64&) -> i32;
extern fn gn_sequential_forward(graph: u64, model: u64, input: u64, out_node: u64&) -> i32;
