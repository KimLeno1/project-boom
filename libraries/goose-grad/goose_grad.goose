// GooseGrad 0.2.0 — the Goose-facing API.
//
// A reverse-mode autodiff engine over GooseTensor. This file declares the
// interface only; graph storage, traversal and ownership live in the native
// core, and all arithmetic is GooseTensor's.
//
// The two cross-entropy losses are fused graph nodes: their numerically stable
// form needs exp/log, which GooseTensor does not expose, so the native core
// computes the scalar and the analytic gradient in one operation that still
// participates in the ordinary reverse traversal.
//
// Typical use:
//
//   var g: u64 = 0;
//   gg_graph_create(g);
//   var x: u64 = 0;                       // a GooseTensor handle
//   gg_leaf(g, x, 1, leaf);               // tracked
//   gg_mul(g, leaf, leaf, y);             // x * x
//   gg_sum(g, y, loss);
//   gg_backward(g, loss);
//   gg_node_grad(g, leaf, grad);          // borrowed handle
//   gg_graph_destroy(g);                  // releases everything the graph held
//
// The graph takes its own reference to every tensor it is given, so a caller
// may release its handle immediately after gg_leaf without freeing the data.

namespace goose_grad;

import goose_tensor from "../goose-tensor";

// ---- status codes (must match enum gg_status in the C header) -----------

const SUCCESS: i32 = 0;
const INVALID_ARGUMENT: i32 = 1;
const OUT_OF_MEMORY: i32 = 2;
const INTERNAL_ERROR: i32 = 3;
const INVALID_HANDLE: i32 = 4;
const SHAPE_MISMATCH: i32 = 5;
const UNSUPPORTED: i32 = 6;
const NOT_SCALAR: i32 = 7;
const NO_GRADIENT: i32 = 8;

// Graph and node are opaque tokens, never pointers.
type Graph = u64;
type Node = u64;

// ---- identity -----------------------------------------------------------

extern fn gg_abi_version(out_major: u32&, out_minor: u32&) -> i32;

// ---- graph lifetime -----------------------------------------------------

extern fn gg_graph_create(out_graph: u64&) -> i32;
extern fn gg_graph_destroy(g: u64) -> i32;
extern fn gg_graph_node_count(g: u64, out_count: u64&) -> i32;
extern fn gg_graph_live_stats(out_graphs: u64&, out_nodes: u64&) -> i32;

// ---- values -------------------------------------------------------------

// Wraps a GooseTensor handle. requires_grad: 1 tracked, 0 constant.
extern fn gg_leaf(g: u64, tensor: u64, requires_grad: i32, out_node: u64&) -> i32;

extern fn gg_add(g: u64, a: u64, b: u64, out_node: u64&) -> i32;
extern fn gg_sub(g: u64, a: u64, b: u64, out_node: u64&) -> i32;
extern fn gg_mul(g: u64, a: u64, b: u64, out_node: u64&) -> i32;
extern fn gg_add_row_bias(g: u64, a: u64, bias: u64, out_node: u64&) -> i32;
extern fn gg_mul_scalar(g: u64, a: u64, scalar: f32, out_node: u64&) -> i32;
extern fn gg_matmul(g: u64, a: u64, b: u64, out_node: u64&) -> i32;
extern fn gg_transpose(g: u64, a: u64, out_node: u64&) -> i32;
extern fn gg_sum(g: u64, a: u64, out_node: u64&) -> i32;
extern fn gg_mean(g: u64, a: u64, out_node: u64&) -> i32;
extern fn gg_relu(g: u64, a: u64, out_node: u64&) -> i32;
extern fn gg_sigmoid(g: u64, a: u64, out_node: u64&) -> i32;
extern fn gg_tanh(g: u64, a: u64, out_node: u64&) -> i32;
extern fn gg_softmax_last(g: u64, a: u64, out_node: u64&) -> i32;

// ---- fused losses (mean reduction over all elements) --------------------
//
// Both take raw logits and a target of the same rank-2 shape. The target is a
// constant: it never receives a gradient. The result is a 1-element node that
// gg_backward accepts directly.
extern fn gg_bce_with_logits(g: u64, logits: u64, target: u64, out_node: u64&) -> i32;
extern fn gg_cce_with_logits(g: u64, logits: u64, target: u64, out_node: u64&) -> i32;

// ---- differentiation ----------------------------------------------------

extern fn gg_backward(g: u64, loss: u64) -> i32;
extern fn gg_zero_grad(g: u64) -> i32;

// ---- inspection (handles are borrowed; do not release them) -------------

extern fn gg_node_tensor(g: u64, node: u64, out_tensor: u64&) -> i32;
extern fn gg_node_grad(g: u64, node: u64, out_grad: u64&) -> i32;
extern fn gg_node_requires_grad(g: u64, node: u64, out_requires_grad: i32&) -> i32;

// Value of a node holding exactly one element; NOT_SCALAR otherwise.
extern fn gg_node_scalar(g: u64, node: u64, out_value: f32&) -> i32;
