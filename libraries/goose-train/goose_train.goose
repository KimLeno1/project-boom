// GooseTrain 0.2.0 — losses and optimizers.
//
// Losses (pure Goose, three scalar nodes over GooseGrad):
//
//   mse(prediction, target)                     mean((prediction - target)^2)
//   binary_cross_entropy_with_logits(logits, y) mean of the stable BCE form
//   categorical_cross_entropy_with_logits(z, y) mean of the stable CCE form
//
// Optimizers (native state, persistent across graphs):
//
//   sgd_create       p <- p - lr * g
//   momentum_create  v <- m*v + g;  p <- p - lr * v
//   adam_create      Adam with first/second moments and bias correction
//
// Every loss returns a GooseGrad node holding one element, so the result goes
// straight into gg_backward and receives the graph's ordinary analytic
// gradient. There is no hand-written gradient in this package: MSE is composed
// from differentiable GooseGrad operations, and the two cross-entropies use
// GooseGrad's fused, stable nodes.
//
// The loss half is pure Goose. The optimizer half has a native sidecar
// (native/goose_train_optimizers.c) because its state must outlive graphs and
// a whole step must be validated before any parameter is written. That sidecar
// owns optimizer records and moment tensors; GooseNeural keeps ownership of
// the parameters themselves. See GOOSETRAIN_OPTIMIZERS.md.
//
// Ownership: a returned loss node is owned by the graph, like any other node.
// The caller's tensor handles are only borrowed. An optimizer is an explicit
// handle that must be destroyed; a parameter tensor is never released here.

namespace goose_train;

import goose_tensor from "../goose-tensor";
import goose_grad from "../goose-grad";
import goose_neural from "../goose-neural";

// ---- status codes (mirror gg_status) ------------------------------------

const SUCCESS: i32 = 0;
const INVALID_ARGUMENT: i32 = 1;
const OUT_OF_MEMORY: i32 = 2;
const INTERNAL_ERROR: i32 = 3;
const INVALID_HANDLE: i32 = 4;
const SHAPE_MISMATCH: i32 = 5;
const UNSUPPORTED: i32 = 6;
const NOT_SCALAR: i32 = 7;
const NO_GRADIENT: i32 = 8;
const NON_FINITE: i32 = 9;
const DUPLICATE_PARAMETER: i32 = 10;
const GRAPH_ALREADY_STEPPED: i32 = 11;
const STEP_OVERFLOW: i32 = 12;

// ---- optimizer kinds and defaults ---------------------------------------

const KIND_SGD: i32 = 0;
const KIND_MOMENTUM: i32 = 1;
const KIND_ADAM: i32 = 2;

const ADAM_DEFAULT_LR: f64 = 0.001;
const ADAM_DEFAULT_BETA1: f64 = 0.9;
const ADAM_DEFAULT_BETA2: f64 = 0.999;
const ADAM_DEFAULT_EPSILON: f64 = 1e-8;

// ---- shape contract -----------------------------------------------------
//
// All three losses take rank-2 [rows, features] tensors. The check is explicit
// rather than left to shape errors deep inside an operation, so a caller gets
// UNSUPPORTED for a rank problem and SHAPE_MISMATCH only for a real mismatch.
// The arguments are graph *nodes*, so the rank is read from the borrowed
// tensor behind the node, never by passing the node handle to GooseTensor.

fn require_rank2(g: u64, node: u64) -> i32 {
    var tensor: u64 = 0;
    if goose_grad::gg_node_tensor(g, node, tensor) != goose_grad::SUCCESS {
        return goose_grad::INVALID_HANDLE;
    }
    var ndim: u64 = 0;
    if goose_tensor::ga_tensor_ndim(tensor, ndim) != goose_tensor::SUCCESS {
        return goose_grad::INVALID_HANDLE;
    }
    if ndim != 2 { return goose_grad::UNSUPPORTED; }
    return goose_grad::SUCCESS;
}

// ---- mean squared error -------------------------------------------------

// L = mean((prediction - target)^2) over every element.
// dL/dprediction = 2 * (prediction - target) / N, produced by GooseGrad's
// sub, mul and mean backward rules; nothing here differentiates by hand.
fn mse(g: u64, prediction: u64, target: u64, out_loss: u64&) -> i32 {
    out_loss = 0;
    let shape_status = require_rank2(g, prediction);
    if shape_status != goose_grad::SUCCESS { return shape_status; }
    let target_status = require_rank2(g, target);
    if target_status != goose_grad::SUCCESS { return target_status; }

    var difference: u64 = 0;
    let subtract_status = goose_grad::gg_sub(g, prediction, target, difference);
    if subtract_status != goose_grad::SUCCESS { return subtract_status; }

    var squared: u64 = 0;
    let square_status = goose_grad::gg_mul(g, difference, difference, squared);
    if square_status != goose_grad::SUCCESS { return square_status; }

    return goose_grad::gg_mean(g, squared, out_loss);
}

// ---- binary cross-entropy with logits -----------------------------------

// L = mean(max(z, 0) - z*y + log1p(exp(-|z|)))
// dL/dz = (sigmoid(z) - y) / N.
// Targets are soft labels in [0, 1]; 0 and 1 give ordinary binary labels.
fn binary_cross_entropy_with_logits(g: u64, logits: u64, target: u64, out_loss: u64&) -> i32 {
    out_loss = 0;
    let logits_status = require_rank2(g, logits);
    if logits_status != goose_grad::SUCCESS { return logits_status; }
    let target_status = require_rank2(g, target);
    if target_status != goose_grad::SUCCESS { return target_status; }
    return goose_grad::gg_bce_with_logits(g, logits, target, out_loss);
}

// ---- categorical cross-entropy with logits ------------------------------

// L = mean_i( logsumexp(logits_i) - sum_j target_ij * logits_ij )
// dL/dz = (softmax(z_i) - target_i) / rows.
// Targets are per-row distributions: one-hot, or soft labels that sum to 1
// within 1e-3.
fn categorical_cross_entropy_with_logits(g: u64, logits: u64, target: u64, out_loss: u64&) -> i32 {
    out_loss = 0;
    let logits_status = require_rank2(g, logits);
    if logits_status != goose_grad::SUCCESS { return logits_status; }
    let target_status = require_rank2(g, target);
    if target_status != goose_grad::SUCCESS { return target_status; }
    return goose_grad::gg_cce_with_logits(g, logits, target, out_loss);
}

// ---- optimizers ---------------------------------------------------------
//
// An optimizer is bound to a set of GooseNeural parameters at registration and
// keeps its state until optimizer_destroy. The lifecycle for one update is:
//
//   graph -> forward -> loss -> gg_backward -> optimizer_step -> destroy graph
//
// optimizer_step reads gradients through gn_linear_weight_grad and
// gn_linear_bias_grad, so the graph must be the one that produced the most
// recent forward pass for every registered layer. A second step on the same
// graph is rejected rather than applying the same gradient twice.
//
// State is keyed by goose_neural::Parameter (a tagged identity), never by a
// tensor handle. Frozen parameters are skipped and keep their state.

type Optimizer = u64;

extern fn gt_optimizer_create(
    kind: i32,
    learning_rate: f64,
    momentum: f64,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
    out_optimizer: u64&
) -> i32;

extern fn gt_optimizer_destroy(optimizer: u64) -> i32;

extern fn gt_optimizer_add_parameter(optimizer: u64, parameter: u64) -> i32;

extern fn gt_optimizer_add_layer(optimizer: u64, layer: u64) -> i32;

extern fn gt_optimizer_add_sequential(optimizer: u64, model: u64) -> i32;

extern fn gt_optimizer_parameter_count(optimizer: u64, out_count: u64&) -> i32;

extern fn gt_optimizer_step_count(optimizer: u64, out_steps: u64&) -> i32;

extern fn gt_optimizer_step(optimizer: u64, graph: u64) -> i32;

extern fn gt_optimizer_parameter_state(
    optimizer: u64,
    parameter: u64,
    first: f32[:],
    second: f32[:],
    out_steps: u64&,
    out_numel: u64&
) -> i32;

extern fn gt_optimizer_live_stats(
    out_optimizers: u64&,
    out_parameters: u64&,
    out_state_bytes: u64&
) -> i32;

// SGD: parameter = parameter - learning_rate * gradient.
fn sgd_create(learning_rate: f64, out_optimizer: Optimizer&) -> i32 {
    out_optimizer = 0;
    return gt_optimizer_create(KIND_SGD, learning_rate, 0.0, 0.0, 0.0, 0.0, out_optimizer);
}

// Classical momentum:
//   velocity = momentum * velocity + gradient
//   parameter = parameter - learning_rate * velocity
// with velocity initialised to zero. momentum must be in [0, 1).
fn momentum_create(learning_rate: f64, momentum: f64, out_optimizer: Optimizer&) -> i32 {
    out_optimizer = 0;
    return gt_optimizer_create(KIND_MOMENTUM, learning_rate, momentum, 0.0, 0.0, 0.0, out_optimizer);
}

// Adam:
//   m = beta1 * m + (1 - beta1) * g
//   v = beta2 * v + (1 - beta2) * g^2
//   parameter = parameter - learning_rate * (m / (1 - beta1^t))
//                              / (sqrt(v / (1 - beta2^t)) + epsilon)
// beta1 and beta2 must be in [0, 1); epsilon must be positive.
fn adam_create(learning_rate: f64, beta1: f64, beta2: f64, epsilon: f64, out_optimizer: Optimizer&) -> i32 {
    out_optimizer = 0;
    return gt_optimizer_create(KIND_ADAM, learning_rate, 0.0, beta1, beta2, epsilon, out_optimizer);
}

fn adam_create_default(out_optimizer: Optimizer&) -> i32 {
    out_optimizer = 0;
    return gt_optimizer_create(KIND_ADAM, ADAM_DEFAULT_LR, 0.0, ADAM_DEFAULT_BETA1, ADAM_DEFAULT_BETA2, ADAM_DEFAULT_EPSILON, out_optimizer);
}

// Convenience: the stable identity of a layer's weight or bias. This is what
// optimizer_add_parameter expects; a raw tensor handle is not accepted.
fn weight_parameter(layer: u64, out_parameter: u64&) -> i32 {
    out_parameter = 0;
    return goose_neural::gn_linear_parameter(layer, goose_neural::ROLE_WEIGHT, out_parameter);
}

fn bias_parameter(layer: u64, out_parameter: u64&) -> i32 {
    out_parameter = 0;
    return goose_neural::gn_linear_parameter(layer, goose_neural::ROLE_BIAS, out_parameter);
}
