/* GooseTrain 0.2.0 — optimizer ABI.
 *
 * Three first-order optimizers over persistent GooseNeural parameters:
 *
 *   SGD       p <- p - lr * g
 *   Momentum  v <- momentum * v + g;  p <- p - lr * v
 *   Adam      m <- b1*m + (1-b1)*g
 *             v <- b2*v + (1-b2)*g^2
 *             p <- p - lr * (m/(1-b1^t)) / (sqrt(v/(1-b2^t)) + eps)
 *
 * Ownership:
 *   - The optimizer owns only its own records and moment tensors. Parameters
 *     stay owned by GooseNeural; this module writes them in place through
 *     ga_tensor_set_f32.
 *   - State is keyed by gn_parameter (a tagged identity), never by a raw
 *     tensor handle. Layer ids are never reused, so stale identities fail
 *     resolution instead of aliasing a new layer.
 *   - A step validates every registered parameter and gradient before it
 *     commits anything, so a rejected step leaves the model unchanged.
 *   - Destroy releases every moment tensor and optimizer-owned record. It
 *     never releases a parameter tensor.
 *
 * Lifecycle: forward -> loss -> backward -> gt_optimizer_step -> destroy graph.
 * A second step on the same graph is rejected (GT_GRAPH_ALREADY_STEPPED);
 * create a new graph for the next iteration.
 */

#ifndef GOOSE_TRAIN_OPTIMIZERS_H
#define GOOSE_TRAIN_OPTIMIZERS_H

#include <stdint.h>

#include "goose_tensor.h"
#include "goose_grad.h"
#include "goose_neural.h"

#ifdef __cplusplus
extern "C" {
#endif

/* GooseTrain statuses. The loss half of the package returns GooseGrad's codes;
 * these values deliberately match them where the meanings coincide, then
 * extend the set for optimizer-specific failures. */
typedef int32_t gt_status;

enum {
    GT_SUCCESS               = 0,
    GT_INVALID_ARGUMENT      = 1,
    GT_OUT_OF_MEMORY         = 2,
    GT_INTERNAL_ERROR        = 3,
    GT_INVALID_HANDLE        = 4,
    GT_SHAPE_MISMATCH        = 5,
    GT_UNSUPPORTED           = 6,
    GT_NOT_SCALAR            = 7,
    GT_NO_GRADIENT           = 8,
    GT_NON_FINITE            = 9,
    GT_DUPLICATE_PARAMETER   = 10,
    GT_GRAPH_ALREADY_STEPPED = 11,
    GT_STEP_OVERFLOW         = 12
};

enum {
    GT_KIND_SGD      = 0,
    GT_KIND_MOMENTUM = 1,
    GT_KIND_ADAM     = 2
};

#define GT_ADAM_DEFAULT_LR      0.001
#define GT_ADAM_DEFAULT_BETA1   0.9
#define GT_ADAM_DEFAULT_BETA2   0.999
#define GT_ADAM_DEFAULT_EPSILON 1e-8

/* Tagged optimizer handle: 0x4F50 ("OP") in the top 16 bits, then a
 * monotonically increasing id. 0 is never valid and destroyed ids are never
 * reused. */
typedef uint64_t gt_optimizer;

/* Creates an optimizer. Every hyperparameter is double so callers do not lose
 * precision before validation; unused fields are ignored by kind.
 *
 * Validation:
 *   SGD       lr finite and > 0
 *   Momentum  lr finite and > 0; momentum finite and in [0, 1)
 *   Adam      lr finite and > 0; beta1, beta2 finite and in [0, 1);
 *             epsilon finite and > 0
 */
gt_status gt_optimizer_create(int32_t kind, double learning_rate, double momentum,
                              double beta1, double beta2, double epsilon,
                              gt_optimizer* out_optimizer);

/* Releases every moment tensor and record owned by the optimizer. Parameters
 * are untouched. A repeated destroy returns GT_INVALID_HANDLE. */
gt_status gt_optimizer_destroy(gt_optimizer optimizer);

/* Registers one parameter identity, both parameters of a linear layer, or every
 * linear layer of a sequential model in forward order. Registration is atomic:
 * a failure (including duplicate parameter, stale child layer, or OOM) leaves
 * the optimizer exactly as it was via full rollback. Registering the same
 * identity twice returns GT_DUPLICATE_PARAMETER. Momentum and Adam allocate
 * their moment tensors here, so OUT_OF_MEMORY is reported before any training
 * step rather than in the middle of one. */
gt_status gt_optimizer_add_parameter(gt_optimizer optimizer, gn_parameter parameter);
gt_status gt_optimizer_add_layer(gt_optimizer optimizer, gn_linear layer);
gt_status gt_optimizer_add_sequential(gt_optimizer optimizer, gn_sequential model);

gt_status gt_optimizer_parameter_count(gt_optimizer optimizer, uint64_t* out_count);

/* Number of successful step calls. Per-parameter update counts (which Adam
 * uses for bias correction) are available from gt_optimizer_parameter_state. */
gt_status gt_optimizer_step_count(gt_optimizer optimizer, uint64_t* out_steps);

/* Applies one update using gradients from `graph`.
 *
 * Preconditions: gg_backward(graph, loss) has completed, every registered
 * trainable parameter participated in that forward pass, and the graph has
 * not already been stepped. Frozen parameters are skipped and keep their
 * state. Validation and staged computation complete for every parameter
 * before the first write, so an error from this call changes no parameter.
 *
 * GT_NO_GRADIENT means a trainable parameter has no gradient (usually backward
 * was not run). GT_GRAPH_ALREADY_STEPPED means the same graph was stepped
 * before. */
gt_status gt_optimizer_step(gt_optimizer optimizer, gg_graph graph);

/* Copies one parameter's persistent state out for inspection.
 *
 * Momentum: `first` receives velocity. Adam: `first` receives m and `second`
 * receives v. SGD has no state; both buffers are ignored. `out_steps` is the
 * per-parameter update count (Adam's t) and `out_numel` the parameter size.
 * A buffer shorter than numel returns GT_SHAPE_MISMATCH. Either pointer may be
 * NULL when that value is not wanted. */
gt_status gt_optimizer_parameter_state(gt_optimizer optimizer, gn_parameter parameter,
                                       ga_f32_out first, ga_f32_out second,
                                       uint64_t* out_steps, uint64_t* out_numel);

/* Live optimizer records, live registered parameters and the bytes held by the
 * optimizer's own (non-tensor) allocations. Moment tensors are counted by
 * ga_tensor_live_stats. All three return to 0 after the last destroy. */
gt_status gt_optimizer_live_stats(uint64_t* out_optimizers, uint64_t* out_parameters,
                                  uint64_t* out_state_bytes);

#ifdef __cplusplus
}
#endif

#endif /* GOOSE_TRAIN_OPTIMIZERS_H */
