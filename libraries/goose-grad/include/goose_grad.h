/* GooseGrad 0.2.0 — public C ABI.
 *
 * A reverse-mode automatic differentiation engine over GooseTensor handles.
 * Nearly all arithmetic is delegated to GooseTensor; each operation becomes a
 * graph node with an analytic backward rule. The two cross-entropy losses are
 * fused (forward and backward in one node) because their numerically stable
 * form needs exp/log, which GooseTensor does not expose as an operation.
 * Everything else here is graph structure, bookkeeping and ownership.
 *
 * Ownership contract (see documentation in the package README):
 *   - gg_leaf retains the tensor it is given; the caller's handle stays theirs.
 *   - Every node's tensor is owned by the graph and released at destroy.
 *   - Intermediate results are owned by the graph, never by the caller.
 *   - Gradient tensors are owned by the graph: replaced on each backward and
 *     freed at zero_grad, backward, or destroy.
 *   - gg_node_tensor and gg_node_grad return BORROWED handles, valid until the
 *     next backward, zero_grad or destroy. Copy the data out; do not release.
 */

#ifndef GOOSE_GRAD_H
#define GOOSE_GRAD_H

#include <stdint.h>

#include "goose_tensor.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef int32_t gg_status;

enum {
    GG_SUCCESS           = 0,
    GG_INVALID_ARGUMENT  = 1,
    GG_OUT_OF_MEMORY     = 2,
    GG_INTERNAL_ERROR    = 3,
    GG_INVALID_HANDLE    = 4,
    GG_SHAPE_MISMATCH    = 5,
    GG_UNSUPPORTED       = 6,
    GG_NOT_SCALAR        = 7,
    GG_NO_GRADIENT       = 8
};

typedef uint64_t gg_graph;
typedef uint64_t gg_node;

/* ---- identity ---------------------------------------------------------- */

gg_status gg_abi_version(uint32_t* out_major, uint32_t* out_minor);

/* ---- graph lifetime ---------------------------------------------------- */

gg_status gg_graph_create(gg_graph* out_graph);
gg_status gg_graph_destroy(gg_graph g);
gg_status gg_graph_node_count(gg_graph g, uint64_t* out_count);
gg_status gg_graph_live_stats(uint64_t* out_graphs, uint64_t* out_nodes);

/* ---- values ------------------------------------------------------------ */

/* Wraps an existing tensor. requires_grad is 0 (constant) or 1 (tracked).
 * The graph takes its own reference; the caller keeps theirs. */
gg_status gg_leaf(gg_graph g, ga_handle tensor, int32_t requires_grad, gg_node* out);

/* Forward operations. Each returns a new node whose gradient requirement is
 * the OR of its parents'. Inputs must already belong to the same graph. */
gg_status gg_add(gg_graph g, gg_node a, gg_node b, gg_node* out);
gg_status gg_sub(gg_graph g, gg_node a, gg_node b, gg_node* out);
gg_status gg_mul(gg_graph g, gg_node a, gg_node b, gg_node* out);
/* Rank-2 [rows, columns] + [1, columns] only. */
gg_status gg_add_row_bias(gg_graph g, gg_node a, gg_node bias, gg_node* out);
gg_status gg_mul_scalar(gg_graph g, gg_node a, float scalar, gg_node* out);
gg_status gg_matmul(gg_graph g, gg_node a, gg_node b, gg_node* out);
gg_status gg_transpose(gg_graph g, gg_node a, gg_node* out);
gg_status gg_sum(gg_graph g, gg_node a, gg_node* out);
gg_status gg_mean(gg_graph g, gg_node a, gg_node* out);
gg_status gg_relu(gg_graph g, gg_node a, gg_node* out);
gg_status gg_sigmoid(gg_graph g, gg_node a, gg_node* out);
gg_status gg_tanh(gg_graph g, gg_node a, gg_node* out);
gg_status gg_softmax_last(gg_graph g, gg_node a, gg_node* out);

/* ---- fused losses -------------------------------------------------------
 *
 * Cross-entropy over raw logits, reduced by the mean, as ordinary graph nodes:
 * they require a gradient exactly when their logits do, participate in the
 * same reverse traversal, and accumulate gradient contributions from several
 * downstream paths. Targets are always treated as constants and never receive
 * a gradient.
 *
 *   gg_bce_with_logits: loss = mean(max(z,0) - z*y + log1p(exp(-|z|)))
 *                       dL/dz = (sigmoid(z) - y) / N,  soft labels y in [0,1]
 *   gg_cce_with_logits: loss = mean_i(logsumexp(z_i) - sum_j y_ij*z_ij)
 *                       dL/dz = (softmax(z_i) - y_i) / rows
 *
 * Errors: GG_INVALID_HANDLE for unknown graph/node handles,
 * GG_UNSUPPORTED for a rank other than 2, GG_SHAPE_MISMATCH for different
 * shapes, GG_INVALID_ARGUMENT for non-finite values, targets outside [0,1],
 * and (CCE) a target row whose sum differs from 1 by more than 1e-3.
 */
gg_status gg_bce_with_logits(gg_graph g, gg_node logits, gg_node target, gg_node* out);
gg_status gg_cce_with_logits(gg_graph g, gg_node logits, gg_node target, gg_node* out);

/* ---- differentiation --------------------------------------------------- */

/* Computes gradients for every node that requires them, starting from `loss`
 * with dL/dloss = 1. `loss` must hold exactly one element (GG_NOT_SCALAR).
 * Gradients are recomputed from scratch: any previous gradients are freed
 * first, so repeated backward calls do not accumulate across calls. Multiple
 * paths to one node accumulate correctly within a call. */
gg_status gg_backward(gg_graph g, gg_node loss);

/* Frees every stored gradient. */
gg_status gg_zero_grad(gg_graph g);

/* ---- inspection (borrowed handles) ------------------------------------- */

gg_status gg_node_tensor(gg_graph g, gg_node n, ga_handle* out_tensor);

/* The gradient, or 0 when the node has none. Borrowed: do not release. */
gg_status gg_node_grad(gg_graph g, gg_node n, ga_handle* out_grad);

gg_status gg_node_requires_grad(gg_graph g, gg_node n, int32_t* out_requires_grad);

/* Value of a node holding exactly one element. GG_NOT_SCALAR otherwise. */
gg_status gg_node_scalar(gg_graph g, gg_node n, float* out_value);

#ifdef __cplusplus
}
#endif

#endif /* GOOSE_GRAD_H */
