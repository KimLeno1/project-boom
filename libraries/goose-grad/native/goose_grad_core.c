/* GooseGrad 0.2.0 — native core.
 *
 * Reverse-mode autodiff over GooseTensor. This file owns the graph, the node
 * records, the reverse traversal and all reference-count bookkeeping. Values
 * and gradients are produced by ga_tensor_* calls wherever an operation
 * exists; the fused cross-entropy losses compute their scalar and gradient
 * directly here because GooseTensor has no exp/log primitive.
 *
 * Ordering: a node's parents always have smaller indices than the node itself,
 * so iterating indices downward is a valid reverse topological order.
 *
 * Ownership:
 *   - node.tensor is one reference owned by the graph (retained at creation).
 *   - node.grad   is one reference owned by the graph (or 0).
 *   - backward results are borrowed from the graph by the caller.
 */

#include "goose_grad.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define GG_ABI_MAJOR 0
#define GG_ABI_MINOR 2
#define GG_MAX_GRAPHS 64
#define GG_MAX_NODES  (1u << 20)   /* per graph */

enum {
    OP_LEAF = 0,
    OP_ADD,
    OP_SUB,
    OP_MUL,
    OP_MUL_SCALAR,
    OP_MATMUL,
    OP_TRANSPOSE,
    OP_SUM,
    OP_MEAN,
    OP_ADD_ROW_BIAS,
    OP_RELU,
    OP_SIGMOID,
    OP_TANH,
    OP_SOFTMAX_LAST,
    OP_BCE_LOGITS,
    OP_CCE_LOGITS
};

typedef struct {
    ga_handle tensor;          /* graph-owned reference */
    ga_handle grad;            /* graph-owned reference, 0 = none */
    int32_t   op;
    int32_t   p0;              /* parent node indices, -1 for none */
    int32_t   p1;
    float     scalar;
    int32_t   requires_grad;
} gg_node_t;

typedef struct {
    uint64_t   id;             /* 0 while the slot is free */
    int        live;
    gg_node_t* nodes;
    int64_t    count;
    int64_t    cap;
} gg_graph_slot;

static gg_graph_slot g_graphs[GG_MAX_GRAPHS];
static uint64_t      g_next_id     = 1;
static uint64_t      g_live_graphs = 0;
static uint64_t      g_live_nodes  = 0;

/* ---- lookup ------------------------------------------------------------ */

static gg_graph_slot* graph_of(gg_graph g) {
    if (g == 0) return NULL;
    for (int i = 0; i < GG_MAX_GRAPHS; i++) {
        if (g_graphs[i].live && g_graphs[i].id == g) return &g_graphs[i];
    }
    return NULL;
}

/* Node handles carry the graph id in the high 32 bits and index+1 in the low
 * 32, so a node handle from one graph can never be mistaken for one in
 * another, and a destroyed graph's nodes cannot alias a new graph's nodes
 * until 2^32 graphs have lived in this process. */
static gg_node make_node(gg_graph_slot* G, int64_t idx) {
    return ((uint64_t)(uint32_t)G->id << 32) | (uint64_t)(idx + 1);
}

static int64_t node_index(gg_graph_slot* G, gg_node n) {
    if ((uint32_t)(n >> 32) != (uint32_t)G->id) return -1;
    int64_t idx = (int64_t)(n & 0xFFFFFFFFu) - 1;
    if (idx < 0 || idx >= G->count) return -1;
    return idx;
}

static gg_status map_ga(ga_status s) {
    switch (s) {
        case GA_SUCCESS:        return GG_SUCCESS;
        case GA_OUT_OF_MEMORY:  return GG_OUT_OF_MEMORY;
        case GA_SHAPE_MISMATCH: return GG_SHAPE_MISMATCH;
        case GA_UNSUPPORTED:    return GG_UNSUPPORTED;
        default:                return GG_INTERNAL_ERROR;
    }
}

/* ---- node storage ------------------------------------------------------ */

static gg_status append_node(gg_graph_slot* G, gg_node_t nd, int64_t* out_idx) {
    if (G->count >= (int64_t)GG_MAX_NODES) return GG_OUT_OF_MEMORY;
    if (G->count == G->cap) {
        int64_t nc = G->cap ? G->cap * 2 : 64;
        gg_node_t* p = (gg_node_t*)realloc(G->nodes, (size_t)nc * sizeof(gg_node_t));
        if (!p) return GG_OUT_OF_MEMORY;
        G->nodes = p;
        G->cap = nc;
    }
    G->nodes[G->count] = nd;
    *out_idx = G->count;
    G->count++;
    g_live_nodes++;
    return GG_SUCCESS;
}

/* ---- tensor helpers (all arithmetic goes through GooseTensor) ---------- */

/* Creates a tensor shaped like `t` filled with `v`. Returns 0 on failure. */
static ga_handle fill_like(ga_handle t, float v) {
    uint64_t ndim = 0, numel = 0;
    if (ga_tensor_ndim(t, &ndim) != GA_SUCCESS) return 0;
    if (ga_tensor_numel(t, &numel) != GA_SUCCESS) return 0;
    if (ndim < 1 || ndim > GA_MAX_RANK) return 0;

    int64_t dims[GA_MAX_RANK];
    uint64_t written = 0;
    ga_i64_out shape_out = { dims, GA_MAX_RANK };
    if (ga_tensor_shape(t, shape_out, &written) != GA_SUCCESS) return 0;

    if (numel > (uint64_t)(SIZE_MAX / sizeof(float))) return 0;
    float* tmp = (float*)malloc((size_t)numel * sizeof(float));
    if (!tmp) return 0;
    for (uint64_t i = 0; i < numel; i++) tmp[i] = v;

    ga_f32_in data = { tmp, (int64_t)numel };
    ga_i64_in shape = { dims, (int64_t)ndim };
    ga_handle out = 0;
    ga_status st = ga_tensor_create_f32(data, shape, GA_DEVICE_CPU, &out);
    free(tmp);
    return st == GA_SUCCESS ? out : 0;
}

static ga_handle make_scalar(float v) {
    float d[1];
    d[0] = v;
    int64_t shape_dims[1] = { 1 };
    ga_f32_in data = { d, 1 };
    ga_i64_in shape = { shape_dims, 1 };
    ga_handle out = 0;
    if (ga_tensor_create_f32(data, shape, GA_DEVICE_CPU, &out) != GA_SUCCESS) return 0;
    return out;
}

/* Reads the single element of a 1-element tensor. */
static int read_scalar(ga_handle t, float* out) {
    float v = 0.0f;
    uint64_t written = 0;
    ga_f32_out dst = { &v, 1 };
    if (ga_tensor_copy_f32(t, dst, &written) != GA_SUCCESS) return 0;
    if (written != 1) return 0;
    *out = v;
    return 1;
}

/* Copies a whole tensor into dst, which must hold `numel` floats. */
static int read_all(ga_handle t, uint64_t numel, float* dst) {
    uint64_t written = 0;
    ga_f32_out out = { dst, (int64_t)numel };
    if (ga_tensor_copy_f32(t, out, &written) != GA_SUCCESS) return 0;
    return written == numel;
}

/* Creates a tensor with `t`'s shape, filled from `data`. */
static ga_status make_shaped_like(ga_handle t, const float* data, uint64_t numel, ga_handle* out) {
    int64_t dims[GA_MAX_RANK];
    uint64_t ndim = 0, written = 0;
    if (ga_tensor_ndim(t, &ndim) != GA_SUCCESS) return GA_BACKEND_ERROR;
    if (ga_tensor_shape(t, (ga_i64_out){ dims, GA_MAX_RANK }, &written) != GA_SUCCESS) return GA_BACKEND_ERROR;
    ga_f32_in d = { data, (int64_t)numel };
    ga_i64_in s = { dims, (int64_t)ndim };
    return ga_tensor_create_f32(d, s, GA_DEVICE_CPU, out);
}

/* Requires two rank-2 tensors with identical, non-empty shapes. */
static gg_status same_rank2(gg_graph_slot* G, int64_t ia, int64_t ib, uint64_t* out_rows, uint64_t* out_cols) {
    uint64_t ra = 0, rb = 0, written = 0;
    if (ga_tensor_ndim(G->nodes[ia].tensor, &ra) != GA_SUCCESS ||
        ga_tensor_ndim(G->nodes[ib].tensor, &rb) != GA_SUCCESS) return GG_INTERNAL_ERROR;
    if (ra != 2 || rb != 2) return GG_UNSUPPORTED;

    int64_t sa[2], sb[2];
    if (ga_tensor_shape(G->nodes[ia].tensor, (ga_i64_out){ sa, 2 }, &written) != GA_SUCCESS ||
        ga_tensor_shape(G->nodes[ib].tensor, (ga_i64_out){ sb, 2 }, &written) != GA_SUCCESS) return GG_INTERNAL_ERROR;
    if (sa[0] != sb[0] || sa[1] != sb[1]) return GG_SHAPE_MISMATCH;
    if (sa[0] <= 0 || sa[1] <= 0) return GG_SHAPE_MISMATCH;
    *out_rows = (uint64_t)sa[0];
    *out_cols = (uint64_t)sa[1];
    return GG_SUCCESS;
}

/* Appends a node that owns `tensor`, transferring that reference. */
static gg_status install_op(gg_graph_slot* G, ga_handle tensor, int32_t op,
                            int64_t p0, int64_t p1, int32_t requires_grad, gg_node* out) {
    gg_node_t nd;
    memset(&nd, 0, sizeof(nd));
    nd.tensor        = tensor;
    nd.op            = op;
    nd.p0            = (int32_t)p0;
    nd.p1            = (int32_t)p1;
    nd.requires_grad = requires_grad;

    int64_t idx = 0;
    gg_status st = append_node(G, nd, &idx);
    if (st != GG_SUCCESS) {
        ga_tensor_release(tensor);
        return st;
    }
    *out = make_node(G, idx);
    return GG_SUCCESS;
}

/* ---- gradient accumulation --------------------------------------------- */

/* Adds `h` (borrowed) into node idx's gradient. Constants are skipped: a
 * tensor that does not require a gradient must not receive one. */
static gg_status push_grad(gg_graph_slot* G, int64_t idx, ga_handle h) {
    if (idx < 0) return GG_INTERNAL_ERROR;
    if (!G->nodes[idx].requires_grad) return GG_SUCCESS;

    if (G->nodes[idx].grad == 0) {
        if (ga_tensor_retain(h) != GA_SUCCESS) return GG_INTERNAL_ERROR;
        G->nodes[idx].grad = h;
        return GG_SUCCESS;
    }

    ga_handle sum = 0;
    ga_status st = ga_tensor_add(G->nodes[idx].grad, h, &sum);
    if (st != GA_SUCCESS) return map_ga(st);
    ga_tensor_release(G->nodes[idx].grad);
    G->nodes[idx].grad = sum;
    return GG_SUCCESS;
}

static gg_status push_owned(gg_graph_slot* G, int64_t idx, ga_handle h) {
    if (h == 0) return GG_OUT_OF_MEMORY;
    gg_status st = push_grad(G, idx, h);
    ga_tensor_release(h);
    return st;
}

static void free_grads(gg_graph_slot* G) {
    for (int64_t i = 0; i < G->count; i++) {
        if (G->nodes[i].grad) {
            ga_tensor_release(G->nodes[i].grad);
            G->nodes[i].grad = 0;
        }
    }
}

/* ---- identity ---------------------------------------------------------- */

gg_status gg_abi_version(uint32_t* out_major, uint32_t* out_minor) {
    if (!out_major || !out_minor) return GG_INVALID_ARGUMENT;
    *out_major = GG_ABI_MAJOR;
    *out_minor = GG_ABI_MINOR;
    return GG_SUCCESS;
}

/* ---- graph lifetime ---------------------------------------------------- */

gg_status gg_graph_create(gg_graph* out_graph) {
    if (!out_graph) return GG_INVALID_ARGUMENT;
    *out_graph = 0;
    for (int i = 0; i < GG_MAX_GRAPHS; i++) {
        if (!g_graphs[i].live) {
            g_graphs[i].live  = 1;
            g_graphs[i].id    = g_next_id++;
            g_graphs[i].nodes = NULL;
            g_graphs[i].count = 0;
            g_graphs[i].cap   = 0;
            g_live_graphs++;
            *out_graph = g_graphs[i].id;
            return GG_SUCCESS;
        }
    }
    return GG_OUT_OF_MEMORY;
}

gg_status gg_graph_destroy(gg_graph g) {
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;

    for (int64_t i = 0; i < G->count; i++) {
        if (G->nodes[i].grad) ga_tensor_release(G->nodes[i].grad);
        if (G->nodes[i].tensor) ga_tensor_release(G->nodes[i].tensor);
    }
    g_live_nodes -= (uint64_t)G->count;

    free(G->nodes);
    G->nodes = NULL;
    G->count = 0;
    G->cap   = 0;
    G->live  = 0;
    G->id    = 0;
    g_live_graphs--;
    return GG_SUCCESS;
}

gg_status gg_graph_node_count(gg_graph g, uint64_t* out_count) {
    if (!out_count) return GG_INVALID_ARGUMENT;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    *out_count = (uint64_t)G->count;
    return GG_SUCCESS;
}

gg_status gg_graph_live_stats(uint64_t* out_graphs, uint64_t* out_nodes) {
    if (!out_graphs || !out_nodes) return GG_INVALID_ARGUMENT;
    *out_graphs = g_live_graphs;
    *out_nodes  = g_live_nodes;
    return GG_SUCCESS;
}

/* ---- values ------------------------------------------------------------ */

gg_status gg_leaf(gg_graph g, ga_handle tensor, int32_t requires_grad, gg_node* out) {
    if (!out) return GG_INVALID_ARGUMENT;
    *out = 0;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    if (requires_grad != 0 && requires_grad != 1) return GG_INVALID_ARGUMENT;

    /* retain both validates the handle and gives the graph its own reference */
    if (ga_tensor_retain(tensor) != GA_SUCCESS) return GG_INVALID_HANDLE;

    gg_node_t nd;
    memset(&nd, 0, sizeof(nd));
    nd.tensor        = tensor;
    nd.op            = OP_LEAF;
    nd.p0            = -1;
    nd.p1            = -1;
    nd.requires_grad = requires_grad;

    int64_t idx = 0;
    gg_status st = append_node(G, nd, &idx);
    if (st != GG_SUCCESS) {
        ga_tensor_release(tensor);
        return st;
    }
    *out = make_node(G, idx);
    return GG_SUCCESS;
}

typedef enum { BIN_ADD, BIN_SUB, BIN_MUL, BIN_MATMUL, BIN_ADD_ROW_BIAS } gg_binop;

static gg_status make_binary(gg_graph g, gg_node na, gg_node nb, gg_binop kind, gg_node* out) {
    if (!out) return GG_INVALID_ARGUMENT;
    *out = 0;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;

    int64_t ia = node_index(G, na);
    int64_t ib = node_index(G, nb);
    if (ia < 0 || ib < 0) return GG_INVALID_HANDLE;

    ga_handle ta = G->nodes[ia].tensor;
    ga_handle tb = G->nodes[ib].tensor;
    int32_t req = G->nodes[ia].requires_grad || G->nodes[ib].requires_grad;

    ga_handle r = 0;
    ga_status st;
    int32_t op;
    switch (kind) {
        case BIN_ADD:    st = ga_tensor_add(ta, tb, &r);    op = OP_ADD;    break;
        case BIN_SUB:    st = ga_tensor_sub(ta, tb, &r);    op = OP_SUB;    break;
        case BIN_MUL:    st = ga_tensor_mul(ta, tb, &r);    op = OP_MUL;    break;
        case BIN_MATMUL: st = ga_tensor_matmul(ta, tb, &r); op = OP_MATMUL; break;
        case BIN_ADD_ROW_BIAS: st = ga_tensor_add_row_bias(ta, tb, &r); op = OP_ADD_ROW_BIAS; break;
        default: return GG_INTERNAL_ERROR;
    }
    if (st != GA_SUCCESS) return map_ga(st);

    gg_node_t nd;
    memset(&nd, 0, sizeof(nd));
    nd.tensor        = r;              /* graph takes the new reference */
    nd.op            = op;
    nd.p0            = (int32_t)ia;
    nd.p1            = (int32_t)ib;
    nd.requires_grad = req;

    int64_t idx = 0;
    gg_status as = append_node(G, nd, &idx);
    if (as != GG_SUCCESS) {
        ga_tensor_release(r);
        return as;
    }
    *out = make_node(G, idx);
    return GG_SUCCESS;
}

gg_status gg_add(gg_graph g, gg_node a, gg_node b, gg_node* out) { return make_binary(g, a, b, BIN_ADD, out); }
gg_status gg_sub(gg_graph g, gg_node a, gg_node b, gg_node* out) { return make_binary(g, a, b, BIN_SUB, out); }
gg_status gg_mul(gg_graph g, gg_node a, gg_node b, gg_node* out) { return make_binary(g, a, b, BIN_MUL, out); }
gg_status gg_matmul(gg_graph g, gg_node a, gg_node b, gg_node* out) { return make_binary(g, a, b, BIN_MATMUL, out); }
gg_status gg_add_row_bias(gg_graph g, gg_node a, gg_node b, gg_node* out) { return make_binary(g, a, b, BIN_ADD_ROW_BIAS, out); }

gg_status gg_mul_scalar(gg_graph g, gg_node a, float scalar, gg_node* out) {
    if (!out) return GG_INVALID_ARGUMENT;
    *out = 0;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    int64_t ia = node_index(G, a);
    if (ia < 0) return GG_INVALID_HANDLE;

    ga_handle r = 0;
    ga_status st = ga_tensor_mul_scalar(G->nodes[ia].tensor, scalar, &r);
    if (st != GA_SUCCESS) return map_ga(st);

    gg_node_t nd;
    memset(&nd, 0, sizeof(nd));
    nd.tensor        = r;
    nd.op            = OP_MUL_SCALAR;
    nd.p0            = (int32_t)ia;
    nd.p1            = -1;
    nd.scalar        = scalar;
    nd.requires_grad = G->nodes[ia].requires_grad;

    int64_t idx = 0;
    gg_status as = append_node(G, nd, &idx);
    if (as != GG_SUCCESS) { ga_tensor_release(r); return as; }
    *out = make_node(G, idx);
    return GG_SUCCESS;
}

typedef enum { UN_TRANSPOSE, UN_SUM, UN_MEAN, UN_RELU, UN_SIGMOID, UN_TANH, UN_SOFTMAX_LAST } gg_unop;

static gg_status make_unary(gg_graph g, gg_node a, gg_unop kind, gg_node* out) {
    if (!out) return GG_INVALID_ARGUMENT;
    *out = 0;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    int64_t ia = node_index(G, a);
    if (ia < 0) return GG_INVALID_HANDLE;

    ga_handle ta = G->nodes[ia].tensor;
    ga_handle r = 0;
    ga_status st;
    int32_t op;

    if (kind == UN_TRANSPOSE) {
        st = ga_tensor_transpose(ta, &r); op = OP_TRANSPOSE;
    } else if (kind == UN_RELU) {
        st = ga_tensor_relu(ta, &r); op = OP_RELU;
    } else if (kind == UN_SIGMOID) {
        st = ga_tensor_sigmoid(ta, &r); op = OP_SIGMOID;
    } else if (kind == UN_TANH) {
        st = ga_tensor_tanh(ta, &r); op = OP_TANH;
    } else if (kind == UN_SOFTMAX_LAST) {
        st = ga_tensor_softmax_last(ta, &r); op = OP_SOFTMAX_LAST;
    } else {
        /* sum/mean need the scalar element; a 1-element tensor is required */
        uint64_t numel = 0;
        if (ga_tensor_numel(ta, &numel) != GA_SUCCESS) return GG_INTERNAL_ERROR;
        if (numel < 1) return GG_INVALID_ARGUMENT;
        float total = 0.0f;
        if (kind == UN_SUM) {
            st = ga_tensor_sum(ta, &total); op = OP_SUM;
        } else {
            st = ga_tensor_mean(ta, &total); op = OP_MEAN;
        }
        if (st == GA_SUCCESS) {
            r = make_scalar(total);
            st = r ? GA_SUCCESS : GA_OUT_OF_MEMORY;
        }
    }
    if (st != GA_SUCCESS) return map_ga(st);

    gg_node_t nd;
    memset(&nd, 0, sizeof(nd));
    nd.tensor        = r;
    nd.op            = op;
    nd.p0            = (int32_t)ia;
    nd.p1            = -1;
    nd.requires_grad = G->nodes[ia].requires_grad;

    int64_t idx = 0;
    gg_status as = append_node(G, nd, &idx);
    if (as != GG_SUCCESS) { ga_tensor_release(r); return as; }
    *out = make_node(G, idx);
    return GG_SUCCESS;
}

gg_status gg_transpose(gg_graph g, gg_node a, gg_node* out) { return make_unary(g, a, UN_TRANSPOSE, out); }
gg_status gg_sum(gg_graph g, gg_node a, gg_node* out)       { return make_unary(g, a, UN_SUM, out); }
gg_status gg_mean(gg_graph g, gg_node a, gg_node* out)      { return make_unary(g, a, UN_MEAN, out); }
gg_status gg_relu(gg_graph g, gg_node a, gg_node* out)       { return make_unary(g, a, UN_RELU, out); }
gg_status gg_sigmoid(gg_graph g, gg_node a, gg_node* out)    { return make_unary(g, a, UN_SIGMOID, out); }
gg_status gg_tanh(gg_graph g, gg_node a, gg_node* out)       { return make_unary(g, a, UN_TANH, out); }
gg_status gg_softmax_last(gg_graph g, gg_node a, gg_node* out) { return make_unary(g, a, UN_SOFTMAX_LAST, out); }

/* ---- fused losses ------------------------------------------------------ */

/* loss = mean( max(z,0) - z*y + log1p(exp(-|z|)) )
 *
 * The log1p form is the stable softplus: exp(-|z|) <= 1, so neither the
 * exponential nor the logarithm can overflow, and the value is accurate for
 * large |z| where the naive log(sigmoid(z)) would underflow to -inf. */
gg_status gg_bce_with_logits(gg_graph g, gg_node na, gg_node nb, gg_node* out) {
    if (!out) return GG_INVALID_ARGUMENT;
    *out = 0;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    int64_t ia = node_index(G, na);
    int64_t ib = node_index(G, nb);
    if (ia < 0 || ib < 0) return GG_INVALID_HANDLE;

    uint64_t rows = 0, cols = 0;
    gg_status st = same_rank2(G, ia, ib, &rows, &cols);
    if (st != GG_SUCCESS) return st;
    uint64_t n = rows * cols;

    float* z = (float*)malloc((size_t)n * sizeof(float));
    float* y = (float*)malloc((size_t)n * sizeof(float));
    if (!z || !y) { free(z); free(y); return GG_OUT_OF_MEMORY; }
    if (!read_all(G->nodes[ia].tensor, n, z) || !read_all(G->nodes[ib].tensor, n, y)) {
        free(z); free(y);
        return GG_INTERNAL_ERROR;
    }

    double total = 0.0;
    for (uint64_t i = 0; i < n; i++) {
        double zi = (double)z[i];
        double yi = (double)y[i];
        if (!isfinite(zi) || !isfinite(yi) || yi < 0.0 || yi > 1.0) {
            free(z); free(y);
            return GG_INVALID_ARGUMENT;
        }
        double positive = zi > 0.0 ? zi : 0.0;
        total += positive - zi * yi + log1p(exp(-fabs(zi)));
    }
    free(z); free(y);

    ga_handle scalar = make_scalar((float)(total / (double)n));
    if (!scalar) return GG_OUT_OF_MEMORY;
    return install_op(G, scalar, OP_BCE_LOGITS, ia, ib, G->nodes[ia].requires_grad, out);
}

/* loss = mean_i( logsumexp(z_i) - sum_j y_ij*z_ij )
 *
 * Evaluated as log(sum exp(z-max)) + max*(1-rowsum) + sum y*(max-z). Every
 * term is bounded by zero or by the spread of the row, so a row with large
 * logits (for example 1000 and 1001) keeps its exact small loss instead of
 * cancelling two huge numbers. Algebraically identical to the definition. */
gg_status gg_cce_with_logits(gg_graph g, gg_node na, gg_node nb, gg_node* out) {
    if (!out) return GG_INVALID_ARGUMENT;
    *out = 0;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    int64_t ia = node_index(G, na);
    int64_t ib = node_index(G, nb);
    if (ia < 0 || ib < 0) return GG_INVALID_HANDLE;

    uint64_t rows = 0, cols = 0;
    gg_status st = same_rank2(G, ia, ib, &rows, &cols);
    if (st != GG_SUCCESS) return st;
    uint64_t n = rows * cols;

    float* z = (float*)malloc((size_t)n * sizeof(float));
    float* y = (float*)malloc((size_t)n * sizeof(float));
    if (!z || !y) { free(z); free(y); return GG_OUT_OF_MEMORY; }
    if (!read_all(G->nodes[ia].tensor, n, z) || !read_all(G->nodes[ib].tensor, n, y)) {
        free(z); free(y);
        return GG_INTERNAL_ERROR;
    }

    double total = 0.0;
    for (uint64_t r = 0; r < rows; r++) {
        const float* zr = z + r * cols;
        const float* yr = y + r * cols;
        double rowsum = 0.0, max = -(double)INFINITY;
        for (uint64_t c = 0; c < cols; c++) {
            double zi = (double)zr[c];
            double yi = (double)yr[c];
            if (!isfinite(zi) || !isfinite(yi) || yi < 0.0 || yi > 1.0) {
                free(z); free(y);
                return GG_INVALID_ARGUMENT;
            }
            rowsum += yi;
            if (zi > max) max = zi;
        }
        if (fabs(rowsum - 1.0) > 1e-3) { free(z); free(y); return GG_INVALID_ARGUMENT; }

        double shifted = 0.0, weighted = 0.0;
        for (uint64_t c = 0; c < cols; c++) {
            shifted  += exp((double)zr[c] - max);
            weighted += (double)yr[c] * (max - (double)zr[c]);
        }
        total += log(shifted) + max * (1.0 - rowsum) + weighted;
    }
    free(z); free(y);

    ga_handle scalar = make_scalar((float)(total / (double)rows));
    if (!scalar) return GG_OUT_OF_MEMORY;
    return install_op(G, scalar, OP_CCE_LOGITS, ia, ib, G->nodes[ia].requires_grad, out);
}

/* ---- backward ---------------------------------------------------------- */

static gg_status backward_node(gg_graph_slot* G, int64_t i) {
    gg_node_t nd = G->nodes[i];        /* copy: push_grad does not realloc nodes */
    ga_handle dC = nd.grad;

    switch (nd.op) {
        case OP_LEAF:
            return GG_SUCCESS;

        case OP_ADD:
            if (push_grad(G, nd.p0, dC) != GG_SUCCESS) return GG_INTERNAL_ERROR;
            return push_grad(G, nd.p1, dC);

        case OP_ADD_ROW_BIAS: {
            if (push_grad(G, nd.p0, dC) != GG_SUCCESS) return GG_INTERNAL_ERROR;
            ga_handle db = 0;
            if (ga_tensor_sum_axis(dC, 0, &db) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            return push_owned(G, nd.p1, db);
        }

        case OP_SUB: {
            if (push_grad(G, nd.p0, dC) != GG_SUCCESS) return GG_INTERNAL_ERROR;
            ga_handle neg = 0;
            if (ga_tensor_mul_scalar(dC, -1.0f, &neg) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            gg_status st = push_owned(G, nd.p1, neg);
            return st;
        }

        case OP_MUL: {
            ga_handle ta = G->nodes[nd.p0].tensor;
            ga_handle tb = G->nodes[nd.p1].tensor;
            ga_handle da = 0, db = 0;
            if (ga_tensor_mul(dC, tb, &da) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            if (ga_tensor_mul(dC, ta, &db) != GA_SUCCESS) {
                ga_tensor_release(da);
                return GG_INTERNAL_ERROR;
            }
            gg_status s1 = push_owned(G, nd.p0, da);
            gg_status s2 = push_owned(G, nd.p1, db);
            return s1 != GG_SUCCESS ? s1 : s2;
        }

        case OP_MUL_SCALAR: {
            ga_handle da = 0;
            if (ga_tensor_mul_scalar(dC, nd.scalar, &da) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            return push_owned(G, nd.p0, da);
        }

        case OP_MATMUL: {
            ga_handle A  = G->nodes[nd.p0].tensor;
            ga_handle B  = G->nodes[nd.p1].tensor;
            ga_handle Bt = 0, At = 0, dA = 0, dB = 0;

            if (ga_tensor_transpose(B, &Bt) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            if (ga_tensor_matmul(dC, Bt, &dA) != GA_SUCCESS) {
                ga_tensor_release(Bt);
                return GG_INTERNAL_ERROR;
            }
            ga_tensor_release(Bt);

            if (ga_tensor_transpose(A, &At) != GA_SUCCESS) {
                ga_tensor_release(dA);
                return GG_INTERNAL_ERROR;
            }
            if (ga_tensor_matmul(At, dC, &dB) != GA_SUCCESS) {
                ga_tensor_release(At);
                ga_tensor_release(dA);
                return GG_INTERNAL_ERROR;
            }
            ga_tensor_release(At);

            gg_status s1 = push_owned(G, nd.p0, dA);
            gg_status s2 = push_owned(G, nd.p1, dB);
            return s1 != GG_SUCCESS ? s1 : s2;
        }

        case OP_TRANSPOSE: {
            ga_handle dA = 0;
            if (ga_tensor_transpose(dC, &dA) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            return push_owned(G, nd.p0, dA);
        }

        case OP_SUM: {
            float g = 0.0f;
            if (!read_scalar(dC, &g)) return GG_INTERNAL_ERROR;
            ga_handle dA = fill_like(G->nodes[nd.p0].tensor, g);
            return push_owned(G, nd.p0, dA);
        }

        case OP_MEAN: {
            float g = 0.0f;
            uint64_t n = 0;
            if (!read_scalar(dC, &g)) return GG_INTERNAL_ERROR;
            if (ga_tensor_numel(G->nodes[nd.p0].tensor, &n) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            if (n == 0) return GG_INTERNAL_ERROR;
            ga_handle dA = fill_like(G->nodes[nd.p0].tensor, g / (float)n);
            return push_owned(G, nd.p0, dA);
        }

        case OP_RELU: {
            ga_handle dA = 0;
            if (ga_tensor_relu_backward(G->nodes[nd.p0].tensor, dC, &dA) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            return push_owned(G, nd.p0, dA);
        }

        case OP_SIGMOID: {
            ga_handle dA = 0;
            if (ga_tensor_sigmoid_backward(nd.tensor, dC, &dA) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            return push_owned(G, nd.p0, dA);
        }

        case OP_TANH: {
            ga_handle dA = 0;
            if (ga_tensor_tanh_backward(nd.tensor, dC, &dA) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            return push_owned(G, nd.p0, dA);
        }

        case OP_SOFTMAX_LAST: {
            ga_handle dA = 0;
            if (ga_tensor_softmax_backward(nd.tensor, dC, &dA) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            return push_owned(G, nd.p0, dA);
        }

        /* dL/dz = dL/dloss * (sigmoid(z) - y) / N. The target is constant. */
        case OP_BCE_LOGITS: {
            float upstream = 0.0f;
            if (!read_scalar(dC, &upstream)) return GG_INTERNAL_ERROR;
            uint64_t n = 0;
            if (ga_tensor_numel(G->nodes[nd.p0].tensor, &n) != GA_SUCCESS || n == 0) return GG_INTERNAL_ERROR;

            float* g = (float*)malloc((size_t)n * sizeof(float));
            float* z = (float*)malloc((size_t)n * sizeof(float));
            float* y = (float*)malloc((size_t)n * sizeof(float));
            if (!g || !z || !y) { free(g); free(z); free(y); return GG_OUT_OF_MEMORY; }
            if (!read_all(G->nodes[nd.p0].tensor, n, z) || !read_all(G->nodes[nd.p1].tensor, n, y)) {
                free(g); free(z); free(y);
                return GG_INTERNAL_ERROR;
            }
            for (uint64_t i = 0; i < n; i++) {
                double zi = (double)z[i];
                double sig = zi >= 0.0 ? 1.0 / (1.0 + exp(-zi)) : exp(zi) / (1.0 + exp(zi));
                g[i] = (float)((double)upstream * (sig - (double)y[i]) / (double)n);
            }
            free(z); free(y);

            ga_handle dA = 0;
            ga_status st = make_shaped_like(G->nodes[nd.p0].tensor, g, n, &dA);
            free(g);
            if (st != GA_SUCCESS) return map_ga(st);
            return push_owned(G, nd.p0, dA);
        }

        /* dL/dz_i = dL/dloss * (softmax(z_i) - y_i) / rows. Target constant. */
        case OP_CCE_LOGITS: {
            float upstream = 0.0f;
            if (!read_scalar(dC, &upstream)) return GG_INTERNAL_ERROR;
            uint64_t n = 0, ndim = 0, written = 0;
            if (ga_tensor_numel(G->nodes[nd.p0].tensor, &n) != GA_SUCCESS || n == 0) return GG_INTERNAL_ERROR;
            int64_t dims[GA_MAX_RANK];
            if (ga_tensor_ndim(G->nodes[nd.p0].tensor, &ndim) != GA_SUCCESS || ndim != 2) return GG_INTERNAL_ERROR;
            if (ga_tensor_shape(G->nodes[nd.p0].tensor, (ga_i64_out){ dims, GA_MAX_RANK }, &written) != GA_SUCCESS) return GG_INTERNAL_ERROR;
            uint64_t rows = (uint64_t)dims[0], cols = (uint64_t)dims[1];

            float* g = (float*)malloc((size_t)n * sizeof(float));
            float* z = (float*)malloc((size_t)n * sizeof(float));
            float* y = (float*)malloc((size_t)n * sizeof(float));
            if (!g || !z || !y) { free(g); free(z); free(y); return GG_OUT_OF_MEMORY; }
            if (!read_all(G->nodes[nd.p0].tensor, n, z) || !read_all(G->nodes[nd.p1].tensor, n, y)) {
                free(g); free(z); free(y);
                return GG_INTERNAL_ERROR;
            }
            for (uint64_t r = 0; r < rows; r++) {
                const float* zr = z + r * cols;
                const float* yr = y + r * cols;
                float* gr = g + r * cols;
                double max = (double)zr[0];
                for (uint64_t c = 1; c < cols; c++) if ((double)zr[c] > max) max = (double)zr[c];
                double sum = 0.0;
                for (uint64_t c = 0; c < cols; c++) sum += exp((double)zr[c] - max);
                for (uint64_t c = 0; c < cols; c++) {
                    double p = exp((double)zr[c] - max) / sum;
                    gr[c] = (float)((double)upstream * (p - (double)yr[c]) / (double)rows);
                }
            }
            free(z); free(y);

            ga_handle dA = 0;
            ga_status st = make_shaped_like(G->nodes[nd.p0].tensor, g, n, &dA);
            free(g);
            if (st != GA_SUCCESS) return map_ga(st);
            return push_owned(G, nd.p0, dA);
        }

        default:
            return GG_UNSUPPORTED;
    }
}

gg_status gg_zero_grad(gg_graph g) {
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    free_grads(G);
    return GG_SUCCESS;
}

gg_status gg_backward(gg_graph g, gg_node loss) {
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    int64_t li = node_index(G, loss);
    if (li < 0) return GG_INVALID_HANDLE;
    if (!G->nodes[li].requires_grad) return GG_NO_GRADIENT;

    uint64_t numel = 0;
    if (ga_tensor_numel(G->nodes[li].tensor, &numel) != GA_SUCCESS) return GG_INTERNAL_ERROR;
    if (numel != 1) return GG_NOT_SCALAR;

    /* Gradients are recomputed from scratch on every call. */
    free_grads(G);

    ga_handle seed = make_scalar(1.0f);
    if (!seed) return GG_OUT_OF_MEMORY;
    G->nodes[li].grad = seed;

    for (int64_t i = G->count - 1; i >= 0; i--) {
        if (G->nodes[i].grad == 0) continue;
        if (!G->nodes[i].requires_grad) continue;
        gg_status st = backward_node(G, i);
        if (st != GG_SUCCESS) return st;
    }
    return GG_SUCCESS;
}

/* ---- inspection -------------------------------------------------------- */

gg_status gg_node_tensor(gg_graph g, gg_node n, ga_handle* out_tensor) {
    if (!out_tensor) return GG_INVALID_ARGUMENT;
    *out_tensor = 0;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    int64_t idx = node_index(G, n);
    if (idx < 0) return GG_INVALID_HANDLE;
    *out_tensor = G->nodes[idx].tensor;
    return GG_SUCCESS;
}

gg_status gg_node_grad(gg_graph g, gg_node n, ga_handle* out_grad) {
    if (!out_grad) return GG_INVALID_ARGUMENT;
    *out_grad = 0;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    int64_t idx = node_index(G, n);
    if (idx < 0) return GG_INVALID_HANDLE;
    *out_grad = G->nodes[idx].grad;
    return GG_SUCCESS;
}

gg_status gg_node_requires_grad(gg_graph g, gg_node n, int32_t* out_requires_grad) {
    if (!out_requires_grad) return GG_INVALID_ARGUMENT;
    *out_requires_grad = 0;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    int64_t idx = node_index(G, n);
    if (idx < 0) return GG_INVALID_HANDLE;
    *out_requires_grad = G->nodes[idx].requires_grad;
    return GG_SUCCESS;
}

gg_status gg_node_scalar(gg_graph g, gg_node n, float* out_value) {
    if (!out_value) return GG_INVALID_ARGUMENT;
    *out_value = 0.0f;
    gg_graph_slot* G = graph_of(g);
    if (!G) return GG_INVALID_HANDLE;
    int64_t idx = node_index(G, n);
    if (idx < 0) return GG_INVALID_HANDLE;
    uint64_t numel = 0;
    if (ga_tensor_numel(G->nodes[idx].tensor, &numel) != GA_SUCCESS) return GG_INTERNAL_ERROR;
    if (numel != 1) return GG_NOT_SCALAR;
    if (!read_scalar(G->nodes[idx].tensor, out_value)) return GG_INTERNAL_ERROR;
    return GG_SUCCESS;
}
