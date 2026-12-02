/* GooseTrain 0.2.0 — optimizer core (C11).
 *
 * This file owns optimizer state, validates a whole step before touching a
 * parameter, and delegates every parameter read/write to GooseTensor and every
 * gradient lookup to GooseNeural. It performs no autograd work of its own.
 *
 * Parameter identity is gn_parameter (tagged, from GooseNeural), not a tensor
 * handle. Moment tensors are ordinary GooseTensor handles owned by this
 * registry and released on optimizer destruction.
 *
 * Threading: the registry is process-global and unlocked, and the package
 * sidecar declares main_thread_only = true.
 */

#include "goose_train_optimizers.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define GT_OPTIMIZER_TAG     0x4F50000000000000ULL /* "OP" */
#define GT_OPTIMIZER_MASK    0xFFFF000000000000ULL
#define GT_OPTIMIZER_PAYLOAD 0x0000FFFFFFFFFFFFULL

typedef struct {
    gn_parameter parameter;   /* stable identity, owned by GooseNeural */
    ga_handle first;          /* Momentum velocity, or Adam m */
    ga_handle second;         /* Adam v */
    uint64_t steps;           /* per-parameter updates, Adam's t */
    uint64_t numel;
    int ndim;
    int64_t shape[GA_MAX_RANK];
} gt_param_slot;

typedef struct {
    uint64_t id;
    int live;
    int32_t kind;
    double learning_rate;
    double momentum;
    double beta1;
    double beta2;
    double epsilon;
    uint64_t updates;         /* successful step calls */
    uint64_t last_graph;      /* graph of the previous successful step */
    gt_param_slot* params;
    uint64_t param_count;
    uint64_t param_capacity;
} gt_optimizer_slot;

static gt_optimizer_slot* g_optimizers = NULL;
static uint64_t g_optimizer_count = 0;       /* high-water mark */
static uint64_t g_optimizer_capacity = 0;
static uint64_t g_next_optimizer = 1;
static uint64_t g_live_optimizers = 0;
static uint64_t g_live_parameters = 0;

/* ---- status mapping ---------------------------------------------------- */

static gt_status from_ga(ga_status status) {
    switch (status) {
        case GA_SUCCESS:          return GT_SUCCESS;
        case GA_INVALID_ARGUMENT: return GT_INVALID_ARGUMENT;
        case GA_OUT_OF_MEMORY:    return GT_OUT_OF_MEMORY;
        case GA_INVALID_HANDLE:   return GT_INVALID_HANDLE;
        case GA_SHAPE_MISMATCH:   return GT_SHAPE_MISMATCH;
        case GA_BUFFER_TOO_SMALL: return GT_SHAPE_MISMATCH;
        default:                  return GT_INTERNAL_ERROR;
    }
}

static gt_status from_gn(gn_status status) {
    switch (status) {
        case GN_SUCCESS:        return GT_SUCCESS;
        case GN_INVALID_ARGUMENT: return GT_INVALID_ARGUMENT;
        case GN_OUT_OF_MEMORY:  return GT_OUT_OF_MEMORY;
        case GN_INVALID_HANDLE: return GT_INVALID_HANDLE;
        case GN_SHAPE_MISMATCH: return GT_SHAPE_MISMATCH;
        case GN_FROZEN:         return GT_INVALID_ARGUMENT;
        default:                return GT_INTERNAL_ERROR;
    }
}

/* ---- registry ---------------------------------------------------------- */

static int valid_hyperparameters(int32_t kind, double lr, double momentum,
                                 double beta1, double beta2, double epsilon) {
    if (!isfinite(lr) || lr <= 0.0) return 0;
    switch (kind) {
        case GT_KIND_SGD:
            return 1;
        case GT_KIND_MOMENTUM:
            return isfinite(momentum) && momentum >= 0.0 && momentum < 1.0;
        case GT_KIND_ADAM:
            return isfinite(beta1) && beta1 >= 0.0 && beta1 < 1.0
                && isfinite(beta2) && beta2 >= 0.0 && beta2 < 1.0
                && isfinite(epsilon) && epsilon > 0.0;
        default:
            return 0;
    }
}

static int ensure_optimizer_capacity(void) {
    if (g_optimizer_count < g_optimizer_capacity) return 1;
    uint64_t capacity = g_optimizer_capacity ? g_optimizer_capacity * 2 : 8;
    if (capacity < g_optimizer_capacity) return 0;
    gt_optimizer_slot* grown = (gt_optimizer_slot*)realloc(
        g_optimizers, (size_t)capacity * sizeof(gt_optimizer_slot));
    if (!grown) return 0;
    g_optimizers = grown;
    g_optimizer_capacity = capacity;
    return 1;
}

static gt_optimizer_slot* optimizer_of(gt_optimizer handle) {
    if ((handle & GT_OPTIMIZER_MASK) != GT_OPTIMIZER_TAG) return NULL;
    uint64_t id = handle & GT_OPTIMIZER_PAYLOAD;
    for (uint64_t i = 0; i < g_optimizer_count; i++) {
        if (g_optimizers[i].live && g_optimizers[i].id == id) return &g_optimizers[i];
    }
    return NULL;
}

static gt_optimizer encode_optimizer(uint64_t id) {
    return GT_OPTIMIZER_TAG | id;
}

static gt_param_slot* find_parameter(gt_optimizer_slot* optimizer, gn_parameter parameter) {
    for (uint64_t i = 0; i < optimizer->param_count; i++) {
        if (optimizer->params[i].parameter == parameter) return &optimizer->params[i];
    }
    return NULL;
}

static int ensure_parameter_capacity(gt_optimizer_slot* optimizer) {
    if (optimizer->param_count < optimizer->param_capacity) return 1;
    uint64_t capacity = optimizer->param_capacity ? optimizer->param_capacity * 2 : 4;
    if (capacity < optimizer->param_capacity) return 0;
    gt_param_slot* grown = (gt_param_slot*)realloc(
        optimizer->params, (size_t)capacity * sizeof(gt_param_slot));
    if (!grown) return 0;
    optimizer->params = grown;
    optimizer->param_capacity = capacity;
    return 1;
}

static gt_status make_zero_like(const gt_param_slot* parameter, ga_handle* out) {
    *out = 0;
    if (parameter->numel > (uint64_t)(SIZE_MAX / sizeof(float))) return GT_OUT_OF_MEMORY;
    float* zeros = (float*)calloc((size_t)parameter->numel, sizeof(float));
    if (!zeros) return GT_OUT_OF_MEMORY;
    ga_status status = ga_tensor_create_f32(
        (ga_f32_in){zeros, (int64_t)parameter->numel},
        (ga_i64_in){parameter->shape, parameter->ndim},
        GA_DEVICE_CPU, out);
    free(zeros);
    return from_ga(status);
}

/* ---- creation and destruction ------------------------------------------ */

gt_status gt_optimizer_create(int32_t kind, double learning_rate, double momentum,
                              double beta1, double beta2, double epsilon,
                              gt_optimizer* out_optimizer) {
    if (!out_optimizer) return GT_INVALID_ARGUMENT;
    *out_optimizer = 0;
    if (!valid_hyperparameters(kind, learning_rate, momentum, beta1, beta2, epsilon)) {
        return GT_INVALID_ARGUMENT;
    }
    if (g_next_optimizer > GT_OPTIMIZER_PAYLOAD) return GT_OUT_OF_MEMORY;

    uint64_t slot = g_optimizer_count;
    for (uint64_t i = 0; i < g_optimizer_count; i++) {
        if (!g_optimizers[i].live) { slot = i; break; }
    }
    if (slot == g_optimizer_count && !ensure_optimizer_capacity()) return GT_OUT_OF_MEMORY;

    gt_optimizer_slot* optimizer = &g_optimizers[slot];
    memset(optimizer, 0, sizeof(*optimizer));
    optimizer->id = g_next_optimizer++;
    optimizer->live = 1;
    optimizer->kind = kind;
    optimizer->learning_rate = learning_rate;
    optimizer->momentum = momentum;
    optimizer->beta1 = beta1;
    optimizer->beta2 = beta2;
    optimizer->epsilon = epsilon;
    if (slot == g_optimizer_count) g_optimizer_count++;
    g_live_optimizers++;
    *out_optimizer = encode_optimizer(optimizer->id);
    return GT_SUCCESS;
}

gt_status gt_optimizer_destroy(gt_optimizer handle) {
    gt_optimizer_slot* optimizer = optimizer_of(handle);
    if (!optimizer) return GT_INVALID_HANDLE;

    for (uint64_t i = 0; i < optimizer->param_count; i++) {
        gt_param_slot* parameter = &optimizer->params[i];
        if (parameter->first) ga_tensor_release(parameter->first);
        if (parameter->second) ga_tensor_release(parameter->second);
    }
    free(optimizer->params);
    g_live_parameters -= optimizer->param_count;
    g_live_optimizers--;
    memset(optimizer, 0, sizeof(*optimizer));
    if (g_live_optimizers == 0) {
        free(g_optimizers);
        g_optimizers = NULL;
        g_optimizer_count = 0;
        g_optimizer_capacity = 0;
    }
    return GT_SUCCESS;
}

/* ---- parameter registration -------------------------------------------- */

static void rollback_parameters(gt_optimizer_slot* optimizer, uint64_t count) {
    while (optimizer->param_count > count) {
        gt_param_slot* parameter = &optimizer->params[--optimizer->param_count];
        if (parameter->first) ga_tensor_release(parameter->first);
        if (parameter->second) ga_tensor_release(parameter->second);
        g_live_parameters--;
        memset(parameter, 0, sizeof(*parameter));
    }
}

static gt_status add_parameter_record(gt_optimizer_slot* optimizer, gn_parameter parameter) {
    ga_handle value = 0;
    gt_status status = from_gn(gn_parameter_value(parameter, &value));
    if (status != GT_SUCCESS) return status;
    if (find_parameter(optimizer, parameter)) return GT_DUPLICATE_PARAMETER;

    uint64_t ndim = 0;
    if (ga_tensor_ndim(value, &ndim) != GA_SUCCESS) return GT_INVALID_HANDLE;
    if (ndim < 1 || ndim > GA_MAX_RANK) return GT_SHAPE_MISMATCH;

    int64_t shape[GA_MAX_RANK] = {0, 0, 0, 0};
    uint64_t written = 0;
    if (ga_tensor_shape(value, (ga_i64_out){shape, GA_MAX_RANK}, &written) != GA_SUCCESS) {
        return GT_INVALID_HANDLE;
    }
    uint64_t numel = 0;
    if (ga_tensor_numel(value, &numel) != GA_SUCCESS || numel == 0) return GT_INVALID_HANDLE;

    gt_param_slot prepared;
    memset(&prepared, 0, sizeof(prepared));
    prepared.parameter = parameter;
    prepared.numel = numel;
    prepared.ndim = (int)ndim;
    for (int i = 0; i < (int)ndim; i++) prepared.shape[i] = shape[i];

    if (optimizer->kind == GT_KIND_MOMENTUM || optimizer->kind == GT_KIND_ADAM) {
        status = make_zero_like(&prepared, &prepared.first);
        if (status != GT_SUCCESS) return status;
    }
    if (optimizer->kind == GT_KIND_ADAM) {
        status = make_zero_like(&prepared, &prepared.second);
        if (status != GT_SUCCESS) {
            ga_tensor_release(prepared.first);
            return status;
        }
    }

    if (!ensure_parameter_capacity(optimizer)) {
        if (prepared.first) ga_tensor_release(prepared.first);
        if (prepared.second) ga_tensor_release(prepared.second);
        return GT_OUT_OF_MEMORY;
    }

    optimizer->params[optimizer->param_count++] = prepared;
    g_live_parameters++;
    return GT_SUCCESS;
}

gt_status gt_optimizer_add_parameter(gt_optimizer handle, gn_parameter parameter) {
    gt_optimizer_slot* optimizer = optimizer_of(handle);
    if (!optimizer) return GT_INVALID_HANDLE;
    return add_parameter_record(optimizer, parameter);
}

static gt_status add_layer_records(gt_optimizer_slot* optimizer, gn_linear layer) {
    gn_parameter weight = 0;
    gn_parameter bias = 0;
    gt_status status = from_gn(gn_linear_parameter(layer, GN_ROLE_WEIGHT, &weight));
    if (status != GT_SUCCESS) return status;
    status = from_gn(gn_linear_parameter(layer, GN_ROLE_BIAS, &bias));
    if (status != GT_SUCCESS) return status;

    uint64_t before = optimizer->param_count;
    status = add_parameter_record(optimizer, weight);
    if (status != GT_SUCCESS) return status;
    status = add_parameter_record(optimizer, bias);
    if (status != GT_SUCCESS) rollback_parameters(optimizer, before);
    return status;
}

gt_status gt_optimizer_add_layer(gt_optimizer handle, gn_linear layer) {
    gt_optimizer_slot* optimizer = optimizer_of(handle);
    if (!optimizer) return GT_INVALID_HANDLE;
    return add_layer_records(optimizer, layer);
}

gt_status gt_optimizer_add_sequential(gt_optimizer handle, gn_sequential model) {
    gt_optimizer_slot* optimizer = optimizer_of(handle);
    if (!optimizer) return GT_INVALID_HANDLE;

    uint64_t linear_count = 0;
    gt_status status = from_gn(gn_sequential_linear_count(model, &linear_count));
    if (status != GT_SUCCESS) return status;

    uint64_t before = optimizer->param_count;
    for (uint64_t i = 0; i < linear_count; i++) {
        gn_linear layer = 0;
        status = from_gn(gn_sequential_linear_at(model, i, &layer));
        if (status != GT_SUCCESS) {
            rollback_parameters(optimizer, before);
            return status;
        }
        status = add_layer_records(optimizer, layer);
        if (status != GT_SUCCESS) {
            rollback_parameters(optimizer, before);
            return status;
        }
    }
    return GT_SUCCESS;
}

/* ---- inspection -------------------------------------------------------- */

gt_status gt_optimizer_parameter_count(gt_optimizer handle, uint64_t* out_count) {
    if (!out_count) return GT_INVALID_ARGUMENT;
    *out_count = 0;
    gt_optimizer_slot* optimizer = optimizer_of(handle);
    if (!optimizer) return GT_INVALID_HANDLE;
    *out_count = optimizer->param_count;
    return GT_SUCCESS;
}

gt_status gt_optimizer_step_count(gt_optimizer handle, uint64_t* out_steps) {
    if (!out_steps) return GT_INVALID_ARGUMENT;
    *out_steps = 0;
    gt_optimizer_slot* optimizer = optimizer_of(handle);
    if (!optimizer) return GT_INVALID_HANDLE;
    *out_steps = optimizer->updates;
    return GT_SUCCESS;
}

static gt_status copy_out(ga_handle source, ga_f32_out dst, uint64_t numel) {
    if (dst.len == 0) return GT_SUCCESS;            /* "not requested" */
    if (dst.len < (int64_t)numel) return GT_SHAPE_MISMATCH;
    if (!dst.data) return GT_INVALID_ARGUMENT;
    uint64_t written = 0;
    return from_ga(ga_tensor_copy_f32(source, dst, &written));
}

gt_status gt_optimizer_parameter_state(gt_optimizer handle, gn_parameter parameter,
                                       ga_f32_out first, ga_f32_out second,
                                       uint64_t* out_steps, uint64_t* out_numel) {
    if (out_steps) *out_steps = 0;
    if (out_numel) *out_numel = 0;
    gt_optimizer_slot* optimizer = optimizer_of(handle);
    if (!optimizer) return GT_INVALID_HANDLE;
    gt_param_slot* slot = find_parameter(optimizer, parameter);
    if (!slot) return GT_INVALID_HANDLE;

    if (out_steps) *out_steps = slot->steps;
    if (out_numel) *out_numel = slot->numel;
    if (optimizer->kind == GT_KIND_SGD) return GT_SUCCESS;

    gt_status status = copy_out(slot->first, first, slot->numel);
    if (status != GT_SUCCESS) return status;
    if (optimizer->kind == GT_KIND_ADAM) return copy_out(slot->second, second, slot->numel);
    return GT_SUCCESS;
}

gt_status gt_optimizer_live_stats(uint64_t* out_optimizers, uint64_t* out_parameters,
                                  uint64_t* out_state_bytes) {
    if (out_optimizers) *out_optimizers = g_live_optimizers;
    if (out_parameters) *out_parameters = g_live_parameters;
    if (out_state_bytes) {
        *out_state_bytes = g_live_optimizers * (uint64_t)sizeof(gt_optimizer_slot)
                         + g_live_parameters * (uint64_t)sizeof(gt_param_slot);
    }
    return GT_SUCCESS;
}

/* ---- one step ---------------------------------------------------------- */

typedef struct {
    gt_param_slot* parameter;
    ga_handle value;
    float* p;
    float* g;
    float* first;
    float* second;
    int active;
} step_stage;

static int all_finite(const float* values, uint64_t count) {
    for (uint64_t i = 0; i < count; i++) {
        if (!isfinite((double)values[i])) return 0;
    }
    return 1;
}

static gt_status read_into(ga_handle source, float* dst, uint64_t numel) {
    uint64_t written = 0;
    return from_ga(ga_tensor_copy_f32(source, (ga_f32_out){dst, (int64_t)numel}, &written));
}

static gt_status same_shape(ga_handle tensor, const gt_param_slot* parameter) {
    uint64_t ndim = 0;
    if (ga_tensor_ndim(tensor, &ndim) != GA_SUCCESS) return GT_INVALID_HANDLE;
    if (ndim != (uint64_t)parameter->ndim) return GT_SHAPE_MISMATCH;
    int64_t shape[GA_MAX_RANK] = {0, 0, 0, 0};
    uint64_t written = 0;
    if (ga_tensor_shape(tensor, (ga_i64_out){shape, GA_MAX_RANK}, &written) != GA_SUCCESS) {
        return GT_INVALID_HANDLE;
    }
    for (int i = 0; i < parameter->ndim; i++) {
        if (shape[i] != parameter->shape[i]) return GT_SHAPE_MISMATCH;
    }
    return GT_SUCCESS;
}

static gt_status gradient_for(gg_graph graph, gn_parameter parameter, ga_handle* out) {
    *out = 0;
    gn_linear layer = 0;
    int32_t role = 0;
    gt_status status = from_gn(gn_parameter_layer(parameter, &layer));
    if (status != GT_SUCCESS) return status;
    status = from_gn(gn_parameter_role(parameter, &role));
    if (status != GT_SUCCESS) return status;
    gn_status result = role == GN_ROLE_WEIGHT
        ? gn_linear_weight_grad(graph, layer, out)
        : gn_linear_bias_grad(graph, layer, out);
    if (result == GN_FROZEN) return GT_UNSUPPORTED;   /* treated as frozen by caller */
    return from_gn(result);
}

static void free_step(step_stage* stages, float* scratch) {
    free(stages);
    free(scratch);
}

gt_status gt_optimizer_step(gt_optimizer handle, gg_graph graph) {
    gt_optimizer_slot* optimizer = optimizer_of(handle);
    if (!optimizer) return GT_INVALID_HANDLE;

    uint64_t node_count = 0;
    if (gg_graph_node_count(graph, &node_count) != GG_SUCCESS) return GT_INVALID_HANDLE;
    if (optimizer->last_graph == graph) return GT_GRAPH_ALREADY_STEPPED;
    if (optimizer->updates == UINT64_MAX) return GT_STEP_OVERFLOW;

    /* Pass 0: every identity must resolve and every trainable parameter must
     * fit the step counter and a finite staging buffer. */
    uint64_t active = 0;
    uint64_t total = 0;
    for (uint64_t i = 0; i < optimizer->param_count; i++) {
        gt_param_slot* parameter = &optimizer->params[i];
        gn_linear layer = 0;
        int32_t role = 0;
        int32_t trainable = 0;
        if (gn_parameter_layer(parameter->parameter, &layer) != GN_SUCCESS) return GT_INVALID_HANDLE;
        if (gn_parameter_role(parameter->parameter, &role) != GN_SUCCESS) return GT_INVALID_HANDLE;
        if (gn_parameter_trainable(parameter->parameter, &trainable) != GN_SUCCESS) {
            return GT_INVALID_HANDLE;
        }
        if (!trainable) continue;
        if (parameter->steps == UINT64_MAX) return GT_STEP_OVERFLOW;
        if (parameter->numel > UINT64_MAX - total) return GT_OUT_OF_MEMORY;
        total += parameter->numel;
        active++;
    }

    /* A step with nothing trainable is still a successful, consumed graph. */
    if (active == 0) {
        optimizer->updates++;
        optimizer->last_graph = graph;
        return GT_SUCCESS;
    }

    uint64_t width = optimizer->kind == GT_KIND_SGD ? 2
                   : optimizer->kind == GT_KIND_MOMENTUM ? 3 : 4;
    if (total > (uint64_t)(SIZE_MAX / sizeof(float)) / width) return GT_OUT_OF_MEMORY;

    step_stage* stages = (step_stage*)calloc((size_t)active, sizeof(step_stage));
    float* scratch = (float*)malloc((size_t)total * (size_t)width * sizeof(float));
    if (!stages || !scratch) { free_step(stages, scratch); return GT_OUT_OF_MEMORY; }

    /* Partition one scratch block into p, g, first, second per parameter. */
    float* cursor = scratch;
    uint64_t s = 0;
    for (uint64_t i = 0; i < optimizer->param_count; i++) {
        gt_param_slot* parameter = &optimizer->params[i];
        int32_t trainable = 0;
        if (gn_parameter_trainable(parameter->parameter, &trainable) != GN_SUCCESS) {
            free_step(stages, scratch); return GT_INVALID_HANDLE;
        }
        if (!trainable) continue;
        stages[s].parameter = parameter;
        stages[s].p = cursor; cursor += parameter->numel;
        stages[s].g = cursor; cursor += parameter->numel;
        if (width >= 3) { stages[s].first = cursor; cursor += parameter->numel; }
        if (width == 4) { stages[s].second = cursor; cursor += parameter->numel; }
        s++;
    }

    /* Pass 1: validate and compute every new value into scratch. Nothing is
     * written to a parameter or a moment tensor here. */
    for (uint64_t i = 0; i < active; i++) {
        step_stage* stage = &stages[i];
        gt_param_slot* parameter = stage->parameter;

        int32_t trainable = 0;
        if (gn_parameter_trainable(parameter->parameter, &trainable) != GN_SUCCESS) {
            free_step(stages, scratch); return GT_INVALID_HANDLE;
        }
        if (!trainable) continue;                     /* frozen before the step */

        gt_status status = from_gn(gn_parameter_value(parameter->parameter, &stage->value));
        if (status != GT_SUCCESS) { free_step(stages, scratch); return status; }

        ga_handle gradient = 0;
        status = gradient_for(graph, parameter->parameter, &gradient);
        if (status == GT_UNSUPPORTED) continue;       /* frozen between passes */
        if (status != GT_SUCCESS) { free_step(stages, scratch); return status; }
        if (gradient == 0) { free_step(stages, scratch); return GT_NO_GRADIENT; }

        status = same_shape(stage->value, parameter);
        if (status != GT_SUCCESS) { free_step(stages, scratch); return status; }
        status = same_shape(gradient, parameter);
        if (status != GT_SUCCESS) { free_step(stages, scratch); return status; }

        status = read_into(stage->value, stage->p, parameter->numel);
        if (status != GT_SUCCESS) { free_step(stages, scratch); return status; }
        status = read_into(gradient, stage->g, parameter->numel);
        if (status != GT_SUCCESS) { free_step(stages, scratch); return status; }
        if (!all_finite(stage->p, parameter->numel)) { free_step(stages, scratch); return GT_NON_FINITE; }
        if (!all_finite(stage->g, parameter->numel)) { free_step(stages, scratch); return GT_NON_FINITE; }

        if (width >= 3) {
            status = read_into(parameter->first, stage->first, parameter->numel);
            if (status != GT_SUCCESS) { free_step(stages, scratch); return status; }
            if (!all_finite(stage->first, parameter->numel)) { free_step(stages, scratch); return GT_NON_FINITE; }
        }
        if (width == 4) {
            status = read_into(parameter->second, stage->second, parameter->numel);
            if (status != GT_SUCCESS) { free_step(stages, scratch); return status; }
            if (!all_finite(stage->second, parameter->numel)) { free_step(stages, scratch); return GT_NON_FINITE; }
        }

        double t = (double)(parameter->steps + 1);
        double bias1 = 1.0;
        double bias2 = 1.0;
        if (optimizer->kind == GT_KIND_ADAM) {
            bias1 = 1.0 - pow(optimizer->beta1, t);
            bias2 = 1.0 - pow(optimizer->beta2, t);
            if (!(bias1 > 0.0) || !(bias2 > 0.0)) { free_step(stages, scratch); return GT_INTERNAL_ERROR; }
        }

        for (uint64_t j = 0; j < parameter->numel; j++) {
            double p = (double)stage->p[j];
            double g = (double)stage->g[j];
            double next = p;
            if (optimizer->kind == GT_KIND_SGD) {
                next = p - optimizer->learning_rate * g;
            } else if (optimizer->kind == GT_KIND_MOMENTUM) {
                double v = optimizer->momentum * (double)stage->first[j] + g;
                stage->first[j] = (float)v;
                next = p - optimizer->learning_rate * v;
            } else {
                double m = optimizer->beta1 * (double)stage->first[j] + (1.0 - optimizer->beta1) * g;
                double v = optimizer->beta2 * (double)stage->second[j] + (1.0 - optimizer->beta2) * g * g;
                stage->first[j] = (float)m;
                stage->second[j] = (float)v;
                next = p - optimizer->learning_rate * (m / bias1) / (sqrt(v / bias2) + optimizer->epsilon);
            }
            if (!isfinite(next)) { free_step(stages, scratch); return GT_NON_FINITE; }
            stage->p[j] = (float)next;
        }
        if (width >= 3 && !all_finite(stage->first, parameter->numel)) {
            free_step(stages, scratch); return GT_NON_FINITE;
        }
        if (width == 4 && !all_finite(stage->second, parameter->numel)) {
            free_step(stages, scratch); return GT_NON_FINITE;
        }
        stage->active = 1;
    }

    /* Pass 2: commit. Every precondition was checked above. A live borrowed
     * handle with the same numel cannot fail here in this single-threaded
     * registry, but report it rather than hiding a broken invariant. */
    for (uint64_t i = 0; i < active; i++) {
        step_stage* stage = &stages[i];
        if (!stage->active) continue;
        gt_param_slot* parameter = stage->parameter;
        ga_status written = ga_tensor_set_f32(
            stage->value, (ga_f32_in){stage->p, (int64_t)parameter->numel});
        if (written != GA_SUCCESS) { free_step(stages, scratch); return from_ga(written); }
        if (width >= 3) {
            written = ga_tensor_set_f32(
                parameter->first, (ga_f32_in){stage->first, (int64_t)parameter->numel});
            if (written != GA_SUCCESS) { free_step(stages, scratch); return from_ga(written); }
        }
        if (width == 4) {
            written = ga_tensor_set_f32(
                parameter->second, (ga_f32_in){stage->second, (int64_t)parameter->numel});
            if (written != GA_SUCCESS) { free_step(stages, scratch); return from_ga(written); }
        }
        parameter->steps++;
    }

    optimizer->updates++;
    optimizer->last_graph = graph;
    free_step(stages, scratch);
    return GT_SUCCESS;
}
