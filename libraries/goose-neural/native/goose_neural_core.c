#include "goose_neural.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#define GN_MAX_LAYERS 128
#define GN_MAX_MODELS 32
#define GN_MAX_MODEL_LAYERS 32

enum { KIND_LINEAR = 0, KIND_RELU, KIND_SIGMOID, KIND_TANH, KIND_SOFTMAX };

typedef struct { uint64_t id; int live; int trainable; int64_t input_features; int64_t output_features; ga_handle weight; ga_handle bias; gg_graph last_graph; gg_node weight_node; gg_node bias_node; } linear_slot;
typedef struct { uint64_t id; int live; int count; int kinds[GN_MAX_MODEL_LAYERS]; gn_linear layers[GN_MAX_MODEL_LAYERS]; } sequential_slot;

static linear_slot g_layers[GN_MAX_LAYERS];
static sequential_slot g_models[GN_MAX_MODELS];
static uint64_t g_next_layer = 1;
static uint64_t g_next_model = 1;

static linear_slot* layer_of(gn_linear id) { for (int i = 0; i < GN_MAX_LAYERS; i++) if (g_layers[i].live && g_layers[i].id == id) return &g_layers[i]; return NULL; }
static sequential_slot* model_of(gn_sequential id) { for (int i = 0; i < GN_MAX_MODELS; i++) if (g_models[i].live && g_models[i].id == id) return &g_models[i]; return NULL; }
static gn_status from_gg(gg_status status) { if (status == GG_SUCCESS) return GN_SUCCESS; if (status == GG_INVALID_HANDLE) return GN_INVALID_HANDLE; if (status == GG_SHAPE_MISMATCH || status == GG_UNSUPPORTED) return GN_SHAPE_MISMATCH; if (status == GG_OUT_OF_MEMORY) return GN_OUT_OF_MEMORY; return GN_BACKEND_ERROR; }
static uint64_t next_random(uint64_t* state) { *state ^= *state << 13; *state ^= *state >> 7; *state ^= *state << 17; return *state; }
static float random_signed(uint64_t* state) { return ((float)(next_random(state) >> 40) / 8388607.5f) - 1.0f; }

gn_status gn_linear_create(int64_t input_features, int64_t output_features, int32_t initializer, uint64_t seed, gn_linear* out) {
    if (!out) return GN_INVALID_ARGUMENT;
    *out = 0;
    if (input_features < 1 || output_features < 1 || (initializer < GN_INIT_ZERO || initializer > GN_INIT_HE_UNIFORM)) return GN_INVALID_ARGUMENT;
    for (int slot = 0; slot < GN_MAX_LAYERS; slot++) if (!g_layers[slot].live) {
        if (input_features > INT64_MAX / output_features) return GN_INVALID_ARGUMENT;
        int64_t count = input_features * output_features;
        float* values = (float*)malloc((size_t)count * sizeof(float));
        if (!values) return GN_OUT_OF_MEMORY;
        float limit = initializer == GN_INIT_XAVIER_UNIFORM ? sqrtf(6.0f / (float)(input_features + output_features)) : (initializer == GN_INIT_HE_UNIFORM ? sqrtf(6.0f / (float)input_features) : 0.0f);
        uint64_t state = seed ? seed : 1;
        for (int64_t i = 0; i < count; i++) values[i] = limit == 0.0f ? 0.0f : random_signed(&state) * limit;
        int64_t weight_shape[2] = { input_features, output_features };
        int64_t bias_shape[2] = { 1, output_features };
        float* zeros = (float*)calloc((size_t)output_features, sizeof(float));
        ga_handle weight = 0, bias = 0;
        ga_status create_weight = ga_tensor_create_f32((ga_f32_in){values, count}, (ga_i64_in){weight_shape, 2}, GA_DEVICE_CPU, &weight);
        ga_status create_bias = zeros ? ga_tensor_create_f32((ga_f32_in){zeros, output_features}, (ga_i64_in){bias_shape, 2}, GA_DEVICE_CPU, &bias) : GA_OUT_OF_MEMORY;
        free(values); free(zeros);
        if (create_weight != GA_SUCCESS || create_bias != GA_SUCCESS) { if (weight) ga_tensor_release(weight); if (bias) ga_tensor_release(bias); return create_weight == GA_OUT_OF_MEMORY || create_bias == GA_OUT_OF_MEMORY ? GN_OUT_OF_MEMORY : GN_BACKEND_ERROR; }
        g_layers[slot] = (linear_slot){ g_next_layer++, 1, 1, input_features, output_features, weight, bias, 0, 0, 0 };
        *out = g_layers[slot].id;
        return GN_SUCCESS;
    }
    return GN_OUT_OF_MEMORY;
}

gn_status gn_linear_create_from_tensors(ga_handle weight, ga_handle bias, gn_linear* out) {
    if (!out) return GN_INVALID_ARGUMENT;
    *out = 0;
    uint64_t weight_rank = 0, bias_rank = 0, written = 0;
    int64_t weight_shape[2] = {0, 0}, bias_shape[2] = {0, 0};
    if (ga_tensor_ndim(weight, &weight_rank) != GA_SUCCESS || ga_tensor_ndim(bias, &bias_rank) != GA_SUCCESS) return GN_INVALID_HANDLE;
    if (weight_rank != 2 || bias_rank != 2 || ga_tensor_shape(weight, (ga_i64_out){weight_shape, 2}, &written) != GA_SUCCESS || ga_tensor_shape(bias, (ga_i64_out){bias_shape, 2}, &written) != GA_SUCCESS) return GN_SHAPE_MISMATCH;
    if (bias_shape[0] != 1 || bias_shape[1] != weight_shape[1]) return GN_SHAPE_MISMATCH;
    for (int slot = 0; slot < GN_MAX_LAYERS; slot++) if (!g_layers[slot].live) {
        if (ga_tensor_retain(weight) != GA_SUCCESS || ga_tensor_retain(bias) != GA_SUCCESS) { ga_tensor_release(weight); return GN_BACKEND_ERROR; }
        g_layers[slot] = (linear_slot){ g_next_layer++, 1, 1, weight_shape[0], weight_shape[1], weight, bias, 0, 0, 0 };
        *out = g_layers[slot].id;
        return GN_SUCCESS;
    }
    return GN_OUT_OF_MEMORY;
}

gn_status gn_linear_destroy(gn_linear layer) { linear_slot* L = layer_of(layer); if (!L) return GN_INVALID_HANDLE; ga_tensor_release(L->weight); ga_tensor_release(L->bias); memset(L, 0, sizeof(*L)); return GN_SUCCESS; }
gn_status gn_linear_set_trainable(gn_linear layer, int32_t trainable) { linear_slot* L = layer_of(layer); if (!L) return GN_INVALID_HANDLE; if (trainable != 0 && trainable != 1) return GN_INVALID_ARGUMENT; L->trainable = trainable; return GN_SUCCESS; }
gn_status gn_linear_weight(gn_linear layer, ga_handle* out) { if (!out) return GN_INVALID_ARGUMENT; *out = 0; linear_slot* L = layer_of(layer); if (!L) return GN_INVALID_HANDLE; *out = L->weight; return GN_SUCCESS; }
gn_status gn_linear_bias(gn_linear layer, ga_handle* out) { if (!out) return GN_INVALID_ARGUMENT; *out = 0; linear_slot* L = layer_of(layer); if (!L) return GN_INVALID_HANDLE; *out = L->bias; return GN_SUCCESS; }

gn_status gn_linear_forward(gg_graph graph, gn_linear layer, gg_node input, gg_node* out) {
    if (!out) return GN_INVALID_ARGUMENT;
    *out = 0;
    linear_slot* L = layer_of(layer); if (!L) return GN_INVALID_HANDLE;
    ga_handle input_tensor = 0; if (gg_node_tensor(graph, input, &input_tensor) != GG_SUCCESS) return GN_INVALID_HANDLE;
    uint64_t ndim = 0, written = 0; int64_t shape[2] = {0, 0};
    if (ga_tensor_ndim(input_tensor, &ndim) != GA_SUCCESS || ndim != 2 || ga_tensor_shape(input_tensor, (ga_i64_out){shape, 2}, &written) != GA_SUCCESS) return GN_SHAPE_MISMATCH;
    if (shape[1] != L->input_features) return GN_SHAPE_MISMATCH;
    gg_node weight_node = 0, bias_node = 0, product = 0;
    gg_status status = gg_leaf(graph, L->weight, L->trainable, &weight_node);
    if (status == GG_SUCCESS) status = gg_leaf(graph, L->bias, L->trainable, &bias_node);
    if (status == GG_SUCCESS) status = gg_matmul(graph, input, weight_node, &product);
    if (status == GG_SUCCESS) status = gg_add_row_bias(graph, product, bias_node, out);
    if (status != GG_SUCCESS) return from_gg(status);
    L->last_graph = graph; L->weight_node = weight_node; L->bias_node = bias_node;
    return GN_SUCCESS;
}

static gn_status parameter_grad(gg_graph graph, gn_linear layer, int weight, ga_handle* out) { if (!out) return GN_INVALID_ARGUMENT; *out = 0; linear_slot* L = layer_of(layer); if (!L) return GN_INVALID_HANDLE; if (!L->trainable) return GN_FROZEN; if (L->last_graph != graph) return GN_INVALID_ARGUMENT; return from_gg(gg_node_grad(graph, weight ? L->weight_node : L->bias_node, out)); }
gn_status gn_linear_weight_grad(gg_graph graph, gn_linear layer, ga_handle* out) { return parameter_grad(graph, layer, 1, out); }
gn_status gn_linear_bias_grad(gg_graph graph, gn_linear layer, ga_handle* out) { return parameter_grad(graph, layer, 0, out); }

/* ---- stable parameter identity ----------------------------------------- */

#define GN_PARAMETER_TAG     0x474E000000000000ULL
#define GN_PARAMETER_MASK    0xFFFF000000000000ULL
#define GN_PARAMETER_PAYLOAD 0x0000FFFFFFFFFFFFULL

static int decode_parameter(gn_parameter parameter, linear_slot** out_layer, int32_t* out_role) {
    if ((parameter & GN_PARAMETER_MASK) != GN_PARAMETER_TAG) return 0;
    uint64_t payload = parameter & GN_PARAMETER_PAYLOAD;
    int32_t role = (int32_t)(payload & 1u);
    linear_slot* L = layer_of(payload >> 1);
    if (!L) return 0;
    if (out_role) *out_role = role;
    if (out_layer) *out_layer = L;
    return 1;
}

gn_status gn_linear_parameter(gn_linear layer, int32_t role, gn_parameter* out_parameter) {
    if (!out_parameter) return GN_INVALID_ARGUMENT;
    *out_parameter = 0;
    if (role != GN_ROLE_WEIGHT && role != GN_ROLE_BIAS) return GN_INVALID_ARGUMENT;
    linear_slot* L = layer_of(layer);
    if (!L) return GN_INVALID_HANDLE;
    if (L->id > (GN_PARAMETER_PAYLOAD >> 1)) return GN_BACKEND_ERROR;
    *out_parameter = GN_PARAMETER_TAG | (L->id << 1) | (uint64_t)role;
    return GN_SUCCESS;
}

gn_status gn_parameter_layer(gn_parameter parameter, gn_linear* out_layer) {
    if (!out_layer) return GN_INVALID_ARGUMENT;
    *out_layer = 0;
    linear_slot* L = NULL;
    if (!decode_parameter(parameter, &L, NULL)) return GN_INVALID_HANDLE;
    *out_layer = L->id;
    return GN_SUCCESS;
}

gn_status gn_parameter_role(gn_parameter parameter, int32_t* out_role) {
    if (!out_role) return GN_INVALID_ARGUMENT;
    *out_role = -1;
    int32_t role = 0;
    if (!decode_parameter(parameter, NULL, &role)) return GN_INVALID_HANDLE;
    *out_role = role;
    return GN_SUCCESS;
}

gn_status gn_parameter_value(gn_parameter parameter, ga_handle* out_tensor) {
    if (!out_tensor) return GN_INVALID_ARGUMENT;
    *out_tensor = 0;
    linear_slot* L = NULL;
    int32_t role = 0;
    if (!decode_parameter(parameter, &L, &role)) return GN_INVALID_HANDLE;
    *out_tensor = role == GN_ROLE_WEIGHT ? L->weight : L->bias;
    return GN_SUCCESS;
}

gn_status gn_parameter_trainable(gn_parameter parameter, int32_t* out_trainable) {
    if (!out_trainable) return GN_INVALID_ARGUMENT;
    *out_trainable = 0;
    linear_slot* L = NULL;
    if (!decode_parameter(parameter, &L, NULL)) return GN_INVALID_HANDLE;
    *out_trainable = L->trainable;
    return GN_SUCCESS;
}

gn_status gn_sequential_create(gn_sequential* out) { if (!out) return GN_INVALID_ARGUMENT; *out = 0; for (int i = 0; i < GN_MAX_MODELS; i++) if (!g_models[i].live) { g_models[i] = (sequential_slot){g_next_model++, 1, 0, {0}, {0}}; *out = g_models[i].id; return GN_SUCCESS; } return GN_OUT_OF_MEMORY; }
gn_status gn_sequential_destroy(gn_sequential model) { sequential_slot* M = model_of(model); if (!M) return GN_INVALID_HANDLE; memset(M, 0, sizeof(*M)); return GN_SUCCESS; }
static gn_status add_part(gn_sequential model, int kind, gn_linear layer) { sequential_slot* M = model_of(model); if (!M) return GN_INVALID_HANDLE; if (M->count == GN_MAX_MODEL_LAYERS) return GN_OUT_OF_MEMORY; if (kind == KIND_LINEAR && !layer_of(layer)) return GN_INVALID_HANDLE; M->kinds[M->count] = kind; M->layers[M->count] = layer; M->count++; return GN_SUCCESS; }
gn_status gn_sequential_add_linear(gn_sequential model, gn_linear layer) { return add_part(model, KIND_LINEAR, layer); }
gn_status gn_sequential_add_relu(gn_sequential model) { return add_part(model, KIND_RELU, 0); }
gn_status gn_sequential_add_sigmoid(gn_sequential model) { return add_part(model, KIND_SIGMOID, 0); }
gn_status gn_sequential_add_tanh(gn_sequential model) { return add_part(model, KIND_TANH, 0); }
gn_status gn_sequential_add_softmax(gn_sequential model) { return add_part(model, KIND_SOFTMAX, 0); }

gn_status gn_sequential_linear_count(gn_sequential model, uint64_t* out_count) {
    if (!out_count) return GN_INVALID_ARGUMENT;
    *out_count = 0;
    sequential_slot* M = model_of(model);
    if (!M) return GN_INVALID_HANDLE;
    uint64_t count = 0;
    for (int i = 0; i < M->count; i++) {
        if (M->kinds[i] == KIND_LINEAR) count++;
    }
    *out_count = count;
    return GN_SUCCESS;
}

gn_status gn_sequential_linear_at(gn_sequential model, uint64_t index, gn_linear* out_layer) {
    if (!out_layer) return GN_INVALID_ARGUMENT;
    *out_layer = 0;
    sequential_slot* M = model_of(model);
    if (!M) return GN_INVALID_HANDLE;
    uint64_t seen = 0;
    for (int i = 0; i < M->count; i++) {
        if (M->kinds[i] == KIND_LINEAR) {
            if (seen == index) {
                *out_layer = M->layers[i];
                return GN_SUCCESS;
            }
            seen++;
        }
    }
    return GN_INVALID_ARGUMENT;
}

gn_status gn_sequential_forward(gg_graph graph, gn_sequential model, gg_node input, gg_node* out) { if (!out) return GN_INVALID_ARGUMENT; *out = 0; sequential_slot* M = model_of(model); if (!M) return GN_INVALID_HANDLE; gg_node value = input; for (int i = 0; i < M->count; i++) { gn_status status = GN_SUCCESS; if (M->kinds[i] == KIND_LINEAR) status = gn_linear_forward(graph, M->layers[i], value, &value); else { gg_status result = M->kinds[i] == KIND_RELU ? gg_relu(graph, value, &value) : M->kinds[i] == KIND_SIGMOID ? gg_sigmoid(graph, value, &value) : M->kinds[i] == KIND_TANH ? gg_tanh(graph, value, &value) : gg_softmax_last(graph, value, &value); status = from_gg(result); } if (status != GN_SUCCESS) return status; } *out = value; return GN_SUCCESS; }
