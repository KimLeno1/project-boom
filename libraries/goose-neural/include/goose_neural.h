#ifndef GOOSE_NEURAL_H
#define GOOSE_NEURAL_H

#include <stdint.h>
#include "goose_grad.h"

typedef int32_t gn_status;
enum { GN_SUCCESS = 0, GN_INVALID_ARGUMENT = 1, GN_OUT_OF_MEMORY = 2, GN_INVALID_HANDLE = 3, GN_SHAPE_MISMATCH = 4, GN_BACKEND_ERROR = 5, GN_FROZEN = 6 };
enum { GN_INIT_ZERO = 0, GN_INIT_XAVIER_UNIFORM = 1, GN_INIT_HE_UNIFORM = 2 };
typedef uint64_t gn_linear;
typedef uint64_t gn_sequential;

gn_status gn_linear_create(int64_t input_features, int64_t output_features, int32_t initializer, uint64_t seed, gn_linear* out);
/* Wraps caller tensors with shapes [input_features, output_features] and
 * [1, output_features]. The layer retains both values. */
gn_status gn_linear_create_from_tensors(ga_handle weight, ga_handle bias, gn_linear* out);
gn_status gn_linear_destroy(gn_linear layer);
gn_status gn_linear_set_trainable(gn_linear layer, int32_t trainable);
gn_status gn_linear_weight(gn_linear layer, ga_handle* out);
gn_status gn_linear_bias(gn_linear layer, ga_handle* out);
gn_status gn_linear_forward(gg_graph graph, gn_linear layer, gg_node input, gg_node* out);
gn_status gn_linear_weight_grad(gg_graph graph, gn_linear layer, ga_handle* out);
gn_status gn_linear_bias_grad(gg_graph graph, gn_linear layer, ga_handle* out);

/* ---- stable parameter identity -----------------------------------------
 *
 * A gn_parameter is a tagged 64-bit token, not a tensor or layer handle.
 *   bits 63..48 = 0x474E ("GN")
 *   bits 47..1  = layer id
 *   bit  0      = role (0 weight, 1 bias)
 * Layer ids are allocated monotonically and never reused, so an identity
 * from a destroyed layer resolves to GN_INVALID_HANDLE and can never alias a
 * later layer. An optimizer therefore keys its state by identity rather than
 * by a numerical handle that could collide with another registry.
 *
 * gn_parameter_value returns the layer-owned tensor, BORROWED. The caller must
 * not release it: GooseNeural keeps ownership and releases it at layer
 * destruction. */
enum { GN_ROLE_WEIGHT = 0, GN_ROLE_BIAS = 1 };
typedef uint64_t gn_parameter;

gn_status gn_linear_parameter(gn_linear layer, int32_t role, gn_parameter* out_parameter);
gn_status gn_parameter_layer(gn_parameter parameter, gn_linear* out_layer);
gn_status gn_parameter_role(gn_parameter parameter, int32_t* out_role);
gn_status gn_parameter_value(gn_parameter parameter, ga_handle* out_tensor);
gn_status gn_parameter_trainable(gn_parameter parameter, int32_t* out_trainable);

gn_status gn_sequential_create(gn_sequential* out);
gn_status gn_sequential_destroy(gn_sequential model);
gn_status gn_sequential_add_linear(gn_sequential model, gn_linear layer);
gn_status gn_sequential_add_relu(gn_sequential model);
gn_status gn_sequential_add_sigmoid(gn_sequential model);
gn_status gn_sequential_add_tanh(gn_sequential model);
gn_status gn_sequential_add_softmax(gn_sequential model);
gn_status gn_sequential_linear_count(gn_sequential model, uint64_t* out_count);
gn_status gn_sequential_linear_at(gn_sequential model, uint64_t index, gn_linear* out_layer);
gn_status gn_sequential_forward(gg_graph graph, gn_sequential model, gg_node input, gg_node* out);

#endif
