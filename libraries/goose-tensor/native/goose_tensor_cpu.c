/* GooseTensor 0.3.0 — CPU reference backend.
 *
 * Pure C11. There is no C++ here, so no exception can ever cross the ABI.
 * A future LibTorch backend implements this same header and must catch
 * c10::Error / std::bad_alloc at its boundary before returning a status.
 *
 * Ownership: every tensor's payload is malloc'd here and only freed by
 * ga_tensor_release. Goose never sees the pointer.
 *
 * Threading: the registry is process-global and unlocked. The package
 * sidecar declares main_thread_only = true, and Goose workers are separate
 * programs with their own globals anyway, so a handle cannot cross one.
 */

#include "goose_tensor.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#define GA_ABI_MAJOR 0
#define GA_ABI_MINOR 3
#define GA_MAX_SLOTS 1024

typedef struct {
    uint64_t id;                  /* 0 while the slot is free */
    int      live;
    uint32_t refs;                /* references held; payload freed at 0 */
    int      ndim;
    int64_t  dims[GA_MAX_RANK];
    int64_t  numel;
    float*   data;
} ga_slot;

static ga_slot  g_slots[GA_MAX_SLOTS];
static uint64_t g_next_id      = 1;
static uint64_t g_live_tensors = 0;
static uint64_t g_live_bytes   = 0;

/* ---- registry ---------------------------------------------------------- */

static int slot_of(ga_handle h) {
    if (h == 0) return -1;
    for (int i = 0; i < GA_MAX_SLOTS; i++) {
        if (g_slots[i].live && g_slots[i].id == h) return i;
    }
    return -1;
}

static int take_slot(void) {
    for (int i = 0; i < GA_MAX_SLOTS; i++) {
        if (!g_slots[i].live) return i;
    }
    return -1;
}

/* Creates a tensor from already-validated parts. Takes ownership of `buf`. */
static ga_status install(float* buf, int ndim, const int64_t* dims,
                         int64_t numel, ga_handle* out) {
    int s = take_slot();
    if (s < 0) {                       /* registry full: the caller keeps buf */
        return GA_OUT_OF_MEMORY;
    }
    ga_slot* t = &g_slots[s];
    t->live  = 1;
    t->id    = g_next_id++;
    t->refs  = 1;
    t->ndim  = ndim;
    t->numel = numel;
    t->data  = buf;
    for (int i = 0; i < ndim; i++) t->dims[i] = dims[i];
    for (int i = ndim; i < GA_MAX_RANK; i++) t->dims[i] = 0;

    g_live_tensors++;
    g_live_bytes += (uint64_t)numel * sizeof(float);
    *out = t->id;
    return GA_SUCCESS;
}

/* Allocates a payload and installs it. `dims` must already be validated. */
static ga_status make(int ndim, const int64_t* dims, int64_t numel,
                      const float* src, ga_handle* out) {
    if ((uint64_t)numel > (uint64_t)(SIZE_MAX / sizeof(float))) {
        return GA_OUT_OF_MEMORY;
    }
    float* buf = (float*)malloc((size_t)numel * sizeof(float));
    if (!buf) return GA_OUT_OF_MEMORY;

    if (src) {
        memcpy(buf, src, (size_t)numel * sizeof(float));
    } else {
        memset(buf, 0, (size_t)numel * sizeof(float));
    }

    ga_status st = install(buf, ndim, dims, numel, out);
    if (st != GA_SUCCESS) free(buf);
    return st;
}

static int dims_equal(const ga_slot* a, const ga_slot* b) {
    if (a->ndim != b->ndim) return 0;
    for (int i = 0; i < a->ndim; i++) {
        if (a->dims[i] != b->dims[i]) return 0;
    }
    return 1;
}

/* ---- identity ---------------------------------------------------------- */

ga_status ga_tensor_abi_version(uint32_t* out_major, uint32_t* out_minor) {
    if (!out_major || !out_minor) return GA_INVALID_ARGUMENT;
    *out_major = GA_ABI_MAJOR;
    *out_minor = GA_ABI_MINOR;
    return GA_SUCCESS;
}

/* ---- creation and inspection ------------------------------------------- */

ga_status ga_tensor_create_f32(ga_f32_in data, ga_i64_in shape,
                               uint32_t device, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    if (device != GA_DEVICE_CPU) return GA_DEVICE_ERROR;
    if (!shape.data) return GA_INVALID_ARGUMENT;
    if (shape.len < 1 || shape.len > GA_MAX_RANK) return GA_INVALID_ARGUMENT;

    int64_t dims[GA_MAX_RANK];
    int64_t n = 1;
    for (int i = 0; i < (int)shape.len; i++) {
        int64_t d = shape.data[i];
        if (d <= 0) return GA_INVALID_ARGUMENT;
        if (n > INT64_MAX / d) return GA_INVALID_ARGUMENT;
        n *= d;
        dims[i] = d;
    }
    if (data.len != n) return GA_SHAPE_MISMATCH;
    if (!data.data) return GA_INVALID_ARGUMENT;

    return make((int)shape.len, dims, n, data.data, out);
}

ga_status ga_tensor_ndim(ga_handle h, uint64_t* out_ndim) {
    if (!out_ndim) return GA_INVALID_ARGUMENT;
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    *out_ndim = (uint64_t)g_slots[s].ndim;
    return GA_SUCCESS;
}

ga_status ga_tensor_numel(ga_handle h, uint64_t* out_numel) {
    if (!out_numel) return GA_INVALID_ARGUMENT;
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    *out_numel = (uint64_t)g_slots[s].numel;
    return GA_SUCCESS;
}

ga_status ga_tensor_shape(ga_handle h, ga_i64_out dst, uint64_t* out_written) {
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* t = &g_slots[s];
    if (out_written) *out_written = (uint64_t)t->ndim;
    if (!dst.data || dst.len < t->ndim) return GA_BUFFER_TOO_SMALL;
    for (int i = 0; i < t->ndim; i++) dst.data[i] = t->dims[i];
    return GA_SUCCESS;
}

ga_status ga_tensor_copy_f32(ga_handle h, ga_f32_out dst, uint64_t* out_written) {
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* t = &g_slots[s];
    if (out_written) *out_written = (uint64_t)t->numel;
    if (!dst.data) return GA_INVALID_ARGUMENT;
    if (dst.len < t->numel) return GA_BUFFER_TOO_SMALL;
    memcpy(dst.data, t->data, (size_t)t->numel * sizeof(float));
    return GA_SUCCESS;
}

ga_status ga_tensor_set_f32(ga_handle h, ga_f32_in data) {
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    ga_slot* t = &g_slots[s];
    if (!data.data) return GA_INVALID_ARGUMENT;
    if (data.len != t->numel) return GA_SHAPE_MISMATCH;
    memcpy(t->data, data.data, (size_t)t->numel * sizeof(float));
    return GA_SUCCESS;
}

ga_status ga_tensor_reshape(ga_handle h, ga_i64_in shape, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* t = &g_slots[s];
    if (!shape.data) return GA_INVALID_ARGUMENT;
    if (shape.len < 1 || shape.len > GA_MAX_RANK) return GA_INVALID_ARGUMENT;

    int64_t dims[GA_MAX_RANK];
    int64_t n = 1;
    for (int i = 0; i < (int)shape.len; i++) {
        int64_t d = shape.data[i];
        if (d <= 0) return GA_INVALID_ARGUMENT;
        if (n > INT64_MAX / d) return GA_INVALID_ARGUMENT;
        n *= d;
        dims[i] = d;
    }
    if (n != t->numel) return GA_SHAPE_MISMATCH;

    return make((int)shape.len, dims, n, t->data, out);
}

/* ---- elementwise ------------------------------------------------------- */

typedef enum { GA_OP_ADD, GA_OP_SUB, GA_OP_MUL } ga_binop;

static ga_status binary(ga_handle ha, ga_handle hb, ga_binop op, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int sa = slot_of(ha), sb = slot_of(hb);
    if (sa < 0 || sb < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[sa];
    const ga_slot* b = &g_slots[sb];
    if (!dims_equal(a, b)) return GA_SHAPE_MISMATCH;

    int64_t n = a->numel;
    if ((uint64_t)n > (uint64_t)(SIZE_MAX / sizeof(float))) return GA_OUT_OF_MEMORY;
    float* buf = (float*)malloc((size_t)n * sizeof(float));
    if (!buf) return GA_OUT_OF_MEMORY;

    switch (op) {
        case GA_OP_ADD: for (int64_t i = 0; i < n; i++) buf[i] = a->data[i] + b->data[i]; break;
        case GA_OP_SUB: for (int64_t i = 0; i < n; i++) buf[i] = a->data[i] - b->data[i]; break;
        case GA_OP_MUL: for (int64_t i = 0; i < n; i++) buf[i] = a->data[i] * b->data[i]; break;
        default: free(buf); return GA_BACKEND_ERROR;
    }

    ga_status st = install(buf, a->ndim, a->dims, n, out);
    if (st != GA_SUCCESS) free(buf);
    return st;
}

ga_status ga_tensor_add(ga_handle a, ga_handle b, ga_handle* out) {
    return binary(a, b, GA_OP_ADD, out);
}
ga_status ga_tensor_sub(ga_handle a, ga_handle b, ga_handle* out) {
    return binary(a, b, GA_OP_SUB, out);
}
ga_status ga_tensor_mul(ga_handle a, ga_handle b, ga_handle* out) {
    return binary(a, b, GA_OP_MUL, out);
}

ga_status ga_tensor_mul_scalar(ga_handle ha, float scalar, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int s = slot_of(ha);
    if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[s];

    int64_t n = a->numel;
    if ((uint64_t)n > (uint64_t)(SIZE_MAX / sizeof(float))) return GA_OUT_OF_MEMORY;
    float* buf = (float*)malloc((size_t)n * sizeof(float));
    if (!buf) return GA_OUT_OF_MEMORY;
    for (int64_t i = 0; i < n; i++) buf[i] = a->data[i] * scalar;

    ga_status st = install(buf, a->ndim, a->dims, n, out);
    if (st != GA_SUCCESS) free(buf);
    return st;
}

static ga_status unary(ga_handle h, int kind, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[s];
    float* buf = (float*)malloc((size_t)a->numel * sizeof(float));
    if (!buf) return GA_OUT_OF_MEMORY;
    for (int64_t i = 0; i < a->numel; i++) {
        float x = a->data[i];
        if (kind == 0) buf[i] = x > 0.0f ? x : 0.0f;
        if (kind == 1) buf[i] = x >= 0.0f ? 1.0f / (1.0f + expf(-x)) : expf(x) / (1.0f + expf(x));
        if (kind == 2) buf[i] = tanhf(x);
    }
    ga_status st = install(buf, a->ndim, a->dims, a->numel, out);
    if (st != GA_SUCCESS) free(buf);
    return st;
}

ga_status ga_tensor_relu(ga_handle a, ga_handle* out) { return unary(a, 0, out); }
ga_status ga_tensor_sigmoid(ga_handle a, ga_handle* out) { return unary(a, 1, out); }
ga_status ga_tensor_tanh(ga_handle a, ga_handle* out) { return unary(a, 2, out); }

ga_status ga_tensor_add_row_bias(ga_handle ha, ga_handle hb, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int sa = slot_of(ha), sb = slot_of(hb);
    if (sa < 0 || sb < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[sa]; const ga_slot* b = &g_slots[sb];
    if (a->ndim != 2 || b->ndim != 2) return GA_UNSUPPORTED;
    if (b->dims[0] != 1 || a->dims[1] != b->dims[1]) return GA_SHAPE_MISMATCH;
    float* buf = (float*)malloc((size_t)a->numel * sizeof(float));
    if (!buf) return GA_OUT_OF_MEMORY;
    for (int64_t row = 0; row < a->dims[0]; row++) for (int64_t col = 0; col < a->dims[1]; col++) buf[row * a->dims[1] + col] = a->data[row * a->dims[1] + col] + b->data[col];
    ga_status st = install(buf, 2, a->dims, a->numel, out);
    if (st != GA_SUCCESS) free(buf);
    return st;
}

static ga_status activation_backward(ga_handle hx, ga_handle hu, int kind, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int sx = slot_of(hx), su = slot_of(hu);
    if (sx < 0 || su < 0) return GA_INVALID_HANDLE;
    const ga_slot* x = &g_slots[sx]; const ga_slot* u = &g_slots[su];
    if (!dims_equal(x, u)) return GA_SHAPE_MISMATCH;
    float* buf = (float*)malloc((size_t)x->numel * sizeof(float));
    if (!buf) return GA_OUT_OF_MEMORY;
    for (int64_t i = 0; i < x->numel; i++) {
        float d = kind == 0 ? (x->data[i] > 0.0f ? 1.0f : 0.0f) : (kind == 1 ? x->data[i] * (1.0f - x->data[i]) : 1.0f - x->data[i] * x->data[i]);
        buf[i] = u->data[i] * d;
    }
    ga_status st = install(buf, x->ndim, x->dims, x->numel, out);
    if (st != GA_SUCCESS) free(buf);
    return st;
}

ga_status ga_tensor_relu_backward(ga_handle input, ga_handle upstream, ga_handle* out) { return activation_backward(input, upstream, 0, out); }
ga_status ga_tensor_sigmoid_backward(ga_handle output, ga_handle upstream, ga_handle* out) { return activation_backward(output, upstream, 1, out); }
ga_status ga_tensor_tanh_backward(ga_handle output, ga_handle upstream, ga_handle* out) { return activation_backward(output, upstream, 2, out); }

/* ---- linear algebra ---------------------------------------------------- */

ga_status ga_tensor_matmul(ga_handle ha, ga_handle hb, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int sa = slot_of(ha), sb = slot_of(hb);
    if (sa < 0 || sb < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[sa];
    const ga_slot* b = &g_slots[sb];
    if (a->ndim != 2 || b->ndim != 2) return GA_UNSUPPORTED;

    int64_t m = a->dims[0], k = a->dims[1], k2 = b->dims[0], n = b->dims[1];
    if (k != k2) return GA_SHAPE_MISMATCH;
    if (m > INT64_MAX / n) return GA_INVALID_ARGUMENT;
    int64_t numel = m * n;

    if ((uint64_t)numel > (uint64_t)(SIZE_MAX / sizeof(float))) return GA_OUT_OF_MEMORY;
    float* buf = (float*)malloc((size_t)numel * sizeof(float));
    if (!buf) return GA_OUT_OF_MEMORY;

    /* ikj order: each C row is finished before the next starts, and B is
     * walked contiguously. The accumulation over p is still ascending, so
     * results are identical to the naive ijk form, only faster. */
    memset(buf, 0, (size_t)numel * sizeof(float));
    for (int64_t i = 0; i < m; i++) {
        const float* arow = a->data + i * k;
        float*       crow = buf + i * n;
        for (int64_t p = 0; p < k; p++) {
            const float av = arow[p];
            const float* brow = b->data + p * n;
            for (int64_t j = 0; j < n; j++) {
                crow[j] += av * brow[j];
            }
        }
    }

    int64_t dims[2] = { m, n };
    ga_status st = install(buf, 2, dims, numel, out);
    if (st != GA_SUCCESS) free(buf);
    return st;
}

ga_status ga_tensor_transpose(ga_handle ha, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int s = slot_of(ha);
    if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[s];
    if (a->ndim != 2) return GA_UNSUPPORTED;

    int64_t r = a->dims[0], c = a->dims[1];
    int64_t numel = a->numel;
    if ((uint64_t)numel > (uint64_t)(SIZE_MAX / sizeof(float))) return GA_OUT_OF_MEMORY;
    float* buf = (float*)malloc((size_t)numel * sizeof(float));
    if (!buf) return GA_OUT_OF_MEMORY;

    for (int64_t i = 0; i < r; i++) {
        for (int64_t j = 0; j < c; j++) {
            buf[j * r + i] = a->data[i * c + j];
        }
    }

    int64_t dims[2] = { c, r };
    ga_status st = install(buf, 2, dims, numel, out);
    if (st != GA_SUCCESS) free(buf);
    return st;
}

ga_status ga_tensor_sum(ga_handle ha, float* out_sum) {
    if (!out_sum) return GA_INVALID_ARGUMENT;
    int s = slot_of(ha);
    if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[s];
    float acc = 0.0f;
    for (int64_t i = 0; i < a->numel; i++) acc += a->data[i];
    *out_sum = acc;
    return GA_SUCCESS;
}

ga_status ga_tensor_mean(ga_handle ha, float* out_mean) {
    if (!out_mean) return GA_INVALID_ARGUMENT;
    int s = slot_of(ha);
    if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[s];
    float acc = 0.0f;
    for (int64_t i = 0; i < a->numel; i++) acc += a->data[i];
    *out_mean = acc / (float)a->numel;
    return GA_SUCCESS;
}

static ga_status reduce_axis(ga_handle h, int32_t axis, int maximum, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int s = slot_of(h); if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[s];
    if (a->ndim != 2) return GA_UNSUPPORTED;
    if (axis != 0 && axis != 1) return GA_INVALID_ARGUMENT;
    int64_t rows = a->dims[0], cols = a->dims[1];
    int64_t dims[2] = { axis == 0 ? 1 : rows, axis == 0 ? cols : 1 };
    int64_t count = dims[0] * dims[1];
    float* buf = (float*)malloc((size_t)count * sizeof(float));
    if (!buf) return GA_OUT_OF_MEMORY;
    if (axis == 0) for (int64_t c = 0; c < cols; c++) { float value = a->data[c]; for (int64_t r = 1; r < rows; r++) value = maximum && a->data[r * cols + c] > value ? a->data[r * cols + c] : (maximum ? value : value + a->data[r * cols + c]); buf[c] = value; }
    if (axis == 1) for (int64_t r = 0; r < rows; r++) { float value = a->data[r * cols]; for (int64_t c = 1; c < cols; c++) value = maximum && a->data[r * cols + c] > value ? a->data[r * cols + c] : (maximum ? value : value + a->data[r * cols + c]); buf[r] = value; }
    ga_status st = install(buf, 2, dims, count, out); if (st != GA_SUCCESS) free(buf); return st;
}

ga_status ga_tensor_sum_axis(ga_handle a, int32_t axis, ga_handle* out) { return reduce_axis(a, axis, 0, out); }
ga_status ga_tensor_max_axis(ga_handle a, int32_t axis, ga_handle* out) { return reduce_axis(a, axis, 1, out); }

ga_status ga_tensor_softmax_last(ga_handle h, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int s = slot_of(h); if (s < 0) return GA_INVALID_HANDLE;
    const ga_slot* a = &g_slots[s]; if (a->ndim != 2) return GA_UNSUPPORTED;
    int64_t rows = a->dims[0], cols = a->dims[1];
    float* buf = (float*)malloc((size_t)a->numel * sizeof(float)); if (!buf) return GA_OUT_OF_MEMORY;
    for (int64_t r = 0; r < rows; r++) { float max = a->data[r * cols]; float sum = 0.0f; for (int64_t c = 1; c < cols; c++) if (a->data[r * cols + c] > max) max = a->data[r * cols + c]; for (int64_t c = 0; c < cols; c++) { float e = expf(a->data[r * cols + c] - max); buf[r * cols + c] = e; sum += e; } for (int64_t c = 0; c < cols; c++) buf[r * cols + c] /= sum; }
    ga_status st = install(buf, 2, a->dims, a->numel, out); if (st != GA_SUCCESS) free(buf); return st;
}

ga_status ga_tensor_softmax_backward(ga_handle hy, ga_handle hu, ga_handle* out) {
    if (!out) return GA_INVALID_ARGUMENT;
    *out = 0;
    int sy = slot_of(hy), su = slot_of(hu); if (sy < 0 || su < 0) return GA_INVALID_HANDLE;
    const ga_slot* y = &g_slots[sy]; const ga_slot* u = &g_slots[su]; if (!dims_equal(y, u)) return GA_SHAPE_MISMATCH; if (y->ndim != 2) return GA_UNSUPPORTED;
    int64_t rows = y->dims[0], cols = y->dims[1]; float* buf = (float*)malloc((size_t)y->numel * sizeof(float)); if (!buf) return GA_OUT_OF_MEMORY;
    for (int64_t r = 0; r < rows; r++) { float dot = 0.0f; for (int64_t c = 0; c < cols; c++) dot += y->data[r * cols + c] * u->data[r * cols + c]; for (int64_t c = 0; c < cols; c++) buf[r * cols + c] = y->data[r * cols + c] * (u->data[r * cols + c] - dot); }
    ga_status st = install(buf, 2, y->dims, y->numel, out); if (st != GA_SUCCESS) free(buf); return st;
}

/* ---- lifetime ---------------------------------------------------------- */

ga_status ga_tensor_retain(ga_handle h) {
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    if (g_slots[s].refs == UINT32_MAX) return GA_REFCOUNT_OVERFLOW;
    g_slots[s].refs++;
    return GA_SUCCESS;
}

ga_status ga_tensor_ref_count(ga_handle h, uint64_t* out_refs) {
    if (!out_refs) return GA_INVALID_ARGUMENT;
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    *out_refs = (uint64_t)g_slots[s].refs;
    return GA_SUCCESS;
}

ga_status ga_tensor_release(ga_handle h) {
    int s = slot_of(h);
    if (s < 0) return GA_INVALID_HANDLE;
    ga_slot* t = &g_slots[s];

    /* Still held elsewhere: drop one reference and keep the payload. */
    if (t->refs > 1) {
        t->refs--;
        return GA_SUCCESS;
    }

    g_live_bytes -= (uint64_t)t->numel * sizeof(float);
    g_live_tensors--;
    free(t->data);
    t->data  = NULL;
    t->live  = 0;
    t->id    = 0;
    t->refs  = 0;
    t->ndim  = 0;
    t->numel = 0;
    return GA_SUCCESS;
}

ga_status ga_tensor_live_stats(uint64_t* out_tensors, uint64_t* out_bytes) {
    if (!out_tensors || !out_bytes) return GA_INVALID_ARGUMENT;
    *out_tensors = g_live_tensors;
    *out_bytes   = g_live_bytes;
    return GA_SUCCESS;
}
