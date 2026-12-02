#include "goose_data.h"
#include <stdlib.h>
#include <string.h>

#define GD_MAX_DATASETS 64
typedef struct { uint64_t id; int live; ga_handle inputs; ga_handle targets; uint64_t rows; uint64_t input_features; uint64_t target_features; uint64_t* order; } dataset_slot;
static dataset_slot g_datasets[GD_MAX_DATASETS]; static uint64_t g_next_id = 1;
static dataset_slot* dataset_of(gd_dataset id) { for (int i = 0; i < GD_MAX_DATASETS; i++) if (g_datasets[i].live && g_datasets[i].id == id) return &g_datasets[i]; return NULL; }
static uint64_t random_next(uint64_t* state) { *state ^= *state << 13; *state ^= *state >> 7; *state ^= *state << 17; return *state; }

static gd_status install(ga_handle inputs, ga_handle targets, uint64_t rows, uint64_t input_features, uint64_t target_features, uint64_t* order, gd_dataset* out) {
    for (int i = 0; i < GD_MAX_DATASETS; i++) {
        if (!g_datasets[i].live) {
            g_datasets[i] = (dataset_slot){g_next_id++, 1, inputs, targets, rows, input_features, target_features, order};
            *out = g_datasets[i].id;
            return GD_SUCCESS;
        }
    }
    return GD_OUT_OF_MEMORY;
}

gd_status gd_dataset_create(ga_handle inputs, ga_handle targets, gd_dataset* out) {
    if (!out) return GD_INVALID_ARGUMENT;
    *out = 0;
    uint64_t input_rank = 0, target_rank = 0, written = 0; int64_t input_shape[2], target_shape[2];
    if (ga_tensor_ndim(inputs, &input_rank) != GA_SUCCESS || ga_tensor_ndim(targets, &target_rank) != GA_SUCCESS) return GD_INVALID_HANDLE;
    if (input_rank != 2 || target_rank != 2 || ga_tensor_shape(inputs, (ga_i64_out){input_shape, 2}, &written) != GA_SUCCESS || ga_tensor_shape(targets, (ga_i64_out){target_shape, 2}, &written) != GA_SUCCESS) return GD_SHAPE_MISMATCH;
    if (input_shape[0] != target_shape[0]) return GD_SHAPE_MISMATCH;
    uint64_t rows = (uint64_t)input_shape[0]; uint64_t* order = (uint64_t*)malloc((size_t)rows * sizeof(uint64_t)); if (!order) return GD_OUT_OF_MEMORY;
    for (uint64_t i = 0; i < rows; i++) order[i] = i;
    if (ga_tensor_retain(inputs) != GA_SUCCESS || ga_tensor_retain(targets) != GA_SUCCESS) { free(order); return GD_INVALID_HANDLE; }
    gd_status status = install(inputs, targets, rows, (uint64_t)input_shape[1], (uint64_t)target_shape[1], order, out);
    if (status != GD_SUCCESS) { ga_tensor_release(inputs); ga_tensor_release(targets); free(order); }
    return status;
}

gd_status gd_dataset_destroy(gd_dataset id) { dataset_slot* d = dataset_of(id); if (!d) return GD_INVALID_HANDLE; ga_tensor_release(d->inputs); ga_tensor_release(d->targets); free(d->order); memset(d, 0, sizeof(*d)); return GD_SUCCESS; }
gd_status gd_dataset_info(gd_dataset id, uint64_t* samples, uint64_t* input_features, uint64_t* target_features) { dataset_slot* d = dataset_of(id); if (!d) return GD_INVALID_HANDLE; if (!samples || !input_features || !target_features) return GD_INVALID_ARGUMENT; *samples=d->rows; *input_features=d->input_features; *target_features=d->target_features; return GD_SUCCESS; }

static gd_status gather(dataset_slot* d, const uint64_t* rows, uint64_t count, ga_handle* out_inputs, ga_handle* out_targets) {
    *out_inputs=0; *out_targets=0;
    /* A split dataset indexes into the full source tensors, so the read
     * buffers must be sized by the tensors themselves, not by d->rows.
     * GooseTensor has no strided read yet, so each gather reads the whole
     * source and then picks the requested rows. */
    uint64_t input_total=0, target_total=0, written=0;
    if (ga_tensor_numel(d->inputs,&input_total)!=GA_SUCCESS || ga_tensor_numel(d->targets,&target_total)!=GA_SUCCESS) return GD_INVALID_HANDLE;
    if (input_total > (uint64_t)(SIZE_MAX/sizeof(float)) || target_total > (uint64_t)(SIZE_MAX/sizeof(float))) return GD_OUT_OF_MEMORY;
    float* all_inputs=(float*)malloc((size_t)input_total*sizeof(float)); float* all_targets=(float*)malloc((size_t)target_total*sizeof(float)); float* batch_inputs=(float*)malloc((size_t)(count*d->input_features)*sizeof(float)); float* batch_targets=(float*)malloc((size_t)(count*d->target_features)*sizeof(float));
    if (!all_inputs || !all_targets || !batch_inputs || !batch_targets) { free(all_inputs); free(all_targets); free(batch_inputs); free(batch_targets); return GD_OUT_OF_MEMORY; }
    if (ga_tensor_copy_f32(d->inputs,(ga_f32_out){all_inputs,(int64_t)input_total},&written)!=GA_SUCCESS || ga_tensor_copy_f32(d->targets,(ga_f32_out){all_targets,(int64_t)target_total},&written)!=GA_SUCCESS) { free(all_inputs); free(all_targets); free(batch_inputs); free(batch_targets); return GD_INVALID_HANDLE; }
    for(uint64_t i=0;i<count;i++){ memcpy(batch_inputs+i*d->input_features,all_inputs+rows[i]*d->input_features,(size_t)d->input_features*sizeof(float)); memcpy(batch_targets+i*d->target_features,all_targets+rows[i]*d->target_features,(size_t)d->target_features*sizeof(float)); }
    int64_t input_shape[2]={(int64_t)count,(int64_t)d->input_features}, target_shape[2]={(int64_t)count,(int64_t)d->target_features};
    ga_status a=ga_tensor_create_f32((ga_f32_in){batch_inputs,(int64_t)(count*d->input_features)},(ga_i64_in){input_shape,2},GA_DEVICE_CPU,out_inputs); ga_status b=ga_tensor_create_f32((ga_f32_in){batch_targets,(int64_t)(count*d->target_features)},(ga_i64_in){target_shape,2},GA_DEVICE_CPU,out_targets);
    free(all_inputs); free(all_targets); free(batch_inputs); free(batch_targets); if(a!=GA_SUCCESS||b!=GA_SUCCESS){if(*out_inputs)ga_tensor_release(*out_inputs);if(*out_targets)ga_tensor_release(*out_targets);*out_inputs=0;*out_targets=0;return GD_OUT_OF_MEMORY;} return GD_SUCCESS;
}
gd_status gd_dataset_sample(gd_dataset id,uint64_t index,ga_handle* out_inputs,ga_handle* out_targets){dataset_slot*d=dataset_of(id);if(!d)return GD_INVALID_HANDLE;if(!out_inputs||!out_targets)return GD_INVALID_ARGUMENT;if(index>=d->rows)return GD_OUT_OF_RANGE;return gather(d,&d->order[index],1,out_inputs,out_targets);}
gd_status gd_dataset_batch(gd_dataset id,uint64_t size,int32_t shuffle,uint64_t seed,uint64_t batch,int32_t drop,ga_handle*oi,ga_handle*ot,uint64_t*count){dataset_slot*d=dataset_of(id);if(!d)return GD_INVALID_HANDLE;if(!oi||!ot||!count||size==0||(shuffle!=0&&shuffle!=1)||(drop!=0&&drop!=1))return GD_INVALID_ARGUMENT;*oi=0;*ot=0;*count=0;uint64_t start=batch*size;if(start>=d->rows)return GD_OUT_OF_RANGE;uint64_t n=d->rows-start;if(n<size&&drop)return GD_OUT_OF_RANGE;if(n>size)n=size;uint64_t*order=(uint64_t*)malloc((size_t)d->rows*sizeof(uint64_t));if(!order)return GD_OUT_OF_MEMORY;memcpy(order,d->order,(size_t)d->rows*sizeof(uint64_t));if(shuffle){uint64_t state=seed?seed:1;for(uint64_t i=d->rows-1;i>0;i--){uint64_t j=random_next(&state)%(i+1);uint64_t temp=order[i];order[i]=order[j];order[j]=temp;}}gd_status s=gather(d,order+start,n,oi,ot);free(order);*count=s==GD_SUCCESS?n:0;return s;}
gd_status gd_dataset_split(gd_dataset id,float fraction,uint64_t seed,gd_dataset*out_train,gd_dataset*out_validation){dataset_slot*d=dataset_of(id);if(!d)return GD_INVALID_HANDLE;if(!out_train||!out_validation||!(fraction>0.0f&&fraction<1.0f)||d->rows<2)return GD_INVALID_ARGUMENT;*out_train=0;*out_validation=0;uint64_t validation=(uint64_t)(fraction*(float)d->rows);if(validation==0)validation=1;if(validation>=d->rows)validation=d->rows-1;uint64_t*order=(uint64_t*)malloc((size_t)d->rows*sizeof(uint64_t));if(!order)return GD_OUT_OF_MEMORY;memcpy(order,d->order,(size_t)d->rows*sizeof(uint64_t));uint64_t state=seed?seed:1;for(uint64_t i=d->rows-1;i>0;i--){uint64_t j=random_next(&state)%(i+1);uint64_t temp=order[i];order[i]=order[j];order[j]=temp;}uint64_t train=d->rows-validation;uint64_t*train_order=(uint64_t*)malloc((size_t)train*sizeof(uint64_t));uint64_t*validation_order=(uint64_t*)malloc((size_t)validation*sizeof(uint64_t));if(!train_order||!validation_order){free(order);free(train_order);free(validation_order);return GD_OUT_OF_MEMORY;}memcpy(train_order,order,(size_t)train*sizeof(uint64_t));memcpy(validation_order,order+train,(size_t)validation*sizeof(uint64_t));free(order);if(ga_tensor_retain(d->inputs)!=GA_SUCCESS||ga_tensor_retain(d->targets)!=GA_SUCCESS){free(train_order);free(validation_order);return GD_INVALID_HANDLE;}gd_status a=install(d->inputs,d->targets,train,d->input_features,d->target_features,train_order,out_train);if(a!=GD_SUCCESS){ga_tensor_release(d->inputs);ga_tensor_release(d->targets);free(train_order);free(validation_order);return a;}if(ga_tensor_retain(d->inputs)!=GA_SUCCESS||ga_tensor_retain(d->targets)!=GA_SUCCESS){gd_dataset_destroy(*out_train);free(validation_order);return GD_INVALID_HANDLE;}gd_status b=install(d->inputs,d->targets,validation,d->input_features,d->target_features,validation_order,out_validation);if(b!=GD_SUCCESS){gd_dataset_destroy(*out_train);ga_tensor_release(d->inputs);ga_tensor_release(d->targets);free(validation_order);}return b;}
