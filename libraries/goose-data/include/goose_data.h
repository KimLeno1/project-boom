#ifndef GOOSE_DATA_H
#define GOOSE_DATA_H

#include <stdint.h>
#include "goose_tensor.h"

typedef int32_t gd_status;
enum { GD_SUCCESS = 0, GD_INVALID_ARGUMENT = 1, GD_OUT_OF_MEMORY = 2, GD_INVALID_HANDLE = 3, GD_SHAPE_MISMATCH = 4, GD_OUT_OF_RANGE = 5 };
typedef uint64_t gd_dataset;

gd_status gd_dataset_create(ga_handle inputs, ga_handle targets, gd_dataset* out);
gd_status gd_dataset_destroy(gd_dataset dataset);
gd_status gd_dataset_info(gd_dataset dataset, uint64_t* samples, uint64_t* input_features, uint64_t* target_features);
gd_status gd_dataset_sample(gd_dataset dataset, uint64_t index, ga_handle* out_inputs, ga_handle* out_targets);
gd_status gd_dataset_batch(gd_dataset dataset, uint64_t batch_size, int32_t shuffle, uint64_t seed, uint64_t batch_index, int32_t drop_last, ga_handle* out_inputs, ga_handle* out_targets, uint64_t* out_samples);
gd_status gd_dataset_split(gd_dataset dataset, float validation_fraction, uint64_t seed, gd_dataset* out_train, gd_dataset* out_validation);

#endif
