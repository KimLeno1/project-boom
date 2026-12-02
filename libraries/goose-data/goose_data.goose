namespace goose_data;

import goose_tensor from "../goose-tensor";

const SUCCESS: i32 = 0;
const INVALID_ARGUMENT: i32 = 1;
const OUT_OF_MEMORY: i32 = 2;
const INVALID_HANDLE: i32 = 3;
const SHAPE_MISMATCH: i32 = 4;
const OUT_OF_RANGE: i32 = 5;
type Dataset = u64;

extern fn gd_dataset_create(inputs: u64, targets: u64, out_dataset: u64&) -> i32;
extern fn gd_dataset_destroy(dataset: u64) -> i32;
extern fn gd_dataset_info(dataset: u64, samples: u64&, input_features: u64&, target_features: u64&) -> i32;
extern fn gd_dataset_sample(dataset: u64, index: u64, out_inputs: u64&, out_targets: u64&) -> i32;
extern fn gd_dataset_batch(dataset: u64, batch_size: u64, shuffle: i32, seed: u64, batch_index: u64, drop_last: i32, out_inputs: u64&, out_targets: u64&, out_samples: u64&) -> i32;
extern fn gd_dataset_split(dataset: u64, validation_fraction: f32, seed: u64, out_train: u64&, out_validation: u64&) -> i32;
