import goose_tensor from "../libraries/goose-tensor";
import goose_data from "../libraries/goose-data";

fn main() {
    let inputs: f32[8] = [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0];
    let targets: f32[4] = [101.0, 102.0, 103.0, 104.0];
    let input_shape: i64[2] = [4, 2]; let target_shape: i64[2] = [4, 1];
    var x: u64 = 0; var y: u64 = 0; var dataset: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(inputs[..], input_shape[..], goose_tensor::DEVICE_CPU, x) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_create_f32(targets[..], target_shape[..], goose_tensor::DEVICE_CPU, y) == goose_tensor::SUCCESS);
    assert(goose_data::gd_dataset_create(x, y, dataset) == goose_data::SUCCESS);
    assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(y) == goose_tensor::SUCCESS);
    var samples: u64 = 0; var features: u64 = 0; var target_features: u64 = 0; assert(goose_data::gd_dataset_info(dataset, samples, features, target_features) == goose_data::SUCCESS); assert(samples == 4 && features == 2 && target_features == 1);
    var bx: u64 = 0; var by: u64 = 0; var count: u64 = 0; assert(goose_data::gd_dataset_batch(dataset, 3, 0, 0, 0, 0, bx, by, count) == goose_data::SUCCESS); assert(count == 3); var values: f32[6] = [0.0,0.0,0.0,0.0,0.0,0.0]; var written: u64 = 0; assert(goose_tensor::ga_tensor_copy_f32(bx, values[..], written) == goose_tensor::SUCCESS); assert(values[0] == 1.0 && values[4] == 3.0); assert(goose_tensor::ga_tensor_release(bx) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(by) == goose_tensor::SUCCESS);
    assert(goose_data::gd_dataset_batch(dataset, 3, 0, 0, 1, 0, bx, by, count) == goose_data::SUCCESS); assert(count == 1); assert(goose_tensor::ga_tensor_release(bx) == goose_tensor::SUCCESS); assert(goose_tensor::ga_tensor_release(by) == goose_tensor::SUCCESS);
    var train: u64 = 0; var validation: u64 = 0; assert(goose_data::gd_dataset_split(dataset, 0.25, 7, train, validation) == goose_data::SUCCESS); assert(goose_data::gd_dataset_info(train, samples, features, target_features) == goose_data::SUCCESS); assert(samples == 3); assert(goose_data::gd_dataset_info(validation, samples, features, target_features) == goose_data::SUCCESS); assert(samples == 1);
    assert(goose_data::gd_dataset_destroy(train) == goose_data::SUCCESS); assert(goose_data::gd_dataset_destroy(validation) == goose_data::SUCCESS); assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);
    var live: u64 = 1; var bytes: u64 = 1; assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS); assert(live == 0 && bytes == 0); print("DATA SMOKE TEST PASSED");
}
