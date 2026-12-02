// Explicit epoch coverage, deterministic shuffle, split, and lifetime tests.

import goose_tensor from "../libraries/goose-tensor";
import goose_data from "../libraries/goose-data";

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var result: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, result) == goose_tensor::SUCCESS);
    return result;
}

fn batch_ids(dataset: u64, shuffle: i32, seed: u64, ids: i64[:]) {
    let batch_size: u64 = 3;
    for batch_index in 3 {
        var inputs: u64 = 0;
        var targets: u64 = 0;
        var count: u64 = 0;
        assert(goose_data::gd_dataset_batch(dataset, batch_size, shuffle, seed, batch_index as u64, 0, inputs, targets, count) == goose_data::SUCCESS);
        var input_values: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        var target_values: f32[3] = [0.0, 0.0, 0.0];
        var written: u64 = 0;
        assert(goose_tensor::ga_tensor_copy_f32(inputs, input_values[..], written) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_copy_f32(targets, target_values[..], written) == goose_tensor::SUCCESS);
        for row in count as i64 {
            let id = input_values[row * 2] as i64;
            assert(input_values[row * 2 + 1] == input_values[row * 2] * 10.0);
            assert(target_values[row] == 100.0 + input_values[row * 2]);
            ids[batch_index * 3 + row] = id;
        }
        assert(goose_tensor::ga_tensor_release(inputs) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(targets) == goose_tensor::SUCCESS);
    }
}

fn main() {
    let input_shape: i64[2] = [8, 2];
    let target_shape: i64[2] = [8, 1];
    let input_data: f32[16] = [0.0, 0.0, 1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0, 5.0, 50.0, 6.0, 60.0, 7.0, 70.0];
    let target_data: f32[8] = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0];
    var source_inputs: u64 = make(input_data[..], input_shape[..]);
    var source_targets: u64 = make(target_data[..], target_shape[..]);
    var dataset: u64 = 0;
    assert(goose_data::gd_dataset_create(source_inputs, source_targets, dataset) == goose_data::SUCCESS);
    assert(goose_tensor::ga_tensor_release(source_inputs) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(source_targets) == goose_tensor::SUCCESS);

    var original: i64[8] = [-1, -1, -1, -1, -1, -1, -1, -1];
    var shuffled_a: i64[8] = [-1, -1, -1, -1, -1, -1, -1, -1];
    var shuffled_b: i64[8] = [-1, -1, -1, -1, -1, -1, -1, -1];
    var shuffled_other: i64[8] = [-1, -1, -1, -1, -1, -1, -1, -1];
    batch_ids(dataset, 0, 0, original[..]);
    batch_ids(dataset, 1, 44, shuffled_a[..]);
    batch_ids(dataset, 1, 44, shuffled_b[..]);
    batch_ids(dataset, 1, 45, shuffled_other[..]);
    var seen: i64[8] = [0, 0, 0, 0, 0, 0, 0, 0];
    var changed: bool = false;
    var other_changed: bool = false;
    for i in 8 {
        assert(original[i] == i);
        assert(shuffled_a[i] == shuffled_b[i]);
        if shuffled_a[i] != original[i] { changed = true; }
        if shuffled_a[i] != shuffled_other[i] { other_changed = true; }
        assert(shuffled_a[i] >= 0 && shuffled_a[i] < 8);
        seen[shuffled_a[i]] += 1;
    }
    for i in 8 { assert(seen[i] == 1); }
    assert(changed && other_changed);

    // drop_last excludes only the incomplete third batch for a size of three.
    var bx: u64 = 0; var by: u64 = 0; var count: u64 = 0;
    assert(goose_data::gd_dataset_batch(dataset, 3, 0, 0, 2, 1, bx, by, count) == goose_data::OUT_OF_RANGE);

    var train: u64 = 0; var validation: u64 = 0;
    assert(goose_data::gd_dataset_split(dataset, 0.25, 99, train, validation) == goose_data::SUCCESS);
    var split_seen: i64[8] = [0, 0, 0, 0, 0, 0, 0, 0];
    for split in 2 {
        let selected = if split == 0 { train } else { validation };
        var samples: u64 = 0; var features: u64 = 0; var target_features: u64 = 0;
        assert(goose_data::gd_dataset_info(selected, samples, features, target_features) == goose_data::SUCCESS);
        for index in samples as i64 {
            assert(goose_data::gd_dataset_sample(selected, index as u64, bx, by) == goose_data::SUCCESS);
            var row: f32[2] = [0.0, 0.0]; var target: f32[1] = [0.0]; var written: u64 = 0;
            assert(goose_tensor::ga_tensor_copy_f32(bx, row[..], written) == goose_tensor::SUCCESS);
            assert(goose_tensor::ga_tensor_copy_f32(by, target[..], written) == goose_tensor::SUCCESS);
            let id = row[0] as i64;
            assert(target[0] == 100.0 + row[0]);
            split_seen[id] += 1;
            assert(goose_tensor::ga_tensor_release(bx) == goose_tensor::SUCCESS);
            assert(goose_tensor::ga_tensor_release(by) == goose_tensor::SUCCESS);
        }
    }
    for i in 8 { assert(split_seen[i] == 1); }
    assert(goose_data::gd_dataset_split(dataset, 0.0, 1, train, validation) == goose_data::INVALID_ARGUMENT);
    assert(goose_data::gd_dataset_split(dataset, 1.0, 1, train, validation) == goose_data::INVALID_ARGUMENT);

    assert(goose_data::gd_dataset_destroy(train) == goose_data::SUCCESS);
    assert(goose_data::gd_dataset_destroy(validation) == goose_data::SUCCESS);
    assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);
    var live: u64 = 1; var bytes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(live == 0 && bytes == 0);
    print("DATA COVERAGE TEST PASSED");
}
