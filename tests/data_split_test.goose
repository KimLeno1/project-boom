// GooseData — train/validation split identity, completeness and rounding.
//
// Row i is [id, id*10] and target i is 100+id, so each split's sample
// identities can be checked directly. Validation count is floor(fraction *
// samples) clamped so both sides keep at least one sample.

import goose_tensor from "../libraries/goose-tensor";
import goose_data from "../libraries/goose-data";

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var result: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, result) == goose_tensor::SUCCESS);
    return result;
}

// Reads every sample of `dataset`, writing ids and asserting input/target
// pairing. Returns the sample count.
fn split_ids(dataset: u64, ids: i64[:]) -> u64 {
    var samples: u64 = 0;
    var input_features: u64 = 0;
    var target_features: u64 = 0;
    assert(goose_data::gd_dataset_info(dataset, samples, input_features, target_features) == goose_data::SUCCESS);
    assert(input_features == 2 && target_features == 1);

    for i in samples as i64 {
        var inputs: u64 = 0;
        var targets: u64 = 0;
        assert(goose_data::gd_dataset_sample(dataset, i as u64, inputs, targets) == goose_data::SUCCESS);

        var row: f32[2] = [0.0, 0.0];
        var target: f32[1] = [0.0];
        var written: u64 = 0;
        assert(goose_tensor::ga_tensor_copy_f32(inputs, row[..], written) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_copy_f32(targets, target[..], written) == goose_tensor::SUCCESS);
        assert(row[1] == row[0] * 10.0);
        assert(target[0] == 100.0 + row[0]);
        ids[i] = row[0] as i64;

        assert(goose_tensor::ga_tensor_release(inputs) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(targets) == goose_tensor::SUCCESS);
    }
    return samples;
}

// Every id from 0..total-1 appears exactly once across train and validation.
fn assert_disjoint_and_complete(train: i64[:], train_n: u64, validation: i64[:], validation_n: u64, total: u64) {
    assert(train_n + validation_n == total);
    var seen: i64[12] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for i in train_n as i64 { assert(train[i] >= 0 && train[i] < total as i64); seen[train[i]] += 1; }
    for i in validation_n as i64 { assert(validation[i] >= 0 && validation[i] < total as i64); seen[validation[i]] += 1; }
    for i in total as i64 { assert(seen[i] == 1); }
}

fn same_order(a: i64[:], b: i64[:], n: u64) -> bool {
    for i in n as i64 {
        if a[i] != b[i] { return false; }
    }
    return true;
}

fn main() {
    let SAMPLES: u64 = 12;
    let input_shape: i64[2] = [12, 2];
    let target_shape: i64[2] = [12, 1];
    let input_data: f32[24] = [0.0, 0.0,  1.0, 10.0,  2.0, 20.0,  3.0, 30.0,
                               4.0, 40.0, 5.0, 50.0,  6.0, 60.0,  7.0, 70.0,
                               8.0, 80.0, 9.0, 90.0, 10.0, 100.0, 11.0, 110.0];
    let target_data: f32[12] = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0,
                                106.0, 107.0, 108.0, 109.0, 110.0, 111.0];

    var source_inputs: u64 = make(input_data[..], input_shape[..]);
    var source_targets: u64 = make(target_data[..], target_shape[..]);
    var dataset: u64 = 0;
    assert(goose_data::gd_dataset_create(source_inputs, source_targets, dataset) == goose_data::SUCCESS);
    assert(goose_tensor::ga_tensor_release(source_inputs) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(source_targets) == goose_tensor::SUCCESS);

    // ---- rounding rule: validation = floor(fraction * 12) ---------------
    let fractions: f32[5] = [0.1, 0.25, 0.5, 0.75, 0.9];
    let expected_validation: u64[5] = [1, 3, 6, 9, 10];

    var train_ids: i64[12] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    var validation_ids: i64[12] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];

    for f in 5 {
        var train: u64 = 0;
        var validation: u64 = 0;
        assert(goose_data::gd_dataset_split(dataset, fractions[f], 1234, train, validation) == goose_data::SUCCESS);

        let train_n = split_ids(train, train_ids[..]);
        let validation_n = split_ids(validation, validation_ids[..]);
        print("fraction ", fractions[f], " -> train ", train_n, " validation ", validation_n);
        assert(validation_n == expected_validation[f]);
        assert(train_n == SAMPLES - expected_validation[f]);
        assert_disjoint_and_complete(train_ids[..], train_n, validation_ids[..], validation_n, SAMPLES);

        assert(goose_data::gd_dataset_destroy(train) == goose_data::SUCCESS);
        assert(goose_data::gd_dataset_destroy(validation) == goose_data::SUCCESS);
    }

    // ---- same seed produces the same split ------------------------------
    var t1: i64[12] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    var v1: i64[12] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    var t2: i64[12] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    var v2: i64[12] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    var train: u64 = 0;
    var validation: u64 = 0;

    assert(goose_data::gd_dataset_split(dataset, 0.25, 555, train, validation) == goose_data::SUCCESS);
    let n1 = split_ids(train, t1[..]);
    let m1 = split_ids(validation, v1[..]);
    assert(goose_data::gd_dataset_destroy(train) == goose_data::SUCCESS);
    assert(goose_data::gd_dataset_destroy(validation) == goose_data::SUCCESS);

    assert(goose_data::gd_dataset_split(dataset, 0.25, 555, train, validation) == goose_data::SUCCESS);
    let n2 = split_ids(train, t2[..]);
    let m2 = split_ids(validation, v2[..]);
    assert(goose_data::gd_dataset_destroy(train) == goose_data::SUCCESS);
    assert(goose_data::gd_dataset_destroy(validation) == goose_data::SUCCESS);

    assert(n1 == n2 && m1 == m2);
    assert(same_order(t1[..], t2[..], n1));
    assert(same_order(v1[..], v2[..], m1));

    // ---- a different seed selects different samples ---------------------
    var t3: i64[12] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    var v3: i64[12] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    assert(goose_data::gd_dataset_split(dataset, 0.25, 556, train, validation) == goose_data::SUCCESS);
    let n3 = split_ids(train, t3[..]);
    let m3 = split_ids(validation, v3[..]);
    assert(goose_data::gd_dataset_destroy(train) == goose_data::SUCCESS);
    assert(goose_data::gd_dataset_destroy(validation) == goose_data::SUCCESS);
    assert(n3 == n1 && m3 == m1);
    assert(!same_order(t1[..], t3[..], n1) || !same_order(v1[..], v3[..], m1));

    // ---- invalid fractions are rejected --------------------------------
    let bad: f32[5] = [0.0, 1.0, -0.5, 1.5, 2.0];
    for i in 5 {
        assert(goose_data::gd_dataset_split(dataset, bad[i], 1, train, validation) == goose_data::INVALID_ARGUMENT);
    }

    // ---- small datasets: clamp keeps one sample on each side -----------
    {
        let shape2: i64[2] = [2, 2];
        let shape21: i64[2] = [2, 1];
        let x2: f32[4] = [0.0, 0.0, 1.0, 10.0];
        let y2: f32[2] = [100.0, 101.0];
        var xh: u64 = make(x2[..], shape2[..]);
        var yh: u64 = make(y2[..], shape21[..]);
        var small: u64 = 0;
        assert(goose_data::gd_dataset_create(xh, yh, small) == goose_data::SUCCESS);
        assert(goose_tensor::ga_tensor_release(xh) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(yh) == goose_tensor::SUCCESS);

        assert(goose_data::gd_dataset_split(small, 0.1, 9, train, validation) == goose_data::SUCCESS);
        var samples: u64 = 0;
        var a: u64 = 0;
        var b: u64 = 0;
        assert(goose_data::gd_dataset_info(train, samples, a, b) == goose_data::SUCCESS);
        assert(samples == 1);
        assert(goose_data::gd_dataset_info(validation, samples, a, b) == goose_data::SUCCESS);
        assert(samples == 1);
        assert(goose_data::gd_dataset_destroy(train) == goose_data::SUCCESS);
        assert(goose_data::gd_dataset_destroy(validation) == goose_data::SUCCESS);

        // 3 samples, half: floor(1.5) = 1 validation, 2 train.
        let shape3: i64[2] = [3, 2];
        let shape31: i64[2] = [3, 1];
        let x3: f32[6] = [0.0, 0.0, 1.0, 10.0, 2.0, 20.0];
        let y3: f32[3] = [100.0, 101.0, 102.0];
        var xh3: u64 = make(x3[..], shape3[..]);
        var yh3: u64 = make(y3[..], shape31[..]);
        var three: u64 = 0;
        assert(goose_data::gd_dataset_create(xh3, yh3, three) == goose_data::SUCCESS);
        assert(goose_tensor::ga_tensor_release(xh3) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(yh3) == goose_tensor::SUCCESS);

        var t3ids: i64[3] = [-1, -1, -1];
        var v3ids: i64[3] = [-1, -1, -1];
        assert(goose_data::gd_dataset_split(three, 0.5, 9, train, validation) == goose_data::SUCCESS);
        let tn = split_ids(train, t3ids[..]);
        let vn = split_ids(validation, v3ids[..]);
        assert(tn == 2 && vn == 1);
        assert_disjoint_and_complete(t3ids[..], tn, v3ids[..], vn, 3);
        assert(goose_data::gd_dataset_destroy(train) == goose_data::SUCCESS);
        assert(goose_data::gd_dataset_destroy(validation) == goose_data::SUCCESS);

        // A one-row dataset cannot be split at all.
        let shape1: i64[2] = [1, 2];
        let shape11: i64[2] = [1, 1];
        let x1: f32[2] = [0.0, 0.0];
        let y1: f32[1] = [100.0];
        var xh1: u64 = make(x1[..], shape1[..]);
        var yh1: u64 = make(y1[..], shape11[..]);
        var one: u64 = 0;
        assert(goose_data::gd_dataset_create(xh1, yh1, one) == goose_data::SUCCESS);
        assert(goose_tensor::ga_tensor_release(xh1) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(yh1) == goose_tensor::SUCCESS);
        assert(goose_data::gd_dataset_split(one, 0.5, 9, train, validation) == goose_data::INVALID_ARGUMENT);
        assert(goose_data::gd_dataset_destroy(one) == goose_data::SUCCESS);

        assert(goose_data::gd_dataset_destroy(small) == goose_data::SUCCESS);
        assert(goose_data::gd_dataset_destroy(three) == goose_data::SUCCESS);
    }

    assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);

    var live: u64 = 1;
    var bytes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(live == 0 && bytes == 0);
    print("DATA SPLIT TEST PASSED");
}
