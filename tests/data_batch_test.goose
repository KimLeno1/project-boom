// GooseData — batching: sizes, drop_last, epoch coverage, alignment and
// independent ownership of the returned tensors.

import goose_tensor from "../libraries/goose-tensor";
import goose_data from "../libraries/goose-data";

const SAMPLES: u64 = 7;

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var result: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, result) == goose_tensor::SUCCESS);
    return result;
}

// Fetches one batch, verifies row alignment, writes its ids and returns the
// row count.
fn fetch(dataset: u64, size: u64, shuffle: i32, seed: u64, index: u64, drop: i32, ids: i64[:]) -> u64 {
    var inputs: u64 = 0;
    var targets: u64 = 0;
    var count: u64 = 0;
    assert(goose_data::gd_dataset_batch(dataset, size, shuffle, seed, index, drop, inputs, targets, count) == goose_data::SUCCESS);
    assert(count > 0 && count <= size);

    var in_values: f32[14] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                              0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var out_values: f32[7] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var written: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(inputs, in_values[..], written) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_copy_f32(targets, out_values[..], written) == goose_tensor::SUCCESS);
    for r in count as i64 {
        let id = in_values[r * 2];
        assert(in_values[r * 2 + 1] == id * 10.0);
        assert(out_values[r] == 100.0 + id);
        ids[r] = id as i64;
    }

    assert(goose_tensor::ga_tensor_release(inputs) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(targets) == goose_tensor::SUCCESS);
    return count;
}

fn assert_epoch_of(ids: i64[:], rows: u64) {
    var seen: i64[7] = [0, 0, 0, 0, 0, 0, 0];
    for i in rows as i64 {
        assert(ids[i] >= 0 && ids[i] < SAMPLES as i64);
        seen[ids[i]] += 1;
    }
    for i in SAMPLES as i64 {
        assert(seen[i] == 1);
    }
}

fn main() {
    let input_shape: i64[2] = [7, 2];
    let target_shape: i64[2] = [7, 1];
    let input_data: f32[14] = [0.0, 0.0, 1.0, 10.0, 2.0, 20.0, 3.0, 30.0,
                               4.0, 40.0, 5.0, 50.0, 6.0, 60.0];
    let target_data: f32[7] = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0];

    var source_inputs: u64 = make(input_data[..], input_shape[..]);
    var source_targets: u64 = make(target_data[..], target_shape[..]);
    var dataset: u64 = 0;
    assert(goose_data::gd_dataset_create(source_inputs, source_targets, dataset) == goose_data::SUCCESS);
    assert(goose_tensor::ga_tensor_release(source_inputs) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(source_targets) == goose_tensor::SUCCESS);

    var ids: i64[7] = [-1, -1, -1, -1, -1, -1, -1];

    // ---- one batch the size of the dataset ------------------------------
    let n_full = fetch(dataset, SAMPLES, 0, 0, 0, 0, ids[..]);
    assert(n_full == SAMPLES);
    for i in 7 { assert(ids[i] == i); }
    assert_epoch_of(ids[..], n_full);

    // ---- batch size 1: one sample per batch, seven batches --------------
    for b in 7 {
        let n = fetch(dataset, 1, 0, 0, b as u64, 0, ids[..]);
        assert(n == 1);
        assert(ids[0] == b);
    }

    // ---- a size that does not divide the dataset ------------------------
    assert(fetch(dataset, 3, 0, 0, 0, 0, ids[..]) == 3);
    assert(ids[0] == 0 && ids[1] == 1 && ids[2] == 2);
    assert(fetch(dataset, 3, 0, 0, 1, 0, ids[..]) == 3);
    assert(ids[0] == 3 && ids[1] == 4 && ids[2] == 5);

    // Final incomplete batch, kept.
    let n_last = fetch(dataset, 3, 0, 0, 2, 0, ids[..]);
    print("size 3 batch 2 count: ", n_last);
    assert(n_last == 1 && ids[0] == 6);

    // The same batch is rejected when drop_last is set, and nothing is
    // returned.
    var bx: u64 = 999;
    var by: u64 = 999;
    var count: u64 = 999;
    let dropped = goose_data::gd_dataset_batch(dataset, 3, 0, 0, 2, 1, bx, by, count);
    print("drop_last on incomplete batch -> ", dropped);
    assert(dropped == goose_data::OUT_OF_RANGE);
    assert(bx == 0 && by == 0 && count == 0);

    // Batches past the end are out of range whether or not drop_last is set.
    assert(goose_data::gd_dataset_batch(dataset, 3, 0, 0, 3, 0, bx, by, count) == goose_data::OUT_OF_RANGE);
    assert(goose_data::gd_dataset_batch(dataset, SAMPLES, 0, 0, 1, 1, bx, by, count) == goose_data::OUT_OF_RANGE);

    // ---- a drop_last epoch covers 6 of 7 samples, each exactly once -----
    var epoch: i64[7] = [-1, -1, -1, -1, -1, -1, -1];
    var visited: u64 = 0;
    for b in 2 {
        let n = fetch(dataset, 3, 0, 0, b as u64, 1, ids[..]);
        for r in n as i64 { epoch[(visited as i64) + r] = ids[r]; }
        visited += n;
    }
    assert(visited == 6);
    var epoch_seen: i64[7] = [0, 0, 0, 0, 0, 0, 0];
    for i in 6 { epoch_seen[epoch[i]] += 1; }
    var omitted: i64 = 0;
    for i in 7 {
        assert(epoch_seen[i] <= 1);
        if epoch_seen[i] == 0 { omitted += 1; }
    }
    assert(omitted == 1);

    // ---- a shuffled, non-repeating epoch with size 3 --------------------
    var shuffled: i64[7] = [-1, -1, -1, -1, -1, -1, -1];
    var got: u64 = 0;
    for b in 3 {
        let n = fetch(dataset, 3, 1, 4242, b as u64, 0, ids[..]);
        for r in n as i64 { shuffled[(got as i64) + r] = ids[r]; }
        got += n;
    }
    assert(got == SAMPLES);
    assert_epoch_of(shuffled[..], SAMPLES);

    // ---- returned batches own their data independently -----------------
    // 3 samples x 2 features + 3 targets = 24 + 12 bytes.
    var live: u64 = 0;
    var bytes: u64 = 0;
    var batch_x: u64 = 0;
    var batch_y: u64 = 0;
    var batch_n: u64 = 0;
    assert(goose_data::gd_dataset_batch(dataset, 3, 0, 0, 0, 0, batch_x, batch_y, batch_n) == goose_data::SUCCESS);
    assert(batch_n == 3);

    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    print("live with dataset+batch: ", live, " tensors ", bytes, " bytes");
    // dataset: 14 inputs + 7 targets = 84 bytes; batch: 6 + 3 = 36 bytes.
    assert(live == 4 && bytes == 120);

    // Destroying the dataset must not invalidate the batch.
    assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(live == 2 && bytes == 36);

    var check: f32[6] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
    var written: u64 = 0;
    assert(goose_tensor::ga_tensor_copy_f32(batch_x, check[..], written) == goose_tensor::SUCCESS);
    assert(check[0] == 0.0 && check[2] == 1.0 && check[4] == 2.0);

    assert(goose_tensor::ga_tensor_release(batch_x) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(batch_y) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(live == 0 && bytes == 0);

    // ---- the reverse order: release the batch, dataset keeps working ----
    var rx: u64 = make(input_data[..], input_shape[..]);
    var ry: u64 = make(target_data[..], target_shape[..]);
    var second: u64 = 0;
    assert(goose_data::gd_dataset_create(rx, ry, second) == goose_data::SUCCESS);
    assert(goose_tensor::ga_tensor_release(rx) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(ry) == goose_tensor::SUCCESS);

    var tx: u64 = 0;
    var ty: u64 = 0;
    var tn: u64 = 0;
    assert(goose_data::gd_dataset_batch(second, 2, 0, 0, 0, 0, tx, ty, tn) == goose_data::SUCCESS);
    assert(tn == 2);
    assert(goose_tensor::ga_tensor_release(tx) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(ty) == goose_tensor::SUCCESS);

    // ---- invalid arguments ---------------------------------------------
    assert(goose_data::gd_dataset_batch(second, 0, 0, 0, 0, 0, tx, ty, tn) == goose_data::INVALID_ARGUMENT);
    assert(goose_data::gd_dataset_batch(second, 2, 2, 0, 0, 0, tx, ty, tn) == goose_data::INVALID_ARGUMENT);
    assert(goose_data::gd_dataset_batch(second, 2, 0, 0, 0, 2, tx, ty, tn) == goose_data::INVALID_ARGUMENT);
    assert(goose_data::gd_dataset_batch(0, 2, 0, 0, 0, 0, tx, ty, tn) == goose_data::INVALID_HANDLE);

    // ---- sample bounds -------------------------------------------------
    var sx: u64 = 0;
    var sy: u64 = 0;
    assert(goose_data::gd_dataset_sample(second, 6, sx, sy) == goose_data::SUCCESS);
    assert(goose_tensor::ga_tensor_release(sx) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(sy) == goose_tensor::SUCCESS);
    assert(goose_data::gd_dataset_sample(second, 7, sx, sy) == goose_data::OUT_OF_RANGE);

    assert(goose_data::gd_dataset_destroy(second) == goose_data::SUCCESS);
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(live == 0 && bytes == 0);
    print("DATA BATCH TEST PASSED");
}
