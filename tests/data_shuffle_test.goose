// GooseData — shuffle coverage, determinism and input/target pairing.
//
// Every sample is identifiable: row i is [id, id*10] and target i is 100+id.
// So a shuffled traversal can be verified by identity, not just by comparing
// two output arrays.

import goose_tensor from "../libraries/goose-tensor";
import goose_data from "../libraries/goose-data";

const SAMPLES: u64 = 16;

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var result: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, result) == goose_tensor::SUCCESS);
    return result;
}

// Walks one full epoch at `size`, writing each sample's id in visit order and
// asserting the input/target pairing on every row. Returns the row count.
fn epoch_ids(dataset: u64, size: u64, shuffle: i32, seed: u64, ids: i64[:]) -> u64 {
    let batches: i64 = ((SAMPLES + size - 1) / size) as i64;
    var total: u64 = 0;
    for b in batches {
        var inputs: u64 = 0;
        var targets: u64 = 0;
        var count: u64 = 0;
        assert(goose_data::gd_dataset_batch(dataset, size, shuffle, seed, b as u64, 0, inputs, targets, count) == goose_data::SUCCESS);
        assert(count <= size);

        var in_values: f32[32] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                  0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        var out_values: f32[16] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                                   0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0];
        var written: u64 = 0;
        assert(goose_tensor::ga_tensor_copy_f32(inputs, in_values[..], written) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_copy_f32(targets, out_values[..], written) == goose_tensor::SUCCESS);

        for r in count as i64 {
            let id = in_values[r * 2];
            assert(in_values[r * 2 + 1] == id * 10.0);
            assert(out_values[r] == 100.0 + id);
            ids[(total as i64) + r] = id as i64;
        }
        total += count;

        assert(goose_tensor::ga_tensor_release(inputs) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(targets) == goose_tensor::SUCCESS);
    }
    return total;
}

// Every id in 0..SAMPLES-1 exactly once, and nothing else.
fn assert_permutation(ids: i64[:], rows: u64) {
    assert(rows == SAMPLES);
    var seen: i64[16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    for i in rows as i64 {
        let id = ids[i];
        assert(id >= 0 && id < SAMPLES as i64);
        seen[id] += 1;
    }
    for i in 16 {
        assert(seen[i] == 1);
    }
}

fn same_order(a: i64[:], b: i64[:], n: i64) -> bool {
    for i in n {
        if a[i] != b[i] { return false; }
    }
    return true;
}

fn count_differences(a: i64[:], b: i64[:], n: i64) -> i64 {
    var different: i64 = 0;
    for i in n {
        if a[i] != b[i] { different += 1; }
    }
    return different;
}

fn main() {
    let input_shape: i64[2] = [16, 2];
    let target_shape: i64[2] = [16, 1];
    let input_data: f32[32] = [0.0, 0.0,  1.0, 10.0,  2.0, 20.0,  3.0, 30.0,
                               4.0, 40.0, 5.0, 50.0,  6.0, 60.0,  7.0, 70.0,
                               8.0, 80.0, 9.0, 90.0, 10.0, 100.0, 11.0, 110.0,
                               12.0, 120.0, 13.0, 130.0, 14.0, 140.0, 15.0, 150.0];
    let target_data: f32[16] = [100.0, 101.0, 102.0, 103.0, 104.0, 105.0, 106.0, 107.0,
                                108.0, 109.0, 110.0, 111.0, 112.0, 113.0, 114.0, 115.0];
    var source_inputs: u64 = make(input_data[..], input_shape[..]);
    var source_targets: u64 = make(target_data[..], target_shape[..]);
    var dataset: u64 = 0;
    assert(goose_data::gd_dataset_create(source_inputs, source_targets, dataset) == goose_data::SUCCESS);
    assert(goose_tensor::ga_tensor_release(source_inputs) == goose_tensor::SUCCESS);
    assert(goose_tensor::ga_tensor_release(source_targets) == goose_tensor::SUCCESS);

    // ---- shuffling disabled preserves the original order ----------------
    var plain: i64[16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    assert(epoch_ids(dataset, SAMPLES, 0, 0, plain[..]) == SAMPLES);
    for i in 16 {
        assert(plain[i] == i);
    }

    // ---- one shuffled full-dataset traversal is a permutation -----------
    var one: i64[16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    assert(epoch_ids(dataset, SAMPLES, 1, 7001, one[..]) == SAMPLES);
    assert_permutation(one[..], SAMPLES);

    // ---- same seed reproduces the same order exactly --------------------
    var repeat: i64[16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    assert(epoch_ids(dataset, SAMPLES, 1, 7001, repeat[..]) == SAMPLES);
    assert(same_order(one[..], repeat[..], 16));

    // ---- a different seed changes the order ----------------------------
    var other: i64[16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    assert(epoch_ids(dataset, SAMPLES, 1, 7002, other[..]) == SAMPLES);
    assert_permutation(other[..], SAMPLES);
    assert(count_differences(one[..], other[..], 16) > 0);

    // Seeding is normalized: seed 0 and seed 1 produce the same stream.
    // This is documented in the README rather than left as a surprise.
    var seed_zero: i64[16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    var seed_one: i64[16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
    assert(epoch_ids(dataset, SAMPLES, 1, 0, seed_zero[..]) == SAMPLES);
    assert(epoch_ids(dataset, SAMPLES, 1, 1, seed_one[..]) == SAMPLES);
    assert(same_order(seed_zero[..], seed_one[..], 16));

    // ---- coverage holds for every batch size ---------------------------
    // Same seed => same permutation, so any batch size must reproduce the
    // full-dataset order, just grouped differently.
    let batch_sizes: i64[7] = [1, 2, 3, 5, 8, 15, 16];
    for i in 7 {
        let batch_size = batch_sizes[i] as u64;
        var walked: i64[16] = [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1];
        assert(epoch_ids(dataset, batch_size, 1, 7001, walked[..]) == SAMPLES);
        assert_permutation(walked[..], SAMPLES);
        assert(same_order(one[..], walked[..], 16));
    }

    assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);
    var live: u64 = 1;
    var bytes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(live == 0 && bytes == 0);
    print("DATA SHUFFLE TEST PASSED");
}
