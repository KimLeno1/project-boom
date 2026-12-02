// GooseData — ownership, lifecycle and repeated create/destroy.
//
// The caller keeps ownership of the tensors it passes in; the dataset holds
// its own references. Everything must return to a zero baseline.

import goose_tensor from "../libraries/goose-tensor";
import goose_data from "../libraries/goose-data";

fn make(data: const f32[:], shape: const i64[:]) -> u64 {
    var result: u64 = 0;
    assert(goose_tensor::ga_tensor_create_f32(data, shape, goose_tensor::DEVICE_CPU, result) == goose_tensor::SUCCESS);
    return result;
}

fn assert_clean() {
    var live: u64 = 1;
    var bytes: u64 = 1;
    assert(goose_tensor::ga_tensor_live_stats(live, bytes) == goose_tensor::SUCCESS);
    assert(live == 0 && bytes == 0);
}

fn main() {
    let input_shape: i64[2] = [4, 2];
    let target_shape: i64[2] = [4, 1];
    let input_data: f32[8] = [0.0, 0.0, 1.0, 10.0, 2.0, 20.0, 3.0, 30.0];
    let target_data: f32[4] = [100.0, 101.0, 102.0, 103.0];

    // ---- creation validates shapes and handles --------------------------
    {
        var x: u64 = make(input_data[..], input_shape[..]);
        var y: u64 = make(target_data[..], target_shape[..]);
        let rank1: i64[1] = [4];
        var bad: u64 = 77;

        assert(goose_data::gd_dataset_create(x, y, bad) == goose_data::SUCCESS);
        assert(bad != 0 && bad != 77);
        assert(goose_data::gd_dataset_destroy(bad) == goose_data::SUCCESS);

        // A rank-1 tensor is not a rank-2 dataset.
        var flat: u64 = make(target_data[..], rank1[..]);
        assert(goose_data::gd_dataset_create(flat, y, bad) == goose_data::SHAPE_MISMATCH);
        assert(bad == 0);
        assert(goose_tensor::ga_tensor_release(flat) == goose_tensor::SUCCESS);

        // Rows must agree between inputs and targets.
        let shape3: i64[2] = [3, 1];
        let target3: f32[3] = [100.0, 101.0, 102.0];
        var short_y: u64 = make(target3[..], shape3[..]);
        assert(goose_data::gd_dataset_create(x, short_y, bad) == goose_data::SHAPE_MISMATCH);
        assert(goose_tensor::ga_tensor_release(short_y) == goose_tensor::SUCCESS);

        // Unknown handles are rejected without touching the output handle.
        assert(goose_data::gd_dataset_create(0, y, bad) == goose_data::INVALID_HANDLE);
        assert(goose_data::gd_dataset_create(x, 0, bad) == goose_data::INVALID_HANDLE);

        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(y) == goose_tensor::SUCCESS);
    }
    assert_clean();

    // ---- the caller's release leaves the dataset's reference intact -----
    {
        var x: u64 = make(input_data[..], input_shape[..]);
        var y: u64 = make(target_data[..], target_shape[..]);
        var dataset: u64 = 0;
        assert(goose_data::gd_dataset_create(x, y, dataset) == goose_data::SUCCESS);

        var refs: u64 = 0;
        assert(goose_tensor::ga_tensor_ref_count(x, refs) == goose_tensor::SUCCESS);
        print("inputs refs after dataset create: ", refs);
        assert(refs == 2);

        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(y) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_ref_count(x, refs) == goose_tensor::SUCCESS);
        print("inputs refs after caller release: ", refs);
        assert(refs == 1);

        // The data is still reachable through the dataset.
        var sx: u64 = 0;
        var sy: u64 = 0;
        assert(goose_data::gd_dataset_sample(dataset, 3, sx, sy) == goose_data::SUCCESS);
        var row: f32[2] = [0.0, 0.0];
        var written: u64 = 0;
        assert(goose_tensor::ga_tensor_copy_f32(sx, row[..], written) == goose_tensor::SUCCESS);
        assert(row[0] == 3.0 && row[1] == 30.0);
        assert(goose_tensor::ga_tensor_release(sx) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(sy) == goose_tensor::SUCCESS);

        // The final release is the dataset's, and it frees the tensors.
        assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);
        assert(goose_tensor::ga_tensor_ref_count(x, refs) == goose_tensor::INVALID_HANDLE);
        assert_clean();
    }

    // ---- dead dataset handles stay invalid ------------------------------
    {
        var x: u64 = make(input_data[..], input_shape[..]);
        var y: u64 = make(target_data[..], target_shape[..]);
        var dataset: u64 = 0;
        assert(goose_data::gd_dataset_create(x, y, dataset) == goose_data::SUCCESS);
        assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);
        assert(goose_data::gd_dataset_destroy(dataset) == goose_data::INVALID_HANDLE);

        var a: u64 = 0;
        var b: u64 = 0;
        var c: u64 = 0;
        assert(goose_data::gd_dataset_info(dataset, a, b, c) == goose_data::INVALID_HANDLE);
        assert(goose_data::gd_dataset_sample(dataset, 0, a, b) == goose_data::INVALID_HANDLE);
        assert(goose_data::gd_dataset_batch(dataset, 2, 0, 0, 0, 0, a, b, c) == goose_data::INVALID_HANDLE);

        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(y) == goose_tensor::SUCCESS);
        assert_clean();
    }

    // ---- repeated create/destroy cycles --------------------------------
    {
        var x: u64 = make(input_data[..], input_shape[..]);
        var y: u64 = make(target_data[..], target_shape[..]);
        for i in 500 {
            var dataset: u64 = 0;
            assert(goose_data::gd_dataset_create(x, y, dataset) == goose_data::SUCCESS);
            var samples: u64 = 0;
            var a: u64 = 0;
            var b: u64 = 0;
            assert(goose_data::gd_dataset_info(dataset, samples, a, b) == goose_data::SUCCESS);
            assert(samples == 4);
            assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);
        }
        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(y) == goose_tensor::SUCCESS);
        assert_clean();
    }

    // ---- repeated dataset + batch cycles, dataset destroyed first ------
    {
        var x: u64 = make(input_data[..], input_shape[..]);
        var y: u64 = make(target_data[..], target_shape[..]);
        for i in 300 {
            var dataset: u64 = 0;
            assert(goose_data::gd_dataset_create(x, y, dataset) == goose_data::SUCCESS);
            var bx: u64 = 0;
            var by: u64 = 0;
            var n: u64 = 0;
            assert(goose_data::gd_dataset_batch(dataset, 2, 1, i as u64 + 1, 0, 0, bx, by, n) == goose_data::SUCCESS);
            assert(n == 2);

            assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);

            var probe: f32[4] = [0.0, 0.0, 0.0, 0.0];
            var written: u64 = 0;
            assert(goose_tensor::ga_tensor_copy_f32(bx, probe[..], written) == goose_tensor::SUCCESS);
            assert(probe[1] == probe[0] * 10.0);

            assert(goose_tensor::ga_tensor_release(bx) == goose_tensor::SUCCESS);
            assert(goose_tensor::ga_tensor_release(by) == goose_tensor::SUCCESS);
        }
        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(y) == goose_tensor::SUCCESS);
        assert_clean();
    }

    // ---- a split outlives the dataset it came from ----------------------
    {
        var x: u64 = make(input_data[..], input_shape[..]);
        var y: u64 = make(target_data[..], target_shape[..]);
        var dataset: u64 = 0;
        assert(goose_data::gd_dataset_create(x, y, dataset) == goose_data::SUCCESS);
        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(y) == goose_tensor::SUCCESS);

        var train: u64 = 0;
        var validation: u64 = 0;
        assert(goose_data::gd_dataset_split(dataset, 0.25, 3, train, validation) == goose_data::SUCCESS);
        assert(goose_data::gd_dataset_destroy(dataset) == goose_data::SUCCESS);

        var sx: u64 = 0;
        var sy: u64 = 0;
        assert(goose_data::gd_dataset_sample(train, 0, sx, sy) == goose_data::SUCCESS);
        assert(goose_tensor::ga_tensor_release(sx) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(sy) == goose_tensor::SUCCESS);
        assert(goose_data::gd_dataset_sample(validation, 0, sx, sy) == goose_data::SUCCESS);
        assert(goose_tensor::ga_tensor_release(sx) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(sy) == goose_tensor::SUCCESS);

        assert(goose_data::gd_dataset_destroy(train) == goose_data::SUCCESS);
        assert(goose_data::gd_dataset_destroy(validation) == goose_data::SUCCESS);
        assert_clean();
    }

    // ---- the 64-dataset registry reports exhaustion and recovers -------
    {
        var x: u64 = make(input_data[..], input_shape[..]);
        var y: u64 = make(target_data[..], target_shape[..]);
        var held: u64[64] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                             0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        for i in 64 {
            assert(goose_data::gd_dataset_create(x, y, held[i]) == goose_data::SUCCESS);
            assert(held[i] != 0);
        }
        var extra: u64 = 0;
        let full = goose_data::gd_dataset_create(x, y, extra);
        print("dataset 65 -> ", full);
        assert(full == goose_data::OUT_OF_MEMORY);
        assert(extra == 0);

        // A rejected create must not leave a stray reference behind.
        var refs: u64 = 0;
        assert(goose_tensor::ga_tensor_ref_count(x, refs) == goose_tensor::SUCCESS);
        assert(refs == 65);

        for i in 64 {
            assert(goose_data::gd_dataset_destroy(held[i]) == goose_data::SUCCESS);
        }
        assert(goose_tensor::ga_tensor_ref_count(x, refs) == goose_tensor::SUCCESS);
        assert(refs == 1);

        var again: u64 = 0;
        assert(goose_data::gd_dataset_create(x, y, again) == goose_data::SUCCESS);
        assert(goose_data::gd_dataset_destroy(again) == goose_data::SUCCESS);

        assert(goose_tensor::ga_tensor_release(x) == goose_tensor::SUCCESS);
        assert(goose_tensor::ga_tensor_release(y) == goose_tensor::SUCCESS);
        assert_clean();
    }

    print("DATA LIFECYCLE TEST PASSED");
}
