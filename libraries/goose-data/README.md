# GooseData 0.1.1

Datasets, seeded shuffling, batches and train/validation splits over retained
rank-2 f32 tensors.

```goose
import goose_data from "../libraries/goose-data";
```

## Data model

A dataset wraps two rank-2 tensors with the same number of rows:

```
inputs  [samples, input_features]
targets [samples, target_features]
```

Row `i` of `inputs` is paired with row `i` of `targets`. Every operation that
returns samples returns them with that pairing intact.

| Call | Result |
|---|---|
| `gd_dataset_create(inputs, targets, out)` | retains both tensors; validates rank, row agreement |
| `gd_dataset_info(d, samples, in_features, target_features)` | counts |
| `gd_dataset_sample(d, index, out_inputs, out_targets)` | one row pair, as new tensors |
| `gd_dataset_batch(d, size, shuffle, seed, index, drop_last, out_inputs, out_targets, out_count)` | a slice of one epoch |
| `gd_dataset_split(d, fraction, seed, out_train, out_validation)` | two datasets with disjoint sample orders |
| `gd_dataset_destroy(d)` | releases the dataset's references |

Status codes: `SUCCESS 0`, `INVALID_ARGUMENT 1`, `OUT_OF_MEMORY 2`,
`INVALID_HANDLE 3`, `SHAPE_MISMATCH 4`, `OUT_OF_RANGE 5`.

## Shuffling

A dataset stores an index order. `shuffle = 0` leaves it at `0, 1, 2, ...`;
`shuffle = 1` permutes it with an xorshift64 stream seeded from `seed`.

- The permutation is a function of `seed` and the dataset's row count only.
  Every `gd_dataset_batch` call with the same seed therefore sees the *same*
  permutation, so an epoch made of batches `0 .. ceil(samples/size)-1` with one
  seed visits each sample exactly once. Batches from different seeds are
  unrelated slices and must not be mixed within one epoch.
- `seed = 0` is normalized to `1`, so seeds `0` and `1` produce the same order.
  All other distinct seeds produce distinct streams (verified in
  `tests/data_shuffle_test.goose`).
- This is a small deterministic PRNG for reproducible training, not a
  cryptographic generator.

## Batching

- `batch_index` is a slice of the permuted order:
  `start = batch_index * size`.
- Full batches have `size` rows. The final batch may be shorter; it is returned
  when `drop_last = 0` and rejected with `OUT_OF_RANGE` when `drop_last = 1`.
- A `batch_index` whose start is at or past the last sample returns
  `OUT_OF_RANGE`, and `out_inputs`, `out_targets` and `out_count` are set to 0.
- Returned batches are independent copies: releasing the dataset, or destroying
  it, does not affect a batch that was already returned, and vice versa.

## Splits

`gd_dataset_split(d, fraction, seed, ...)` shuffles the index order with `seed`
and cuts it:

```
validation = floor(fraction * samples)     (f32 arithmetic)
validation is clamped to [1, samples - 1]
train      = samples - validation
```

The two resulting datasets share the retained source tensors but have disjoint
row orders, so no sample appears in both. They stay usable after the parent
dataset is destroyed. `fraction` must satisfy `0 < fraction < 1` (NaN is
rejected), and a dataset needs at least two samples to be split; otherwise the
call returns `INVALID_ARGUMENT`. Rounding examples for 12 samples: `0.1 -> 1`,
`0.25 -> 3`, `0.5 -> 6`, `0.75 -> 9`, `0.9 -> 10` validation samples.

## Ownership

- `gd_dataset_create` retains the tensors it is given. The caller keeps its own
  reference and may release it immediately; the dataset's copy stays valid.
- `gd_dataset_destroy` releases exactly those references and frees the index
  order. Double destroy returns `INVALID_HANDLE`.
- Samples and batches are newly created tensors owned by the caller, who must
  release them.
- The registry holds 64 live datasets. A 65th create returns `OUT_OF_MEMORY`
  without leaving a stray tensor reference, and works again after a destroy.

## Limits and not-implemented

In-memory numeric data only: no CSV/JSON reader, no transforms, no parallel or
background loading, no persistent dataset format, no variable-length records.
Inputs must be rank 2 and f32.

Performance note: GooseTensor has no strided read, so `sample` and `batch` copy
the whole source tensor and then select rows. That is fine for the dataset sizes
in use; it is the first thing to replace if loading becomes a bottleneck.

## Fixed in 0.1.1

Sampling and batching a split dataset used to allocate its read buffer from the
split's row count while copying from the full source tensor. Any split shorter
than its parent therefore failed with `BUFFER_TOO_SMALL`, surfaced as
`INVALID_HANDLE`. `gather` now sizes the buffer from the tensors' own element
counts. Covered by `tests/data_split_test.goose`,
`tests/data_batch_test.goose` and `tests/data_coverage_test.goose`.

## Test

```bash
./tests/run_tests.sh
```

GooseData is covered by `data_smoke`, `data_coverage`, `data_shuffle`,
`data_split`, `data_batch` and `data_lifecycle` tests. Each one ends by
asserting that live tensor count and bytes are back to zero.
