# experiments/ — runs and configurations (reserved)

One directory per experiment, holding the configuration used, the seed, the
dataset hash, the metrics produced, and a pointer to the checkpoint.

Nothing exists yet. The convention is recorded now so that the first real run
is reproducible rather than a notebook cell that no longer exists.

Each run belongs with the model package in `checkpoints/`, which carries the
manifest the Goose side will parse.
