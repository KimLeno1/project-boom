# checkpoints/ — model packages (reserved)

The durable contract between training (wherever it runs) and inference (this
repository). One directory per model version:

```
model-package/
├── manifest.json        model id, version, architecture, dtype, dataset hash, metrics
├── weights.safetensors  tensors, not a pickle
└── config.json          hyperparameters needed to rebuild the graph
```

`safetensors` rather than `.pt` because loading a pickled checkpoint executes
arbitrary code, and these files will eventually be loaded by Goose code.

Nothing is stored here yet. No model has been trained.
