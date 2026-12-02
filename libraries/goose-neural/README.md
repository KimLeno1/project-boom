# GooseNeural 0.1.0

GooseNeural provides CPU neural-network building blocks on GooseTensor and GooseGrad. It owns no tensor arithmetic and does not implement another differentiation engine.

## Layers and parameters

`gn_linear_create` creates a persistent `Y = XW + b` layer. Weights are `[input_features, output_features]`, biases are `[1, output_features]`, and input is rank-2 `[batch, input_features]`. Bias addition supports only this explicit row-bias shape.

Layers own their weight and bias tensors. `gn_linear_forward` creates temporary graph nodes that retain the persistent values. Parameter gradients are graph-local borrowed tensors accessed with `gn_linear_weight_grad` and `gn_linear_bias_grad`, then invalid when the graph is cleared or destroyed. A frozen layer creates constant graph leaves and returns `FROZEN` for parameter-gradient requests.

Initializers are zero, Xavier uniform with `sqrt(6 / (fan_in + fan_out))`, and He uniform with `sqrt(6 / fan_in)`. The seed is deterministic and zero maps to a fixed nonzero internal seed.

`gn_linear_create_from_tensors` is intended for deterministic tests and retains caller tensors after validating their shapes.

## Activations and composition

GooseGrad provides ReLU, stable sigmoid, tanh, and stable row-wise softmax. ReLU uses derivative zero at exactly zero. `Sequential` chains linear layers and those activations in one graph.

## Limits

CPU and f32 only. Inputs, weights, biases, and softmax values are rank-2. The package has no optimizer, loss layer, arbitrary broadcasting, batched matmul, checkpointing, or automatic parameter updates.
