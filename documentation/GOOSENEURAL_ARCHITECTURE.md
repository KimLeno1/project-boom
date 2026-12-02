# GooseNeural architecture

GooseNeural is a thin boundary over the existing libraries.

```text
GooseNeural layer registry
  persistent weight and bias tensors
  graph-local GooseGrad leaves and operation nodes
  GooseTensor CPU kernels
```

Persistent layer values survive individual graphs. A forward pass creates fresh GooseGrad leaves for those values and records their node handles only for that graph. Graph destruction releases its retained references while the layer continues to own its parameters. Layer destruction releases the persistent references.

The linear layer uses a deliberately narrow bias rule: matrix `[batch, features]` plus bias `[1, features]`. Its backward rule preserves the matrix gradient and reduces the bias gradient across axis zero to `[1, features]`.

## Parameter identity

A layer handle is a small registry id and is only valid until the layer is
destroyed. Optimizer state needs something stronger: an identity that stays
meaningful across graphs, cannot alias a later layer, and names a specific
weight or bias.

`gn_parameter` is that identity:

```text
bits 63..48  tag 0x474E ("GN")
bits 47..1   layer id (monotonic, never reused) << 1
bit  0       role: 0 weight, 1 bias
```

`gn_linear_parameter(layer, role, out)` produces it;
`gn_parameter_layer`, `gn_parameter_role`, `gn_parameter_value` and
`gn_parameter_trainable` resolve it. `gn_parameter_value` returns the
layer-owned tensor **borrowed**: the caller must not release it, because the
layer keeps ownership and releases it at layer destruction.

Because layer ids are never reused, an identity from a destroyed layer fails
resolution instead of naming a new layer. An optimizer can therefore key
persistent state by identity without risking cross-model state leakage.

## Sequential inspection

`gn_sequential_linear_count(model, out_count)` and
`gn_sequential_linear_at(model, index, out_layer)` provide read-only access to
the linear layers inside a `gn_sequential` model in forward order, allowing
`gt_optimizer_add_sequential` to bind every trainable linear layer without
exposing internal model storage.

## Trainability

`gn_linear_set_trainable(layer, flag)` controls whether `gn_linear_weight_grad`
and `gn_linear_bias_grad` expose gradients for that layer. The flag is checked
before the graph check, so a frozen layer reports `GN_FROZEN` even when it did
not participate in the graph. GooseTrain re-reads the flag on every optimizer
step, so freezing takes effect on the next graph without re-registering the
parameters.

## Shape

Parameter shapes are fixed when the layer is created and cannot be changed
through the public API. `ga_tensor_reshape` returns a new tensor and never
mutates the layer. An optimizer stores the parameter shape at registration and
rejects a gradient with a different shape, but a registered parameter's own
shape cannot change underneath it.

## Mutation

GooseTensor is otherwise functional: operations return new tensors. The single
intentional in-place operation is `ga_tensor_set_f32`, added in GooseTensor
0.3.0 so GooseTrain can write updated values into the layer-owned parameter
payload. It mutates storage that any live graph holder shares, so an optimizer
step must run after backward and before the graph is destroyed. See
[GOOSETRAIN_OPTIMIZERS.md](GOOSETRAIN_OPTIMIZERS.md).
