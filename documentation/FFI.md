# FFI: how Goose calls the native backend

Everything here was verified against goose v2026.4 on gcc 14.2.0, not assumed
from another language's FFI.

## 1. Type mapping

| Goose | C | Notes |
|---|---|---|
| `i32` | `int32_t` | use `int32_t`, not `int`, for the return type |
| `u32` | `uint32_t` | |
| `i64` | `int64_t` | |
| `u64` | `uint64_t` | also the type for opaque handles |
| `f32` | `float` | |
| `f64` | `double` | |
| `bool` | one byte | |
| `T&` (out-param) | `T*` | passed implicitly; see §3 |
| `T[:]` | `struct { T* data; int64_t len; }` **by value** | see §2 |
| `const T[:]` | `struct { const T* data; int64_t len; }` | |

`u8[>..]&` (a builder) is the one exception: C receives the runtime's
`gs_rref` and must include `goose.h` to append. GooseTensor does not use it.

## 2. Slices cross as one struct

A slice is **not** lowered to `(pointer, count)` as two arguments. It is one
by-value struct whose first field is the pointer and second the length:

```goose
extern fn f(data: const f32[:]) -> i32;
```

```c
typedef struct { const float* data; int64_t len; } ga_f32_in;
int32_t f(ga_f32_in data);
```

Two consequences that cause silent corruption if wrong:

1. **The length is signed.** Declare `int64_t len`, never `uint64_t len`.
2. **The arity differs.** A Goose call with one slice argument is one C
   argument, not two. The original starter scaffold declared
   `(const float* data, uint64_t data_len, ...)` for a single Goose slice —
   four Goose arguments against six C parameters. Arguments after that point
   land in the wrong registers.

`{ptr, i64}` is 16 bytes with 8-byte alignment on both sides, so no packing
directive is needed.

## 3. Out-parameters are implicit

```goose
extern fn ga_tensor_numel(handle: u64, out_numel: u64&) -> i32;
```

```c
int32_t ga_tensor_numel(uint64_t handle, uint64_t* out_numel);
```

Call it with the variable, **not** with `&`:

```goose
var n: u64 = 0;
ga_tensor_numel(h, n);        // correct
ga_tensor_numel(h, &n);       // warning: "redundant &"
```

The same applies to `f32&`, `i64[:]` destinations and every other reference
parameter.

## 4. Array slicing syntax

`[:]` is a **type**, not an expression. To pass a fixed array as a slice use
`[..]`:

```goose
let shape: i64[2] = [2, 2];
ga_tensor_create_f32(data[..], shape[..], 0, h);   // correct
// data[:]  -> "expression expected, found ':'"
```

## 5. Declaration forms

Both of these declare an extern and are valid:

```goose
extern fn ga_tensor_sum(a: u64, out: f32&) -> i32;    // symbol = Goose name
extern fn hypot(x: f64, y: f64) -> f64 = "hypot";     // explicit symbol
```

For a shared library resolved at startup:

```goose
extern "ga" {
    fn ga_tensor_sum(a: u64, out: f32&) -> i32;
}
```

and in the sidecar, `dylibs_linux = ["ga=libga.so"];`.

## 6. Module-level declarations

Verified to compile in v2026.4: `const NAME: i32 = 0;` and `type Handle = u64;`
at file scope inside a namespace. Both are used in `goose_tensor.goose`.

## 7. Building the native part

A package's sidecar (`goose_tensor.build`) selects one of two routes.

**Plain C sources** — what GooseTensor uses:

```goose
c_sources = ["native/goose_tensor_cpu.c"];
c_include = ["include"];
main_thread_only = true;
```

Compiled with the discovered C compiler and linked statically into the
program. `main_thread_only = true` makes calling the package from a `thread_fn`
a compile error, which is correct for a process-global handle registry.

**A CMake project** — used when wrapping an existing C/C++ library:

```goose
cmake_target = "goose_tensor_native";
```

Goose writes a wrapper project around the package's `CMakeLists.txt`, builds
the named target once per C compiler under `~/.goose/build`, and links it.

### The lazy-build trap, verified

The native part is built **only if the program actually references one of the
package's `extern fn`s**. A program that merely imports the package and reads a
constant compiles, links nothing and runs — even if the backend cannot compile
at all. Confirmed directly: with `cmake_target` pointing at a CMake project
requiring LibTorch, a program that only read `DEVICE_CPU` built successfully
with link line

```
/usr/bin/cc -O2 t.c .../goose_runtime.o -o t -lm -pthread -ldl
```

and `ldd` showed no native library. Calling `ga_tensor_numel` caused the real
build and the real failure. **Any claim that a native package builds must
reference an extern.**

## 8. Debugging an ABI mismatch

Symptoms of a wrong declaration, in order of likelihood: garbage tensor
contents, a crash inside `malloc`, or parameters that silently shift. Check
arity first, then length signedness, then field order.

To inspect what Goose generated:

```bash
goose -o out.c --standalone program.goose     # the whole program and runtime
goose build program.goose -v                  # every command the build runs
goose build program.goose --dry-run           # the commands without running
```

GooseTensor's ABI is exercised end-to-end by `tests/tensor_smoke_test.goose`,
which would fail loudly on any of these mistakes.

## 9. A handle is only meaningful to its own library

`u64` is the type of every opaque token in this project, but the libraries do
not share a namespace of handles:

| Token | Belongs to | First call it accepts |
|---|---|---|
| tensor handle | GooseTensor | `ga_tensor_*` |
| graph handle | GooseGrad | `gg_graph_*`, `gg_leaf` |
| node handle | GooseGrad | `gg_node_*`, `gg_backward` |
| layer handle | GooseNeural | `gn_linear_*` |
| parameter identity | GooseNeural | `gn_parameter_*` |
| dataset handle | GooseData | `gd_dataset_*` |
| optimizer handle | GooseTrain | `gt_optimizer_*` |

Passing a **node** handle to `ga_tensor_ndim` returns `INVALID_HANDLE`: node
handles encode the graph id in the high 32 bits, so they cannot alias a small
tensor id. Resolve a node to its tensor first:

```goose
var tensor: u64 = 0;
goose_grad::gg_node_tensor(graph, node, tensor);   // borrowed, do not release
goose_tensor::ga_tensor_ndim(tensor, ndim);
```

The remaining registries (tensor, layer, dataset, graph) each hand out their own
small increasing ids, so a handle from one of them *can* numerically equal a
live handle in another. Nothing in the ABI detects that; the compiler's
`type X = u64` aliases are documentation, not a check. The rule is therefore
unqualified: a handle is only ever passed back to the library that produced it.
Tagged handles are a possible future hardening for those registries, but
changing their encoding now would break every stored handle and is deliberately
out of scope.

Two newer token types are already tagged, precisely because they must not be
confused with a raw handle:

- `gn_parameter` (`GooseNeural`) has `0x474E` in the top 16 bits, then the
  layer id and a weight/bias role bit. It is not a layer handle and not a
  tensor handle; it is the stable identity an optimizer keys its state on.
- `gt_optimizer` (`GooseTrain`) has `0x4F50` in the top 16 bits, then a
  monotonically increasing optimizer id. `0` is never valid.

Because layer ids are monotonic and never reused, a parameter identity from a
destroyed layer resolves to `INVALID_HANDLE` rather than aliasing a new layer.
