# MLX 0.32.5 compatibility boundary

The vendored MLX core is pinned in `PINS.md` to version 0.32.5, commit
`cfc675e9e59cb6ee29a647cf8fe87ef844eff879`. mlx-c remains the unchanged 0.8.0
export. Its own dependency declaration does not establish compatibility with
this newer core. The crate builds these adaptations reproducibly in Cargo
`OUT_DIR` without editing vendored sources:

1. `generator.rs` adds `window_size=-1` to the legacy attention forwarding call.
   `bridge.h` exposes the additional windowed ABI. Legacy F32 helpers retain
   their contracts; dtype-general attention exposes masks, sinks, window,
   scale and the native fused requirement.
2. The generated default mlx-c error handler records the diagnostic in shared
   thread-local storage and returns. C wrappers then return their error status
   instead of terminating the host process. Explicit raw error-handler overrides
   remain available and retain their caller-defined behavior.
3. Generated mlx-c translation units forward exception messages as `"%s"` data
   to the printf-style error API. Filenames or compiler diagnostics containing
   `%s` or `%n` survive literally, without consuming nonexistent arguments.
   The attention adaptation receives the same transformation.
4. `mlx_alloy_vmap` exposes the public native vector-of-arrays transformation.
   mlx-c 0.8.0 only exposes its internal trace/replace pieces. The supplemental
   callable copies the axis metadata and retains the source callback. Before
   every application it rejects input axes outside `[-1, rank)`, where `-1`
   means unmapped. Native 0.32.5's trace otherwise permits `axis == rank` before
   an unchecked shape access. Other shape, dtype and vmap rules remain native.

The supplemental error accessor returns borrowed thread-local storage. Rust
copies it before another native operation. Successful supplemental operations
clear that thread's error; successful legacy operations do not.

`import_validation.rs` generates a replacement `export.cpp` in Cargo `OUT_DIR`.
CMake requires exactly one pinned serialization translation unit and substitutes
that generated file without changing `vendor/`. Each replacement rejects source
drift. The adapter bounds file-controlled container/tape/function counts, checks
Boolean and dtype encodings, rejects negative/overflowing shapes, checks sibling
IDs/shapes/types before native array creation, verifies keyword metadata, and
checks constant payload length before seeking. Reader short reads already throw.
Imported streams must have nonnegative identifiers and available, valid device
metadata; reusing one serialized stream identity for a different device rejects.
Large nonnegative stream identifiers retain upstream remapping semantics.
Resolved streams come from MLX's current-thread default for the serialized
device. Upstream's process-wide stream search can select an encoder belonging
to a terminated worker; the adapter never adopts another worker's stream or
mutates process defaults.
Input and tape IDs must be unique, primitive/constant/sibling IDs cannot collide
with existing arrays, placeholders must refer to trace inputs, and undefined
graph references return explicit errors before native primitive construction.
Valid file encoding and upstream numerical operations remain unchanged.
For the reviewed stateless arithmetic/comparison/logical and selected unary
elementwise primitives, input/output arity is checked before calling native
`output_shapes`. Inputs must already have the matching promoted/broadcast
metadata produced by MLX's public constructors. Stored output shapes and dtypes
must agree with that native contract. Other primitives remain outside this
bounded validation, and valid-file execution coverage does not imply complete
malformed-state coverage for all primitives.
Transpose, Reshape and AsType also receive bounded state validation: unary
arity and one output, a complete normalized transpose permutation, at most one
reshape inference dimension with checked nonnegative dimension products, native
reshape size validation, and matching inferred output shapes/dtypes. Native
shape inference runs only after those preconditions. Independent fixtures cover
inferred/empty reshapes, transposes and F16/BF16/Int32 casts on CPU and Metal.

Slice validates rank-matched start/stop/stride state, normalized starts, safe
stride arithmetic and the inferred output footprint. Broadcast and BroadcastAxes
validate target shapes and ignored axes before native shape inference. Reductions
validate operation kinds, sorted unique axes, output shape/type and empty min/max
axes. Independent CPU and Metal fixtures exercise forward/reverse/empty slices,
ordinary and shapeless broadcasts, scalar/empty broadcasts, reductions with dtype
promotion and empty reduction identities. Outputs require exact value bits;
these checks do not widen numerical tolerances.

These are bounded parser repairs, not a complete safe-import proof. Primitive
state, graph-shape consistency, data-dependent index constraints, complete graph
invariants and shapeless execution need further validation before an
arbitrary serialized file can be exposed as a safe Rust imported function.
The maintained raw-import regression is deliberately ignored by default because
it requires an external corpus. Generate that corpus with
`scripts/mlx_import_corpus.py --input <independent-Add-export> --output <external-dir>`;
optional `--additional-valid` exports add every truncation plus a valid recovery
case. Run `native_import_validation` explicitly with `ALLOY_MLX_IMPORT_CORPUS`
set to that directory and `--ignored --test-threads=1`.
Generate trusted execution fixtures with
`scripts/mlx_import_elementwise_reference.py --output <new-external-dir>` and set
`ALLOY_MLX_IMPORT_ELEMENTWISE` to that directory for the execution test.
For ordered validation, the generator accepts `--family slice`, `broadcast` or
`reduction`; select the same `ALLOY_MLX_IMPORT_CASE_GROUP` for the Rust tests.
The default `all` group checks the complete corpus and execution matrix.

Generators reject unrecognized attention signatures, default-handler bodies and
exception-forwarding forms. CMake substitutes the generated source files and
adds the supplemental implementation. Native dependencies remain local through
the existing disconnected FetchContent configuration.

The native macOS deployment baseline defaults to 14.0. An explicitly supplied
`MACOSX_DEPLOYMENT_TARGET` (14.0 or newer) is forwarded to CMake and recorded as
`ALLOY_MLX_MACOS_DEPLOYMENT_TARGET` in the crate build. For example, building
with `MACOSX_DEPLOYMENT_TARGET=15.0` enables upstream CPU FP8 F64 kernels; MLX
deliberately disables those kernels for deployment targets below 15.0. Such a
build requires the selected newer macOS baseline. The default is not raised,
and unsupported double conversion is never replaced with a float32 cast.

`scripts/bindgen_check.sh --test` uses the pinned bindgen/Clang builder to compare
checked-in bindings with regeneration and compare two regenerations. Its input
copy excludes `.local-runner`; scratch defaults outside the checkout under
`~/.codex/artifacts/alloy/bindgen`.

Run the pin check, raw-binding inventory check and native adapter/error tests
after changing this boundary. Their passing results establish those checks,
not complete safe API coverage, model qualification or performance. The wider
method inventory comes from `scripts/mlx_api_inventory.py`; partial semantic,
shape/dtype and transformation coverage stays explicit in that matrix.

Safe indexing uses owned range-proven indices because native gather kernels
assume valid indices. Arbitrary integer arrays are checked with native
comparisons and a reduced Boolean observation; native argsort-produced indices
can stay lazy. Static slice metadata is checked before native zero-stride
division or signed dimension overflow.

Generic Rust callback shape checks are not rerun by a native shapeless cache.
`Closure::compile(false)` remains safely shape-specialized; new shapes retrace.
`Closure::compile(true)` returns `ShapelessRequiresUnsafeApplication` and points
to `compile_shapeless()`. Its owned `ShapelessClosure` requires an unsafe
application with explicit dynamic graph-shape guarantees. This preserves the
native feature without treating a first-shape index proof as valid for every
subsequent shape. General safe shape-polymorphic constraints remain open.
