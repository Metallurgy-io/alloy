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
must agree with that native contract. Additional validators and the checked-import policy are described below.
Valid-file execution coverage does not imply complete malformed-state coverage
for every upstream primitive.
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

## Checked public import

`serialization::import_function(&CStr)` now uses the supplemental
`mlx_alloy_import_function` entry point. It returns an owned worker-local
`ImportedFunction`; `apply(&[Array])` accepts matching positional signatures and
returns owned lazy arrays. Output graphs and constants survive dropping the
function. Shape/dtype mismatches and failed applications leave it usable.
`ImportError` distinguishes unsupported primitives, unsupported graph/primitive
states, native diagnostics, and Rust array-handle errors. Raw mlx-c import
remains available through the unsafe bindings and retains its broader native
contract.

The checked boundary is deliberately a supported subset, not full MLX import
coverage. `import_policy.tsv` accounts for all 116 serialized primitive types
in the pinned factory (aliases share their type's row). Its 104 admitted types
have validators in `import_validation.rs` and `import_policy.inc`; the other 12
reject at the primitive name **before state deserialization or construction**.
Unknown names also reject. The source adaptation unit test requires an exact
match between the pinned factory and this policy. Adding a registry type cannot
silently grant it checked-import support.

The additional validators cover unary math and complex projections, Select,
bitwise operations, normalized matrix/AddMM inputs and batches, sort/partition/
arg-reduction axes, Scan enums and Boolean accumulation, Softmax, LogSumExp, SearchSorted,
Full, Squeeze, ExpandDims, Flatten, Unflatten, Pad, NumberOfElements,
DynamicSlice, DynamicSliceUpdate, SliceUpdate, MaskedScatter, and CPU linear-algebra
primitives (QRF, SVD, Inverse, Cholesky, Eig, Eigh). They check arity, normalized
state, input shapes/dtypes and every output shape/dtype before native array
construction. Broadcast retains its additional shape-dependency inputs used
by dynamic tracing. Concatenate sums and flattened sizes use checked wide
arithmetic. Equal's NaNEqual alias follows the same
comparison contract. The generated factory also fixes upstream's misspelled
`CumLogAddExp` export alias.

Checked import additionally:

- accepts shape-specialized graphs only; shapeless import returns
  `UnsupportedState`, without changing raw shapeless behavior;
- copies **all** constants during import, validates Boolean payload bytes, and
  retains no file-backed lazy constant loads;
- validates computed gather/scatter indices and dynamic starts in tape order on every application,
  freezes their checked values, and rechecks primitive metadata before graph
  reconstruction; a failed range check prevents that indexed consumer from
  being constructed;
- rejects integral DivMod/Remainder/FloorDivide until their zero-divisor and
  signed-overflow value proofs exist;
- restricts dimension products (including products of nonzero dimensions in
  empty shapes) to `ShapeElem::max` because native evaluators use signed
  32-bit indexing/counts; larger shapes return `UnsupportedState`;
- rejects a zero-length CPU Softmax axis before the native kernel's division by
  zero, while retaining Metal's explicit empty-output support.

Index validation can synchronize and inspect a CPU copy of the index subgraph,
including for Metal consumers. Numerical graph operations keep their serialized
backend. Applying indexed imports during tracing may fail when actual index
values cannot be evaluated; no placeholder proof or fallback is supplied.
This boundary is not a file/resource quota, a sandbox, a performance claim, or
qualification of arbitrary native primitives. Caller admission controls still
own resource budgets.

Remaining checked-import implementations are explicit: BlockMaskedMM/GatherMM/GatherQMM/
QuantizedMatmul/Quantize;
RMSNorm/RMSNormVJP/LayerNorm/LayerNormVJP/RoPE/ScaledDotProductAttention; and
CustomKernel. These need their own state, shape, dtype, value, backend and
transformation contracts before being admitted. CustomKernel must not gain implicit authorization to
compile file-supplied code.

### Arange and random bits

Arange requires zero inputs and one rank-one output. Before calling any native
length inference, it validates finite start/stop/step, a nonzero step, a finite
ceil-based length within the native signed shape-inference range, and exact
stored output length. Bool outputs reject. The typed start and next value must
be representable; signed 32/64-bit progression checks also cover native typed
step subtraction and the CPU loop's increment after its final write. Defined
narrow-integer and unsigned arithmetic retain native semantics. Infinite-step
public arange results are constants, not admitted Arange primitive states.
Native backend dtype availability remains observable without fallback.

RandomBits validates unary arity, width in {1,2,4}, the corresponding UInt8/
UInt16/UInt32 output dtype, state/output shape agreement, UInt32 keys ending in a
pair dimension of two, and equality of key-batch and output-batch prefixes.
Empty key batches require empty outputs. Key/output counts are bounded before
native indexing arithmetic. Explicit key values remain unrestricted UInt32
words; no global RNG state or request key is mutated.

The pinned Metal `rbits`/`rbitsc` kernels store a full four-byte primary word even
for a final odd partial word. The adapter rejects that layout before execution:
for a nonempty output, `bytes_per_key % 4 != 0` and
`ceil(bytes_per_key / 4) % 2 != 0` returns
`UnsupportedState("unaligned Metal random tail")`. These are source-qualified
policy rejections, not numerical tolerance exceptions or observed independent
kernel successes. CPU bounded tails remain admitted. Metal's aligned and
bounded secondary-tail layouts execute normally. Kernel correction is required
before widening this particular Metal capability.

`scripts/mlx_import_generator_reference.py --family all --output <new-external-dir>`
builds minimal version-locked wire fixtures and evaluates them with independent
MLX 0.32.5. This keeps zero-input Arange primitives from being constant-folded
away by export. Arange results also match public arange; random byte counts
compatible with public split also match split, using explicit keys. The matrix
covers all output widths, partial byte tails on CPU, scalar/empty outputs,
multiple/nested/empty key batches, transposed and broadcast keys, exact wide
integer values, and CPU F64. Metal F64 execution is not qualified here.

Run `native_import_generators` with `ALLOY_MLX_IMPORT_GENERATORS` naming the
all-family directory and `--ignored --test-threads=1`. Output dtype, shape and
raw integer/floating words must match exactly. No conversion of random values
to Float32 is used. The tests replay calls with the same key, recover after a
wrong key signature, retain outputs after dropping function/input handles, and
verify all entries in `guarded.tsv` reject without executing the unsafe kernel.

### Slice updates and masked assignment

SliceUpdate validates its reduction enum (Max, Min, Sum, Prod or None), binary
arity, matching source/update dtypes and output metadata. It reuses the same
Slice proof for normalized starts, original stop values, safe nonzero strides,
rank and the exact update footprint after the public constructor's broadcast.
The serialized update cannot claim a different region shape. Independent
CPU/Metal fixtures retain the native primitive and cover all five reductions,
reverse, empty and clipped slices, matrix updates and noncontiguous updates.

MaskedScatter requires the normalized native representation: destination and
Boolean mask have identical shapes with a leading batch dimension; source has
a leading dimension matching that batch count and the destination's dtype.
Output metadata must match the destination. Boolean constants are copied and
validated for raw as well as checked import. Computed masks are evaluated and
frozen in owned contiguous snapshots before constructing their consumer.
For each batch, the number of true mask entries must not exceed the source
element count for that batch. A global count alone would allow one batch to
consume another batch's capacity. Short sources reject before CPU dispatch or
Metal execution, including the empty-source case that Metal would otherwise
silently skip. Empty masks and empty batches avoid population division/reads.

Exact execution fixtures include constant/computed/reversed masks, all-true and
all-false masks, empty sources and batches, scalar masks, prefix-mask and source
broadcasting, noncontiguous sources, F16 and Boolean destinations, and vmapped
batches. Regression tests reject both constant and computed per-batch shortages,
then reuse the same function successfully; file overwrite/deletion cannot alter
the validated mask or update values.

### Padding, element counts, and dynamic regions

Pad validates two inputs, matching value/input dtypes, a one-element fill value,
axis and width-vector lengths, original negative axes, nonnegative widths, and
checked cumulative padded dimensions. Repeated axes retain native cumulative
padding semantics; the stored output shape/dtype must match the full footprint.
The independent MLX wheel and this build both report a missing
`gg0_copyfloat32float32` kernel for rank-zero Metal padding. This is preserved as
an observable native evaluation error, without a CPU fallback. Vector, matrix,
empty-input and F16 padding have exact CPU/Metal execution fixtures.

NumberOfElements validates unary/scalar output metadata, normalized axes and the
state-selected output dtype. Repeated/unsorted axes retain native multiplication
order. The adapter computes the same double-valued cardinality or reciprocal
from input metadata, rejecting unsafe integral conversions (including infinite
inverse-zero counts and the rounded 64-bit upper boundary) and finite values
outside the selected floating dtype's range. Floating inverse-zero infinity and
Boolean conversion remain native. Scalar inputs with no axes and empty axis
lists are supported. Independent mean/variance fixtures retain the actual
NumberOfElements node from dynamic tracing, then specialize only the file's
header flag to the recorded shape; general shapeless import remains rejected.

DynamicSlice and DynamicSliceUpdate validate input/output arity and dtypes,
region rank and dimensions, integer scalar/vector start metadata, normalized
unique axes, and matching start/axis counts. Static integer constants are
checked during import. On application, computed starts are copied to owned,
contiguous snapshots before the indexed consumer is constructed, including
nested index graphs. Every entry must satisfy
`0 <= start[i] <= source.shape(axis[i]) - region.shape(axis[i])`.
Each axis has its own bound; an aggregate minimum/maximum does not establish this
proof. This checks all eight integer widths without narrowing UInt64/Int64
values. Negative starts are rejected because these primitives form direct
memory offsets rather than performing gather-style negative-index wrapping.
Empty slices/updates and empty axis lists keep the same metadata/value contract.
The fixtures cover scalar/vector starts, reversed/noncontiguous source views,
all integer widths, computed starts, per-axis failures, recovery and file mutation.

### Reproduce import validation

Generate the malformed corpus with `scripts/mlx_import_corpus.py --input
<independent-two-node-Add-export> --output <new-external-dir>`. Optional
`--additional-valid` exports add every truncation and a recovery case.
`manifest.tsv` covers raw import; `checked-manifest.tsv` adds CPU/Metal policy
rejections and checked-only value cases. Unsupported-policy fixtures omit state
intentionally to prove rejection occurs before its parser.

Generate independent execution fixtures with
`scripts/mlx_import_elementwise_reference.py --output <new-external-dir>` using
the MLX 0.32.5 reference environment. The provenance records the upstream
logcumsumexp export workaround: change the Scan enum in an independent CumSum
export and compare its imported evaluation with Python's logcumsumexp result.
NumberOfElements specialization and explicitly unavailable backend cases are
also recorded in the provenance. `unavailable.tsv` records native errors to
replay without fallback. All reference comparisons remain exact; no tolerance
is widened.

Run `native_import_validation` and `native_checked_import` explicitly with
`--ignored --test-threads=1`, setting `ALLOY_MLX_IMPORT_CORPUS`,
`ALLOY_MLX_IMPORT_ELEMENTWISE`, `ALLOY_MLX_IMPORT_RUNTIME`, and new external
`ALLOY_MLX_IMPORT_MUTATION_OUTPUT` / `ALLOY_MLX_CHECKED_MUTATION_OUTPUT`
directories. The default `all` group exercises the full execution matrix.
Family-only fixture generation remains available for slice, broadcast,
reduction, indexed, layout and runtime investigations.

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

### Depends and View

Depends requires at least one output and strictly more inputs than outputs.
Each output must match the corresponding leading input's shape and dtype;
remaining inputs remain execution dependencies. Tests cover mixed output shapes
and dtypes, shared aliases, chains and empty arrays. A dependency containing the
independently failing Metal scalar Pad still fails when Depends returns an
otherwise valid array; the validator does not prune dependency effects.

View requires one input and one output with the serialized target dtype.
Scalars preserve element width. For non-scalars, the last-axis byte count must
be divisible by the target width; the resulting last dimension and total shape
must fit the import bounds. Output metadata must match that exact result.
Before runtime reconstruction, View receives an owned, aligned, contiguous
snapshot, avoiding native aliasing of misaligned offsets or truncated stride
scaling. Snapshots preserve raw bytes; numerical producers retain their original
backend. Boolean targets additionally require every source byte to be 0 or 1,
proved from owned constants or on every application before constructing the
Boolean View. An invalid application does not poison later valid applications.
Raw import also snapshots every constant so floating-point bytes viewed as
Boolean are rejected at import rather than deferred until application.
This introduces copying and is not a zero-copy or performance qualification.

`scripts/mlx_import_view_reference.py` creates minimal pinned wire graphs and
executes them independently in MLX 0.32.5. Its 31 exact-word CPU/Metal cases cover
all 14 dtypes on CPU, all except float64 on Metal, and scalar views. Payloads
include NaN payload bits, signed zero, low mantissa bits and wide integer words.
Metal's native import rejects float64 metadata; no CPU fallback is supplied.
Generic exported references also cover reverse and transposed inputs, empty
views, Boolean round trips, and changed element widths. Tests use exact bits,
with no tolerance widening, and retain graph ownership after file mutation and
handle drop.

### Convolution, FFT and Hadamard

Convolution requires two identically typed float32/float16/bfloat16 inputs,
matching ranks with 1–3 spatial dimensions, and exactly one parameter per
spatial dimension. Strides and both dilations are positive; serialized padding
is nonnegative (public negative padding is lowered to Slice plus nonnegative
padding). Groups and input/output channels must agree; grouped 3D primitives
remain rejected, matching the public constructor. Nonempty spatial/filter
extents and exact independently calculated output shapes are required.
Arithmetic is widened before proving native signed-int index bounds, including
full dilated extents, border expressions and dilation/stride LCMs. Unfolding
workspace products are bounded too. Metal additionally bounds rounded channels
and potential Winograd transformed buffers. These are conservative admission
limits, not promises that all otherwise valid huge native workloads are admitted.
Zero spatial/channel states and float64 convolution are excluded by this contract.

FFT requires one float32 input for forward real transforms, or complex64 for
complex and inverse real transforms. Axes must be nonempty, unique, in range,
and have positive transform lengths. Only inverse real transforms may carry
the odd-output flag. The final real axis has exactly n/2+1 output elements for
forward transforms, or 2*(n-1)+odd for inverse transforms; all other dimensions
are preserved. Types and output shape must match before array construction.
Normalization products and Metal Bluestein power-of-two workspaces are bounded
before native planning; some huge inputs that fit array metadata are explicitly
rejected. Empty batch dimensions are supported when transform lengths are valid.

Hadamard requires a nonempty nonscalar float32/float16/bfloat16 input, a finite
scale, matching output metadata, and last dimension m*2^k with m in (1,12,20,28)
and k <= 26. Length-one primitive states are excluded: the public operation
lowers those to identity/multiply, while direct evaluators do not provide that
contract. The residual must really be a power of two: native decomposition alone
can accept unsafe lengths such as 36. Invalid states reject before evaluation.

Independent exported references cover all three primitives on CPU and Metal.
Convolution cases include 1D–3D, groups, stride, both dilations, flip, asymmetric
and negative padding, and reduced precision. Hadamard covers the three nonbinary
factors, reduced precision, batches, reversed inputs and custom scale.
`scripts/mlx_import_fft_reference.py` adds 40 exact-word cases covering both
complex components, complex inputs, real forward/inverse and odd outputs,
non-default axis order, transposes, empty batches, prime/Rader and four-step
sizes, identity axes and normalization. Typed contiguous readback preserves bits
without numeric conversion. Expected values come from independent MLX 0.32.5 on
the same serialized backend, with no tolerance widening. Mutation tests include
a convolution weight constant, FFT casts and Hadamard state/graph lifetime.
