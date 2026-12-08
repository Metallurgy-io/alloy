# Independent MLX conformance fixtures

These fixtures are generated with a separately installed MLX 0.32.5 reference,
without loading Rust or the project's C adapter. They verify the Rust/native
boundary, not model compatibility or exhaustive public API coverage.

- `mlx0325.tsv`: dtype-general unary/binary operations.
- `mlx0325-reductions.tsv`: nine native reduction families with all/explicit/
  empty axes, keepdims, integer/Boolean promotion and scalar/empty/nonfinite
  behavior. Expected native failures include core diagnostics; mlx-c may
  append its adapter source location.
- `mlx0325-indexing.tsv`: range-checked gathers, native argsort, reshapes,
  per-axis takes, negative slicing, functional updates, promoted selection
  and cumulative sum flags/dtype.
- `mlx0325-sampling.tsv` and `mlx0325-sampling-sequence.tsv`: request-owned
  greedy/temperature/top-k/top-p/mask composition and exact key transitions.
  Greedy keeps the key; sampling splits draw/next and installs next only on
  admitted commit. Aborted, invalid and restored-key sequences are explicit.
- `mlx0325-random.tsv`: exact uint32 seed and split results.
- `mlx0325-categorical*.tsv`: exact uint32 categorical indices, including all
  output overloads, single-distribution inverse CDF, infinite logits, integer
  logits and empty sample outputs.
- `mlx0325-distributions.tsv`: uniform, normal, broadcast normal, Gumbel,
  Laplace, truncated normal, Bernoulli and randint.
- `mlx0325-complex-normal.tsv`: complex normal components with scalar, array
  and absent parameters.
- `mlx0325-permutation.tsv`: shuffled indices and array-axis permutations.
- `mlx0325-multivariate.tsv`: CPU multivariate-normal reference. MLX 0.32.5's
  SVD dependency is unsupported on Metal; tests preserve that failure.
- `mlx0325-bits.tsv`: exact bits from the reference library's public C++ API;
  the Python API does not expose this operation.
- `mlx0325-transforms.tsv`, `mlx0325-value-grad.tsv`, `mlx0325-vmap.tsv`:
  multi-input/output derivatives, auxiliary values and mapped-axis outputs.

Floating comparisons use the pinned upstream generic operation policy:
float32 atol=1e-6/rtol=1e-5, float16 atol=rtol=1e-3, bfloat16 atol=rtol=1e-2.
Complex64 real and imaginary components use the float32 policy. Shape and
dtype are exact; Boolean/integer results use exact comparisons. Tolerances
were chosen before comparing the Rust implementations.

Generate candidate data outside the checkout using the isolated reference
interpreter and `scripts/mlx_reference_fixtures.py`,
`scripts/mlx_random_reference.py`, or `scripts/mlx_transform_reference.py`,
each with `--output` pointing below `~/.codex/artifacts/alloy/`. The numerical
generator also takes `--root` pointing to this checkout. The generators
refuse another MLX version and emit SHA-256 provenance beside the data.
Review candidate fixtures before adopting them into this directory.

Build `scripts/mlx_bits_reference.cpp` with C++20 against the independent
wheel's `mlx/include` and `mlx/lib` directories, linking `libmlx` with an
appropriate runtime library path. Put the executable and redirected output
under `~/.codex/artifacts/alloy/`. It checks the linked version before emitting
data; retain source, executable, library and output hashes as provenance.

Run the Rust comparisons through the maintained host-lease runner and an
external Cargo target directory. Full API verification additionally requires
the shape/dtype/failure/transformation cases still open in the semantic matrix.
