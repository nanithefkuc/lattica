# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## Unreleased

## [1.3.0] - 2026-12-21

### Added

- Opt-in additive `simd512` feature enabling the x86-64 `v4` (AVX-512) dispatch tier via safe `#[archmage::attune]` kernels, keeping bit-identical output with no FMA. [#20](https://github.com/nanithefkuc/lattica/issues/20).
- `Nested::reduce_into`, writing canonical coset representatives into caller-provided scratch without heap allocation up to dimension 64 and leaving `out` unchanged on error. [#20](https://github.com/nanithefkuc/lattica/issues/20).

### Changed

- Relaxed dependency requirements in `Cargo.toml` from exact (`=`) pins to SemVer caret floors and migrated x86 SIMD kernels to `#[archmage::attune]`.
- Extended bit-identical x86-64 `v3` and opt-in `v4` dispatch across single-vector `transform`, `8`-column (`E_8`), `16`-column, `24x24`, and general-shape `transform_batch` / `transform_batch_soa`. [#20](https://github.com/nanithefkuc/lattica/issues/20).
- Added specialized closed-form `CoordinateMap` paths for `Z^n` and `E_8` bases bypassing generic rational elimination, an `i64` fast path in `ff_update`, and division-free binary `gcd`. [#20](https://github.com/nanithefkuc/lattica/issues/20).
- `Nested::contains` and `Nested::coset_index` reuse the fixed stack workspace up to dimension 64. [#20](https://github.com/nanithefkuc/lattica/issues/20).
- `scripts/coverage.sh` sweeps `v4 v3 scalar` with `--all-features` on AVX-512VL hosts and `v3 scalar` with `--no-default-features --features simd,internals` elsewhere. [#20](https://github.com/nanithefkuc/lattica/issues/20).

### Fixed

- Recovered exact short-vector and Voronoi-relevant enumeration overhead via a checked common-denominator walk (with dividing-denominator fast paths in the reduced-rational fallback) and central half-space symmetry (`+v` / `-v`) in `relevant_vectors`. [#19](https://github.com/nanithefkuc/lattica/issues/19).

## [1.2.0] - 2026-12-14

### Added

- Allocation-free coordinate recovery on `CoordinateMap`:
  `CoordinateMap::coordinates_in` writes certified integer coordinates into
  caller-provided scratch without allocating after preparation, and
  `CoordinateMap::{ambient_dim, rank}` expose the prepared map geometry.

### Changed

- Hardened the test-only counting global allocators in `tests/zero_alloc.rs`
  and `tests/zero_alloc_internals.rs` to per-item `#[allow(unsafe_code)]` with
  `SINCE–THUS` safety proofs and saturating counters, tracked in `UNSAFE.md`.

## [1.1.0] - 2026-12-11

### Added

- Exact coordinate maps for integral bases, including rectangular bases.
  `Basis::coordinate_map`, `coordinates`, and `contains` solve without forming
  a Gram determinant; `unimodular_inverse` reuses the same solver.
  [#9](https://github.com/nanithefkuc/lattica/issues/9).
- `ScaledBasis`, scaled presentations for `BW_16`, `Λ_24`, and `E_8`, and
  `named::e8_generator_bridge`, the exact unimodular map between the two
  `E_8` bases. [#9](https://github.com/nanithefkuc/lattica/issues/9).
- `Nested` quotient algebra: `hermite_form`, canonical `reduce`, `contains`,
  `coset_index`, and `coset_representative_u128`. `u64` representative order
  is unchanged. [#9](https://github.com/nanithefkuc/lattica/issues/9).
- `int::hnf_mod_exponent` for augmented rectangular generators, and
  `construct::construction_b_basis` for even binary codes.
  [#9](https://github.com/nanithefkuc/lattica/issues/9).
- Named lattices `e6`, `e7`, and `d_n_plus`; `d_n_plus` returns a scaled
  presentation whose Gram matrix is integral when `4 | n`.
  [#9](https://github.com/nanithefkuc/lattica/issues/9).

### Changed

- **Breaking:** `LatticeError` adds `NotSymmetric`, `InvalidDelta`,
  `InvalidScale`, and `Singular`; `Degenerate` now covers only empty or
  below-minimum geometry. Migrate matches as follows: `Gram::new` asymmetry →
  `NotSymmetric`; `Delta::new` range → `InvalidDelta`; `ScaledBasis` scale →
  `InvalidScale`; singular `Nested::new` transform and rank-deficient
  `coordinate_map` → `Singular`.
  [#9](https://github.com/nanithefkuc/lattica/issues/9).
- **Breaking:** `Zq::reduce_slice` and `lift_slice` report length mismatches as
  `LatticeError::Range(RangeError::Shape { .. })`. `BadSupport` is reserved for
  malformed sparse supports. [#9](https://github.com/nanithefkuc/lattica/issues/9).
- **Breaking:** `construction_a_basis` and `construction_d_basis` return
  `BadModulus` for a modulus or base below two, as documented, instead of
  `Degenerate`. [#9](https://github.com/nanithefkuc/lattica/issues/9).
- Pin `simdispatch = "=0.2.1"` and `archmage = "=0.9.33"`. Consumers depending
  on `archmage` directly must match the pin.
  [#9](https://github.com/nanithefkuc/lattica/issues/9).
- Repository tooling is a standalone `justfile` backed by `scripts/`;
  `crate.just` is gone and the package uses an explicit `include` list.
  Development targets the `v1` line; releases tag a CI-verified commit on
  `main`. Publishing its GitHub release triggers crates.io trusted
  publishing. [#9](https://github.com/nanithefkuc/lattica/issues/9).

### Fixed

- Fraction-free determinant, adjugate, and GSO updates evaluate pre-division
  products one width above the element type, so representable results no
  longer overflow at `i32` or `i64`. Lovász tests widen the same way.
  [#9](https://github.com/nanithefkuc/lattica/issues/9).
- Determinants recover from an `i128` elimination overflow with certified
  modular reconstruction when a row-normalized bound fits; otherwise the
  overflow is still reported. [#9](https://github.com/nanithefkuc/lattica/issues/9).
- Short-vector enumeration drops the global denominator LCM, cancels row
  factors, and factors orthogonal components separately, widening the
  accepted `census` domain. Callbacks may still precede an error.
  [#9](https://github.com/nanithefkuc/lattica/issues/9).
- `Nested::from_bases` uses the exact basis solve instead of the Gram
  adjugate, so covolume squaring no longer causes overflow.
  [#9](https://github.com/nanithefkuc/lattica/issues/9).
- The `NotNested` documentation states the enforced relation: the shaping
  lattice is a sublattice of the coding lattice.
  [#9](https://github.com/nanithefkuc/lattica/issues/9).

## [1.0.0] - 2026-09-25

### Added

- Reusable enumeration and relevant-vector scratch behind `internals`, with
  allocation-free steady-state enumeration.
  [#3](https://github.com/nanithefkuc/lattica/pull/3).
- `int::hnf_form`, the Hermite form without its transform; constructions,
  `Basis::rank`, and `Nested::new` use it.
  [#7](https://github.com/nanithefkuc/lattica/pull/7).
- `internals::int::adjugate_profiled` and `AdjugatePath` for benchmark path
  attribution. [#3](https://github.com/nanithefkuc/lattica/pull/3).

### Changed

- **Breaking:** unstable APIs move behind the single `lattica::internals`
  facade. Import `kernel::internals::*` from `internals::kernel`, reduction and
  enumeration profiling and scratch from `internals::{reduce, relevant,
  shortvec}`, adjugate profiling from `internals::int`, and the `Zq`
  composition laws from `internals::zq::ZqComposition`.
  [#4](https://github.com/nanithefkuc/lattica/pull/4).
- **Breaking:** `DecodeError` is now `EnumerationError` without the decode-only
  variants; `NotInLattice` becomes `NotALattice` and `InvalidRadius` is integral.
  Decoding errors belong to `lattice-engine`.
- `for_each_short` rejects a negative radius, and `census` rejects a
  non-positive-definite Gram before walking.
- `relevant_vectors` decomposes orthogonal direct sums under one aggregate
  node budget. [#3](https://github.com/nanithefkuc/lattica/pull/3).
- `transform_batch` and `transform_batch_soa` dispatch fixed 24- and 16-output
  kernels, bit-identical to the portable path.
  [#7](https://github.com/nanithefkuc/lattica/pull/7).
- Exact LLL, deep LLL, and enumeration avoid redundant work while keeping
  certificates, operation counts, and emitted vectors unchanged.
  [#3](https://github.com/nanithefkuc/lattica/pull/3).
- Module-named file layout throughout the crate.
  [#2](https://github.com/nanithefkuc/lattica/pull/2).
- Competitor harnesses move to unpublished packages under `external/`.

### Fixed

- `Nested::from_bases` verifies that the solved transform reconstructs the
  shaping basis. [#7](https://github.com/nanithefkuc/lattica/pull/7).
- `Nested::coset_representative` is transactional, and
  `coset_representatives` makes every allocation fallible.
  [#7](https://github.com/nanithefkuc/lattica/pull/7).
- Variable-dimension named constructors validate the rank before allocating.
  [#7](https://github.com/nanithefkuc/lattica/pull/7).
- `transform_batch_soa` accepts an empty batch on every backend.
  [#7](https://github.com/nanithefkuc/lattica/pull/7).
- `IntMatrix` row and column mutators restore their input on overflow.
  [#7](https://github.com/nanithefkuc/lattica/pull/7).

## [0.2.1] - 2026-09-09

### Changed

- Pin `simdispatch = "=0.1.0"` and `archmage = "=0.9.29"` from crates.io.

## [0.2.0]

### Added

- Public `BW16_NUMERATORS` and `LEECH24_NUMERATORS` for ambient decoders.

### Changed

- `relevant` is a root module.

### Removed

- **Breaking:** decoding moves to `lattice-engine`: the `quant` module,
  `Quantizer`, `Scratch`, `mod_lattice`, `CodeMembership`, the Construction A
  decoder, and their examples and tests. The Construction A generator stays.

## [0.1.0]

### Added

- Initial release: checked fixed-width integer linear algebra, `Z_q`
  residues, `Gram` and `Basis`, named lattices, exact enumeration, nested
  pairs, Constructions A and D, fraction-free GSO, Gauss and LLL reduction,
  closed-form and budgeted decoders, and dispatched real-vector batches.
