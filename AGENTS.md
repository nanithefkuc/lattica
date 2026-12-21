# AGENTS.md — `lattica`

Crate-local operating guide for `lattica` (shared ecosystem rules live in root
`AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`). User-facing scope, features,
and examples live in `README.md`; this file does not repeat them.

- **Public measurements:** `BENCHMARKS.md`
- **Release notes and migration:** `CHANGELOG.md`
- **Unsafe residue ledger:** `UNSAFE.md`
- **Branch model & release flow:** `CONTRIBUTING.md` (branch → `v1` → `main`)

---

## Scope & Tooling Quick Start

`lattica` owns point-lattice arithmetic: exact integer linear algebra,
Gram-based reduction, nested cosets, code constructions over caller-supplied
generators, structural enumeration, and real-vector transforms over its own
layouts. Nearest-point decisions and quantization belong to `lattice-engine`;
code generation, field arithmetic, and lattice cryptography are out of scope.

Run all build, test, and benchmark commands on a remote compute node (`U1`);
run `just --list` for the exact recipe surface:

- `just doctor` — verify required tools and MSRV (`1.89`, edition 2024).
- `just test [ARGS]` / `just test tiers` — host tests, or every tier in `v3 scalar`.
- `just validate` / `just validate <check>` — full PR gate or one check (`lint`, `doc`, `deps`, `features`, `tiers`, `miri`, `coverage`, `msrv`, `cross`, `package`, `publish-dry`). `msrv` is not part of `all`.
- `just bench <mode> [ARGS]` — Criterion, CSV, fplll, and perf modes (run under `etale-bench`, pinned to `ETALE_CORE`, per `B2`).

Heavy logic lives in `scripts/`; constants (`MSRV`, `TIERS`, `COV_IGNORE`) live
in `scripts/common.sh`. Normal `cargo` commands are fine for inner-loop work.

---

## Closed Public Module Surface (`A1`, `A2`)

| Module | Holds |
| --- | --- |
| crate root | Re-exports `Basis`, `Gram`, `Int`, `Nested`, `Delta`, `Reduced`, `lll`, `Census`, `census`, `Zq`, and the error types |
| `int` | Sealed `Int` (`i32`, `i64`, `i128`), `IntMatrix`, determinant, adjugate, HNF families, invariant factors, gcd helpers |
| `basis` | `Basis`, `Gram`, `ScaledBasis`, `CoordinateMap`, `unimodular_inverse` |
| `gso`, `reduce` | Fraction-free GSO; Gauss, LLL, deep LLL, `is_reduced` |
| `named` | Classical lattices, published numerators, scaled presentations, E8 bridge |
| `nested` | `Nested` pairs: index, Hermite form, reduction, indexing, representatives |
| `construct` | Construction A/B/D generators |
| `shortvec`, `relevant` | Exact enumeration, census, Voronoi-relevant vectors |
| `kernel` | Dispatched real-vector transforms |
| `zq` | Residue reduction and lifting |
| `error` | `RangeError`, `LatticeError`, `ReduceError`, `EnumerationError`, `Op` |
| `internals` | Feature-gated, re-export-only facade (`K5`); no compatibility promise |

- Module-named parent files (`int.rs` beside `int/`); parents hold docs,
  declarations, re-exports, and genuinely shared items.
- Extend an existing algorithm family instead of adding a parallel engine.
- Stable APIs expose no tier lists, thresholds, or kernel names (`A2`).

---

## Error Classification (`A3`)

`lattica` reports geometry through `Result` rather than panics, so a rejected
call is observable without unwinding. Changing a row is a breaking change.

| Check | Class |
| --- | --- |
| Shape and length mismatches (matrices, slices, buffers, kernels) | `Result`: `RangeError::Shape` |
| Dimension above `MAX_DIM` or family caps | `Result`: `RangeError::Dimension` |
| Fixed-width overflow, including uncertifiable determinant recovery | `Result`: `RangeError::Overflow` |
| Empty or below-minimum geometry | `Result`: `LatticeError::Degenerate` |
| Modulus or base below two | `Result`: `LatticeError::BadModulus` |
| Non-symmetric Gram, invalid `Delta`, invalid scale, singular input | `Result`: `NotSymmetric`, `InvalidDelta`, `InvalidScale`, `Singular` |
| Failed inclusion | `Result`: `LatticeError::NotNested` |
| Non-positive-definite form, node budget, negative radius | `Result`: `EnumerationError` |
| Internal exact-division invariant | `RangeError::InexactDivision` (a bug, not bad input) |

Validation precedes mutation: a rejected mutable call leaves outputs and state
unchanged. Enumeration is the documented exception — callbacks may already
have run when a budget or range error returns.

---

## Domain Invariants

- **Checked exact arithmetic:** `Int` has no operators. Fraction-free updates
  evaluate products one width above `T` (`i32`→`i64`, `i64`→`i128`); `i128`
  reports overflow. No wrapping, arbitrary precision, or float fallback.
- **Arithmetic domain:** checked fixed-width integers of any declared width are
  the existing exact domain. The independent fixed-width foundation crate is
  pre-approved (`U5`) but enters only for a measured consumer need, using a SemVer caret floor.
- **Coordinates, not ambient points:** metrics come from `c G cᵀ`; named
  constructors compute determinants, minima, and kissing numbers, never store them.
- **Reduction:** exact rational `Delta` and fraction-free GSO; the predicate
  enforced equals `reduce::is_reduced`. Floats never decide it.
- **Oracles:** expected values come from independent certificates, brute force,
  or published constants; LLL is checked by certificate, never a pinned basis.
- **Dependencies (`U4`):** runtime deps use SemVer caret floors for
  `simdispatch` and `archmage`, both behind default `simd`. `std` is required
  in every configuration.

---

## Backends, Coverage & Benchmarks

- **Dispatch:** resolve once through `Selection::supports(LATTICA_TIERS)` and
  cache it; never call unrestricted `simdispatch::backend()` or add detection
  (`X3`, `K2`). Dispatched output is bit-identical to the portable reference:
  scalar row order, separate multiply and add, no FMA or reassociation (`K4`).
- **Tiers:** `TIERS` is `v3 scalar`; opt-in feature `simd512` enables the
  `v4` AVX-512 tier (`scripts/coverage.sh` sweeps `v4 v3 scalar` with
  `--all-features` on AVX-512VL hosts and `v3 scalar` with
  `--no-default-features --features simd,internals` elsewhere). `V3GfniCrypto`
  shares the V3 arm and is covered by direct kernel tests; verify the resolved
  backend before claiming ISA coverage (`K3`).
- **Coverage (`U7`):** `COV_IGNORE` is empty; every library line counts.
- **Unsafe:** library code forbids `unsafe`; only counting-allocator test
  adapters carry per-item allowances with `SINCE–THUS` proofs.
- **Benchmarks (`B1–B5`):** `kernel` (Criterion) and `optimization` (CSV) are
  the targets; competitor harnesses live in `external/`, outside the package.
  Allocation promises need counting-allocator tests (`A4`).
