# Benchmarks

Public API timings. Original paired cells are **Core Ultra 7 258V /
Core i7-12700K**. Tiger Lake guard columns instead pair the 1.0.0 baseline and
the unreleased tree on one CPU. Aggregation varies by harness, as listed
below. The sixteen-output table spans the block-8 cutover: the plain dispatched
column predates it and is superseded by the block-8 column beside it.
Original tables use `2b2cd01`; the guard compares `8b50d55` with the
unreleased exact-domain changes.

## Environment

| Host | CPU | Operating system | Rust | Pinned CPU |
| --- | --- | --- | --- | ---: |
| Lunar Lake | Intel Core Ultra 7 258V | Linux 7.2.6, Arch Linux | 1.98.0 | 3 |
| Golden Cove | Intel Core i7-12700K | Linux 7.2.6, CachyOS | 1.98.1 | 8 |
| Tiger Lake | Intel Core i5-1135G7 | Linux 7.2.7, Arch Linux | 1.100.1 | 3 |

Wave 2 paired same-session medians below use fixed host order **Intel Core
i5-1135G7 (Willow Cove, native best `v4` with `simd512`) / Intel Core i7-12700K
(Golden Cove, native best `v3`)**, Linux 7.2.7 Arch Linux / Linux 7.2.6
CachyOS, `rustc 1.100.1 (2026-11-25)`, `RAYON_NUM_THREADS=1`, `setarch -R`,
isolated cores `3` / `8`.

| Setting | Value |
| --- | --- |
| Source | `lattica` at `2b2cd01` on both hosts, except the superseded sixteen-output column |
| SIMD dependency | `simdispatch` resolved to the local working copy through the umbrella patch table; revision not recorded |
| Kernel builds | `--features internals`; portable comparison adds `--no-default-features` |
| Native compiler | GCC 16.2.1 on both hosts |
| Backend evidence | x86 v3 dispatch policy; resolved backend not recorded |
| Input setup | Deterministic inputs and reusable preparation outside timing |
| Allocation | Public result allocation included |

## Real transforms

Column-major coefficients; strided vectors for array-of-structures (AoS)
batches and coordinate planes for structure-of-arrays (SoA) batches.

### 16-output SoA Dispatch

16-by-16 `transform_batch_soa`, Criterion middle estimates.

| Vectors | Scalar (µs) | Dispatched (µs) |
| ---: | ---: | ---: |
| 8 | 0.442/0.495 | 0.450/0.506 |
| 8 (block-8) | 0.437/0.495 | 0.092/0.095 |
| 64 | 1.941/1.943 | 1.604/1.349 |
| 64 (block-8) | 2.299/1.949 | 0.722/0.723 |
| 257 | 8.892/8.058 | 6.747/5.835 |
| 257 (block-8) | 9.455/8.044 | 3.229/3.056 |

### 24-output SoA Dispatch

24-by-24 `transform_batch_soa`.

| Vectors | Scalar (ns) | Dispatched (ns) |
| ---: | ---: | ---: |
| 1 | 780/602 | 202/204 |
| 4 | 879/684 | 97/93 |
| 8 | 1,122/1,014 | 190/179 |
| 16 | 1,507/1,529 | 370/351 |
| 32 | 2,527/2,423 | 743/692 |
| 64 | 4,335/4,285 | 1,482/1,414 |
| 128 | 8,054/8,079 | 2,962/2,818 |
| 257 | 22,758/19,925 | 6,660/6,435 |

### 24-output AoS Dispatch

24-by-24 `transform_batch`, Criterion means. The portable build disables
default features; the dispatched build enables `simd`.

| Vectors | Portable (µs) | Dispatched (µs) |
| ---: | ---: | ---: |
| 1 | 0.0879/0.0896 | 0.0883/0.0909 |
| 4 | 0.3431/0.3477 | 0.2709/0.2621 |
| 8 | 0.6868/0.6886 | 0.4062/0.3837 |
| 64 | 5.4311/5.4322 | 2.1225/2.0312 |
| 257 | 22.009/21.774 | 8.7612/8.2594 |

### Single-vector transforms

Square `transform`, Criterion middle estimates.

| Dimension | Time (ns) |
| ---: | ---: |
| 8 | 16.28/16.20 |
| 16 | 47.64/48.23 |
| 24 | 86.74/86.58 |

### Dispatch geometry

| Public entry | Geometry | Dispatched when |
| --- | --- | --- |
| `transform` | `cols >= 8` (fixed kernels for 8, 16, 24) | Always on x86-64 `v3` and opt-in `v4` |
| `transform_batch` (`AoS`) | `cols >= 8` (fixed kernels for 8, 16, 24; no transpose) | Always on x86-64 `v3` and opt-in `v4` |
| `transform_batch_soa` | 8 outputs, 16 outputs, exact 24-by-24 | Every batch size on x86-64 `v3` and opt-in `v4` |
| `transform_batch_soa` | All other shapes | At least 4 vectors (4-lane `v3` handles `4..=7` on `v4` hosts) |

- Smaller column counts and general `SoA` batches under 4 vectors use the portable path.
- Separate multiply and add preserve scalar accumulation order and bit identity (`K4`); no FMA is used.
- Forced backend requests do not prove that a particular geometry used SIMD; `v4` resolution requires the opt-in `simd512` feature.

### Wave 2 paired kernel medians (Willow Cove `v4` / Golden Cove `v3`)

Single-vector `transform` (ns), same-session base (portable) vs candidate:

| Dimension | Base (ns) | Candidate `v4`/`v3` (ns) | Willow Cove `v3` (ns) |
| ---: | ---: | ---: | ---: |
| 8 | 37.6 / 24.2 | 14.0 / 9.4 | 15.4 |
| 12 | 63.9 / 34.2 | 21.4 / 17.3 | 32.7 |
| 16 | 94.3 / 53.9 | 27.2 / 15.9 | 29.8 |
| 20 | 129.5 / 69.5 | 51.5 / 29.7 | 61.7 |
| 24 | 176.1 / 90.9 | 54.5 / 24.9 | 57.1 |
| 32 | 303.7 / 173.6 | 95.8 / 54.4 | 127.8 |

`transform_batch_soa` (ns), same-session base vs candidate:

| Shape | Vectors | Base (ns) | Candidate `v4`/`v3` (ns) | Willow Cove `v3` (ns) |
| --- | ---: | ---: | ---: | ---: |
| 8x8 | 1 | 255.9 / 70.7 | 85.6 / 38.8 | 85.3 |
| 8x8 | 4 | 165.0 / 86.8 | 40.5 / 22.0 | 40.5 |
| 8x8 | 64 | 1,039.2 / 708.7 | 360.6 / 207.4 | 407.1 |
| 8x8 | 257 | 4,763.6 / 2,063.6 | 1,477.9 / 847.0 | 1,669.2 |
| 16x16 | 8 | 234.6 / 109.8 | 194.1 / 104.7 | 232.3 |
| 16x16 | 64 | 1,554.8 / 764.6 | 1,388.2 / 786.7 | 1,561.8 |
| 16x16 | 257 | 6,465.1 / 3,138.1 | 5,734.4 / 3,150.3 | 6,355.1 |
| 24x24 | 8 | 458.0 / 216.2 | 417.3 / 193.1 | 440.7 |
| 24x24 | 64 | 3,412.7 / 1,485.9 | 3,172.1 / 1,562.0 | 3,424.1 |
| 24x24 | 257 | 14,492.5 / 6,709.3 | 13,249.0 / 6,916.6 | 14,565.1 |
| 12x12 | 4 | 345.9 / 184.7 | 87.6 / 41.5 | 83.1 |
| 12x12 | 257 | 11,405.7 / 5,192.6 | 3,241.9 / 2,023.0 | 4,204.0 |
| 16x12 | 257 | 14,542.6 / 6,496.8 | 4,294.4 / 2,620.2 | 5,914.4 |
| 23x24 | 257 | 45,496.5 / 19,192.9 | 13,286.2 / 7,433.6 | 14,767.2 |
| 8x13 | 257 | 8,032.2 / 3,531.0 | 2,496.2 / 1,792.6 | 3,556.5 |

`transform_batch` (`AoS`, ns), same-session base vs candidate:

| Shape | Vectors | Base (ns) | Candidate `v4`/`v3` (ns) | Willow Cove `v3` (ns) |
| --- | ---: | ---: | ---: | ---: |
| 8x8 | 4 | 127.8 / 71.9 | 36.1 / 21.1 | 45.5 |
| 8x8 | 257 | 8,576.7 / 4,232.6 | 1,853.5 / 1,052.9 | 2,252.3 |
| 12x12 | 257 | 15,355.7 / 9,581.3 | 4,183.9 / 3,793.8 | 6,905.6 |
| 16x16 | 257 | 23,290.0 / 13,412.3 | 5,901.8 / 3,248.3 | 6,253.8 |
| 24x24 | 4 | 526.8 / 286.4 | 192.5 / 103.5 | 217.7 |
| 24x24 | 64 | 4,483.2 / 2,179.9 | 3,091.8 / 1,662.2 | 3,366.9 |
| 24x24 | 257 | 18,519.6 / 8,565.2 | 12,393.5 / 6,418.8 | 13,416.0 |

## Lattice reduction

Public one-shot calls over 16 deterministic integral bases per cell,
`Delta::STRONG`, exact `i128` Gram and transform arithmetic. Result construction
is included; times are medians per basis.

### Ordinary LLL

Adjacent-swap workloads built with deterministic shears.

| Dimension | Geometry | `lll` (µs) |
| ---: | :--- | ---: |
| 8 | `shear_2` | 3.593/3.923 |
| 8 | `shear_4` | 4.181/4.526 |
| 8 | `shear_6` | 4.473/4.942 |
| 16 | `shear_2` | 17.965/18.183 |
| 16 | `shear_4` | 20.405/21.115 |
| 16 | `shear_6` | 20.597/21.987 |
| 24 | `shear_2` | 46.166/48.312 |
| 24 | `shear_4` | 49.318/52.015 |
| 24 | `shear_6` | 50.458/53.755 |

### Deep-insertion LLL

Short basis vectors precede long ones; upper-row shears force deep insertion.

| Dimension | Geometry | `lll_deep` (µs) |
| ---: | :--- | ---: |
| 8 | `insertion_light` | 4.792/4.836 |
| 8 | `insertion_medium` | 5.352/5.544 |
| 8 | `insertion_dense` | 5.801/6.167 |
| 16 | `insertion_light` | 32.708/33.910 |
| 16 | `insertion_medium` | 35.925/37.881 |
| 16 | `insertion_dense` | 40.766/42.406 |
| 24 | `insertion_light` | 107.722/111.617 |
| 24 | `insertion_medium` | 117.629/123.434 |
| 24 | `insertion_dense` | 133.452/139.418 |

### Exact-algebra operations

| Dimension | Positive-definite check (ns) | Triangular determinant (ns) | Fraction-free adjugate solve (µs) | Classical HNF (µs) | Determinant-modular HNF (µs) | Invariant factors (µs) | Tiger Lake `norm_sq` 1.0.0/unreleased (ns) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 776/845 | 62/58 | 8.422/6.754 | 0.340/0.387 | 0.523/0.563 | 0.469/0.508 | - |
| 16 | 5,615/6,030 | 140/154 | 71.643/60.013 | 1.111/1.128 | 2.099/1.925 | 1.570/1.703 | - |
| 24 | 18,580/19,942 | 258/274 | 251.323/201.941 | 2.390/2.417 | 4.088/4.344 | 3.780/4.573 | 1,261.123/1,265.681 |

## Short-vector enumeration

Public `for_each_short` by lattice and squared-radius bound; the release guard
uses `census`. Shell counts or the published E8 kissing number are checked.

| Dimension | Geometry | Vectors | Median (µs) | Tiger Lake 1.0.0/unreleased (µs) |
| ---: | :--- | ---: | ---: | ---: |
| 8 | `Z^8`, squared radius 2 | 128 | 12.6/11.4 | - |
| 8 | `A_8`, squared radius 2 | 72 | 8.4/7.8 | - |
| 8 | `D_8`, squared radius 4 | 1,248 | 69.1/64.4 | - |
| 8 | `E_8`, squared radius 2 | 240 | 22.0/20.6 | - |
| 16 | `Z^16`, squared radius 2 | 512 | 102.0/109.9 | - |
| 16 | `A_16`, squared radius 2 | 272 | 68.6/70.8 | - |
| 16 | `D_16`, squared radius 4 | 29,632 | 4,224.5/4,051.5 | - |
| 24 | `Z^24`, squared radius 2 | 1,152 | 424.8/449.2 | - |
| 24 | `A_24`, squared radius 2 | 600 | 281.3/306.6 | - |
| 24 | `D_24`, squared radius 4 | 171,168 | 46,091.8/46,359.5 | - |
| 24 | `D_24` census, squared radius 2 | 1,104 | - | 1,251.729/1,501.460 |

## Relevant vectors

Public `relevant_vectors`, with published facet counts checked before timing.

| Dimension | Geometry | Facets | Median (µs) | Tiger Lake 1.0.0/unreleased (µs) |
| ---: | :--- | ---: | ---: | ---: |
| 8 | `Z^8` | 16 | 2.6/2.2 | - |
| 8 | `A_8` | 72 | 460.4/450.0 | - |
| 8 | `D_8` | 112 | 1,285.4/1,211.7 | - |
| 8 | `E_8` | 240 | 1,386.7/1,315.8 | - |
| 10 | `Z^10` | 20 | 3.0/3.1 | - |
| 10 | `A_10` | 110 | 6,485.2/6,115.0 | - |
| 10 | `D_10` | 180 | 22,029.0/20,606.6 | - |
| 12 | `Z^12` | 24 | 3.8/3.8 | - |
| 12 | `A_12` | 156 | 92,862.6/89,591.6 | - |
| 12 | `D_12` | 264 | 371,313.4/359,232.1 | 869,510.033/1,660,791.966 |

### Wave 2 paired exact-domain, `CoordinateMap`, and `Nested` medians

Fixed host order: **Intel Core i5-1135G7 / Intel Core i7-12700K**.

| Workload | Base | Candidate |
| --- | ---: | ---: |
| `D_24` `norm_sq` control (ns) | 1,248.8 / 612.1 | 1,253.2 / 560.0 |
| `D_24` `census`, radius-sq 2 (µs) | 1,514.9 / 673.5 | 1,026.2 / 477.2 |
| `D_12` `relevant_vectors` (µs) | 1,655,130.7 / 736,720.0 | 294,075.2 / 130,407.0 |
| `CoordinateMap` prepare `Z^8` (ns) | 2,266.8 / 1,314.7 | 70.7 / 48.6 |
| `CoordinateMap` prepare `E_8` (ns) | 23,898.1 / 12,482.9 | 72.6 / 38.8 |
| `CoordinateMap` query `Z^8` (ns) | 1,820.3 / 829.6 | 11.4 / 6.4 |
| `CoordinateMap` query `E_8` (ns) | 2,094.8 / 973.3 | 22.2 / 11.6 |
| `CoordinateMap` prepare general 8x8 (ns) | 12,481.4 / 6,313.5 | 11,916.3 / 5,977.2 |
| `Nested::reduce` dim 8 (ns) | 162.5 / 83.3 | 114.5 / 50.4 |
| `Nested::reduce_into` dim 8 (ns) | - | 104.9 / 44.5 |
| `Nested::reduce` dim 24 (ns) | 648.8 / 262.1 | 473.5 / 209.5 |
| `Nested::reduce_into` dim 24 (ns) | - | 462.2 / 212.7 |
| `adjugate` dim 24 (µs) | 523.9 / 221.3 | 131.6 / 72.5 |
| `is_positive_definite` dim 24 (µs) | 46.2 / 19.8 | 14.5 / 8.5 |
| `lll` dim 24 `insertion_light` (µs) | 183.2 / 73.7 | 86.7 / 44.4 |
| `lll_deep_prepared` dim 24 `insertion_light` (µs) | 266.9 / 114.7 | 183.1 / 84.0 |
| `for_each_short` `D_8` radius-sq 4 (µs) | 338.1 / 153.6 | 105.9 / 45.2 |
| `for_each_short` `D_16` radius-sq 4 (µs) | 14,830.6 / 6,641.3 | 7,603.9 / 3,476.1 |
| `for_each_short` `D_24` radius-sq 4 (µs) | 141,652.6 / 63,228.2 | 90,385.2 / 40,176.4 |
| `relevant_vectors` `E_8` (µs) | 6,025.6 / 2,701.4 | 1,143.9 / 539.7 |
| `relevant_vectors` `A_12` (µs) | 402,156.6 / 181,216.2 | 75,143.7 / 34,622.9 |

The recorded `1.0.0` Willow Cove guard baseline was `1,251.7 µs` for `D_24`
`census` (radius-sq 2) and `869,510.0 µs` for `D_12` `relevant_vectors`.

## LLL comparison

The same 16 deterministic integral bases per dimension: a banded basis with
`2n` bounded unimodular row shears, `δ = 0.99`.

| Dimension | `lattica` (µs) | fplll (µs) |
| ---: | ---: | ---: |
| 8 | 5.012/22.867 | 13.712/14.679 |
| 16 | 47.556/54.936 | 49.188/49.417 |
| 24 | 171.235/187.169 | 170.685/173.354 |

| Detail | Value |
| --- | --- |
| Competitor | [fplll](https://github.com/fplll/fplll) 5.5.0, `a8dedce384689047daba154bd50d6215e35bf03b` |
| Native build | Static, GCC 16.2.1, `-O3 -march=native -DNDEBUG`; GMP 6.3.0, MPFR 4.2.2 |
| Input fingerprints, dimensions 8/16/24 | `202872` / `1230409` / `3738818` on both hosts |
| Included | Input copy, result allocation, and `lattica` transform construction |
| Excluded | Input generation and process startup |

- The contracts differ: `lattica` returns a reduced Gram matrix and unimodular
  transform; fplll reduces an ambient basis without returning a transform.
- Closest-vector rows from the native binary have no counterpart here and are
  excluded.
- The comparison harness is repository-only under `external/`, outside the
  published crate's build and dependency graph.

## Reproduction and aggregation

Run from the crate root under the target benchmark lock; `scripts/bench.sh`
pins to `ETALE_CORE`:

```sh
just bench save kernel
just bench compare kernel
just bench run optimization
just bench fplll
```

- `kernel` uses Criterion's `before` baseline. The recorded portable build
  used `--no-default-features --features internals`; the benchmark script
  forces all features and does not reproduce that build configuration.
- `optimization` emits CSV; Criterion baseline flags do not supply its
  before/after comparison. Capture separate runs with matching inputs.
- `just bench fplll` runs only the Rust side. Alternate it with the separately
  built native binary for the comparison rounds.

| Harness / result | Aggregation | Sampling |
| --- | --- | --- |
| Criterion SoA and single-vector | Middle estimate, one run per host and feature set | 100 samples, 3 s warmup |
| Criterion AoS | Mean, one run per host and feature set | 100 samples, 3 s warmup |
| 24-by-24 SoA | Criterion group `real_transform_soa_24`; the extracted statistic was not recorded | - |
| Custom algebra, reduction, enumeration | Median of 11 in-process samples | Deterministic inputs |
| LLL comparison | Paired median of 5 interleaved rounds per side | 11 in-process samples per round; alternate first binary |
| Release guard | Median of 3 interleaved process pairs; alternate first binary | One warm process per binary; one measured call per operation per process |

- Release-guard builds use the release profile with default features disabled and
  no additional compiler flags. These exact integer operations do not dispatch
  SIMD kernels. The target benchmark lock and CPU affinity remain held across
  all pairs; ASLR is disabled for each process.
- Inputs are `named::d_n::<i64>(24)` for `shortvec::census` and
  `named::d_n::<i64>(12)` for `relevant::relevant_vectors`, each with node
  budget `1 << 24`. Input construction is outside timing; public result
  allocation is inside. The unchanged control calls `Gram::norm_sq` on the
  24-dimensional Gram with all-one coordinates, averaging 1,000 calls per
  sample. The census guard uses a smaller radius than the original
  `for_each_short` row and is not a replacement for it.

Native comparison build; verify the checkout against the revision above:

```sh
git clone --depth 1 --branch 5.5.0 \
  https://github.com/fplll/fplll.git target/fplll-5.5.0
(cd target/fplll-5.5.0 && ./autogen.sh && \
 ./configure --disable-shared CXXFLAGS="-O3 -march=native -DNDEBUG" && make -j)
c++ -O3 -march=native -DNDEBUG -std=c++17 \
  -Itarget/fplll-5.5.0 external/bench-fplll/fplll_compare.cpp \
  target/fplll-5.5.0/fplll/.libs/libfplll.a \
  -lmpfr -lgmp -lpthread -o target/fplll-compare
taskset -c "$ETALE_CORE" target/fplll-compare
```

| Dimension-8 comparison dispersion | Per-round range (µs) |
| --- | --- |
| `lattica` | 4.4–5.2/5.8–33.2 |
| fplll | 13.4–14.0/14.5–19.9 |

- Short cases are sensitive to timer resolution and run-to-run dispersion.
- Paired cells are independent host measurements, not cross-host speedups.
- Rerun matched baselines before changing a threshold; these recorded values
  do not establish a new performance claim.
