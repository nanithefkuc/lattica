# `lattica` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root
(`src/lib.rs`) and owns zero `unsafe`: SIMD real-vector kernels use `archmage`
safe capability tokens under `simdispatch` selection. `Cargo.toml` sets
`unsafe_code = "deny"` at the package level so integration tests may opt in per
item only where `GlobalAlloc` requires it. `benches/` and library unit tests
contain no `unsafe`.

The sole surviving `unsafe` residue in the repository is the trait-mandated
`GlobalAlloc` surface of the test-only counting allocators in
[`tests/zero_alloc.rs`](tests/zero_alloc.rs) and
[`tests/zero_alloc_internals.rs`](tests/zero_alloc_internals.rs). Each method
carries a per-item `#[allow(unsafe_code)]` and an adjacent `SINCE–THUS` safety
proof, forwarding unchanged pointers and layouts to `std::alloc::System` with
saturating accounting inside a `const`-initialized `thread_local!` `Cell` accessed
through `try_with` so counting cannot recurse or unwind. Any new `unsafe`
requires a per-item `#[allow(unsafe_code)]`, an adjacent `SINCE–THUS` safety
proof, and an entry here.
