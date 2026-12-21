//! Runtime-dispatched kernels over real-vector layouts owned by `lattica`.
//!
//! The matrix-vector primitive walks a column-major transform: each input
//! coordinate updates a contiguous run of outputs. SIMD lanes therefore hold
//! independent outputs (or independent batch vectors in `SoA` layout) while
//! every lane accumulates input coordinates in the same order as the scalar
//! reference. The dispatched result is bit-identical, not merely numerically
//! close: separate multiply and add, with no FMA or reassociation.
//!
//! On x86-64 `v3` (and opt-in `simd512` `v4`) hardware:
//! - single-vector [`transform`] dispatches for `cols >= 8`, with fixed
//!   register-carried kernels for 8, 16, and 24 columns;
//! - [`transform_batch`] (`AoS`) dispatches for `cols >= 8`, amortizing the
//!   dispatch transition across the batch without transposing;
//! - [`transform_batch_soa`] dispatches for 8 columns, 16 columns, and exact
//!   24-by-24 geometry at every batch size, and for all other shapes once the
//!   batch holds at least 4 vectors (4-lane `v3` handles `4..=7` on `v4` hosts
//!   so small batches never drop to scalar).

use crate::error::RangeError;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
pub(crate) mod x86;

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
use simdispatch::{Backend, Selection};

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
const LATTICA_TIERS: &[Backend] = &[
    #[cfg(feature = "simd512")]
    Backend::V4,
    Backend::V3GfniCrypto,
    Backend::V3,
    Backend::Scalar,
];

/// Applies a column-major dense transform, `out = input * matrix`.
///
/// `matrix` contains `rows` contiguous rows of `cols` output coefficients.
/// The output is initialized by this call. On x86-64 `v3` (and opt-in `v4`)
/// hardware, geometries with `cols >= 8` dispatch to bit-identical SIMD
/// kernels; smaller column counts use the portable scalar path.
///
/// # Errors
///
/// [`RangeError::Shape`] if the matrix or either vector has the wrong length.
pub fn transform(
    matrix: &[f64],
    rows: usize,
    cols: usize,
    input: &[f64],
    out: &mut [f64],
) -> Result<(), RangeError> {
    validate_matrix(matrix, rows, cols)?;
    if input.len() != rows {
        return Err(RangeError::Shape {
            expected: rows,
            found: input.len(),
        });
    }
    if out.len() != cols {
        return Err(RangeError::Shape {
            expected: cols,
            found: out.len(),
        });
    }
    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match backend() {
        #[cfg(feature = "simd512")]
        Backend::V4 if cols >= 8 => {
            use archmage::SimdToken;
            if let Some(token) = archmage::X64V4Token::summon() {
                match cols {
                    8 => x86::transform_fixed_8_avx512(token, matrix, input, out),
                    16 => x86::transform_fixed_16_avx512(token, matrix, input, out),
                    24 => x86::transform_fixed_24_avx512(token, matrix, input, out),
                    _ => x86::transform_avx512(token, matrix, cols, input, out),
                }
                return Ok(());
            }
        }
        Backend::V3GfniCrypto | Backend::V3 if cols >= 8 => {
            use archmage::SimdToken;
            if let Some(token) = archmage::X64V3Token::summon() {
                match cols {
                    8 => x86::transform_fixed_8_avx2(token, matrix, input, out),
                    16 => x86::transform_fixed_16_avx2(token, matrix, input, out),
                    24 => x86::transform_fixed_24_avx2(token, matrix, input, out),
                    _ => x86::transform_avx2(token, matrix, cols, input, out),
                }
                return Ok(());
            }
        }
        _ => {}
    }
    portable::transform_scalar(matrix, cols, input, out);
    Ok(())
}

/// Applies one column-major transform to a flat batch of input vectors.
///
/// `inputs` is strided by `rows`; `outputs` is strided by `cols`. On x86-64
/// `v3` (and opt-in `v4`) hardware, geometries with `cols >= 8` dispatch once
/// per batch to register-carried kernels that preserve scalar operation order
/// without transposing; smaller column counts use the portable path.
/// [`transform_batch_soa`] is the lane-parallel primitive for consumers that
/// keep whole batches in structure-of-arrays layout.
///
/// # Errors
///
/// [`RangeError::Shape`] for zero geometry, a malformed matrix, incomplete
/// input vectors, or an output length that does not match the input count.
pub fn transform_batch(
    matrix: &[f64],
    rows: usize,
    cols: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) -> Result<(), RangeError> {
    validate_matrix(matrix, rows, cols)?;
    if !inputs.len().is_multiple_of(rows) {
        return Err(RangeError::Shape {
            expected: inputs.len().div_ceil(rows) * rows,
            found: inputs.len(),
        });
    }
    let vectors = inputs.len() / rows;
    let output_len = vectors.checked_mul(cols).ok_or(RangeError::Shape {
        expected: usize::MAX,
        found: outputs.len(),
    })?;
    if outputs.len() != output_len {
        return Err(RangeError::Shape {
            expected: output_len,
            found: outputs.len(),
        });
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match backend() {
        #[cfg(feature = "simd512")]
        Backend::V4 => {
            use archmage::SimdToken;
            if let Some(token) = archmage::X64V4Token::summon()
                && cols >= 8
            {
                x86::transform_batch_aos_avx512(token, matrix, rows, cols, inputs, outputs);
                return Ok(());
            }
        }
        Backend::V3GfniCrypto | Backend::V3 => {
            use archmage::SimdToken;
            // Selection stays simdispatch's single source of policy; summon only
            // materializes the safe capability token for the selected tier.
            if let Some(token) = archmage::X64V3Token::summon()
                && cols >= 8
            {
                x86::transform_batch_aos_avx2(token, matrix, rows, cols, inputs, outputs);
                return Ok(());
            }
        }
        _ => {}
    }
    let _ = vectors;
    portable::transform_batch_scalar(matrix, rows, cols, inputs, outputs);
    Ok(())
}

/// Applies a transform to a structure-of-arrays batch.
///
/// `inputs` contains `rows` planes of `vectors` values; `outputs` contains
/// `cols` planes. SIMD lanes are independent vectors, while every lane
/// accumulates rows in scalar order. The result is therefore bit-identical to
/// the portable reference across lane boundaries and ragged tails.
///
/// On x86-64 `v3` (and opt-in `v4`) hardware, 8-column, 16-column, and exact
/// 24-by-24 geometries dispatch at every batch size; all other geometries
/// dispatch once the batch holds at least 4 vectors (with 4-lane `v3` handling
/// `4..=7` vectors on `v4` hosts). Everything else uses the portable kernel.
///
/// # Errors
///
/// [`RangeError::Shape`] for zero matrix geometry or buffer lengths that do not
/// equal `rows * vectors` and `cols * vectors`.
pub fn transform_batch_soa(
    matrix: &[f64],
    rows: usize,
    cols: usize,
    vectors: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) -> Result<(), RangeError> {
    validate_matrix(matrix, rows, cols)?;
    let input_len = rows.checked_mul(vectors).ok_or(RangeError::Shape {
        expected: usize::MAX,
        found: inputs.len(),
    })?;
    if inputs.len() != input_len {
        return Err(RangeError::Shape {
            expected: input_len,
            found: inputs.len(),
        });
    }
    let output_len = cols.checked_mul(vectors).ok_or(RangeError::Shape {
        expected: usize::MAX,
        found: outputs.len(),
    })?;
    if outputs.len() != output_len {
        return Err(RangeError::Shape {
            expected: output_len,
            found: outputs.len(),
        });
    }

    // An empty batch has nothing to transform. Returning here keeps every
    // kernel path — dispatched or portable — from slicing zero-length chunks.
    if vectors == 0 {
        return Ok(());
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    match backend() {
        #[cfg(feature = "simd512")]
        Backend::V4 if vectors >= 8 => {
            use archmage::SimdToken;
            if let Some(token) = archmage::X64V4Token::summon() {
                match cols {
                    8 => {
                        x86::transform_batch_soa_fixed_8_block8_avx512(
                            token, matrix, rows, vectors, inputs, outputs,
                        );
                        return Ok(());
                    }
                    16 => {
                        // Measured on Willow Cove: block-8 outperforms block-16.
                        x86::transform_batch_soa_fixed_16_block8_avx512(
                            token, matrix, rows, vectors, inputs, outputs,
                        );
                        return Ok(());
                    }
                    24 if rows == 24 => {
                        x86::transform_batch_soa_fixed_24_block24_avx512(
                            token, matrix, vectors, inputs, outputs,
                        );
                        return Ok(());
                    }
                    _ => {
                        x86::transform_batch_soa_blocked_avx512(
                            token, matrix, rows, cols, vectors, inputs, outputs,
                        );
                        return Ok(());
                    }
                }
            }
        }
        #[cfg(feature = "simd512")]
        Backend::V4 if vectors < 8 => {
            use archmage::SimdToken;
            if let Some(token) = archmage::X64V3Token::summon()
                && dispatch_soa_v3(token, matrix, rows, cols, vectors, inputs, outputs)
            {
                return Ok(());
            }
        }
        Backend::V3GfniCrypto | Backend::V3 => {
            use archmage::SimdToken;
            if let Some(token) = archmage::X64V3Token::summon()
                && dispatch_soa_v3(token, matrix, rows, cols, vectors, inputs, outputs)
            {
                return Ok(());
            }
        }
        _ => {}
    }

    portable::transform_batch_soa_scalar(matrix, cols, vectors, inputs, outputs);
    Ok(())
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn dispatch_soa_v3(
    token: archmage::X64V3Token,
    matrix: &[f64],
    rows: usize,
    cols: usize,
    vectors: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) -> bool {
    match cols {
        8 => {
            x86::transform_batch_soa_fixed_8_block8(token, matrix, rows, vectors, inputs, outputs);
            true
        }
        16 => {
            x86::transform_batch_soa_fixed_16_block8(token, matrix, rows, vectors, inputs, outputs);
            true
        }
        24 if rows == 24 => {
            x86::transform_batch_soa_fixed_24_block12(token, matrix, vectors, inputs, outputs);
            true
        }
        _ if vectors >= 4 => {
            x86::transform_batch_soa_blocked_avx2(
                token, matrix, rows, cols, vectors, inputs, outputs,
            );
            true
        }
        _ => false,
    }
}

fn validate_matrix(matrix: &[f64], rows: usize, cols: usize) -> Result<(), RangeError> {
    if rows == 0 || cols == 0 {
        return Err(RangeError::Shape {
            expected: 1,
            found: 0,
        });
    }
    let matrix_len = rows.checked_mul(cols).ok_or(RangeError::Shape {
        expected: usize::MAX,
        found: matrix.len(),
    })?;
    if matrix.len() != matrix_len {
        return Err(RangeError::Shape {
            expected: matrix_len,
            found: matrix.len(),
        });
    }
    Ok(())
}

#[cfg(all(feature = "simd", target_arch = "x86_64"))]
fn backend() -> Backend {
    use std::sync::LazyLock;
    static BACKEND: LazyLock<Backend> = LazyLock::new(|| {
        Selection::new("SIMD_BACKEND")
            .supports(LATTICA_TIERS)
            .resolve()
    });
    *BACKEND
}

/// Portable scalar references for the dispatched transforms.
///
/// The single-vector and batch kernels here are the bit-identity oracles:
/// every dispatched path performs the same operations in the same order.
/// Identity holds bit-for-bit on non-NaN results; NaN payloads are
/// unspecified by Rust/LLVM when both operands are NaN.
/// Reachable externally only through the `internals` facade.
pub(crate) mod portable {
    /// Portable scalar reference for [`super::transform`].
    pub fn transform_scalar(matrix: &[f64], cols: usize, input: &[f64], out: &mut [f64]) {
        out.fill(0.0);
        for (row, &value) in input.iter().enumerate() {
            let coefficients = &matrix[row * cols..(row + 1) * cols];
            for (slot, &coefficient) in out.iter_mut().zip(coefficients) {
                *slot += value * coefficient;
            }
        }
    }

    /// Portable scalar reference for [`super::transform_batch`].
    pub fn transform_batch_scalar(
        matrix: &[f64],
        rows: usize,
        cols: usize,
        inputs: &[f64],
        outputs: &mut [f64],
    ) {
        for (input, out) in inputs
            .chunks_exact(rows)
            .zip(outputs.chunks_exact_mut(cols))
        {
            transform_scalar(matrix, cols, input, out);
        }
    }

    /// Portable scalar reference for [`super::transform_batch_soa`].
    pub fn transform_batch_soa_scalar(
        matrix: &[f64],
        cols: usize,
        vectors: usize,
        inputs: &[f64],
        outputs: &mut [f64],
    ) {
        if vectors == 0 {
            // Every output plane is empty; zero-length chunking is undefined.
            return;
        }
        for column in 0..cols {
            let out = &mut outputs[column * vectors..(column + 1) * vectors];
            out.fill(0.0);
            for (row, input) in inputs.chunks_exact(vectors).enumerate() {
                let coefficient = matrix[row * cols + column];
                for (slot, &value) in out.iter_mut().zip(input) {
                    *slot += coefficient * value;
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::as_conversions,
    clippy::cast_possible_truncation,
    clippy::float_cmp
)]
mod tests {
    use super::portable::{transform_batch_scalar, transform_batch_soa_scalar, transform_scalar};
    use super::{transform, transform_batch, transform_batch_soa};

    #[test]
    fn dispatched_transform_is_bit_identical_across_boundaries() {
        for rows in 1..=9 {
            for cols in 1..=11 {
                let matrix: Vec<f64> = (0..rows * cols)
                    .map(|i| (f64::from(i as u32) - 17.0) / 32.0)
                    .collect();
                let input: Vec<f64> = (0..rows)
                    .map(|i| (f64::from(i as u32) - 3.0) / 16.0)
                    .collect();
                let mut want = vec![0.0; cols];
                let mut got = vec![0.0; cols];
                transform_scalar(&matrix, cols, &input, &mut want);
                transform(&matrix, rows, cols, &input, &mut got).unwrap();
                assert_eq!(got, want, "{rows}x{cols}");
            }
        }
    }

    #[test]
    fn dispatched_batches_match_scalar_with_ragged_tails() {
        for rows in 1..=9 {
            for cols in 1..=11 {
                let vectors = 13;
                let matrix: Vec<f64> = (0..rows * cols)
                    .map(|i| (f64::from(i as u32) - 17.0) / 32.0)
                    .collect();
                let inputs: Vec<f64> = (0..rows * vectors)
                    .map(|i| (f64::from(i as u32) - 29.0) / 64.0)
                    .collect();
                let mut want = vec![0.0; cols * vectors];
                let mut got = vec![0.0; cols * vectors];
                transform_batch_scalar(&matrix, rows, cols, &inputs, &mut want);
                transform_batch(&matrix, rows, cols, &inputs, &mut got).unwrap();
                assert_eq!(got, want, "{rows}x{cols}, {vectors} vectors");
            }
        }
    }

    #[test]
    fn dispatched_soa_batches_match_scalar_across_lane_boundaries() {
        for rows in 1..=9 {
            for cols in 1..=16 {
                for vectors in (0..=17).chain([64, 65]) {
                    let matrix: Vec<f64> = (0..rows * cols)
                        .map(|i| (f64::from(i as u32) - 17.0) / 32.0)
                        .collect();
                    let inputs: Vec<f64> = (0..rows * vectors)
                        .map(|i| (f64::from(i as u32) - 29.0) / 64.0)
                        .collect();
                    let mut want = vec![0.0; cols * vectors];
                    let mut got = vec![0.0; cols * vectors];
                    transform_batch_soa_scalar(&matrix, cols, vectors, &inputs, &mut want);
                    transform_batch_soa(&matrix, rows, cols, vectors, &inputs, &mut got).unwrap();
                    assert_eq!(got, want, "{rows}x{cols}, {vectors} vectors");
                }
            }
        }
        // The dispatched fixed geometry and its row-count fallbacks.
        for rows in [23usize, 24, 25] {
            for vectors in (0..=17).chain([31, 63, 64, 65, 127, 128, 129, 257]) {
                let matrix: Vec<f64> = (0..rows * 24)
                    .map(|i| (f64::from(i as u32) - 17.0) / 32.0)
                    .collect();
                let inputs: Vec<f64> = (0..rows * vectors)
                    .map(|i| (f64::from(i as u32) - 29.0) / 64.0)
                    .collect();
                let mut want = vec![0.0; 24 * vectors];
                let mut got = vec![0.0; 24 * vectors];
                transform_batch_soa_scalar(&matrix, 24, vectors, &inputs, &mut want);
                transform_batch_soa(&matrix, rows, 24, vectors, &inputs, &mut got).unwrap();
                assert_eq!(got, want, "{rows}x24, {vectors} vectors");
            }
        }
    }

    #[test]
    fn dispatched_aos_batches_match_scalar_at_the_fixed_geometry() {
        let matrix: Vec<f64> = (0..24 * 24)
            .map(|i| (f64::from(u32::try_from(i).unwrap()) - 287.0) / 64.0)
            .collect();
        for vectors in (4..=17).chain([31, 63, 64, 65, 127, 128, 129, 257]) {
            let inputs: Vec<f64> = (0..24 * vectors)
                .map(|i| (f64::from(u32::try_from(i % 251).unwrap()) - 125.0) / 16.0)
                .collect();
            let mut want = vec![0.0; 24 * vectors];
            transform_batch_scalar(&matrix, 24, 24, &inputs, &mut want);
            let mut got = vec![0.0; 24 * vectors];
            transform_batch(&matrix, 24, 24, &inputs, &mut got).unwrap();
            assert_eq!(got, want, "24x24 AoS, {vectors} vectors");
        }
    }

    #[test]
    fn bad_geometry_does_not_mutate_output() {
        let mut out = [7.0; 3];
        assert!(transform(&[1.0; 5], 2, 3, &[1.0; 2], &mut out).is_err());
        assert_eq!(out, [7.0; 3]);
        let mut batch_out = [7.0; 6];
        assert!(transform_batch(&[1.0; 6], 2, 3, &[1.0; 3], &mut batch_out).is_err());
        assert_eq!(batch_out, [7.0; 6]);
        let mut soa_out = [7.0; 6];
        assert!(transform_batch_soa(&[1.0; 6], 2, 3, 2, &[1.0; 3], &mut soa_out).is_err());
        assert_eq!(soa_out, [7.0; 6]);
    }

    #[test]
    fn an_empty_soa_batch_is_accepted_on_every_geometry() {
        // Zero vectors with valid matrix geometry cover the portable
        // reference's zero-length chunking path.
        for (rows, cols) in [(4usize, 4usize), (16, 16), (24, 24)] {
            let matrix = vec![0.25; rows * cols];
            assert_eq!(
                transform_batch_soa(&matrix, rows, cols, 0, &[], &mut []),
                Ok(())
            );
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    mod fixed_24 {
        use super::super::portable::transform_batch_soa_scalar;
        use super::super::x86::{
            transform_batch_soa_fixed_24_block6, transform_batch_soa_fixed_24_block8,
            transform_batch_soa_fixed_24_block12,
        };
        use archmage::{SimdToken, X64V3Token};

        fn matrix() -> Vec<f64> {
            (0u32..24 * 24)
                .map(|i| (f64::from(i) - 287.0) / 64.0)
                .collect()
        }

        fn inputs(vectors: usize) -> Vec<f64> {
            (0..24 * vectors)
                .map(|i| (f64::from(u32::try_from(i % 251).unwrap()) - 125.0) / 16.0)
                .collect()
        }

        #[test]
        fn fixed_kernels_are_bit_identical_across_lane_boundaries() {
            // The kernels need v3 codegen; a host without it (or a forced
            // scalar tier) exercises the portable path instead, which the
            // routing tests cover.
            let Some(token) = X64V3Token::summon() else {
                return;
            };
            for vectors in (1..=17).chain([31, 63, 64, 65, 127, 128, 129, 257]) {
                let matrix = matrix();
                let inputs = inputs(vectors);
                let mut want = vec![0.0; 24 * vectors];
                transform_batch_soa_scalar(&matrix, 24, vectors, &inputs, &mut want);
                let mut got = vec![0.0; 24 * vectors];
                transform_batch_soa_fixed_24_block12(token, &matrix, vectors, &inputs, &mut got);
                assert_eq!(got, want, "block12, {vectors} vectors");
                got.fill(0.0);
                transform_batch_soa_fixed_24_block6(token, &matrix, vectors, &inputs, &mut got);
                assert_eq!(got, want, "block6, {vectors} vectors");
                got.fill(0.0);
                transform_batch_soa_fixed_24_block8(token, &matrix, vectors, &inputs, &mut got);
                assert_eq!(got, want, "block8, {vectors} vectors");
            }
        }

        /// NaN payloads are unspecified by Rust/LLVM, so the bit-identity
        /// claim covers only non-NaN results; this compares NaN inputs after
        /// canonicalizing every NaN, proving the paths agree elsewhere.
        #[test]
        fn fixed_kernels_agree_on_nan_inputs_up_to_payload() {
            use core::cmp::Ordering;
            let Some(token) = X64V3Token::summon() else {
                return;
            };
            let canonicalize = |values: &mut [f64]| {
                for value in values.iter_mut() {
                    if value.is_nan() {
                        *value = f64::NAN;
                    }
                }
            };
            let matrix = matrix();
            let mut inputs = inputs(65);
            inputs[0] = f64::NAN;
            inputs[64] = -f64::NAN;
            inputs[24 * 64 + 23] = f64::NAN;
            let mut want = vec![0.0; 24 * 65];
            transform_batch_soa_scalar(&matrix, 24, 65, &inputs, &mut want);
            let mut got = vec![0.0; 24 * 65];
            transform_batch_soa_fixed_24_block12(token, &matrix, 65, &inputs, &mut got);
            canonicalize(&mut want);
            canonicalize(&mut got);
            assert!(
                got.iter()
                    .zip(want.iter())
                    .all(|(g, w)| g.total_cmp(w) == Ordering::Equal),
                "block12 with NaN inputs"
            );
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    mod fixed_16 {
        use super::super::portable::transform_batch_soa_scalar;
        use super::super::transform_batch_soa;
        use super::super::x86::transform_batch_soa_fixed_16_block8;
        use archmage::{SimdToken, X64V3Token};

        fn matrix(rows: usize) -> Vec<f64> {
            (0..rows * 16)
                .map(|i| (f64::from(i as u32) - 127.0) / 64.0)
                .collect()
        }

        fn inputs(rows: usize, vectors: usize) -> Vec<f64> {
            (0..rows * vectors)
                .map(|i| (f64::from(i as u32 % 251) - 125.0) / 16.0)
                .collect()
        }

        #[test]
        fn fixed_16_is_bit_identical_across_lane_boundaries() {
            let Some(token) = X64V3Token::summon() else {
                return;
            };
            for rows in [1usize, 15, 16, 23, 24] {
                for vectors in (0..=17).chain([31, 63, 64, 65, 127, 128, 129, 257]) {
                    let matrix = matrix(rows);
                    let inputs = inputs(rows, vectors);
                    let mut want = vec![0.0; 16 * vectors];
                    transform_batch_soa_scalar(&matrix, 16, vectors, &inputs, &mut want);
                    let mut got = vec![0.0; 16 * vectors];
                    transform_batch_soa_fixed_16_block8(
                        token, &matrix, rows, vectors, &inputs, &mut got,
                    );
                    assert_eq!(got, want, "{rows} rows, {vectors} vectors");
                }
            }
        }

        /// Sixteen columns dispatch at every batch size.
        #[test]
        fn sixteen_columns_dispatch_without_a_batch_threshold() {
            for rows in [1usize, 16, 24] {
                for vectors in [1usize, 4, 8, 63, 64, 65] {
                    let matrix = matrix(rows);
                    let inputs = inputs(rows, vectors);
                    let mut want = vec![0.0; 16 * vectors];
                    transform_batch_soa_scalar(&matrix, 16, vectors, &inputs, &mut want);
                    let mut got = vec![0.0; 16 * vectors];
                    transform_batch_soa(&matrix, rows, 16, vectors, &inputs, &mut got).unwrap();
                    assert_eq!(got, want, "{rows} rows, {vectors} vectors");
                }
            }
        }
    }

    #[cfg(all(feature = "simd", target_arch = "x86_64"))]
    mod extended_avx2 {
        use super::super::portable::{transform_batch_soa_scalar, transform_scalar};
        use super::super::x86::{
            transform_avx2, transform_batch_soa_avx2, transform_batch_soa_blocked_avx2,
            transform_batch_soa_fixed_8_block8, transform_fixed_8_avx2, transform_fixed_16_avx2,
            transform_fixed_24_avx2,
        };
        use archmage::{SimdToken, X64V3Token};

        fn assert_bits_eq(got: &[f64], want: &[f64], label: &str) {
            assert_eq!(got.len(), want.len(), "{label}: length");
            for (idx, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{label}: lane {idx}");
            }
        }

        fn make_matrix(rows: usize, cols: usize) -> Vec<f64> {
            (0..rows * cols)
                .map(|i| (f64::from(i as u32 % 199) - 99.0) / 64.0)
                .collect()
        }

        fn make_inputs(rows: usize, vectors: usize) -> Vec<f64> {
            (0..rows * vectors)
                .map(|i| (f64::from(i as u32 % 251) - 125.0) / 16.0)
                .collect()
        }

        #[test]
        fn single_vector_avx2_kernels_are_bit_identical() {
            let Some(token) = X64V3Token::summon() else {
                return;
            };
            for rows in [1usize, 3, 8, 13, 16, 24] {
                for cols in (1..=25).chain([32usize]) {
                    let matrix = make_matrix(rows, cols);
                    let input = make_inputs(rows, 1);
                    let mut want = vec![0.0; cols];
                    transform_scalar(&matrix, cols, &input, &mut want);
                    let mut got = vec![0.0; cols];
                    transform_avx2(token, &matrix, cols, &input, &mut got);
                    assert_bits_eq(&got, &want, &format!("single_avx2 {rows}x{cols}"));
                    if cols == 8 {
                        got.fill(0.0);
                        transform_fixed_8_avx2(token, &matrix, &input, &mut got);
                        assert_bits_eq(&got, &want, &format!("single_fixed8_avx2 {rows}x8"));
                    } else if cols == 16 {
                        got.fill(0.0);
                        transform_fixed_16_avx2(token, &matrix, &input, &mut got);
                        assert_bits_eq(&got, &want, &format!("single_fixed16_avx2 {rows}x16"));
                    } else if cols == 24 {
                        got.fill(0.0);
                        transform_fixed_24_avx2(token, &matrix, &input, &mut got);
                        assert_bits_eq(&got, &want, &format!("single_fixed24_avx2 {rows}x24"));
                    }
                }
            }
        }

        #[test]
        fn batch_soa_avx2_new_kernels_are_bit_identical() {
            let Some(token) = X64V3Token::summon() else {
                return;
            };
            for rows in [1usize, 7, 8, 16, 24] {
                for vectors in [0usize, 1, 3, 4, 5, 7, 8, 9, 15, 64, 65] {
                    let m8 = make_matrix(rows, 8);
                    let inp = make_inputs(rows, vectors);
                    let mut want = vec![0.0; 8 * vectors];
                    transform_batch_soa_scalar(&m8, 8, vectors, &inp, &mut want);
                    let mut got = vec![0.0; 8 * vectors];
                    transform_batch_soa_fixed_8_block8(token, &m8, rows, vectors, &inp, &mut got);
                    assert_bits_eq(&got, &want, &format!("fixed8_avx2 {rows}x8 v={vectors}"));
                }
            }
            for (rows, cols) in [
                (4usize, 1),
                (4, 4),
                (4, 5),
                (8, 12),
                (8, 13),
                (12, 20),
                (23, 24),
            ] {
                for vectors in [0usize, 1, 3, 4, 7, 9, 31, 65] {
                    let m = make_matrix(rows, cols);
                    let inp = make_inputs(rows, vectors);
                    let mut want = vec![0.0; cols * vectors];
                    transform_batch_soa_scalar(&m, cols, vectors, &inp, &mut want);
                    let mut got = vec![0.0; cols * vectors];
                    transform_batch_soa_blocked_avx2(
                        token, &m, rows, cols, vectors, &inp, &mut got,
                    );
                    assert_bits_eq(
                        &got,
                        &want,
                        &format!("blocked_avx2 {rows}x{cols} v={vectors}"),
                    );
                    got.fill(0.0);
                    transform_batch_soa_avx2(token, &m, cols, vectors, &inp, &mut got);
                    assert_bits_eq(
                        &got,
                        &want,
                        &format!("generic_avx2 {rows}x{cols} v={vectors}"),
                    );
                }
            }
        }

        #[test]
        fn public_aos_extended_shapes_are_bit_identical() {
            for (rows, cols) in [(8usize, 8usize), (12, 12), (16, 16), (24, 24), (8, 5)] {
                for vectors in [1usize, 3, 4, 8, 17, 65] {
                    let m = make_matrix(rows, cols);
                    let inp = make_inputs(rows, vectors);
                    let mut want = vec![0.0; cols * vectors];
                    super::super::portable::transform_batch_scalar(&m, rows, cols, &inp, &mut want);
                    let mut got = vec![0.0; cols * vectors];
                    super::super::transform_batch(&m, rows, cols, &inp, &mut got).unwrap();
                    assert_bits_eq(&got, &want, &format!("aos {rows}x{cols} v={vectors}"));
                }
            }
        }
    }

    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    mod avx512_tests {
        use super::super::portable::{transform_batch_soa_scalar, transform_scalar};
        use super::super::x86::{
            transform_avx512, transform_batch_soa_blocked_avx512,
            transform_batch_soa_fixed_8_block8_avx512, transform_batch_soa_fixed_16_block8_avx512,
            transform_batch_soa_fixed_16_block16_avx512,
            transform_batch_soa_fixed_24_block12_avx512,
            transform_batch_soa_fixed_24_block24_avx512, transform_fixed_8_avx512,
            transform_fixed_16_avx512, transform_fixed_24_avx512,
        };
        use archmage::{SimdToken, X64V4Token};
        use core::cmp::Ordering;

        fn assert_bits_eq(got: &[f64], want: &[f64], label: &str) {
            assert_eq!(got.len(), want.len(), "{label}: length");
            for (idx, (g, w)) in got.iter().zip(want.iter()).enumerate() {
                assert_eq!(g.to_bits(), w.to_bits(), "{label}: lane {idx}");
            }
        }

        fn make_matrix(rows: usize, cols: usize) -> Vec<f64> {
            (0..rows * cols)
                .map(|i| (f64::from(i as u32 % 199) - 99.0) / 64.0)
                .collect()
        }

        fn make_inputs(rows: usize, vectors: usize) -> Vec<f64> {
            (0..rows * vectors)
                .map(|i| (f64::from(i as u32 % 251) - 125.0) / 16.0)
                .collect()
        }

        #[test]
        fn single_vector_avx512_kernels_are_bit_identical() {
            let Some(token) = X64V4Token::summon() else {
                return;
            };
            for rows in [1usize, 3, 8, 13, 16, 24] {
                for cols in (1..=25).chain([32usize]) {
                    let matrix = make_matrix(rows, cols);
                    let input = make_inputs(rows, 1);
                    let mut want = vec![0.0; cols];
                    transform_scalar(&matrix, cols, &input, &mut want);
                    let mut got = vec![0.0; cols];
                    transform_avx512(token, &matrix, cols, &input, &mut got);
                    assert_bits_eq(&got, &want, &format!("single_avx512 {rows}x{cols}"));
                    if cols == 8 {
                        got.fill(0.0);
                        transform_fixed_8_avx512(token, &matrix, &input, &mut got);
                        assert_bits_eq(&got, &want, &format!("single_fixed8_avx512 {rows}x8"));
                    } else if cols == 16 {
                        got.fill(0.0);
                        transform_fixed_16_avx512(token, &matrix, &input, &mut got);
                        assert_bits_eq(&got, &want, &format!("single_fixed16_avx512 {rows}x16"));
                    } else if cols == 24 {
                        got.fill(0.0);
                        transform_fixed_24_avx512(token, &matrix, &input, &mut got);
                        assert_bits_eq(&got, &want, &format!("single_fixed24_avx512 {rows}x24"));
                    }
                }
            }
        }

        #[test]
        fn batch_soa_avx512_kernels_are_bit_identical() {
            let Some(token) = X64V4Token::summon() else {
                return;
            };
            for vectors in [0usize, 1, 7, 8, 9, 15, 16, 17, 31, 63, 64, 65, 129, 257] {
                let m24 = make_matrix(24, 24);
                let i24 = make_inputs(24, vectors);
                let mut w24 = vec![0.0; 24 * vectors];
                transform_batch_soa_scalar(&m24, 24, vectors, &i24, &mut w24);
                let mut g24 = vec![0.0; 24 * vectors];
                transform_batch_soa_fixed_24_block12_avx512(token, &m24, vectors, &i24, &mut g24);
                assert_bits_eq(&g24, &w24, &format!("24x24 b12 v={vectors}"));
                g24.fill(0.0);
                transform_batch_soa_fixed_24_block24_avx512(token, &m24, vectors, &i24, &mut g24);
                assert_bits_eq(&g24, &w24, &format!("24x24 b24 v={vectors}"));

                for rows in [1usize, 8, 16, 24] {
                    let m16 = make_matrix(rows, 16);
                    let i16 = make_inputs(rows, vectors);
                    let mut w16 = vec![0.0; 16 * vectors];
                    transform_batch_soa_scalar(&m16, 16, vectors, &i16, &mut w16);
                    let mut g16 = vec![0.0; 16 * vectors];
                    transform_batch_soa_fixed_16_block8_avx512(
                        token, &m16, rows, vectors, &i16, &mut g16,
                    );
                    assert_bits_eq(&g16, &w16, &format!("{rows}x16 b8 v={vectors}"));
                    g16.fill(0.0);
                    transform_batch_soa_fixed_16_block16_avx512(
                        token, &m16, rows, vectors, &i16, &mut g16,
                    );
                    assert_bits_eq(&g16, &w16, &format!("{rows}x16 b16 v={vectors}"));

                    let m8 = make_matrix(rows, 8);
                    let mut w8 = vec![0.0; 8 * vectors];
                    transform_batch_soa_scalar(&m8, 8, vectors, &i16, &mut w8);
                    let mut g8 = vec![0.0; 8 * vectors];
                    transform_batch_soa_fixed_8_block8_avx512(
                        token, &m8, rows, vectors, &i16, &mut g8,
                    );
                    assert_bits_eq(&g8, &w8, &format!("{rows}x8 b8 v={vectors}"));
                }
            }
            for (rows, cols) in [
                (4usize, 1),
                (4, 4),
                (4, 5),
                (8, 12),
                (8, 13),
                (12, 20),
                (23, 24),
            ] {
                for vectors in [0usize, 1, 7, 8, 9, 17, 65] {
                    let m = make_matrix(rows, cols);
                    let inp = make_inputs(rows, vectors);
                    let mut want = vec![0.0; cols * vectors];
                    transform_batch_soa_scalar(&m, cols, vectors, &inp, &mut want);
                    let mut got = vec![0.0; cols * vectors];
                    transform_batch_soa_blocked_avx512(
                        token, &m, rows, cols, vectors, &inp, &mut got,
                    );
                    assert_bits_eq(
                        &got,
                        &want,
                        &format!("blocked_avx512 {rows}x{cols} v={vectors}"),
                    );
                }
            }
        }

        #[test]
        fn resolved_backend_honors_v4_override_on_avx512_host() {
            use super::super::backend;
            use simdispatch::Backend;
            if std::env::var("SIMD_BACKEND").as_deref() == Ok("v4")
                && X64V4Token::summon().is_some()
            {
                assert_eq!(backend(), Backend::V4);
            }
        }

        #[test]
        fn avx512_kernels_agree_on_nan_inputs_up_to_payload() {
            let Some(token) = X64V4Token::summon() else {
                return;
            };
            let canonicalize = |values: &mut [f64]| {
                for value in values.iter_mut() {
                    if value.is_nan() {
                        *value = f64::NAN;
                    }
                }
            };
            let matrix = make_matrix(24, 24);
            let mut inputs = make_inputs(24, 65);
            inputs[0] = f64::NAN;
            inputs[64] = -f64::NAN;
            inputs[24 * 64 + 23] = f64::NAN;
            let mut want = vec![0.0; 24 * 65];
            transform_batch_soa_scalar(&matrix, 24, 65, &inputs, &mut want);
            let mut got = vec![0.0; 24 * 65];
            transform_batch_soa_fixed_24_block24_avx512(token, &matrix, 65, &inputs, &mut got);
            canonicalize(&mut want);
            canonicalize(&mut got);
            assert!(
                got.iter()
                    .zip(want.iter())
                    .all(|(g, w)| g.total_cmp(w) == Ordering::Equal),
                "avx512 block24 with NaN inputs"
            );
        }
    }
}
