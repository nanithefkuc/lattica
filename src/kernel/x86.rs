use archmage::prelude::*;

/// Four independent vectors per SIMD register. There is deliberately no FMA:
/// separate multiply and add preserve the scalar operation sequence.
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_batch_soa_avx2(
    _token: X64V3Token,
    matrix: &[f64],
    cols: usize,
    vectors: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) {
    // Zero-length chunking is undefined; an empty batch is a no-op. The
    // public gate never routes an empty batch here, but the `internals`
    // facade can call this kernel directly.
    if vectors == 0 {
        return;
    }
    let vector_end = vectors / 4 * 4;
    for column in 0..cols {
        let out = &mut outputs[column * vectors..(column + 1) * vectors];
        out.fill(0.0);
        for (row, input) in inputs.chunks_exact(vectors).enumerate() {
            let coefficient = _mm256_set1_pd(matrix[row * cols + column]);
            for (destination, values) in out[..vector_end]
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(input[..vector_end].as_chunks::<4>().0)
            {
                let updated = _mm256_add_pd(
                    _mm256_loadu_pd(destination),
                    _mm256_mul_pd(coefficient, _mm256_loadu_pd(values)),
                );
                _mm256_storeu_pd(destination, updated);
            }
            let scalar = matrix[row * cols + column];
            for lane in vector_end..vectors {
                out[lane] += scalar * input[lane];
            }
        }
    }
}

/// Fixed 24-by-24 geometry with register-carried output accumulators.
///
/// Output columns advance in blocks of `BLOCK`, so every loaded input chunk
/// feeds `BLOCK` output planes and each accumulator lives entirely in
/// registers across all twenty-four rows. Every lane still accumulates rows
/// in ascending order with separate multiply and add, which is the exact
/// scalar operation sequence; the ragged tail reuses the scalar expression
/// order directly.
macro_rules! fixed_24_kernel {
    ($name:ident, $block:expr) => {
        /// Fixed-geometry 24-by-24 `SoA` kernel; see the family comment above
        /// for the exactness argument.
        // The rejected block sizes are reachable only through the `internals`
        // facade, so the library target without that feature reports them as
        // unused.
        #[allow(dead_code)]
        #[allow(clippy::used_underscore_binding)]
        #[attune(wrap, import_intrinsics)]
        pub fn $name(
            _token: X64V3Token,
            matrix: &[f64],
            vectors: usize,
            inputs: &[f64],
            outputs: &mut [f64],
        ) {
            const ROWS: usize = 24;
            const COLS: usize = 24;
            const BLOCK: usize = $block;
            debug_assert_eq!(matrix.len(), ROWS * COLS);
            let vector_end = vectors / 4 * 4;
            let mut block = 0;
            while block < COLS {
                for offset in (0..vector_end).step_by(4) {
                    let mut acc = [_mm256_setzero_pd(); BLOCK];
                    for row in 0..ROWS {
                        let values: &[f64; 4] =
                            inputs[row * vectors + offset..][..4].try_into().unwrap();
                        let loaded = _mm256_loadu_pd(values);
                        let coefficients = &matrix[row * COLS + block..][..BLOCK];
                        for (slot, coefficient) in acc.iter_mut().zip(coefficients) {
                            let scaled = _mm256_broadcast_sd(coefficient);
                            *slot = _mm256_add_pd(*slot, _mm256_mul_pd(scaled, loaded));
                        }
                    }
                    for (plane, value) in acc.iter().enumerate() {
                        let destination: &mut [f64; 4] = (&mut outputs
                            [(block + plane) * vectors + offset..][..4])
                            .try_into()
                            .unwrap();
                        _mm256_storeu_pd(destination, *value);
                    }
                }
                block += BLOCK;
            }
            for column in 0..COLS {
                let out = &mut outputs[column * vectors..(column + 1) * vectors];
                for lane in vector_end..vectors {
                    let mut sum = 0.0;
                    for row in 0..ROWS {
                        sum += matrix[row * COLS + column] * inputs[row * vectors + lane];
                    }
                    out[lane] = sum;
                }
            }
        }
    };
}

// The dispatched kernel is block 12. Blocks 6 and 8 are the rejected
// alternatives retained as benchmark evidence, reachable only through the
// `internals` facade.
fixed_24_kernel!(transform_batch_soa_fixed_24_block6, 6);
fixed_24_kernel!(transform_batch_soa_fixed_24_block8, 8);
fixed_24_kernel!(transform_batch_soa_fixed_24_block12, 12);

/// Fixed 16-column geometry with register-carried output accumulators.
///
/// The same exactness argument as the 24-column family above: output columns
/// advance in blocks of `BLOCK`, every loaded input chunk feeds `BLOCK`
/// output planes, and each accumulator lives entirely in registers. Every
/// lane still accumulates rows in ascending order with separate multiply and
/// add, which is the exact scalar operation sequence; the ragged tail reuses
/// the scalar expression order directly. Rows stream, so any row count
/// dispatches; only the sixteen columns are fixed.
macro_rules! fixed_16_kernel {
    ($name:ident, $block:expr) => {
        /// Fixed-geometry 16-column `SoA` kernel; see the family comment
        /// above for the exactness argument.
        #[allow(clippy::used_underscore_binding)]
        #[attune(wrap, import_intrinsics)]
        pub fn $name(
            _token: X64V3Token,
            matrix: &[f64],
            rows: usize,
            vectors: usize,
            inputs: &[f64],
            outputs: &mut [f64],
        ) {
            const COLS: usize = 16;
            const BLOCK: usize = $block;
            debug_assert_eq!(matrix.len(), rows * COLS);
            if vectors == 0 {
                return;
            }
            let vector_end = vectors / 4 * 4;
            let mut block = 0;
            while block < COLS {
                for offset in (0..vector_end).step_by(4) {
                    let mut acc = [_mm256_setzero_pd(); BLOCK];
                    for row in 0..rows {
                        let values: &[f64; 4] =
                            inputs[row * vectors + offset..][..4].try_into().unwrap();
                        let loaded = _mm256_loadu_pd(values);
                        let coefficients = &matrix[row * COLS + block..][..BLOCK];
                        for (slot, coefficient) in acc.iter_mut().zip(coefficients) {
                            let scaled = _mm256_broadcast_sd(coefficient);
                            *slot = _mm256_add_pd(*slot, _mm256_mul_pd(scaled, loaded));
                        }
                    }
                    for (plane, value) in acc.iter().enumerate() {
                        let destination: &mut [f64; 4] = (&mut outputs
                            [(block + plane) * vectors + offset..][..4])
                            .try_into()
                            .unwrap();
                        _mm256_storeu_pd(destination, *value);
                    }
                }
                block += BLOCK;
            }
            for column in 0..COLS {
                let out = &mut outputs[column * vectors..(column + 1) * vectors];
                for lane in vector_end..vectors {
                    let mut sum = 0.0;
                    for row in 0..rows {
                        sum += matrix[row * COLS + column] * inputs[row * vectors + lane];
                    }
                    out[lane] = sum;
                }
            }
        }
    };
}

// The dispatched 16-column kernel is block 8: two blocks of accumulators,
// register-carried across all rows.
fixed_16_kernel!(transform_batch_soa_fixed_16_block8, 8);

/// Fixed 8-column geometry with all eight output accumulators carried in YMM
/// registers across every row. Separate multiply and add preserve scalar
/// operation order and bit identity.
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_batch_soa_fixed_8_block8(
    _token: X64V3Token,
    matrix: &[f64],
    rows: usize,
    vectors: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) {
    const COLS: usize = 8;
    debug_assert_eq!(matrix.len(), rows * COLS);
    if vectors == 0 {
        return;
    }
    let vector_end = vectors / 4 * 4;
    for offset in (0..vector_end).step_by(4) {
        let mut acc = [_mm256_setzero_pd(); COLS];
        for row in 0..rows {
            let values: &[f64; 4] = inputs[row * vectors + offset..][..4].try_into().unwrap();
            let loaded = _mm256_loadu_pd(values);
            let coefficients = &matrix[row * COLS..][..COLS];
            for (slot, coefficient) in acc.iter_mut().zip(coefficients) {
                let scaled = _mm256_broadcast_sd(coefficient);
                *slot = _mm256_add_pd(*slot, _mm256_mul_pd(scaled, loaded));
            }
        }
        for (plane, value) in acc.iter().enumerate() {
            let destination: &mut [f64; 4] = (&mut outputs[plane * vectors + offset..][..4])
                .try_into()
                .unwrap();
            _mm256_storeu_pd(destination, *value);
        }
    }
    for column in 0..COLS {
        let out = &mut outputs[column * vectors..(column + 1) * vectors];
        for lane in vector_end..vectors {
            let mut sum = 0.0;
            for row in 0..rows {
                sum += matrix[row * COLS + column] * inputs[row * vectors + lane];
            }
            out[lane] = sum;
        }
    }
}

/// General-shape AVX2 `SoA` kernel with register-carried output accumulators.
///
/// Output columns advance in blocks of 8, then 4, then 1, carrying each
/// block's accumulators across all rows in YMM registers so every input chunk
/// is loaded once per block. No FMA is used: separate multiply and add match
/// the scalar sequence bit-for-bit.
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_batch_soa_blocked_avx2(
    _token: X64V3Token,
    matrix: &[f64],
    rows: usize,
    cols: usize,
    vectors: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) {
    if vectors == 0 {
        return;
    }
    let vector_end = vectors / 4 * 4;
    let mut col = 0;
    while col + 8 <= cols {
        for offset in (0..vector_end).step_by(4) {
            let mut acc = [_mm256_setzero_pd(); 8];
            for row in 0..rows {
                let values: &[f64; 4] = inputs[row * vectors + offset..][..4].try_into().unwrap();
                let loaded = _mm256_loadu_pd(values);
                let coefficients = &matrix[row * cols + col..][..8];
                for (slot, coefficient) in acc.iter_mut().zip(coefficients) {
                    let scaled = _mm256_broadcast_sd(coefficient);
                    *slot = _mm256_add_pd(*slot, _mm256_mul_pd(scaled, loaded));
                }
            }
            for (plane, value) in acc.iter().enumerate() {
                let destination: &mut [f64; 4] = (&mut outputs[(col + plane) * vectors + offset..]
                    [..4])
                    .try_into()
                    .unwrap();
                _mm256_storeu_pd(destination, *value);
            }
        }
        col += 8;
    }
    while col + 4 <= cols {
        for offset in (0..vector_end).step_by(4) {
            let mut acc = [_mm256_setzero_pd(); 4];
            for row in 0..rows {
                let values: &[f64; 4] = inputs[row * vectors + offset..][..4].try_into().unwrap();
                let loaded = _mm256_loadu_pd(values);
                let coefficients = &matrix[row * cols + col..][..4];
                for (slot, coefficient) in acc.iter_mut().zip(coefficients) {
                    let scaled = _mm256_broadcast_sd(coefficient);
                    *slot = _mm256_add_pd(*slot, _mm256_mul_pd(scaled, loaded));
                }
            }
            for (plane, value) in acc.iter().enumerate() {
                let destination: &mut [f64; 4] = (&mut outputs[(col + plane) * vectors + offset..]
                    [..4])
                    .try_into()
                    .unwrap();
                _mm256_storeu_pd(destination, *value);
            }
        }
        col += 4;
    }
    while col < cols {
        for offset in (0..vector_end).step_by(4) {
            let mut acc = _mm256_setzero_pd();
            for row in 0..rows {
                let values: &[f64; 4] = inputs[row * vectors + offset..][..4].try_into().unwrap();
                let loaded = _mm256_loadu_pd(values);
                let scaled = _mm256_broadcast_sd(&matrix[row * cols + col]);
                acc = _mm256_add_pd(acc, _mm256_mul_pd(scaled, loaded));
            }
            let destination: &mut [f64; 4] = (&mut outputs[col * vectors + offset..][..4])
                .try_into()
                .unwrap();
            _mm256_storeu_pd(destination, acc);
        }
        col += 1;
    }
    for column in 0..cols {
        let out = &mut outputs[column * vectors..(column + 1) * vectors];
        for lane in vector_end..vectors {
            let mut sum = 0.0;
            for row in 0..rows {
                sum += matrix[row * cols + column] * inputs[row * vectors + lane];
            }
            out[lane] = sum;
        }
    }
}

/// Single-vector AVX2 transform (`out = input * matrix`).
///
/// SIMD lanes hold independent output columns; every lane accumulates rows
/// in ascending order with separate multiply and add, matching
/// `portable::transform_scalar` bit-for-bit.
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_avx2(
    _token: X64V3Token,
    matrix: &[f64],
    cols: usize,
    input: &[f64],
    out: &mut [f64],
) {
    let col_end = cols / 4 * 4;
    let mut col = 0;
    while col + 16 <= col_end {
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        let mut a2 = _mm256_setzero_pd();
        let mut a3 = _mm256_setzero_pd();
        for (row, value) in input.iter().enumerate() {
            let v = _mm256_broadcast_sd(value);
            let base = &matrix[row * cols + col..][..16];
            let c0 = _mm256_loadu_pd(base[0..4].try_into().unwrap());
            let c1 = _mm256_loadu_pd(base[4..8].try_into().unwrap());
            let c2 = _mm256_loadu_pd(base[8..12].try_into().unwrap());
            let c3 = _mm256_loadu_pd(base[12..16].try_into().unwrap());
            a0 = _mm256_add_pd(a0, _mm256_mul_pd(v, c0));
            a1 = _mm256_add_pd(a1, _mm256_mul_pd(v, c1));
            a2 = _mm256_add_pd(a2, _mm256_mul_pd(v, c2));
            a3 = _mm256_add_pd(a3, _mm256_mul_pd(v, c3));
        }
        _mm256_storeu_pd((&mut out[col..][..4]).try_into().unwrap(), a0);
        _mm256_storeu_pd((&mut out[col + 4..][..4]).try_into().unwrap(), a1);
        _mm256_storeu_pd((&mut out[col + 8..][..4]).try_into().unwrap(), a2);
        _mm256_storeu_pd((&mut out[col + 12..][..4]).try_into().unwrap(), a3);
        col += 16;
    }
    while col + 8 <= col_end {
        let mut a0 = _mm256_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        for (row, value) in input.iter().enumerate() {
            let v = _mm256_broadcast_sd(value);
            let base = &matrix[row * cols + col..][..8];
            let c0 = _mm256_loadu_pd(base[0..4].try_into().unwrap());
            let c1 = _mm256_loadu_pd(base[4..8].try_into().unwrap());
            a0 = _mm256_add_pd(a0, _mm256_mul_pd(v, c0));
            a1 = _mm256_add_pd(a1, _mm256_mul_pd(v, c1));
        }
        _mm256_storeu_pd((&mut out[col..][..4]).try_into().unwrap(), a0);
        _mm256_storeu_pd((&mut out[col + 4..][..4]).try_into().unwrap(), a1);
        col += 8;
    }
    while col < col_end {
        let mut a0 = _mm256_setzero_pd();
        for (row, value) in input.iter().enumerate() {
            let v = _mm256_broadcast_sd(value);
            let c0 = _mm256_loadu_pd(matrix[row * cols + col..][..4].try_into().unwrap());
            a0 = _mm256_add_pd(a0, _mm256_mul_pd(v, c0));
        }
        _mm256_storeu_pd((&mut out[col..][..4]).try_into().unwrap(), a0);
        col += 4;
    }
    for column in col_end..cols {
        let mut sum = 0.0;
        for (row, &value) in input.iter().enumerate() {
            sum += value * matrix[row * cols + column];
        }
        out[column] = sum;
    }
}

/// Fixed 24-column single-vector AVX2 kernel (6 YMM accumulators, one pass).
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_fixed_24_avx2(_token: X64V3Token, matrix: &[f64], input: &[f64], out: &mut [f64]) {
    const COLS: usize = 24;
    debug_assert_eq!(out.len(), COLS);
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut a2 = _mm256_setzero_pd();
    let mut a3 = _mm256_setzero_pd();
    let mut a4 = _mm256_setzero_pd();
    let mut a5 = _mm256_setzero_pd();
    for (row, value) in input.iter().enumerate() {
        let v = _mm256_broadcast_sd(value);
        let base = &matrix[row * COLS..][..COLS];
        a0 = _mm256_add_pd(
            a0,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[0..4].try_into().unwrap())),
        );
        a1 = _mm256_add_pd(
            a1,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[4..8].try_into().unwrap())),
        );
        a2 = _mm256_add_pd(
            a2,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[8..12].try_into().unwrap())),
        );
        a3 = _mm256_add_pd(
            a3,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[12..16].try_into().unwrap())),
        );
        a4 = _mm256_add_pd(
            a4,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[16..20].try_into().unwrap())),
        );
        a5 = _mm256_add_pd(
            a5,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[20..24].try_into().unwrap())),
        );
    }
    _mm256_storeu_pd((&mut out[0..4]).try_into().unwrap(), a0);
    _mm256_storeu_pd((&mut out[4..8]).try_into().unwrap(), a1);
    _mm256_storeu_pd((&mut out[8..12]).try_into().unwrap(), a2);
    _mm256_storeu_pd((&mut out[12..16]).try_into().unwrap(), a3);
    _mm256_storeu_pd((&mut out[16..20]).try_into().unwrap(), a4);
    _mm256_storeu_pd((&mut out[20..24]).try_into().unwrap(), a5);
}

/// Fixed 16-column single-vector AVX2 kernel (4 YMM accumulators, one pass).
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_fixed_16_avx2(_token: X64V3Token, matrix: &[f64], input: &[f64], out: &mut [f64]) {
    const COLS: usize = 16;
    debug_assert_eq!(out.len(), COLS);
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    let mut a2 = _mm256_setzero_pd();
    let mut a3 = _mm256_setzero_pd();
    for (row, value) in input.iter().enumerate() {
        let v = _mm256_broadcast_sd(value);
        let base = &matrix[row * COLS..][..COLS];
        a0 = _mm256_add_pd(
            a0,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[0..4].try_into().unwrap())),
        );
        a1 = _mm256_add_pd(
            a1,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[4..8].try_into().unwrap())),
        );
        a2 = _mm256_add_pd(
            a2,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[8..12].try_into().unwrap())),
        );
        a3 = _mm256_add_pd(
            a3,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[12..16].try_into().unwrap())),
        );
    }
    _mm256_storeu_pd((&mut out[0..4]).try_into().unwrap(), a0);
    _mm256_storeu_pd((&mut out[4..8]).try_into().unwrap(), a1);
    _mm256_storeu_pd((&mut out[8..12]).try_into().unwrap(), a2);
    _mm256_storeu_pd((&mut out[12..16]).try_into().unwrap(), a3);
}

/// Fixed 8-column single-vector AVX2 kernel (2 YMM accumulators, one pass).
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_fixed_8_avx2(_token: X64V3Token, matrix: &[f64], input: &[f64], out: &mut [f64]) {
    const COLS: usize = 8;
    debug_assert_eq!(out.len(), COLS);
    let mut a0 = _mm256_setzero_pd();
    let mut a1 = _mm256_setzero_pd();
    for (row, value) in input.iter().enumerate() {
        let v = _mm256_broadcast_sd(value);
        let base = &matrix[row * COLS..][..COLS];
        a0 = _mm256_add_pd(
            a0,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[0..4].try_into().unwrap())),
        );
        a1 = _mm256_add_pd(
            a1,
            _mm256_mul_pd(v, _mm256_loadu_pd(base[4..8].try_into().unwrap())),
        );
    }
    _mm256_storeu_pd((&mut out[0..4]).try_into().unwrap(), a0);
    _mm256_storeu_pd((&mut out[4..8]).try_into().unwrap(), a1);
}

/// Fixed 24-by-24 `SoA` AVX-512 kernel (eight independent vectors per register).
///
/// Separate `_mm512_mul_pd` and `_mm512_add_pd` preserve scalar operation order
/// and bit identity (`K4`); FMA is deliberately not used.
#[cfg(feature = "simd512")]
macro_rules! fixed_24_kernel_avx512 {
    ($name:ident, $block:expr) => {
        /// Fixed-geometry 24-by-24 `SoA` AVX-512 kernel; see the family comment
        /// above for the exactness argument.
        #[allow(dead_code)]
        #[allow(clippy::used_underscore_binding)]
        #[attune(wrap, import_intrinsics)]
        pub fn $name(
            _token: X64V4Token,
            matrix: &[f64],
            vectors: usize,
            inputs: &[f64],
            outputs: &mut [f64],
        ) {
            const ROWS: usize = 24;
            const COLS: usize = 24;
            const BLOCK: usize = $block;
            debug_assert_eq!(matrix.len(), ROWS * COLS);
            let vector_end = vectors / 8 * 8;
            let mut block = 0;
            while block < COLS {
                for offset in (0..vector_end).step_by(8) {
                    let mut acc = [_mm512_setzero_pd(); BLOCK];
                    for row in 0..ROWS {
                        let values: &[f64; 8] =
                            inputs[row * vectors + offset..][..8].try_into().unwrap();
                        let loaded = _mm512_loadu_pd(values);
                        let coefficients = &matrix[row * COLS + block..][..BLOCK];
                        for (slot, &coefficient) in acc.iter_mut().zip(coefficients) {
                            let scaled = _mm512_set1_pd(coefficient);
                            *slot = _mm512_add_pd(*slot, _mm512_mul_pd(scaled, loaded));
                        }
                    }
                    for (plane, value) in acc.iter().enumerate() {
                        let destination: &mut [f64; 8] = (&mut outputs
                            [(block + plane) * vectors + offset..][..8])
                            .try_into()
                            .unwrap();
                        _mm512_storeu_pd(destination, *value);
                    }
                }
                block += BLOCK;
            }
            for column in 0..COLS {
                let out = &mut outputs[column * vectors..(column + 1) * vectors];
                for lane in vector_end..vectors {
                    let mut sum = 0.0;
                    for row in 0..ROWS {
                        sum += matrix[row * COLS + column] * inputs[row * vectors + lane];
                    }
                    out[lane] = sum;
                }
            }
        }
    };
}

#[cfg(feature = "simd512")]
fixed_24_kernel_avx512!(transform_batch_soa_fixed_24_block12_avx512, 12);
#[cfg(feature = "simd512")]
fixed_24_kernel_avx512!(transform_batch_soa_fixed_24_block24_avx512, 24);

/// Fixed 16-column `SoA` AVX-512 kernel (eight independent vectors per register).
#[cfg(feature = "simd512")]
macro_rules! fixed_16_kernel_avx512 {
    ($name:ident, $block:expr) => {
        /// Fixed-geometry 16-column `SoA` AVX-512 kernel; separate multiply and
        /// add preserve scalar order and bit identity (`K4`).
        #[allow(dead_code)]
        #[allow(clippy::used_underscore_binding)]
        #[attune(wrap, import_intrinsics)]
        pub fn $name(
            _token: X64V4Token,
            matrix: &[f64],
            rows: usize,
            vectors: usize,
            inputs: &[f64],
            outputs: &mut [f64],
        ) {
            const COLS: usize = 16;
            const BLOCK: usize = $block;
            debug_assert_eq!(matrix.len(), rows * COLS);
            if vectors == 0 {
                return;
            }
            let vector_end = vectors / 8 * 8;
            let mut block = 0;
            while block < COLS {
                for offset in (0..vector_end).step_by(8) {
                    let mut acc = [_mm512_setzero_pd(); BLOCK];
                    for row in 0..rows {
                        let values: &[f64; 8] =
                            inputs[row * vectors + offset..][..8].try_into().unwrap();
                        let loaded = _mm512_loadu_pd(values);
                        let coefficients = &matrix[row * COLS + block..][..BLOCK];
                        for (slot, &coefficient) in acc.iter_mut().zip(coefficients) {
                            let scaled = _mm512_set1_pd(coefficient);
                            *slot = _mm512_add_pd(*slot, _mm512_mul_pd(scaled, loaded));
                        }
                    }
                    for (plane, value) in acc.iter().enumerate() {
                        let destination: &mut [f64; 8] = (&mut outputs
                            [(block + plane) * vectors + offset..][..8])
                            .try_into()
                            .unwrap();
                        _mm512_storeu_pd(destination, *value);
                    }
                }
                block += BLOCK;
            }
            for column in 0..COLS {
                let out = &mut outputs[column * vectors..(column + 1) * vectors];
                for lane in vector_end..vectors {
                    let mut sum = 0.0;
                    for row in 0..rows {
                        sum += matrix[row * COLS + column] * inputs[row * vectors + lane];
                    }
                    out[lane] = sum;
                }
            }
        }
    };
}

#[cfg(feature = "simd512")]
fixed_16_kernel_avx512!(transform_batch_soa_fixed_16_block8_avx512, 8);
#[cfg(feature = "simd512")]
fixed_16_kernel_avx512!(transform_batch_soa_fixed_16_block16_avx512, 16);

/// Fixed 8-column `SoA` AVX-512 kernel (all eight output planes in ZMM
/// registers across every row; eight independent vectors per pass).
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_batch_soa_fixed_8_block8_avx512(
    _token: X64V4Token,
    matrix: &[f64],
    rows: usize,
    vectors: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) {
    const COLS: usize = 8;
    debug_assert_eq!(matrix.len(), rows * COLS);
    if vectors == 0 {
        return;
    }
    let vector_end = vectors / 8 * 8;
    for offset in (0..vector_end).step_by(8) {
        let mut acc = [_mm512_setzero_pd(); COLS];
        for row in 0..rows {
            let values: &[f64; 8] = inputs[row * vectors + offset..][..8].try_into().unwrap();
            let loaded = _mm512_loadu_pd(values);
            let coefficients = &matrix[row * COLS..][..COLS];
            for (slot, &coefficient) in acc.iter_mut().zip(coefficients) {
                let scaled = _mm512_set1_pd(coefficient);
                *slot = _mm512_add_pd(*slot, _mm512_mul_pd(scaled, loaded));
            }
        }
        for (plane, value) in acc.iter().enumerate() {
            let destination: &mut [f64; 8] = (&mut outputs[plane * vectors + offset..][..8])
                .try_into()
                .unwrap();
            _mm512_storeu_pd(destination, *value);
        }
    }
    for column in 0..COLS {
        let out = &mut outputs[column * vectors..(column + 1) * vectors];
        for lane in vector_end..vectors {
            let mut sum = 0.0;
            for row in 0..rows {
                sum += matrix[row * COLS + column] * inputs[row * vectors + lane];
            }
            out[lane] = sum;
        }
    }
}

/// General-shape AVX-512 `SoA` kernel with register-carried accumulators.
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_batch_soa_blocked_avx512(
    _token: X64V4Token,
    matrix: &[f64],
    rows: usize,
    cols: usize,
    vectors: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) {
    if vectors == 0 {
        return;
    }
    let vector_end = vectors / 8 * 8;
    let mut col = 0;
    while col + 8 <= cols {
        for offset in (0..vector_end).step_by(8) {
            let mut acc = [_mm512_setzero_pd(); 8];
            for row in 0..rows {
                let values: &[f64; 8] = inputs[row * vectors + offset..][..8].try_into().unwrap();
                let loaded = _mm512_loadu_pd(values);
                let coefficients = &matrix[row * cols + col..][..8];
                for (slot, &coefficient) in acc.iter_mut().zip(coefficients) {
                    let scaled = _mm512_set1_pd(coefficient);
                    *slot = _mm512_add_pd(*slot, _mm512_mul_pd(scaled, loaded));
                }
            }
            for (plane, value) in acc.iter().enumerate() {
                let destination: &mut [f64; 8] = (&mut outputs[(col + plane) * vectors + offset..]
                    [..8])
                    .try_into()
                    .unwrap();
                _mm512_storeu_pd(destination, *value);
            }
        }
        col += 8;
    }
    while col + 4 <= cols {
        for offset in (0..vector_end).step_by(8) {
            let mut acc = [_mm512_setzero_pd(); 4];
            for row in 0..rows {
                let values: &[f64; 8] = inputs[row * vectors + offset..][..8].try_into().unwrap();
                let loaded = _mm512_loadu_pd(values);
                let coefficients = &matrix[row * cols + col..][..4];
                for (slot, &coefficient) in acc.iter_mut().zip(coefficients) {
                    let scaled = _mm512_set1_pd(coefficient);
                    *slot = _mm512_add_pd(*slot, _mm512_mul_pd(scaled, loaded));
                }
            }
            for (plane, value) in acc.iter().enumerate() {
                let destination: &mut [f64; 8] = (&mut outputs[(col + plane) * vectors + offset..]
                    [..8])
                    .try_into()
                    .unwrap();
                _mm512_storeu_pd(destination, *value);
            }
        }
        col += 4;
    }
    while col < cols {
        for offset in (0..vector_end).step_by(8) {
            let mut acc = _mm512_setzero_pd();
            for row in 0..rows {
                let values: &[f64; 8] = inputs[row * vectors + offset..][..8].try_into().unwrap();
                let loaded = _mm512_loadu_pd(values);
                let scaled = _mm512_set1_pd(matrix[row * cols + col]);
                acc = _mm512_add_pd(acc, _mm512_mul_pd(scaled, loaded));
            }
            let destination: &mut [f64; 8] = (&mut outputs[col * vectors + offset..][..8])
                .try_into()
                .unwrap();
            _mm512_storeu_pd(destination, acc);
        }
        col += 1;
    }
    for column in 0..cols {
        let out = &mut outputs[column * vectors..(column + 1) * vectors];
        for lane in vector_end..vectors {
            let mut sum = 0.0;
            for row in 0..rows {
                sum += matrix[row * cols + column] * inputs[row * vectors + lane];
            }
            out[lane] = sum;
        }
    }
}

/// Single-vector AVX-512 transform (`out = input * matrix`).
///
/// Uses 512-bit blocks of 8 output columns, then a 256-bit block of 4 output
/// columns so multiples of 4 (such as 12 and 20) avoid a scalar tail. Every
/// lane accumulates rows in ascending order with separate multiply and add
/// (`K4`).
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_avx512(
    _token: X64V4Token,
    matrix: &[f64],
    cols: usize,
    input: &[f64],
    out: &mut [f64],
) {
    let mut col = 0;
    while col + 16 <= cols {
        let mut a0 = _mm512_setzero_pd();
        let mut a1 = _mm512_setzero_pd();
        for (row, &value) in input.iter().enumerate() {
            let v = _mm512_set1_pd(value);
            let base = &matrix[row * cols + col..][..16];
            let c0 = _mm512_loadu_pd(base[0..8].try_into().unwrap());
            let c1 = _mm512_loadu_pd(base[8..16].try_into().unwrap());
            a0 = _mm512_add_pd(a0, _mm512_mul_pd(v, c0));
            a1 = _mm512_add_pd(a1, _mm512_mul_pd(v, c1));
        }
        _mm512_storeu_pd((&mut out[col..][..8]).try_into().unwrap(), a0);
        _mm512_storeu_pd((&mut out[col + 8..][..8]).try_into().unwrap(), a1);
        col += 16;
    }
    if col + 12 <= cols {
        let mut a0 = _mm512_setzero_pd();
        let mut a1 = _mm256_setzero_pd();
        for (row, value) in input.iter().enumerate() {
            let v512 = _mm512_set1_pd(*value);
            let v256 = _mm256_broadcast_sd(value);
            let base = &matrix[row * cols + col..][..12];
            let c0 = _mm512_loadu_pd(base[0..8].try_into().unwrap());
            let c1 = _mm256_loadu_pd(base[8..12].try_into().unwrap());
            a0 = _mm512_add_pd(a0, _mm512_mul_pd(v512, c0));
            a1 = _mm256_add_pd(a1, _mm256_mul_pd(v256, c1));
        }
        _mm512_storeu_pd((&mut out[col..][..8]).try_into().unwrap(), a0);
        _mm256_storeu_pd((&mut out[col + 8..][..4]).try_into().unwrap(), a1);
        col += 12;
    } else if col + 8 <= cols {
        let mut a0 = _mm512_setzero_pd();
        for (row, &value) in input.iter().enumerate() {
            let v = _mm512_set1_pd(value);
            let c0 = _mm512_loadu_pd(matrix[row * cols + col..][..8].try_into().unwrap());
            a0 = _mm512_add_pd(a0, _mm512_mul_pd(v, c0));
        }
        _mm512_storeu_pd((&mut out[col..][..8]).try_into().unwrap(), a0);
        col += 8;
    } else if col + 4 <= cols {
        let mut a0 = _mm256_setzero_pd();
        for (row, value) in input.iter().enumerate() {
            let v = _mm256_broadcast_sd(value);
            let c0 = _mm256_loadu_pd(matrix[row * cols + col..][..4].try_into().unwrap());
            a0 = _mm256_add_pd(a0, _mm256_mul_pd(v, c0));
        }
        _mm256_storeu_pd((&mut out[col..][..4]).try_into().unwrap(), a0);
        col += 4;
    }
    for column in col..cols {
        let mut sum = 0.0;
        for (row, &value) in input.iter().enumerate() {
            sum += value * matrix[row * cols + column];
        }
        out[column] = sum;
    }
}

/// Applies an `AoS` batch transform on AVX2 with one dispatch transition for
/// the whole batch.
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_batch_aos_avx2(
    token: X64V3Token,
    matrix: &[f64],
    rows: usize,
    cols: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) {
    match cols {
        8 => {
            for (input, out) in inputs
                .chunks_exact(rows)
                .zip(outputs.as_chunks_mut::<8>().0.iter_mut())
            {
                let mut a0 = _mm256_setzero_pd();
                let mut a1 = _mm256_setzero_pd();
                for (row, value) in input.iter().enumerate() {
                    let v = _mm256_broadcast_sd(value);
                    let base = &matrix[row * 8..][..8];
                    a0 = _mm256_add_pd(
                        a0,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[0..4].try_into().unwrap())),
                    );
                    a1 = _mm256_add_pd(
                        a1,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[4..8].try_into().unwrap())),
                    );
                }
                _mm256_storeu_pd((&mut out[0..4]).try_into().unwrap(), a0);
                _mm256_storeu_pd((&mut out[4..8]).try_into().unwrap(), a1);
            }
        }
        16 => {
            for (input, out) in inputs
                .chunks_exact(rows)
                .zip(outputs.as_chunks_mut::<16>().0.iter_mut())
            {
                let mut a0 = _mm256_setzero_pd();
                let mut a1 = _mm256_setzero_pd();
                let mut a2 = _mm256_setzero_pd();
                let mut a3 = _mm256_setzero_pd();
                for (row, value) in input.iter().enumerate() {
                    let v = _mm256_broadcast_sd(value);
                    let base = &matrix[row * 16..][..16];
                    a0 = _mm256_add_pd(
                        a0,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[0..4].try_into().unwrap())),
                    );
                    a1 = _mm256_add_pd(
                        a1,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[4..8].try_into().unwrap())),
                    );
                    a2 = _mm256_add_pd(
                        a2,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[8..12].try_into().unwrap())),
                    );
                    a3 = _mm256_add_pd(
                        a3,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[12..16].try_into().unwrap())),
                    );
                }
                _mm256_storeu_pd((&mut out[0..4]).try_into().unwrap(), a0);
                _mm256_storeu_pd((&mut out[4..8]).try_into().unwrap(), a1);
                _mm256_storeu_pd((&mut out[8..12]).try_into().unwrap(), a2);
                _mm256_storeu_pd((&mut out[12..16]).try_into().unwrap(), a3);
            }
        }
        24 => {
            for (input, out) in inputs
                .chunks_exact(rows)
                .zip(outputs.as_chunks_mut::<24>().0.iter_mut())
            {
                let mut a0 = _mm256_setzero_pd();
                let mut a1 = _mm256_setzero_pd();
                let mut a2 = _mm256_setzero_pd();
                let mut a3 = _mm256_setzero_pd();
                let mut a4 = _mm256_setzero_pd();
                let mut a5 = _mm256_setzero_pd();
                for (row, value) in input.iter().enumerate() {
                    let v = _mm256_broadcast_sd(value);
                    let base = &matrix[row * 24..][..24];
                    a0 = _mm256_add_pd(
                        a0,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[0..4].try_into().unwrap())),
                    );
                    a1 = _mm256_add_pd(
                        a1,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[4..8].try_into().unwrap())),
                    );
                    a2 = _mm256_add_pd(
                        a2,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[8..12].try_into().unwrap())),
                    );
                    a3 = _mm256_add_pd(
                        a3,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[12..16].try_into().unwrap())),
                    );
                    a4 = _mm256_add_pd(
                        a4,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[16..20].try_into().unwrap())),
                    );
                    a5 = _mm256_add_pd(
                        a5,
                        _mm256_mul_pd(v, _mm256_loadu_pd(base[20..24].try_into().unwrap())),
                    );
                }
                _mm256_storeu_pd((&mut out[0..4]).try_into().unwrap(), a0);
                _mm256_storeu_pd((&mut out[4..8]).try_into().unwrap(), a1);
                _mm256_storeu_pd((&mut out[8..12]).try_into().unwrap(), a2);
                _mm256_storeu_pd((&mut out[12..16]).try_into().unwrap(), a3);
                _mm256_storeu_pd((&mut out[16..20]).try_into().unwrap(), a4);
                _mm256_storeu_pd((&mut out[20..24]).try_into().unwrap(), a5);
            }
        }
        _ => {
            for (input, out) in inputs
                .chunks_exact(rows)
                .zip(outputs.chunks_exact_mut(cols))
            {
                transform_avx2(token, matrix, cols, input, out);
            }
        }
    }
}

/// Applies an `AoS` batch transform on AVX-512 with one dispatch transition
/// for the whole batch.
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_batch_aos_avx512(
    token: X64V4Token,
    matrix: &[f64],
    rows: usize,
    cols: usize,
    inputs: &[f64],
    outputs: &mut [f64],
) {
    match cols {
        8 => {
            for (input, out) in inputs
                .chunks_exact(rows)
                .zip(outputs.as_chunks_mut::<8>().0.iter_mut())
            {
                let mut a0 = _mm512_setzero_pd();
                for (row, &value) in input.iter().enumerate() {
                    let v = _mm512_set1_pd(value);
                    let c0 = _mm512_loadu_pd(matrix[row * 8..][..8].try_into().unwrap());
                    a0 = _mm512_add_pd(a0, _mm512_mul_pd(v, c0));
                }
                _mm512_storeu_pd((&mut out[0..8]).try_into().unwrap(), a0);
            }
        }
        16 => {
            for (input, out) in inputs
                .chunks_exact(rows)
                .zip(outputs.as_chunks_mut::<16>().0.iter_mut())
            {
                let mut a0 = _mm512_setzero_pd();
                let mut a1 = _mm512_setzero_pd();
                for (row, &value) in input.iter().enumerate() {
                    let v = _mm512_set1_pd(value);
                    let base = &matrix[row * 16..][..16];
                    a0 = _mm512_add_pd(
                        a0,
                        _mm512_mul_pd(v, _mm512_loadu_pd(base[0..8].try_into().unwrap())),
                    );
                    a1 = _mm512_add_pd(
                        a1,
                        _mm512_mul_pd(v, _mm512_loadu_pd(base[8..16].try_into().unwrap())),
                    );
                }
                _mm512_storeu_pd((&mut out[0..8]).try_into().unwrap(), a0);
                _mm512_storeu_pd((&mut out[8..16]).try_into().unwrap(), a1);
            }
        }
        24 => {
            for (input, out) in inputs
                .chunks_exact(rows)
                .zip(outputs.as_chunks_mut::<24>().0.iter_mut())
            {
                let mut a0 = _mm512_setzero_pd();
                let mut a1 = _mm512_setzero_pd();
                let mut a2 = _mm512_setzero_pd();
                for (row, &value) in input.iter().enumerate() {
                    let v = _mm512_set1_pd(value);
                    let base = &matrix[row * 24..][..24];
                    a0 = _mm512_add_pd(
                        a0,
                        _mm512_mul_pd(v, _mm512_loadu_pd(base[0..8].try_into().unwrap())),
                    );
                    a1 = _mm512_add_pd(
                        a1,
                        _mm512_mul_pd(v, _mm512_loadu_pd(base[8..16].try_into().unwrap())),
                    );
                    a2 = _mm512_add_pd(
                        a2,
                        _mm512_mul_pd(v, _mm512_loadu_pd(base[16..24].try_into().unwrap())),
                    );
                }
                _mm512_storeu_pd((&mut out[0..8]).try_into().unwrap(), a0);
                _mm512_storeu_pd((&mut out[8..16]).try_into().unwrap(), a1);
                _mm512_storeu_pd((&mut out[16..24]).try_into().unwrap(), a2);
            }
        }
        _ => {
            for (input, out) in inputs
                .chunks_exact(rows)
                .zip(outputs.chunks_exact_mut(cols))
            {
                transform_avx512(token, matrix, cols, input, out);
            }
        }
    }
}

/// Fixed 24-column single-vector AVX-512 kernel (3 ZMM accumulators, one pass).
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_fixed_24_avx512(
    _token: X64V4Token,
    matrix: &[f64],
    input: &[f64],
    out: &mut [f64],
) {
    const COLS: usize = 24;
    debug_assert_eq!(out.len(), COLS);
    let mut a0 = _mm512_setzero_pd();
    let mut a1 = _mm512_setzero_pd();
    let mut a2 = _mm512_setzero_pd();
    for (row, &value) in input.iter().enumerate() {
        let v = _mm512_set1_pd(value);
        let base = &matrix[row * COLS..][..COLS];
        a0 = _mm512_add_pd(
            a0,
            _mm512_mul_pd(v, _mm512_loadu_pd(base[0..8].try_into().unwrap())),
        );
        a1 = _mm512_add_pd(
            a1,
            _mm512_mul_pd(v, _mm512_loadu_pd(base[8..16].try_into().unwrap())),
        );
        a2 = _mm512_add_pd(
            a2,
            _mm512_mul_pd(v, _mm512_loadu_pd(base[16..24].try_into().unwrap())),
        );
    }
    _mm512_storeu_pd((&mut out[0..8]).try_into().unwrap(), a0);
    _mm512_storeu_pd((&mut out[8..16]).try_into().unwrap(), a1);
    _mm512_storeu_pd((&mut out[16..24]).try_into().unwrap(), a2);
}

/// Fixed 16-column single-vector AVX-512 kernel (2 ZMM accumulators, one pass).
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_fixed_16_avx512(
    _token: X64V4Token,
    matrix: &[f64],
    input: &[f64],
    out: &mut [f64],
) {
    const COLS: usize = 16;
    debug_assert_eq!(out.len(), COLS);
    let mut a0 = _mm512_setzero_pd();
    let mut a1 = _mm512_setzero_pd();
    for (row, &value) in input.iter().enumerate() {
        let v = _mm512_set1_pd(value);
        let base = &matrix[row * COLS..][..COLS];
        a0 = _mm512_add_pd(
            a0,
            _mm512_mul_pd(v, _mm512_loadu_pd(base[0..8].try_into().unwrap())),
        );
        a1 = _mm512_add_pd(
            a1,
            _mm512_mul_pd(v, _mm512_loadu_pd(base[8..16].try_into().unwrap())),
        );
    }
    _mm512_storeu_pd((&mut out[0..8]).try_into().unwrap(), a0);
    _mm512_storeu_pd((&mut out[8..16]).try_into().unwrap(), a1);
}

/// Fixed 8-column single-vector AVX-512 kernel (1 ZMM accumulator, one pass).
#[cfg(feature = "simd512")]
#[allow(clippy::used_underscore_binding)]
#[attune(wrap, import_intrinsics)]
pub fn transform_fixed_8_avx512(
    _token: X64V4Token,
    matrix: &[f64],
    input: &[f64],
    out: &mut [f64],
) {
    const COLS: usize = 8;
    debug_assert_eq!(out.len(), COLS);
    let mut a0 = _mm512_setzero_pd();
    for (row, &value) in input.iter().enumerate() {
        let v = _mm512_set1_pd(value);
        let c0 = _mm512_loadu_pd(matrix[row * COLS..][..8].try_into().unwrap());
        a0 = _mm512_add_pd(a0, _mm512_mul_pd(v, c0));
    }
    _mm512_storeu_pd((&mut out[0..8]).try_into().unwrap(), a0);
}
