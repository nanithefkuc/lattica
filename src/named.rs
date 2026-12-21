//! The classical lattices, as Gram matrices.
//!
//! Each constructor returns a [`Gram`], because that is what every metric
//! question in this crate is asked of. Where the lattice also has an integral
//! ambient basis — `Z^n`, `A_n`, `D_n` do; `E_8` does not — a `*_basis`
//! constructor returns it, and the two agree by construction:
//! `basis.gram() == gram()`. That agreement is a cross-check, not a definition,
//! since the Gram matrices here are written from the Dynkin diagrams and the
//! bases from their ambient coordinates.
//!
//! No constructor hardcodes a determinant, a minimal norm, or a kissing number.
//! Those are properties to be *computed* — see [`crate::shortvec`] — and
//! hardcoding them would make the acceptance tests circular.

use super::basis::{Basis, Gram, ScaledBasis};
use super::error::{LatticeError, RangeError};
use super::int::{Int, IntMatrix};

/// The integer lattice `Z^n`.
///
/// Determinant 1, minimal squared norm 1, kissing number `2n`.
///
/// # Errors
///
/// [`LatticeError::Degenerate`] if `n` is zero, and [`LatticeError::Range`] if
/// `n` exceeds the matrix dimension limit.
pub fn zn<T: Int>(n: usize) -> Result<Gram<T>, LatticeError> {
    if n == 0 {
        return Err(LatticeError::Degenerate);
    }
    check_rank(n)?;
    let mut data = vec![T::ZERO; n * n];
    for i in 0..n {
        data[i * n + i] = T::ONE;
    }
    Gram::from_rows(n, &data)
}

/// The standard basis of `Z^n`.
///
/// # Errors
///
/// As [`zn`].
pub fn zn_basis<T: Int>(n: usize) -> Result<Basis<T>, LatticeError> {
    if n == 0 {
        return Err(LatticeError::Degenerate);
    }
    check_rank(n)?;
    let mut data = vec![T::ZERO; n * n];
    for i in 0..n {
        data[i * n + i] = T::ONE;
    }
    Ok(Basis::from_rows(n, n, &data)?)
}

/// The root lattice `A_n`, of rank `n`.
///
/// `A_n = {x ∈ Z^(n+1) : Σ x_i = 0}`. Determinant `n+1`, minimal squared norm
/// 2, kissing number `n(n+1)`. Its Gram matrix is the `A_n` Cartan matrix: a
/// path of `n` nodes.
///
/// # Errors
///
/// [`LatticeError::Degenerate`] if `n` is zero, and [`LatticeError::Range`] on
/// a dimension that is too large.
pub fn a_n<T: Int>(n: usize) -> Result<Gram<T>, LatticeError> {
    if n == 0 {
        return Err(LatticeError::Degenerate);
    }
    check_rank(n)?;
    cartan(n, &path_edges(n))
}

/// The standard basis of `A_n`, as `n` vectors in `Z^(n+1)`.
///
/// Row `i` is `e_i - e_{i+1}`.
///
/// # Errors
///
/// As [`a_n`].
pub fn a_n_basis<T: Int>(n: usize) -> Result<Basis<T>, LatticeError> {
    if n == 0 {
        return Err(LatticeError::Degenerate);
    }
    check_rank(n)?;
    let ambient = n + 1;
    let mut data = vec![T::ZERO; n * ambient];
    for i in 0..n {
        data[i * ambient + i] = T::ONE;
        data[i * ambient + i + 1] = T::ZERO.try_sub(T::ONE)?;
    }
    Ok(Basis::from_rows(n, ambient, &data)?)
}

/// The checkerboard lattice `D_n`, of rank `n`, for `n >= 3`.
///
/// `D_n = {x ∈ Z^n : Σ x_i even}`. Determinant 4, minimal squared norm 2,
/// kissing number `2n(n-1)`. Its Gram matrix is the `D_n` Cartan matrix: a path
/// of `n-1` nodes with the last node forked off the second-to-last.
///
/// `D_3` is isomorphic to `A_3` and `D_2` to `A_1 ⊕ A_1`; the lower cases are
/// rejected rather than silently aliased, since the Dynkin construction below
/// does not describe them.
///
/// # Errors
///
/// [`LatticeError::Degenerate`] if `n < 3`, and [`LatticeError::Range`] on a
/// dimension that is too large.
pub fn d_n<T: Int>(n: usize) -> Result<Gram<T>, LatticeError> {
    if n < 3 {
        return Err(LatticeError::Degenerate);
    }
    check_rank(n)?;
    let mut edges = path_edges(n - 1);
    // The fork: node n-1 attaches to node n-3, not to the end of the path.
    edges.push((n - 3, n - 1));
    cartan(n, &edges)
}

/// The standard basis of `D_n`, as `n` vectors in `Z^n`.
///
/// Rows `0..n-1` are `e_i - e_{i+1}`; the last row is `e_{n-2} + e_{n-1}`.
///
/// # Errors
///
/// As [`d_n`].
pub fn d_n_basis<T: Int>(n: usize) -> Result<Basis<T>, LatticeError> {
    if n < 3 {
        return Err(LatticeError::Degenerate);
    }
    check_rank(n)?;
    let minus_one = T::ZERO.try_sub(T::ONE)?;
    let mut data = vec![T::ZERO; n * n];
    for i in 0..n - 1 {
        data[i * n + i] = T::ONE;
        data[i * n + i + 1] = minus_one;
    }
    data[(n - 1) * n + (n - 2)] = T::ONE;
    data[(n - 1) * n + (n - 1)] = T::ONE;
    Ok(Basis::from_rows(n, n, &data)?)
}

/// The exceptional lattice `E_8`, as a Gram matrix.
///
/// For the *decoder* see `lattice-engine`'s `e8`; this is the algebraic side.
///
/// Determinant 1, minimal squared norm 2, kissing number 240. It is the
/// smallest even unimodular lattice, and the densest packing in eight
/// dimensions.
///
/// `E_8` has no integral basis in `Z^8` — half its vectors have half-integer
/// coordinates — so there is no `e8_basis`. Its Gram matrix is integral all the
/// same, which is exactly the reason this crate works in coordinates rather
/// than in ambient space.
///
/// The Gram matrix is the `E_8` Cartan matrix in Bourbaki labelling: a path
/// `1–3–4–5–6–7–8` with node 2 attached to node 4.
///
/// # Errors
///
/// [`LatticeError::Range`] cannot occur at this fixed dimension, but the
/// allocation path is shared with the checked constructors.
pub fn e8<T: Int>() -> Result<Gram<T>, LatticeError> {
    // Bourbaki indices are 1-based; these are the same edges, zero-based.
    let edges = [(0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (6, 7), (1, 3)];
    cartan(8, &edges)
}

/// The exceptional lattice `E_6`, as its Cartan Gram matrix.
///
/// Bourbaki labelling: a path `1–3–4–5–6` with node 2 attached to node 4.
/// Determinant, minimal norm, and kissing number are left to computation.
///
/// # Errors
///
/// [`LatticeError::Range`] cannot occur at this fixed dimension.
pub fn e6<T: Int>() -> Result<Gram<T>, LatticeError> {
    cartan(6, &[(0, 2), (2, 3), (3, 4), (4, 5), (1, 3)])
}

/// The exceptional lattice `E_7`, as its Cartan Gram matrix.
///
/// Bourbaki labelling: a path `1–3–4–5–6–7` with node 2 attached to node 4.
///
/// # Errors
///
/// [`LatticeError::Range`] cannot occur at this fixed dimension.
pub fn e7<T: Int>() -> Result<Gram<T>, LatticeError> {
    cartan(7, &[(0, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 3)])
}

/// `D_n^+ = D_n ∪ (D_n + ½·1)`, as a scaled presentation over `sqrt(4)`.
///
/// The numerator is the Hermite basis of the doubled `D_n` generators
/// together with the all-ones glue vector. Its scaled Gram matrix is
/// integral exactly when `4 | n`; for `n ≡ 2 (mod 4)` the lattice is not
/// integral and [`ScaledBasis::gram`] reports [`LatticeError::InvalidScale`].
///
/// # Errors
///
/// [`LatticeError::Degenerate`] unless `n` is even and at least 4;
/// [`LatticeError::Range`] on a dimension that is too large or overflow.
pub fn d_n_plus<T: Int>(n: usize) -> Result<ScaledBasis<T>, LatticeError> {
    if n < 4 || !n.is_multiple_of(2) {
        return Err(LatticeError::Degenerate);
    }
    check_rank(n)?;
    let d = d_n_basis::<T>(n)?;
    let two = T::from_i8(2);
    let mut data = vec![T::ZERO; (n + 1) * n];
    for i in 0..n {
        for j in 0..n {
            data[i * n + j] = d.as_matrix().get(i, j).try_mul(two)?;
        }
    }
    for slot in &mut data[n * n..] {
        *slot = T::ONE;
    }
    let (form, _) = crate::int::hnf_form(&IntMatrix::from_rows(n + 1, n, &data)?)?;
    let numerator = Basis::from_rows(n, n, &form.as_slice()[..n * n])?;
    ScaledBasis::new(numerator, T::from_i8(4))
}

/// A real generator matrix for `E_8`, one basis vector per row.
///
/// `E_8` is the one named lattice with no integral ambient basis — half its
/// vectors have half-integer coordinates — so this is `f64` where the others
/// return [`Basis`]. Its determinant is 1 and its Gram matrix is integral and
/// even, which is the whole reason the rest of the crate works in coordinates
/// rather than in ambient space.
///
/// Consumers doing ambient geometry — shaping a constellation, generating a
/// dither, plotting — need this; consumers asking metric questions should use
/// [`e8`] and stay exact.
///
/// The rows are `2e_0`, then `e_i - e_{i-1}` for `i` in `1..7`, then the glue
/// vector `(½, …, ½)`.
#[must_use]
pub fn e8_generator() -> [[f64; 8]; 8] {
    let numerators = e8_generator_numerators();
    let mut rows = [[0.0; 8]; 8];
    for (row, values) in rows.iter_mut().zip(numerators.as_chunks::<8>().0) {
        for (slot, &value) in row.iter_mut().zip(values) {
            *slot = f64::from(value) / 2.0;
        }
    }
    rows
}

/// Twice the legacy ambient basis, shared by its real and exact presentations.
pub(crate) fn e8_generator_numerators() -> [i8; 64] {
    let mut rows = [0; 64];
    rows[0] = 4;
    for i in 1..7 {
        rows[i * 8 + i] = 2;
        rows[i * 8 + i - 1] = -2;
    }
    rows[56..].fill(1);
    rows
}

/// Numerator generator of `E_8` in the scaled presentation: twice the
/// Bourbaki simple roots, as integers.
///
/// Row `i` is twice the [`e8`] simple root labelled `i` in the Bourbaki
/// convention its Gram matrix uses: six integer difference roots, the root
/// `2(e_6 + e_7)`, and the half-integer root `(-1,-1,-1,1,1,1,1,-1)`
/// attached at the fork of the path. Dividing the rows by `2` gives the
/// simple roots themselves, and [`e8_scaled`] derives exactly the [`e8`]
/// Gram matrix from them.
pub const E8_NUMERATORS: [i8; 64] = [
    2, -2, 0, 0, 0, 0, 0, 0, -1, -1, -1, 1, 1, 1, 1, -1, 0, 2, -2, 0, 0, 0, 0, 0, 0, 0, 2, -2, 0,
    0, 0, 0, 0, 0, 0, 2, -2, 0, 0, 0, 0, 0, 0, 0, 2, -2, 0, 0, 0, 0, 0, 0, 0, 2, -2, 0, 0, 0, 0, 0,
    0, 0, 2, 2,
];

/// The `E_8` lattice as a scaled presentation: the Bourbaki simple roots
/// doubled, over `sqrt(4)`.
///
/// This is the Cartan-aligned presentation: dividing the rows of
/// [`E8_NUMERATORS`] by `2` gives the Bourbaki simple roots of [`e8`], and
/// the derived Gram matrix is exactly [`e8`]. The f64 [`e8_generator`]
/// presentation generates the same lattice; [`e8_generator_bridge`] carries
/// coordinates between the two exactly.
///
/// # Errors
///
/// [`LatticeError::Range`] cannot occur at this fixed dimension, but the
/// allocation path is shared with the checked constructors.
pub fn e8_scaled<T: Int>() -> Result<ScaledBasis<T>, LatticeError> {
    scaled_from_numerators(8, &E8_NUMERATORS, T::from_i8(4))
}

/// The exact unimodular bridge between the [`e8_generator`] f64
/// presentation and the [`e8_scaled`] numerator presentation.
///
/// Returns the integer matrix `U` with
///
/// ```text
/// U · (2 · e8_generator()) == E8_NUMERATORS
/// ```
///
/// as an identity over `T`. Each row of `U` is derived by solving for one
/// row of [`E8_NUMERATORS`] in the doubled generator rows with the exact
/// rational solver, and the identity is then verified entry by entry before
/// the matrix is returned. Because both matrices generate `2·E_8`, `U` is
/// unimodular: a point `p = Σ cᵢ rᵢ` in the old presentation has numerator
/// coordinates `d` in the new one with `Uᵀ d = c`.
///
/// # Errors
///
/// [`LatticeError::NotNested`] if the two presentations do not generate the
/// same lattice, so no unimodular bridge exists; [`LatticeError::Range`] on
/// a shape mismatch or an overflow.
pub fn e8_generator_bridge<T: Int>() -> Result<IntMatrix<T>, LatticeError> {
    let doubled_data: Vec<T> = e8_generator_numerators()
        .into_iter()
        .map(T::from_i8)
        .collect();
    let doubled = Basis::from_rows(8, 8, &doubled_data)?;

    // Each numerator row is an integer combination of the doubled old rows,
    // because both presentations generate `2·E_8`. Solve row by row with the
    // exact solver; every row is certified by reconstructing it.
    let map = doubled.coordinate_map()?;
    let numerator_data = E8_NUMERATORS.map(T::from_i8);
    let mut bridge_data = [T::ZERO; 64];
    for i in 0..8 {
        let coefficients = map
            .coordinates(&numerator_data[i * 8..(i + 1) * 8])?
            .ok_or(LatticeError::NotNested)?;
        for (j, &value) in coefficients.iter().enumerate() {
            bridge_data[i * 8 + j] = value;
        }
    }
    let bridge = IntMatrix::from_rows(8, 8, &bridge_data)?;

    // CoordinateMap verifies reconstruction; the determinant certifies that
    // inclusion is equality rather than a proper finite-index sublattice.
    if crate::int::det(&bridge)?.try_abs()? != T::ONE {
        return Err(LatticeError::NotNested);
    }
    Ok(bridge)
}

/// The 16-dimensional Barnes–Wall lattice `BW_16`.
///
/// Its Gram determinant is 256, minimal squared norm is 4, and kissing number
/// is 4320. The constructor derives the Gram matrix from the published
/// half-integral generator; none of those invariants is stored.
///
/// # Errors
///
/// The fixed generator is valid for every supported integer width. Errors are
/// reported through the shared checked construction path.
pub fn bw16<T: Int>() -> Result<Gram<T>, LatticeError> {
    bw16_scaled::<T>()?.gram()
}

/// The 24-dimensional Leech lattice `Λ_24`.
///
/// Its Gram determinant is 1, minimal squared norm is 4, and kissing number is
/// 196560. The Gram matrix is derived from a published integer numerator
/// matrix divided by `sqrt(8)`.
///
/// # Errors
///
/// The fixed generator is valid for every supported integer width. Errors are
/// reported through the shared checked construction path.
pub fn leech24<T: Int>() -> Result<Gram<T>, LatticeError> {
    leech24_scaled::<T>()?.gram()
}

/// The `BW_16` lattice as a scaled presentation: the published numerator
/// generator over `sqrt(4)`.
///
/// The numerator is [`BW16_NUMERATORS`] unchanged — the lattice is that
/// matrix divided by `2` — and [`bw16`] derives the Gram matrix from this
/// presentation, so numerator and scale are preserved exactly.
///
/// # Errors
///
/// As [`bw16`].
pub fn bw16_scaled<T: Int>() -> Result<ScaledBasis<T>, LatticeError> {
    scaled_from_numerators(16, &BW16_NUMERATORS, T::from_i8(4))
}

/// The Leech lattice `Λ_24` as a scaled presentation: the published
/// numerator generator over `sqrt(8)`.
///
/// The numerator is [`LEECH24_NUMERATORS`] unchanged — the lattice is that
/// matrix divided by `sqrt(8)` — and [`leech24`] derives the Gram matrix
/// from this presentation, so numerator and scale are preserved exactly.
///
/// # Errors
///
/// As [`leech24`].
pub fn leech24_scaled<T: Int>() -> Result<ScaledBasis<T>, LatticeError> {
    scaled_from_numerators(24, &LEECH24_NUMERATORS, T::from_i8(8))
}

/// Builds a scaled presentation from published numerator rows.
fn scaled_from_numerators<T: Int>(
    dimension: usize,
    numerators: &[i8],
    denominator_sq: T,
) -> Result<ScaledBasis<T>, LatticeError> {
    check_rank(dimension)?;
    let mut data = vec![T::ZERO; dimension * dimension];
    for (slot, &value) in data.iter_mut().zip(numerators) {
        *slot = T::from_i8(value);
    }
    let numerator = Basis::from_rows(dimension, dimension, &data)?;
    ScaledBasis::new(numerator, denominator_sq)
}

/// Published generator numerators of `BW_16`, one basis vector per row.
///
/// The lattice is this matrix divided by `2`. `bw16` derives the Gram matrix
/// from it; the ambient maximum-likelihood decoder in `lattice-engine`
/// consumes it to map basis coordinates to ambient numerators exactly.
pub const BW16_NUMERATORS: [i8; 16 * 16] = [
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 2, 0, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 2, 0, 0,
    0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2,
    0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0, 2, 0, 2,
    0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 2, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 2, 0, 2,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4,
];

/// Published generator numerators of the Leech lattice `Λ_24`, one basis
/// vector per row.
///
/// The lattice is this matrix divided by `√8`. `leech24` derives the Gram
/// matrix from it; the ambient maximum-likelihood decoder in `lattice-engine`
/// consumes it to map basis coordinates to ambient numerators exactly.
pub const LEECH24_NUMERATORS: [i8; 24 * 24] = [
    8, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    4, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 4, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    4, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0,
    0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 2, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0,
    2, 2, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0, 2, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0,
    4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 2, 0, 0, 2,
    2, 2, 0, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 2, 0, 0, 2, 2, 2, 0, 0, 2, 0, 2, 0, 0, 0, 0, 0,
    2, 0, 2, 0, 0, 0, 0, 0, 2, 2, 0, 0, 2, 0, 2, 0, 2, 0, 0, 2, 0, 0, 0, 0, 2, 0, 0, 2, 0, 0, 0, 0,
    0, 2, 2, 2, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 2, 0, 2, 0, 2, 0,
    2, 0, 2, 0, 2, 0, 2, 0, -3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1,
];

/// Builds a simply-laced Cartan matrix: 2 on the diagonal, -1 for each edge.
fn cartan<T: Int>(n: usize, edges: &[(usize, usize)]) -> Result<Gram<T>, LatticeError> {
    let two = T::ONE.try_add(T::ONE)?;
    let minus_one = T::ZERO.try_sub(T::ONE)?;
    let mut data = vec![T::ZERO; n * n];
    for i in 0..n {
        data[i * n + i] = two;
    }
    for &(i, j) in edges {
        if i >= n || j >= n || i == j {
            return Err(LatticeError::Degenerate);
        }
        data[i * n + j] = minus_one;
        data[j * n + i] = minus_one;
    }
    Gram::from_rows(n, &data)
}

/// Rejects a rank whose element counts would overflow before any allocation
/// or edge arithmetic is attempted.
fn check_rank(n: usize) -> Result<(), LatticeError> {
    if n > super::int::MAX_DIM {
        return Err(LatticeError::Range(RangeError::Dimension {
            requested: n,
            max: super::int::MAX_DIM,
        }));
    }
    Ok(())
}

/// Edges of a path on `n` nodes: `0–1–2–…–(n-1)`.
fn path_edges(n: usize) -> Vec<(usize, usize)> {
    (0..n.saturating_sub(1)).map(|i| (i, i + 1)).collect()
}

#[cfg(test)]
mod tests {
    use super::{
        a_n, a_n_basis, bw16, bw16_scaled, cartan, d_n, d_n_basis, e8, e8_generator,
        e8_generator_bridge, e8_scaled, leech24, leech24_scaled, zn, zn_basis,
    };
    use crate::basis::{Basis, Gram, ScaledBasis};
    use crate::error::LatticeError;
    use crate::int::IntMatrix;

    #[test]
    fn degenerate_parameters_are_rejected() {
        assert_eq!(zn::<i64>(0), Err(LatticeError::Degenerate));
        assert_eq!(a_n::<i64>(0), Err(LatticeError::Degenerate));
        assert_eq!(d_n::<i64>(2), Err(LatticeError::Degenerate));
        assert_eq!(d_n_basis::<i64>(2), Err(LatticeError::Degenerate));
    }

    #[test]
    fn an_oversized_dimension_is_rejected_without_allocating() {
        // `(1 << (BITS - 1)) + 1` squared overflows `usize`: before the rank
        // guard this panicked inside `vec![T::ZERO; n * n]` instead of
        // returning the documented dimension error.
        let huge = (1usize << (usize::BITS - 1)) + 1;
        // The constructors return different success types, so each rejection
        // is asserted on its own.
        for rejected in [
            zn::<i64>(huge).is_err(),
            zn_basis::<i64>(huge).is_err(),
            a_n::<i64>(huge).is_err(),
            a_n_basis::<i64>(huge).is_err(),
            d_n::<i64>(huge).is_err(),
            d_n_basis::<i64>(huge).is_err(),
        ] {
            assert!(rejected);
        }
        match zn::<i64>(huge) {
            Err(LatticeError::Range(crate::error::RangeError::Dimension { requested, .. })) => {
                assert_eq!(requested, huge);
            }
            other => panic!("expected a dimension error, got {other:?}"),
        }
    }

    #[test]
    fn ambient_bases_reproduce_the_dynkin_gram_matrices() {
        // Two independent constructions: ambient coordinates versus the Cartan
        // matrix read off the Dynkin diagram.
        for n in 1..=10 {
            assert_eq!(zn_basis::<i64>(n).unwrap().gram().unwrap(), zn(n).unwrap());
            assert_eq!(
                a_n_basis::<i64>(n).unwrap().gram().unwrap(),
                a_n(n).unwrap()
            );
        }
        for n in 3..=10 {
            assert_eq!(
                d_n_basis::<i64>(n).unwrap().gram().unwrap(),
                d_n(n).unwrap()
            );
        }
    }

    #[test]
    fn bases_have_full_rank() {
        for n in 3..=8 {
            assert_eq!(d_n_basis::<i64>(n).unwrap().rank().unwrap(), n);
            assert_eq!(a_n_basis::<i64>(n).unwrap().rank().unwrap(), n);
        }
    }

    #[test]
    fn e8_is_even_and_unimodular() {
        let g = e8::<i64>().unwrap();
        assert_eq!(g.dim(), 8);
        assert_eq!(g.det().unwrap(), 1);
        // Even: every diagonal entry is even, so every vector has even norm.
        for i in 0..8 {
            assert_eq!(g.entry(i, i) % 2, 0);
        }
        assert!(g.is_positive_definite().unwrap());
    }

    #[test]
    fn all_named_lattices_are_positive_definite() {
        for n in 1..=8 {
            assert!(zn::<i64>(n).unwrap().is_positive_definite().unwrap());
            assert!(a_n::<i64>(n).unwrap().is_positive_definite().unwrap());
        }
        for n in 3..=8 {
            assert!(d_n::<i64>(n).unwrap().is_positive_definite().unwrap());
        }
    }

    #[test]
    #[allow(clippy::as_conversions)]
    fn the_e8_generator_matrix_really_generates_e8() {
        // Two unrelated routes to the same lattice: an ambient generator
        // matrix with half-integer entries, and a Cartan matrix read off the
        // Dynkin diagram. Their Gram matrices differ (different bases), but
        // every invariant must agree -- and in dimension 8 an even unimodular
        // lattice is unique, so agreement here is conclusive.
        let rows = e8_generator();
        let mut data = [0i64; 64];
        for i in 0..8 {
            for j in 0..8 {
                let entry: f64 = (0..8).map(|k| rows[i][k] * rows[j][k]).sum();
                assert!(
                    (entry - entry.round()).abs() < 1e-12,
                    "E_8 must be an integral lattice"
                );
                #[allow(clippy::cast_possible_truncation)]
                {
                    data[i * 8 + j] = entry.round() as i64;
                }
            }
        }
        let gram = Gram::from_rows(8, &data).unwrap();
        assert_eq!(gram.det().unwrap(), 1, "unimodular");
        for i in 0..8 {
            assert_eq!(gram.entry(i, i) % 2, 0, "even");
        }
        let census = crate::shortvec::census(&gram, crate::shortvec::DEFAULT_NODE_BUDGET).unwrap();
        assert_eq!(census.min_norm_sq, Some(2));
        assert_eq!(census.kissing_number, 240);
    }

    #[test]
    fn a_one_is_the_scaled_integer_lattice() {
        assert_eq!(a_n::<i64>(1).unwrap(), Gram::from_rows(1, &[2]).unwrap());
    }
    #[test]
    fn high_dimensional_generators_recover_exact_gram_invariants() {
        let barnes_wall = bw16::<i64>().unwrap();
        assert_eq!(barnes_wall.dim(), 16);
        assert_eq!(barnes_wall.det().unwrap(), 256);

        let leech = leech24::<i64>().unwrap();
        assert_eq!(leech.dim(), 24);
        assert_eq!(leech.det().unwrap(), 1);
    }

    #[test]
    fn scaled_and_cartan_constructors_reject_invalid_internal_geometry() {
        // A scale that does not divide the numerator Gram is rejected, not
        // rounded: the scaled presentation would not be an integral lattice.
        let numerator = Basis::from_rows(1, 1, &[1i64]).unwrap();
        assert_eq!(
            ScaledBasis::new(numerator, 2).unwrap().gram(),
            Err(LatticeError::InvalidScale)
        );
        assert_eq!(cartan::<i64>(2, &[(0, 0)]), Err(LatticeError::Degenerate));
    }

    #[test]
    fn scaled_presentations_preserve_the_published_numerators_and_scale() {
        let barnes_wall = bw16_scaled::<i64>().unwrap();
        assert_eq!(barnes_wall.denominator_sq(), 4);
        let mut expected = vec![0i64; 16 * 16];
        for (slot, value) in expected.iter_mut().zip(super::BW16_NUMERATORS) {
            *slot = i64::from(value);
        }
        assert_eq!(
            barnes_wall.numerator().as_matrix(),
            &IntMatrix::from_rows(16, 16, &expected).unwrap()
        );
        assert_eq!(barnes_wall.gram().unwrap(), bw16::<i64>().unwrap());

        let leech = leech24_scaled::<i64>().unwrap();
        assert_eq!(leech.denominator_sq(), 8);
        let mut expected = vec![0i64; 24 * 24];
        for (slot, value) in expected.iter_mut().zip(super::LEECH24_NUMERATORS) {
            *slot = i64::from(value);
        }
        assert_eq!(
            leech.numerator().as_matrix(),
            &IntMatrix::from_rows(24, 24, &expected).unwrap()
        );
        assert_eq!(leech.gram().unwrap(), leech24::<i64>().unwrap());
    }

    #[test]
    fn the_e8_scaled_presentation_is_the_bourbaki_cartan_matrix() {
        // Two independent routes to the same Gram: the scaled presentation
        // derives it from the doubled Bourbaki simple roots; `e8` writes the
        // Cartan matrix from the Dynkin diagram.
        let scaled = e8_scaled::<i64>().unwrap();
        assert_eq!(scaled.denominator_sq(), 4);
        assert_eq!(scaled.gram().unwrap(), e8::<i64>().unwrap());
    }

    #[test]
    fn the_e8_generator_bridge_is_unimodular_and_exact() {
        let bridge = e8_generator_bridge::<i64>().unwrap();
        // Unimodular: |det| = 1.
        assert_eq!(bridge.det().unwrap().abs(), 1);

        // The defining congruence, recomputed here from the untouched f64
        // generator: U · (2 · e8_generator()) == E8_NUMERATORS.
        let generator = e8_generator();
        let mut doubled = vec![0i64; 64];
        for i in 0..8 {
            for j in 0..8 {
                let scaled = generator[i][j] * 2.0;
                assert!((scaled - scaled.round()).abs() < 1e-12);
                #[allow(clippy::as_conversions, clippy::cast_possible_truncation)]
                {
                    doubled[i * 8 + j] = scaled as i64;
                }
            }
        }
        let product = bridge
            .mul(&IntMatrix::from_rows(8, 8, &doubled).unwrap())
            .unwrap();
        let mut numerators = vec![0i64; 64];
        for (slot, value) in numerators.iter_mut().zip(super::E8_NUMERATORS) {
            *slot = i64::from(value);
        }
        for i in 0..8 {
            for j in 0..8 {
                assert_eq!(product.get(i, j), numerators[i * 8 + j], "({i}, {j})");
            }
        }
    }
}
