//! Nested lattice pairs `Λ_s ⊆ Λ_c`, their index, and their cosets.
//!
//! # Nesting is a matrix, not a search
//!
//! A sublattice of `Λ_c` is exactly an integral matrix `T` whose rows are its
//! generators *written in `Λ_c`'s basis*. In that representation inclusion is
//! not a property to be tested — it is a consequence of `T` being integral —
//! the index is `|det T|`, and the coset representatives fall out of the
//! Hermite normal form. Everything is exact integer arithmetic, and no ambient
//! coordinates appear.
//!
//! [`Nested::from_bases`] exists for callers who have two ambient bases and
//! want the inclusion *checked*: it solves `B_s = T · B_c` exactly, verifies
//! that `T` reconstructs the shaping basis, and reports
//! [`LatticeError::NotNested`] when it does not.
//!
//! # A note on determinants
//!
//! With `det Λ` meaning the Gram determinant, `det Λ_s = (det T)² · det Λ_c`,
//! so the index is `sqrt(det Λ_s / det Λ_c)` — the ratio of *covolumes*, not of
//! determinants. It is easy to write the unsquared version by accident; the
//! test suite checks the correct one.

use crate::basis::{Basis, Gram};
use crate::error::{LatticeError, Op, RangeError};
use crate::int::{Int, IntMatrix, hnf_form};

/// A pair `Λ_s ⊆ Λ_c` of a lattice and a finite-index sublattice.
///
/// The coding lattice `Λ_c` is the fine one and carries the code; the shaping
/// lattice `Λ_s` is the coarse sublattice and bounds the constellation. Their
/// quotient is the codebook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Nested<T: Int> {
    coding: Gram<T>,
    transform: IntMatrix<T>,
    index: T,
    radices: Vec<T>,
    hermite: IntMatrix<T>,
}

impl<T: Int> Nested<T> {
    /// Builds the pair from the coding lattice and the sublattice's generators
    /// in coding coordinates.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] if `transform` is not square or disagrees with
    /// the lattice dimension, and [`LatticeError::Singular`] if it is
    /// singular, which would make the sublattice lower-rank rather than
    /// finite-index.
    pub fn new(coding: Gram<T>, transform: IntMatrix<T>) -> Result<Self, LatticeError> {
        let n = coding.dim();
        if transform.rows() != n || transform.cols() != n {
            return Err(RangeError::Shape {
                expected: n,
                found: transform.rows(),
            }
            .into());
        }
        // The Hermite form of `T` is upper triangular with positive diagonal,
        // and the box `0 <= a_i < H_ii` is a complete set of coset
        // representatives for `Z^n / rowspan(H)`. Those diagonal entries are
        // the mixed radices an encoder counts in — and, for a square
        // full-rank form, their product is `|det T|`, the index. One
        // certificate-free elimination serves both; a zero product is exactly
        // singularity.
        let (form, _rank) = hnf_form(&transform)?;
        let mut radices = Vec::with_capacity(n);
        let mut index = T::ONE;
        for i in 0..n {
            let radix = form.get(i, i);
            index = index.try_mul(radix)?;
            radices.push(radix);
        }
        if index.is_zero() {
            return Err(LatticeError::Singular);
        }

        Ok(Self {
            coding,
            transform,
            index,
            radices,
            hermite: form,
        })
    }

    /// Builds the pair from two ambient bases, **checking** that the second is
    /// a sublattice of the first.
    ///
    /// Solves `B_s = T · B_c` row by row: every shaping generator is mapped to
    /// its integral coordinates in the coding basis through the coding basis's
    /// coordinate map, which works for a non-square coding basis — `A_n` has
    /// one — and is exact. A generator outside the coding span has no integral
    /// coordinates, and that is what rejects a non-nested pair. No Gram
    /// determinant or adjugate is ever formed, so a pair whose covolume
    /// overflows the element width is still built; the Gram matrix is computed
    /// only for the final [`new`](Nested::new).
    ///
    /// # Errors
    ///
    /// [`LatticeError::NotNested`] if some shaping generator has no integral
    /// coordinates in the coding basis, meaning it is not in the first
    /// lattice; [`LatticeError::Degenerate`] for a rank-deficient coding
    /// basis; and [`LatticeError::Range`] on a shape mismatch or an overflow.
    pub fn from_bases(coding: &Basis<T>, shaping: &Basis<T>) -> Result<Self, LatticeError> {
        if coding.ambient_dim() != shaping.ambient_dim() {
            return Err(RangeError::Shape {
                expected: coding.ambient_dim(),
                found: shaping.ambient_dim(),
            }
            .into());
        }
        if shaping.count() != coding.count() {
            return Err(RangeError::Shape {
                expected: coding.count(),
                found: shaping.count(),
            }
            .into());
        }
        // The coordinate map rejects a rank-deficient coding basis: such a
        // basis has no unique coordinate system and cannot bound a finite
        // index.
        let map = coding.coordinate_map()?;
        let n = coding.count();
        let mut transform = IntMatrix::<T>::zeros(n, n)?;
        for row in 0..shaping.count() {
            // `Some` carries the integral coordinates that reconstruct the
            // generator exactly, so every accepted row is a genuine element
            // of the coding lattice.
            let Some(coordinates) = map.coordinates(shaping.as_matrix().row(row))? else {
                return Err(LatticeError::NotNested);
            };
            for (column, &coordinate) in coordinates.iter().enumerate() {
                transform.set(row, column, coordinate);
            }
        }
        let gram = coding.gram()?;
        Self::new(gram, transform)
    }

    /// The coding lattice's Gram matrix.
    #[must_use]
    pub const fn coding(&self) -> &Gram<T> {
        &self.coding
    }

    /// The sublattice's generators in coding coordinates.
    #[must_use]
    pub const fn transform(&self) -> &IntMatrix<T> {
        &self.transform
    }

    /// The Hermite normal form of [`transform`](Nested::transform): upper
    /// triangular with a positive diagonal, related to the transform by row
    /// operations alone, so its rows generate the same shaping lattice. Its
    /// diagonal is [`radices`](Nested::radices), and it is the reduction
    /// basis [`reduce`](Nested::reduce) works over.
    #[must_use]
    pub const fn hermite_form(&self) -> &IntMatrix<T> {
        &self.hermite
    }

    /// The index `|Λ_c / Λ_s|`, which is the codebook size.
    #[must_use]
    pub const fn index(&self) -> T {
        self.index
    }

    /// The mixed radices the coset index is written in: the Hermite diagonal of
    /// the transform, whose product is [`index`](Nested::index).
    #[must_use]
    pub fn radices(&self) -> &[T] {
        &self.radices
    }

    /// The shaping lattice's Gram matrix, `T G Tᵀ`.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] on overflow.
    pub fn shaping_gram(&self) -> Result<Gram<T>, LatticeError> {
        let product = self
            .transform
            .mul(self.coding.as_matrix())?
            .mul(&self.transform.transpose()?)?;
        Gram::new(product)
    }

    /// Reduces `coordinates` to its canonical coset representative.
    ///
    /// The reduction walks the retained Hermite form's diagonal in increasing
    /// order: at step `k` it subtracts `floor(v[k] / H_kk)` times row `k`, so
    /// the result is the unique representative of the coset inside the box
    /// `0 <= reduced[k] < H_kk`, the same box the mixed radices count in.
    ///
    /// The arithmetic runs in `i128` and only the final vector is narrowed to
    /// `T`, so an `i32` or `i64` pair has companion headroom for products and
    /// cancellations wider than its own element; an overflow names the width
    /// it actually exceeded.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] with [`RangeError::Shape`] if `coordinates` is
    /// not `n` long, and with [`RangeError::Overflow`] on a width budget
    /// exceeded by an intermediate or by the final narrowing.
    pub fn reduce(&self, coordinates: &[T]) -> Result<Vec<T>, LatticeError> {
        let n = self.radices.len();
        if coordinates.len() != n {
            return Err(RangeError::Shape {
                expected: n,
                found: coordinates.len(),
            }
            .into());
        }
        let mut reduced = vec![T::ZERO; n];
        self.reduce_into(coordinates, &mut reduced)?;
        Ok(reduced)
    }

    /// Reduces `coordinates` to its canonical coset representative into
    /// caller-owned `out`.
    ///
    /// Uses a fixed stack workspace for dimensions up to 64 so steady-state
    /// calls perform zero heap allocations; larger dimensions use a temporary
    /// heap workspace. Validation precedes mutation: a shape error or an
    /// arithmetic overflow leaves `out` unchanged.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] with [`RangeError::Shape`] if `coordinates` or
    /// `out` does not have length `n`, and with [`RangeError::Overflow`] on a
    /// width budget exceeded by an intermediate or by the final narrowing.
    pub fn reduce_into(&self, coordinates: &[T], out: &mut [T]) -> Result<(), LatticeError> {
        let n = self.radices.len();
        if coordinates.len() != n {
            return Err(RangeError::Shape {
                expected: n,
                found: coordinates.len(),
            }
            .into());
        }
        if out.len() != n {
            return Err(RangeError::Shape {
                expected: n,
                found: out.len(),
            }
            .into());
        }
        self.with_reduced_work(coordinates, |work| {
            // Verify every narrowing before mutating `out` so an overflow
            // leaves caller storage untouched.
            for &value in work {
                let _ = T::narrow(value)?;
            }
            for (slot, &value) in out.iter_mut().zip(work.iter()) {
                *slot = T::narrow(value)?;
            }
            Ok(())
        })
    }

    /// Runs `f` on the reduced `i128` coordinate vector, using stack storage
    /// for dimensions up to 64 to avoid heap allocation in the common case.
    fn with_reduced_work<R>(
        &self,
        coordinates: &[T],
        f: impl FnOnce(&[i128]) -> Result<R, LatticeError>,
    ) -> Result<R, LatticeError> {
        const STACK_DIM: usize = 64;
        let n = self.radices.len();
        if coordinates.len() != n {
            return Err(RangeError::Shape {
                expected: n,
                found: coordinates.len(),
            }
            .into());
        }
        if n <= STACK_DIM {
            let mut stack = [0i128; STACK_DIM];
            let work = &mut stack[..n];
            for (slot, &coordinate) in work.iter_mut().zip(coordinates) {
                *slot = coordinate.widen();
            }
            self.reduce_work_in_place(work)?;
            f(work)
        } else {
            let mut work: Vec<i128> = Vec::with_capacity(n);
            for &coordinate in coordinates {
                work.push(coordinate.widen());
            }
            self.reduce_work_in_place(&mut work)?;
            f(&work)
        }
    }

    fn reduce_work_in_place(&self, work: &mut [i128]) -> Result<(), LatticeError> {
        let n = self.radices.len();
        for k in 0..n {
            // Every pivot is positive: the Hermite form sign-normalizes its
            // pivots, and a zero pivot would have rejected the pair as
            // degenerate at construction.
            let pivot = self.hermite.get(k, k).widen();
            let (quotient, remainder) =
                if let (Ok(w64), Ok(p64)) = (i64::try_from(work[k]), i64::try_from(pivot)) {
                    (
                        i128::from(w64.try_div_floor(p64)?),
                        i128::from(w64.rem_euclid(p64)),
                    )
                } else {
                    (work[k].try_div_floor(pivot)?, work[k].rem_euclid(pivot))
                };
            if quotient.is_zero() {
                continue;
            }
            work[k] = remainder;
            for (column, value) in work.iter_mut().enumerate().skip(k + 1) {
                let entry = self.hermite.get(k, column).widen();
                if entry.is_zero() {
                    continue;
                }
                *value = value.try_sub(quotient.try_mul(entry)?)?;
            }
        }
        Ok(())
    }

    /// Whether `coordinates` lie in the shaping lattice.
    ///
    /// A vector is in `Λ_s` exactly when its canonical coset representative is
    /// zero, so this is [`reduce`](Nested::reduce) tested for vanishing, in
    /// coding coordinates.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] if `coordinates` is not `n` long or an
    /// intermediate exceeds a width budget.
    pub fn contains(&self, coordinates: &[T]) -> Result<bool, LatticeError> {
        self.with_reduced_work(coordinates, |work| {
            for &value in work {
                let _ = T::narrow(value)?;
            }
            Ok(work.iter().all(|&value| value == 0))
        })
    }

    /// The index of the coset containing `coordinates`.
    ///
    /// The reduced coordinates are the mixed-radix digits of the coset, least
    /// significant first, so this is the exact inverse of the digit layout
    /// [`coset_representative`](Nested::coset_representative) writes, widened
    /// to `u128` so a codebook wider than any single element type can still be
    /// indexed. The result is always below [`index`](Nested::index).
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] if `coordinates` is not `n` long or an
    /// intermediate exceeds a width budget.
    pub fn coset_index(&self, coordinates: &[T]) -> Result<u128, LatticeError> {
        self.with_reduced_work(coordinates, |work| {
            // Horner from the most significant digit: the value is
            // `sum_k digit_k * prod_{j < k} radix_j`, accumulated in checked
            // `u128`.
            let mut value: u128 = 0;
            for k in (0..self.radices.len()).rev() {
                let narrowed = T::narrow(work[k])?;
                let digit = u128::try_from(narrowed.widen()).map_err(|_| RangeError::Overflow {
                    op: Op::Mul,
                    width_bits: u128::BITS,
                })?;
                let radix =
                    u128::try_from(self.radices[k].widen()).map_err(|_| RangeError::Overflow {
                        op: Op::Mul,
                        width_bits: u128::BITS,
                    })?;
                value = value.checked_mul(radix).ok_or(RangeError::Overflow {
                    op: Op::Mul,
                    width_bits: u128::BITS,
                })?;
                value = value.checked_add(digit).ok_or(RangeError::Overflow {
                    op: Op::Add,
                    width_bits: u128::BITS,
                })?;
            }
            Ok(value)
        })
    }

    /// Writes the `which`-th coset representative for a `u128` index, in
    /// coding coordinates.
    ///
    /// Representatives are enumerated in mixed radix over
    /// [`radices`](Nested::radices), so this is a constant-time map from a
    /// message index to a codeword and never enumerates the codebook. The
    /// `u64` API [`coset_representative`](Nested::coset_representative)
    /// delegates here, for codebooks whose index exceeds `u64`.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] if `which` is at least the index, or if `out`
    /// is the wrong length. A rejected call leaves `out` exactly as the caller
    /// left it.
    pub fn coset_representative_u128(
        &self,
        which: u128,
        out: &mut [T],
    ) -> Result<(), LatticeError> {
        let n = self.radices.len();
        if out.len() != n {
            return Err(RangeError::Shape {
                expected: n,
                found: out.len(),
            }
            .into());
        }
        // First pass: prove the index is in range before anything is written,
        // so a rejected call leaves `out` exactly as the caller left it.
        let mut remaining = which;
        for &radix in &self.radices {
            remaining = mixed_radix_digit(radix, remaining)?.1;
        }
        if remaining != 0 {
            return Err(RangeError::Dimension {
                requested: usize::try_from(which).unwrap_or(usize::MAX),
                max: usize::try_from(self.index.widen()).unwrap_or(usize::MAX),
            }
            .into());
        }
        // Second pass: write the digits.
        let mut remaining = which;
        for (slot, &radix) in out.iter_mut().zip(&self.radices) {
            let (digit, next) = mixed_radix_digit(radix, remaining)?;
            *slot = digit;
            remaining = next;
        }
        Ok(())
    }

    /// Writes the `which`-th coset representative, in coding coordinates.
    ///
    /// Representatives are enumerated in mixed radix over
    /// [`radices`](Nested::radices), so this is a constant-time map from a
    /// message index to a codeword and never enumerates the codebook.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] if `which` is at least the index, or if `out`
    /// is the wrong length.
    pub fn coset_representative(&self, which: u64, out: &mut [T]) -> Result<(), LatticeError> {
        self.coset_representative_u128(u128::from(which), out)
    }

    /// Every coset representative, in coding coordinates.
    ///
    /// Allocates the whole codebook; prefer
    /// [`coset_representative`](Nested::coset_representative) in an encoder.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] if the index does not fit in memory.
    pub fn coset_representatives(&self) -> Result<Vec<Vec<T>>, LatticeError> {
        let count = u64::try_from(self.index.widen()).map_err(|_| RangeError::Overflow {
            op: crate::error::Op::Mul,
            width_bits: 64,
        })?;
        let n = self.radices.len();
        let too_large = || RangeError::Overflow {
            op: crate::error::Op::Mul,
            width_bits: usize::BITS,
        };
        let mut all = Vec::new();
        let mut buffer = Vec::new();
        // Every allocation below is fallible and maps to the same range
        // error: the outer reservation, the scratch buffer, and each
        // representative row. A codebook that cannot fit in memory is the
        // documented error, never an aborting allocation, and a reserved
        // `Vec` never reallocates while it fills within its reservation.
        all.try_reserve(usize::try_from(count).map_err(|_| too_large())?)
            .map_err(|_| too_large())?;
        buffer.try_reserve(n).map_err(|_| too_large())?;
        buffer.resize(n, T::ZERO);
        for which in 0..count {
            self.coset_representative(which, &mut buffer)?;
            let mut row = Vec::new();
            row.try_reserve(n).map_err(|_| too_large())?;
            row.extend_from_slice(&buffer);
            all.push(row);
        }
        Ok(all)
    }
}

/// One mixed-radix digit of an index: `(digit, remaining / radix)`.
///
/// The remainder is a `u128`, so a radix wider than `u64` is reached by a wide
/// index directly rather than through a `u64` intermediate. The digit is
/// nonnegative and strictly below `radix`, so narrowing it into `T` cannot
/// lose information.
fn mixed_radix_digit<T: Int>(radix: T, remaining: u128) -> Result<(T, u128), RangeError> {
    // A radix is a positive Hermite diagonal, hence nonnegative and narrower
    // than `u128`; the conversion cannot fail on a well-formed pair.
    let modulus = u128::try_from(radix.widen()).map_err(|_| RangeError::Overflow {
        op: Op::Mul,
        width_bits: u128::BITS,
    })?;
    let digit = remaining % modulus;
    let as_i128 = i128::try_from(digit).map_err(|_| RangeError::Overflow {
        op: Op::Mul,
        width_bits: u128::BITS,
    })?;
    Ok((T::narrow(as_i128)?, remaining / modulus))
}

#[cfg(test)]
mod tests {
    use super::Nested;
    use crate::basis::Basis;
    use crate::basis::Gram;
    use crate::error::{LatticeError, RangeError};
    use crate::int::IntMatrix;
    use crate::named::{d_n_basis, e8, zn, zn_basis};

    fn scaled_transform(n: usize, factor: i64) -> IntMatrix<i64> {
        let mut m = IntMatrix::<i64>::zeros(n, n).unwrap();
        for i in 0..n {
            m.set(i, i, factor);
        }
        m
    }

    #[test]
    fn a_self_similar_pair_has_index_equal_to_the_scaling_power() {
        for n in 1..=6 {
            for factor in 2..=4i64 {
                let pair = Nested::new(zn(n).unwrap(), scaled_transform(n, factor)).unwrap();
                assert_eq!(pair.index(), factor.pow(u32::try_from(n).unwrap()));
                assert_eq!(pair.radices(), vec![factor; n]);
            }
        }
    }

    #[test]
    fn the_index_is_the_ratio_of_covolumes_not_determinants() {
        // det(Gram_s) = (det T)^2 * det(Gram_c), so the index is the square
        // root of the determinant ratio. Writing it unsquared is the easy
        // mistake, and this is what catches it.
        let pair = Nested::new(e8().unwrap(), scaled_transform(8, 3)).unwrap();
        let coding = pair.coding().det().unwrap();
        let shaping = pair.shaping_gram().unwrap().det().unwrap();
        let ratio = shaping / coding;
        assert_eq!(pair.index() * pair.index(), ratio);
        assert_eq!(pair.index(), 3i64.pow(8));
    }

    #[test]
    fn coset_representatives_are_distinct_and_exactly_index_many() {
        let pair = Nested::new(zn(3).unwrap(), scaled_transform(3, 3)).unwrap();
        let reps = pair.coset_representatives().unwrap();
        assert_eq!(reps.len(), 27);
        let mut sorted = reps.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted.len(), 27, "representatives collide");
        for r in &reps {
            assert!(r.iter().all(|&c| (0..3).contains(&c)));
        }
    }

    #[test]
    fn a_singular_transform_is_not_a_finite_index_sublattice() {
        let mut t = IntMatrix::<i64>::zeros(2, 2).unwrap();
        t.set(0, 0, 1);
        t.set(1, 0, 2);
        assert_eq!(Nested::new(zn(2).unwrap(), t), Err(LatticeError::Singular));
    }

    #[test]
    fn inclusion_is_checked_when_building_from_bases() {
        // D_n sits inside Z^n with index 2.
        let coding = zn_basis::<i64>(4).unwrap();
        let shaping = d_n_basis::<i64>(4).unwrap();
        let pair = Nested::from_bases(&coding, &shaping).unwrap();
        assert_eq!(pair.index(), 2);

        // The reverse is not an inclusion: Z^4 is not inside D_4.
        assert_eq!(
            Nested::from_bases(&shaping, &coding),
            Err(LatticeError::NotNested)
        );
    }

    #[test]
    fn shape_mismatches_are_rejected() {
        let t = IntMatrix::<i64>::zeros(2, 2).unwrap();
        assert!(Nested::new(zn(3).unwrap(), t).is_err());
        let pair = Nested::new(zn(2).unwrap(), scaled_transform(2, 2)).unwrap();
        let mut out = [0i64; 3];
        assert!(pair.coset_representative(0, &mut out).is_err());
    }

    #[test]
    fn an_out_of_range_message_is_rejected() {
        let pair = Nested::new(zn(2).unwrap(), scaled_transform(2, 2)).unwrap();
        let mut out = [0i64; 2];
        assert!(pair.coset_representative(3, &mut out).is_ok());
        assert!(pair.coset_representative(4, &mut out).is_err());
    }

    #[test]
    fn a_non_diagonal_sublattice_still_works() {
        // Generators (1, 2) and (0, 5): index 5, and the Hermite radices are
        // (1, 5) rather than the naive (1, 2)-ish reading of the rows.
        let t = IntMatrix::<i64>::from_rows(2, 2, &[1, 2, 0, 5]).unwrap();
        let pair = Nested::new(zn(2).unwrap(), t).unwrap();
        assert_eq!(pair.index(), 5);
        let reps = pair.coset_representatives().unwrap();
        assert_eq!(reps.len(), 5);
        // T Tᵀ with T = [[1,2],[0,5]], and its determinant is the index squared.
        let shaping = pair.shaping_gram().unwrap();
        assert_eq!(Gram::from_rows(2, &[5, 10, 10, 25]).unwrap(), shaping);
        assert_eq!(shaping.det().unwrap(), 25);
    }

    #[test]
    fn a_shaping_vector_outside_the_coding_span_is_rejected() {
        // The coding basis spans only the first coordinate, while the shaping
        // generator has a second component outside that span. Its projection
        // is integral, so before the reconstruction check this pair was
        // accepted with index 1.
        let coding = Basis::<i64>::from_rows(1, 2, &[1, 0]).unwrap();
        let shaping = Basis::<i64>::from_rows(1, 2, &[1, 1]).unwrap();
        assert_eq!(
            Nested::from_bases(&coding, &shaping),
            Err(LatticeError::NotNested)
        );
    }

    #[test]
    fn a_rejected_coset_index_leaves_the_output_untouched() {
        let pair = Nested::new(zn(2).unwrap(), scaled_transform(2, 2)).unwrap();
        let mut out = [7i64; 2];
        assert!(pair.coset_representative(4, &mut out).is_err());
        assert_eq!(out, [7, 7]);
    }

    #[test]
    fn wide_radices_reach_small_indices_exactly() {
        // A radix wider than `u64` used to overflow the radix conversion even
        // for indices that never touch it.
        let transform = IntMatrix::<i128>::from_rows(2, 2, &[2, 0, 0, 1i128 << 65]).unwrap();
        let pair = Nested::new(zn(2).unwrap(), transform).unwrap();
        let mut out = [0i128; 2];
        pair.coset_representative(1, &mut out).unwrap();
        assert_eq!(out, [1, 0]);
        pair.coset_representative(2, &mut out).unwrap();
        assert_eq!(out, [0, 1]);
    }

    #[test]
    fn the_u64_index_boundary_decomposes_exactly() {
        // index = 4 · 2^62 = 2^64: every `u64` index is in range, and the
        // boundary value itself splits into full digits.
        let transform = IntMatrix::<i128>::from_rows(2, 2, &[4, 0, 0, 1i128 << 62]).unwrap();
        let pair = Nested::new(zn(2).unwrap(), transform).unwrap();
        let mut out = [0i128; 2];
        pair.coset_representative(u64::MAX, &mut out).unwrap();
        assert_eq!(out, [3, (1i128 << 62) - 1]);
    }

    #[test]
    fn an_unrepresentable_codebook_is_an_error_not_an_abort() {
        let transform = IntMatrix::<i128>::from_rows(1, 1, &[1i128 << 63]).unwrap();
        let pair = Nested::new(zn(1).unwrap(), transform).unwrap();
        assert!(matches!(
            pair.coset_representatives(),
            Err(LatticeError::Range(_))
        ));
    }

    #[test]
    fn a_scaled_identity_pair_is_built_without_touching_a_determinant() {
        // 2^16 * I_2 over `i64`: the coding Gram determinant is 2^64, wider
        // than the element, so any path that forms a determinant first fails.
        // Solving row by row through the coordinate map never squares the
        // covolume, and the identical bases solve to the identity transform.
        let coding = Basis::<i64>::from_rows(2, 2, &[1i64 << 16, 0, 0, 1 << 16]).unwrap();
        let pair = Nested::from_bases(&coding, &coding).unwrap();
        assert_eq!(pair.index(), 1);
        assert_eq!(pair.radices(), vec![1, 1]);
        assert_eq!(pair.transform(), &IntMatrix::<i64>::identity(2).unwrap());
        assert_eq!(pair.hermite_form(), &IntMatrix::<i64>::identity(2).unwrap());
    }

    #[test]
    fn a_sheared_hermite_reduces_off_diagonal_and_negative_coordinates() {
        // Generators (1, 2) and (0, 5) are already in Hermite form, so the
        // retained form keeps the off-diagonal 2: this reduction is genuinely
        // sheared, and a diagonal-only transform would answer differently.
        let transform = IntMatrix::<i64>::from_rows(2, 2, &[1, 2, 0, 5]).unwrap();
        let pair = Nested::new(zn(2).unwrap(), transform).unwrap();
        assert_eq!(pair.hermite_form().as_slice(), &[1, 2, 0, 5]);

        // Floor reduction, not truncation: negative coordinates reduce up
        // into the canonical box.
        assert_eq!(pair.reduce(&[-2, 1]).unwrap(), vec![0, 0]);
        assert_eq!(pair.reduce(&[1, -3]).unwrap(), vec![0, 0]);
        assert_eq!(pair.reduce(&[3, 4]).unwrap(), vec![0, 3]);

        // The canonical box holds: digit zero is free, digit one lives in
        // `[0, 5)`.
        let reduced = pair.reduce(&[-7, 11]).unwrap();
        assert_eq!(reduced[0], 0);
        assert!((0..5).contains(&reduced[1]));

        // Reducing a representative changes nothing.
        assert_eq!(pair.reduce(&reduced).unwrap(), reduced);

        // Membership is vanishing of the reduction.
        assert!(pair.contains(&[1, 2]).unwrap());
        assert!(pair.contains(&[0, 5]).unwrap());
        assert!(pair.contains(&[-2, 1]).unwrap());
        assert!(!pair.contains(&[3, 4]).unwrap());

        // The coset index agrees with the representative digits.
        assert_eq!(pair.coset_index(&[3, 4]).unwrap(), 3);
        assert_eq!(pair.coset_index(&[-2, 1]).unwrap(), 0);
    }

    #[test]
    fn the_quotient_is_invariant_under_adding_shaping_vectors() {
        // Λ_s rows in coding coordinates: (1, 2) and (0, 5). Adding any
        // integral combination of them must not move the coset.
        let transform = IntMatrix::<i64>::from_rows(2, 2, &[1, 2, 0, 5]).unwrap();
        let pair = Nested::new(zn(2).unwrap(), transform).unwrap();
        let base = pair.reduce(&[3, 4]).unwrap();
        let base_index = pair.coset_index(&[3, 4]).unwrap();
        assert_eq!(base, vec![0, 3]);
        assert_eq!(base_index, 3);
        for a in -2..=3i64 {
            for b in -2..=3i64 {
                let shifted = [3 + a, 4 + 2 * a + 5 * b];
                assert_eq!(
                    pair.reduce(&shifted).unwrap(),
                    base,
                    "shift ({a}, {b}) moved the coset"
                );
                assert_eq!(pair.coset_index(&shifted).unwrap(), base_index);
                assert_eq!(
                    pair.contains(&shifted).unwrap(),
                    pair.contains(&[3, 4]).unwrap()
                );
            }
        }
    }

    #[test]
    fn small_indices_roundtrip_exhaustively_through_both_apis() {
        // Every index of a small codebook maps to a distinct representative
        // and back, through both the `u64` and the `u128` API, in two element
        // widths.
        let pair = Nested::new(zn(2).unwrap(), scaled_transform(2, 3)).unwrap();
        for which in 0..9u128 {
            let mut wide = [0i64; 2];
            let mut narrow_api = [0i64; 2];
            pair.coset_representative_u128(which, &mut wide).unwrap();
            pair.coset_representative(u64::try_from(which).unwrap(), &mut narrow_api)
                .unwrap();
            assert_eq!(wide, narrow_api, "the u64 API diverges from the u128 one");
            assert_eq!(pair.coset_index(&wide).unwrap(), which);
            assert!(wide.iter().all(|&digit| (0..3).contains(&digit)));
        }
        // Narrow radices in `i32`: index 6, exhaustive over the small width.
        let transform = IntMatrix::<i32>::from_rows(2, 2, &[2, 0, 0, 3]).unwrap();
        let pair = Nested::new(zn(2).unwrap(), transform).unwrap();
        for which in 0..6u128 {
            let mut out = [0i32; 2];
            pair.coset_representative_u128(which, &mut out).unwrap();
            assert_eq!(pair.coset_index(&out).unwrap(), which);
            assert!(out.iter().all(|&digit| digit >= 0));
        }
    }

    #[test]
    fn a_u128_index_beyond_u64_roundtrips_in_i128() {
        // Radices (2^40, 2^40): index 2^80, wider than `u64`, in the widest
        // element type.
        let radix = 1i128 << 40;
        let transform = IntMatrix::<i128>::from_rows(2, 2, &[radix, 0, 0, radix]).unwrap();
        let pair = Nested::new(zn(2).unwrap(), transform).unwrap();
        assert_eq!(pair.index(), radix * radix);
        assert!(pair.index() > i128::from(u64::MAX));
        for which in [
            0u128,
            1,
            (1u128 << 40) - 1,
            1u128 << 40,
            (1u128 << 40) + 1,
            u128::from(u64::MAX),
            u128::from(u64::MAX) + 1,
            (1u128 << 80) - 1,
        ] {
            let mut out = [0i128; 2];
            pair.coset_representative_u128(which, &mut out).unwrap();
            assert_eq!(pair.coset_index(&out).unwrap(), which);
            assert!(out.iter().all(|&digit| digit >= 0 && digit < radix));
        }
        // One past the index is still rejected, with the output untouched.
        let mut out = [0i128; 2];
        let rejected = pair.coset_representative_u128(1u128 << 80, &mut out);
        assert!(rejected.is_err());
        assert_eq!(out, [0, 0]);
    }

    #[test]
    fn reduction_cancellation_has_companion_headroom() {
        // The Hermite form keeps the off-diagonal `2^40 - 1` above the pivot
        // `2^40`. The product `2^24 * (2^40 - 1)` passes through `i128` and
        // comes back into the `i64` box: an element-width reduction would have
        // rejected this as an overflow, but the canonical representative is
        // perfectly representable.
        let radix = 1i64 << 40;
        let transform =
            IntMatrix::<i64>::from_rows(3, 3, &[1, radix - 1, 0, 0, radix, 0, 0, 0, 1]).unwrap();
        let pair = Nested::new(zn(3).unwrap(), transform).unwrap();
        assert_eq!(
            pair.hermite_form().as_slice(),
            &[1, radix - 1, 0, 0, radix, 0, 0, 0, 1]
        );
        let coordinates = [1i64 << 24, 0, 0];
        assert_eq!(pair.reduce(&coordinates).unwrap(), vec![0, 1 << 24, 0]);
        // The same reduction indexes the coset: the intermediate left the
        // `i64` range and came back.
        assert!(!pair.contains(&coordinates).unwrap());
        assert_eq!(pair.coset_index(&coordinates).unwrap(), 1u128 << 24);
    }

    #[test]
    fn reduce_reports_the_width_it_actually_exceeded() {
        // The already-reduced Hermite form [[1, 2, 0], [0, 3, 0], [0, 0, 1]]
        // keeps the off-diagonal 2. An `i128` input at the type maximum drives
        // the quotient into a product wider than the companion width, and the
        // error names 128 rather than any element width.
        let transform = IntMatrix::<i128>::from_rows(3, 3, &[1, 2, 0, 0, 3, 0, 0, 0, 1]).unwrap();
        let pair = Nested::new(zn(3).unwrap(), transform).unwrap();
        let mut coordinates = vec![0i128; 3];
        coordinates[0] = i128::MAX;
        let error = pair
            .reduce(&coordinates)
            .expect_err("the companion width must overflow");
        let LatticeError::Range(RangeError::Overflow { width_bits, .. }) = error else {
            panic!("expected a 128-bit overflow, got {error:?}");
        };
        assert_eq!(width_bits, 128);
    }

    #[test]
    fn the_quotient_apis_validate_shape_and_preserve_rejected_outputs() {
        let pair = Nested::new(zn(2).unwrap(), scaled_transform(2, 2)).unwrap();
        // Wrong-length coordinates are a shape error, never a panic.
        assert!(matches!(
            pair.reduce(&[0, 0, 0]),
            Err(LatticeError::Range(_))
        ));
        assert!(matches!(pair.contains(&[0]), Err(LatticeError::Range(_))));
        assert!(matches!(
            pair.coset_index(&[0, 0, 0]),
            Err(LatticeError::Range(_))
        ));
        // A wide index at or beyond the codebook size is rejected with the
        // output untouched, and the delegating `u64` API keeps the behavior.
        let mut out = [7i64; 2];
        assert!(pair.coset_representative_u128(4, &mut out).is_err());
        let rejected = pair.coset_representative_u128(u128::MAX, &mut out);
        assert!(rejected.is_err());
        assert!(pair.coset_representative(4, &mut out).is_err());
        assert_eq!(out, [7, 7]);
    }

    #[test]
    fn reduce_into_matches_reduce_and_is_transactional() {
        let transform = IntMatrix::<i64>::from_rows(2, 2, &[1, 2, 0, 5]).unwrap();
        let pair = Nested::new(zn(2).unwrap(), transform).unwrap();
        let mut out = [99i64; 2];
        assert!(pair.reduce_into(&[1, 2, 3], &mut out).is_err());
        assert_eq!(out, [99, 99]);
        let mut bad_out = [88i64; 3];
        assert!(pair.reduce_into(&[3, 4], &mut bad_out).is_err());
        assert_eq!(bad_out, [88, 88, 88]);
        for coords in [[3, 4], [-2, 1], [-7, 11], [0, 0]] {
            pair.reduce_into(&coords, &mut out).unwrap();
            assert_eq!(out.as_slice(), pair.reduce(&coords).unwrap().as_slice());
        }

        // Overflow leaves `out` untouched.
        let wide_t = IntMatrix::<i128>::from_rows(3, 3, &[1, 2, 0, 0, 3, 0, 0, 0, 1]).unwrap();
        let wide = Nested::new(zn(3).unwrap(), wide_t).unwrap();
        let mut wide_out = [42i128; 3];
        assert!(wide.reduce_into(&[i128::MAX, 0, 0], &mut wide_out).is_err());
        assert_eq!(wide_out, [42, 42, 42]);

        // Dimension above the stack buffer (64) uses the heap workspace cleanly.
        let big = 65usize;
        let mut big_t = IntMatrix::<i128>::zeros(big, big).unwrap();
        for i in 0..big {
            big_t.set(i, i, 3);
        }
        let big_pair = Nested::new(zn::<i128>(big).unwrap(), big_t).unwrap();
        let mut big_in = vec![0i128; big];
        for (i, slot) in big_in.iter_mut().enumerate() {
            *slot = i128::try_from(i).unwrap() - 30;
        }
        let mut big_out = vec![0i128; big];
        big_pair.reduce_into(&big_in, &mut big_out).unwrap();
        assert_eq!(big_out, big_pair.reduce(&big_in).unwrap());
    }
}
