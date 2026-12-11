//! Exact rational elimination and the reusable coordinate maps built on it.
//!
//! # Why eliminate on the basis, not on the Gram matrix
//!
//! The classical route from a basis `B` to a coordinate map goes through the
//! Gram matrix `B Bᵀ`: solve with `adj(G)` over `det(G)`. That squares the
//! covolume before any arithmetic happens — a basis with entries near the
//! element width overflows in the Gram product alone — and it drags in the
//! adjugate, whose cofactor growth is worse still. This module instead runs
//! rational Gauss–Jordan elimination on `B` itself, tracking the row
//! operations against an identity block. The tracked block *is* the left
//! inverse once the reduction completes, so preparation costs one elimination
//! and every query afterwards is a rational matrix–vector product with an
//! exact reconstruction check against the stored original basis.
//!
//! Fractions are reduced after each operation and common factors cancel
//! before products form. Remaining intermediates are checked; cancellation
//! does not guarantee that every representable answer fits the working width.

use super::Basis;
use crate::error::{LatticeError, Op, RangeError};
use crate::int::{Int, IntMatrix, gcd};

/// A fraction `num / den` held in lowest terms with a positive denominator.
///
/// The invariants — `den > 0` and `gcd(|num|, den) = 1` — are established by
/// every constructor and preserved by every operation. Each operation
/// cancels by the greatest common divisor before it multiplies or adds, so
/// intermediates stay near the size of the result instead of growing with the
/// depth of the elimination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Rat<T: Int> {
    num: T,
    den: T,
}

impl<T: Int> Rat<T> {
    /// The zero fraction.
    fn zero() -> Self {
        Self {
            num: T::ZERO,
            den: T::ONE,
        }
    }

    /// The integer `value` as a fraction.
    fn from_int(value: T) -> Self {
        Self {
            num: value,
            den: T::ONE,
        }
    }

    /// Cancels to lowest terms and moves any sign into the numerator.
    fn normalize(&mut self) -> Result<(), RangeError> {
        if self.num.is_zero() {
            self.num = T::ZERO;
            self.den = T::ONE;
            return Ok(());
        }
        if self.den.is_negative() {
            self.num = self.num.try_neg()?;
            self.den = self.den.try_neg()?;
        }
        // The denominator is positive, so the gcd is positive and divides it;
        // both quotients are exact.
        let divisor = T::narrow(magnitude_gcd(self.num.widen(), self.den.widen())?)?;
        self.num = self.num.try_div_exact(divisor)?;
        self.den = self.den.try_div_exact(divisor)?;
        Ok(())
    }

    /// `self + other`, cancelling before the new denominator forms.
    fn add(self, other: Self) -> Result<Self, RangeError> {
        self.combine(other, false)
    }

    /// `self - other`, without negating a possibly minimum numerator.
    fn sub(self, other: Self) -> Result<Self, RangeError> {
        self.combine(other, true)
    }

    fn combine(self, other: Self, subtract: bool) -> Result<Self, RangeError> {
        let shared = gcd(self.den, other.den)?;
        let left_den = self.den.try_div_exact(shared)?;
        let right_den = other.den.try_div_exact(shared)?;
        let left = self.num.widen().try_mul(right_den.widen())?;
        let right = other.num.widen().try_mul(left_den.widen())?;
        let numerator = if subtract {
            left.try_sub(right)?
        } else {
            left.try_add(right)?
        };
        let divisor = magnitude_gcd(numerator, shared.widen())?;
        Ok(Self {
            num: T::narrow(numerator.try_div_exact(divisor)?)?,
            den: left_den.try_mul(other.den.try_div_exact(T::narrow(divisor)?)?)?,
        })
    }

    /// `self * other`, cancelling across the fraction bars first.
    ///
    /// With both operands in lowest terms, the cross-cancellation leaves the
    /// product already reduced; the final normalisation only settles the
    /// zero numerator, whose denominator must be one.
    fn mul(self, other: Self) -> Result<Self, RangeError> {
        if self.is_zero() || other.is_zero() {
            return Ok(Self::zero());
        }
        let cross_a = T::narrow(magnitude_gcd(self.num.widen(), other.den.widen())?)?;
        let cross_b = T::narrow(magnitude_gcd(other.num.widen(), self.den.widen())?)?;
        let left_num = self.num.try_div_exact(cross_a)?;
        let right_den = other.den.try_div_exact(cross_a)?;
        let right_num = other.num.try_div_exact(cross_b)?;
        let left_den = self.den.try_div_exact(cross_b)?;
        let mut out = Self {
            num: left_num.try_mul(right_num)?,
            den: left_den.try_mul(right_den)?,
        };
        out.normalize()?;
        Ok(out)
    }

    /// `self / other`.
    fn div(self, other: Self) -> Result<Self, RangeError> {
        if other.num.is_zero() {
            return Err(RangeError::Overflow {
                op: Op::Div,
                width_bits: T::WIDTH_BITS,
            });
        }
        // 1 / (n/d) = d/n, normalised so the denominator stays positive.
        let mut reciprocal = Self {
            num: other.den,
            den: other.num,
        };
        reciprocal.normalize()?;
        self.mul(reciprocal)
    }

    /// `true` when the fraction is zero.
    fn is_zero(&self) -> bool {
        self.num.is_zero()
    }

    /// The value as an integer, when the denominator is one.
    fn to_int(self) -> Option<T> {
        if self.den == T::ONE {
            Some(self.num)
        } else {
            None
        }
    }
}

/// The positive denominator bounds the unsigned gcd, including MIN numerators.
fn magnitude_gcd(numerator: i128, denominator: i128) -> Result<i128, RangeError> {
    let mut left = numerator.unsigned_abs();
    let mut right = denominator.unsigned_abs();
    while right != 0 {
        (left, right) = (right, left % right);
    }
    i128::try_from(left).map_err(|_| RangeError::Overflow {
        op: Op::Div,
        width_bits: 128,
    })
}

/// The outcome of a full-row-rank rational reduction.
struct Reduced<T: Int> {
    /// The pivot column of every row, in row order.
    pivots: Vec<usize>,
    /// The tracked row transformation, row-major: `U` with `U · m` in
    /// reduced row echelon form.
    transform: Vec<Vec<Rat<T>>>,
}

/// Rational Gauss–Jordan elimination of `m` with the row transformation
/// tracked against an identity block.
///
/// Reduces `[m | I]` to `[R | U]` with `U · m = R`, the reduced row echelon
/// form of `m`, over fractions cancelled to lowest terms after every
/// operation. `Ok(None)` marks a rank-deficient `m`, for which no left
/// inverse exists; a full-row-rank `m` yields one pivot per row.
fn eliminate<T: Int>(m: &IntMatrix<T>) -> Result<Option<Reduced<T>>, RangeError> {
    let rows = m.rows();
    let cols = m.cols();
    let width = cols + rows;
    let mut work: Vec<Vec<Rat<T>>> = Vec::with_capacity(rows);
    for i in 0..rows {
        let mut row = Vec::with_capacity(width);
        for j in 0..cols {
            row.push(Rat::from_int(m.get(i, j)));
        }
        for j in 0..rows {
            row.push(if i == j {
                Rat::from_int(T::ONE)
            } else {
                Rat::zero()
            });
        }
        work.push(row);
    }

    let mut pivots = Vec::new();
    let mut pivot_row = 0usize;
    'columns: for col in 0..cols {
        let found = work
            .iter()
            .enumerate()
            .skip(pivot_row)
            .find(|(_, row)| !row[col].is_zero())
            .map(|(index, _)| index);
        let Some(pivot) = found else {
            continue 'columns;
        };
        work.swap(pivot_row, pivot);
        // Normalise the pivot entry to one.
        let pivot_value = work[pivot_row][col];
        for value in &mut work[pivot_row] {
            *value = value.div(pivot_value)?;
        }
        // Clear the pivot column in every other row. Columns before `col`
        // need the same treatment: the pivot row may carry non-pivot mass
        // there.
        let (before, rest) = work.split_at_mut(pivot_row);
        let (pivot, after) = rest.split_first_mut().expect("the pivot row was found");
        for row in before.iter_mut().chain(after) {
            let factor = row[col];
            if factor.is_zero() {
                continue;
            }
            for (value, &source) in row.iter_mut().zip(pivot.iter()) {
                if !source.is_zero() {
                    *value = value.sub(factor.mul(source)?)?;
                }
            }
        }
        pivots.push(col);
        pivot_row += 1;
        if pivot_row == rows {
            break 'columns;
        }
    }

    if pivots.len() != rows {
        return Ok(None);
    }
    let mut transform = Vec::with_capacity(rows);
    for row in work {
        transform.push(row[cols..].to_vec());
    }
    Ok(Some(Reduced { pivots, transform }))
}

/// A reusable exact coordinate map for one basis.
///
/// Solves `c · B == point` over the rationals once, at preparation, and
/// answers every later query from the prepared state: pivot extraction, a
/// rational matrix–vector product, an integrality test, and a reconstruction
/// check against the stored original basis. The solve never forms the Gram
/// matrix, its determinant, or an adjugate, so the covolume is never squared.
///
/// Obtain one from [`Basis::coordinate_map`]; the convenience methods
/// [`Basis::coordinates`] and [`Basis::contains`] prepare a map per query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoordinateMap<T: Int> {
    /// The original basis, kept for the reconstruction certificate.
    basis: Basis<T>,
    /// Pivot column of each row of the reduced basis.
    pivots: Vec<usize>,
    /// Tracked row transformation `U` with `U · B` in reduced row echelon
    /// form, row-major.
    transform: Vec<Vec<Rat<T>>>,
}

impl<T: Int> CoordinateMap<T> {
    /// Prepares the coordinate map for `basis`.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Singular`] when the rows of `basis` are rank
    /// deficient, so no coordinate representation exists;
    /// [`LatticeError::Range`] when elimination exceeds the element width.
    pub(crate) fn prepare(basis: &Basis<T>) -> Result<Self, LatticeError> {
        let Some(reduced) = eliminate(basis.as_matrix())? else {
            return Err(LatticeError::Singular);
        };
        Ok(Self {
            basis: basis.clone(),
            pivots: reduced.pivots,
            transform: reduced.transform,
        })
    }

    /// The integer coordinates of `point` in the rows of the basis.
    ///
    /// Returns `Ok(None)` for a point that is not a lattice point: either its
    /// coordinates in the rational row span are not integral, or it lies
    /// outside the span. Every candidate answer is certified by
    /// reconstructing `point` from the stored original basis before it is
    /// returned.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] with [`RangeError::Shape`] if `point` is not
    /// `ambient_dim` long, and with [`RangeError::Overflow`] when an
    /// intermediate of the exact arithmetic exceeds the element width. A
    /// rejected call leaves this map untouched, so it stays reusable.
    pub fn coordinates(&self, point: &[T]) -> Result<Option<Vec<T>>, LatticeError> {
        let ambient = self.basis.ambient_dim();
        if point.len() != ambient {
            return Err(RangeError::Shape {
                expected: ambient,
                found: point.len(),
            }
            .into());
        }
        let rank = self.pivots.len();
        // Pivot coordinates of `point` in the reduced rows: the pivot columns
        // of the reduced basis form an identity, so each pivot coordinate is
        // read straight off `point`.
        let mut integers = Vec::with_capacity(rank);
        for column in 0..rank {
            let mut accumulated = Rat::zero();
            for row in 0..rank {
                let value = Rat::from_int(point[self.pivots[row]]);
                accumulated = accumulated.add(self.transform[row][column].mul(value)?)?;
            }
            let Some(value) = accumulated.to_int() else {
                return Ok(None);
            };
            integers.push(value);
        }
        // The reconstruction certificate against the original basis.
        let rows = self.basis.as_matrix();
        for (k, &expected) in point.iter().enumerate() {
            let mut reconstructed = 0i128;
            for (j, &coefficient) in integers.iter().enumerate() {
                if coefficient.is_zero() {
                    continue;
                }
                reconstructed =
                    reconstructed.try_add(coefficient.widen().try_mul(rows.get(j, k).widen())?)?;
            }
            if reconstructed != expected.widen() {
                // Outside the span of the rows.
                return Ok(None);
            }
        }
        Ok(Some(integers))
    }

    /// Whether `point` is a lattice point of the basis.
    ///
    /// # Errors
    ///
    /// As [`coordinates`](CoordinateMap::coordinates).
    pub fn contains(&self, point: &[T]) -> Result<bool, LatticeError> {
        Ok(self.coordinates(point)?.is_some())
    }
}

/// The exact inverse of a unimodular integer matrix.
///
/// Runs the same rational elimination that powers [`CoordinateMap`]. For a
/// square `m`, full-row-rank reduction produces the identity on the left, so
/// the tracked transformation is `m⁻¹` directly — no adjugate, no
/// determinant, and no squaring of the covolume. The result is integral
/// exactly when `m` is unimodular: an integral `U` with `U · m = I` forces
/// `det m = ±1`, and a unimodular `m` has an integral inverse by definition.
///
/// # Errors
///
/// [`RangeError::Shape`] if `m` is not square. [`LatticeError::NotNested`]
/// when `m` is not unimodular — either singular, or with a non-integral
/// inverse — and [`LatticeError::Range`] when an intermediate exceeds the
/// element width.
pub fn unimodular_inverse<T: Int>(m: &IntMatrix<T>) -> Result<IntMatrix<T>, LatticeError> {
    if !m.is_square() {
        return Err(RangeError::Shape {
            expected: m.rows(),
            found: m.cols(),
        }
        .into());
    }
    let n = m.rows();
    let Some(reduced) = eliminate(m)? else {
        return Err(LatticeError::NotNested);
    };
    let mut inverse = IntMatrix::zeros(n, n)?;
    for (i, row) in reduced.transform.iter().enumerate() {
        for (j, &fraction) in row.iter().enumerate() {
            match fraction.to_int() {
                Some(value) => inverse.set(i, j, value),
                // The inverse exists over the rationals but not over the
                // integers: `m` is not unimodular.
                None => return Err(LatticeError::NotNested),
            }
        }
    }
    Ok(inverse)
}

#[cfg(test)]
mod tests {
    use super::{Rat, unimodular_inverse};
    use crate::basis::Basis;
    use crate::error::{LatticeError, Op, RangeError};
    use crate::int::IntMatrix;

    #[test]
    fn fractions_stay_in_lowest_terms() {
        let half = Rat::from_int(2i64).div(Rat::from_int(4)).unwrap();
        assert_eq!(half, Rat { num: 1, den: 2 });
        let product = Rat { num: 6, den: 1 }.mul(Rat { num: 1, den: 3 }).unwrap();
        assert_eq!(product, Rat::from_int(2));
        let sum = Rat::from_int(1i64).add(Rat { num: 1, den: 2 }).unwrap();
        assert_eq!(sum, Rat { num: 3, den: 2 });
        assert!(Rat::<i64>::zero().add(Rat::zero()).unwrap().is_zero());
        assert_eq!(
            Rat::from_int(-3i64).div(Rat::from_int(2)).unwrap(),
            Rat { num: -3, den: 2 }
        );
    }

    #[test]
    fn coordinates_solve_a_diagonal_basis_exactly() {
        // The regression the exact solve exists for: a basis whose Gram
        // determinant squares past the element width must still coordinate
        // exactly, with no Gram, determinant, or adjugate involved.
        let basis = Basis::<i64>::from_rows(2, 2, &[65536, 0, 0, 65536]).unwrap();
        let map = basis.coordinate_map().unwrap();
        assert_eq!(
            map.coordinates(&[65536, -131_072]).unwrap(),
            Some(vec![1, -2])
        );
        assert_eq!(
            map.coordinates(&[-65536, 65536]).unwrap(),
            Some(vec![-1, 1])
        );
        // In the rational span but not integral.
        assert_eq!(map.coordinates(&[1, 0]).unwrap(), None);
        assert!(map.contains(&[65536, 65536]).unwrap());
        assert!(!map.contains(&[65535, 0]).unwrap());
    }

    #[test]
    fn repeated_prepared_application_is_stable() {
        let basis = Basis::<i64>::from_rows(2, 3, &[1, 2, 3, 0, 1, 4]).unwrap();
        let map = basis.coordinate_map().unwrap();
        for _ in 0..3 {
            assert_eq!(map.coordinates(&[1, 2, 3]).unwrap(), Some(vec![1, 0]));
            // Outside the span: the exact solve makes the mismatch decisive.
            assert_eq!(map.coordinates(&[3, 1, 0]).unwrap(), None);
            assert_eq!(map.coordinates(&[1, 1, 1]).unwrap(), None);
            assert!(map.contains(&[1, 2, 3]).unwrap());
        }
        // The convenience methods on `Basis` agree with the prepared map.
        assert_eq!(basis.coordinates(&[1, 2, 3]).unwrap(), Some(vec![1, 0]));
        assert!(!basis.contains(&[3, 1, 0]).unwrap());
    }

    #[test]
    fn rectangular_bases_reject_out_of_span_and_nonintegral_points() {
        let basis = Basis::<i64>::from_rows(2, 3, &[2, 0, 1, 0, 2, 1]).unwrap();
        let map = basis.coordinate_map().unwrap();
        assert_eq!(map.coordinates(&[2, 2, 2]).unwrap(), Some(vec![1, 1]));
        // Outside the span.
        assert_eq!(map.coordinates(&[2, 2, 1]).unwrap(), None);
        // In the rational span, not over the integers.
        assert_eq!(map.coordinates(&[1, 1, 1]).unwrap(), None);
        assert!(map.contains(&[2, 2, 2]).unwrap());
        assert!(!map.contains(&[1, 1, 1]).unwrap());
    }

    #[test]
    fn rank_deficient_bases_are_degenerate() {
        let basis = Basis::<i64>::from_rows(2, 2, &[1, 0, 2, 0]).unwrap();
        assert_eq!(basis.coordinate_map(), Err(LatticeError::Singular));
        assert!(basis.coordinates(&[1, 0]).is_err());
    }

    #[test]
    fn a_zero_row_basis_supports_only_the_zero_point() {
        let basis = Basis::<i64>::from_rows(0, 3, &[]).unwrap();
        let map = basis.coordinate_map().unwrap();
        assert_eq!(map.coordinates(&[0, 0, 0]).unwrap(), Some(vec![]));
        assert_eq!(map.coordinates(&[0, 1, 0]).unwrap(), None);
        assert!(map.contains(&[0, 0, 0]).unwrap());
        assert!(!map.contains(&[1, 0, 0]).unwrap());
        // A shape error is still a real error.
        assert!(map.coordinates(&[0, 0]).is_err());
    }

    #[test]
    fn shape_and_overflow_errors_are_preserved() {
        let basis = Basis::<i64>::from_rows(2, 2, &[65536, 0, 0, 65536]).unwrap();
        let map = basis.coordinate_map().unwrap();
        assert_eq!(
            map.coordinates(&[1, 2, 3]),
            Err(LatticeError::Range(RangeError::Shape {
                expected: 2,
                found: 3
            }))
        );

        // Elimination itself can exceed the width: normalising the pivot of
        // this basis forms 2^64 - 1 over 2^62.
        let huge = 1i64 << 62;
        let wide = Basis::<i64>::from_rows(2, 2, &[huge, 1, 1, huge]).unwrap();
        assert!(matches!(
            wide.coordinate_map(),
            Err(LatticeError::Range(RangeError::Overflow {
                op: Op::Mul,
                ..
            }))
        ));

        // Reconstruction cancels in the private companion before narrowing.
        let big = 1i64 << 62;
        let triangular =
            Basis::<i64>::from_rows(3, 3, &[big, 0, 0, big, big, 0, -big, -big, big]).unwrap();
        let map = triangular.coordinate_map().unwrap();
        assert_eq!(
            map.coordinates(&[big, 0, big]).unwrap(),
            Some(vec![1, 1, 1])
        );
    }

    #[test]
    fn unimodular_matrices_invert_exactly() {
        let m = IntMatrix::<i64>::from_rows(2, 2, &[1, 1, 0, 1]).unwrap();
        let inverse = unimodular_inverse(&m).unwrap();
        assert_eq!(inverse, IntMatrix::from_rows(2, 2, &[1, -1, 0, 1]).unwrap());
        // The defining identity, checked directly.
        assert_eq!(inverse.mul(&m).unwrap(), IntMatrix::identity(2).unwrap());

        let upper = IntMatrix::<i64>::from_rows(3, 3, &[1, 1, 0, 0, 1, 1, 0, 0, 1]).unwrap();
        let inverse = unimodular_inverse(&upper).unwrap();
        assert_eq!(
            inverse,
            IntMatrix::from_rows(3, 3, &[1, -1, 1, 0, 1, -1, 0, 0, 1]).unwrap()
        );
        assert_eq!(
            inverse.mul(&upper).unwrap(),
            IntMatrix::identity(3).unwrap()
        );
    }

    #[test]
    fn non_unimodular_matrices_are_rejected() {
        // Invertible, but the inverse is not integral.
        let scaled = IntMatrix::<i64>::from_rows(2, 2, &[2, 0, 0, 2]).unwrap();
        assert_eq!(unimodular_inverse(&scaled), Err(LatticeError::NotNested));
        // Singular.
        let singular = IntMatrix::<i64>::from_rows(2, 2, &[1, 2, 2, 4]).unwrap();
        assert_eq!(unimodular_inverse(&singular), Err(LatticeError::NotNested));
        // Not square.
        let rectangular = IntMatrix::<i64>::from_rows(2, 3, &[1, 0, 0, 0, 1, 0]).unwrap();
        assert!(matches!(
            unimodular_inverse(&rectangular),
            Err(LatticeError::Range(RangeError::Shape { .. }))
        ));
    }
}
