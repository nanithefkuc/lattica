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

/// Internal representation of a prepared [`CoordinateMap`].
#[derive(Debug, Clone, PartialEq, Eq)]
enum MapKind<T: Int> {
    /// Standard `Z^n` identity basis: coordinates equal the input point.
    Identity,
    /// `E_8` Bourbaki doubled-root basis (`crate::named::E8_NUMERATORS`).
    E8Bourbaki,
    /// `E_8` legacy doubled-generator basis (`crate::named::e8_generator_numerators`).
    E8Generator,
    /// General full-row-rank basis solved by rational Gauss–Jordan elimination.
    General {
        /// Pivot column of each row of the reduced basis.
        pivots: Vec<usize>,
        /// Tracked row transformation `U` with `U · B` in reduced row echelon
        /// form, row-major.
        transform: Vec<Vec<Rat<T>>>,
    },
}

fn is_identity_matrix<T: Int>(m: &IntMatrix<T>) -> bool {
    if !m.is_square() {
        return false;
    }
    let n = m.rows();
    for i in 0..n {
        for j in 0..n {
            let expected = if i == j { T::ONE } else { T::ZERO };
            if m.get(i, j) != expected {
                return false;
            }
        }
    }
    true
}

fn matches_i8_matrix<T: Int>(m: &IntMatrix<T>, rows: usize, cols: usize, expected: &[i8]) -> bool {
    if m.rows() != rows || m.cols() != cols {
        return false;
    }
    for (idx, &target) in expected.iter().enumerate() {
        if m.as_slice()[idx] != T::from_i8(target) {
            return false;
        }
    }
    true
}

/// Closed-form coordinate extraction for `E8_NUMERATORS` (`2 *` Bourbaki simple roots).
fn solve_e8_bourbaki<T: Int>(point: &[T], scratch: &mut [T]) -> Result<bool, LatticeError> {
    let p: [i128; 8] = [
        point[0].widen(),
        point[1].widen(),
        point[2].widen(),
        point[3].widen(),
        point[4].widen(),
        point[5].widen(),
        point[6].widen(),
        point[7].widen(),
    ];
    let mut sum = 0i128;
    for value in p {
        sum = sum.try_add(value)?;
    }
    if sum % 4 != 0 {
        return Ok(false);
    }
    let c7 = sum / 4;
    let two_c7 = c7.try_mul(2)?;
    let c1 = two_c7.try_sub(p[7])?;
    let t6 = c1.try_add(two_c7)?.try_sub(p[6])?;
    if t6 % 2 != 0 {
        return Ok(false);
    }
    let c6 = t6 / 2;
    let t5 = c1.try_add(c6.try_mul(2)?)?.try_sub(p[5])?;
    if t5 % 2 != 0 {
        return Ok(false);
    }
    let c5 = t5 / 2;
    let t4 = c1.try_add(c5.try_mul(2)?)?.try_sub(p[4])?;
    if t4 % 2 != 0 {
        return Ok(false);
    }
    let c4 = t4 / 2;
    let t3 = c1.try_add(c4.try_mul(2)?)?.try_sub(p[3])?;
    if t3 % 2 != 0 {
        return Ok(false);
    }
    let c3 = t3 / 2;
    let t2 = c3.try_mul(2)?.try_sub(c1)?.try_sub(p[2])?;
    if t2 % 2 != 0 {
        return Ok(false);
    }
    let c2 = t2 / 2;
    let t0 = c2.try_mul(2)?.try_sub(c1)?.try_sub(p[1])?;
    if t0 % 2 != 0 {
        return Ok(false);
    }
    let c0 = t0 / 2;
    // Column 0 closes the reconstruction certificate (columns 1..=7 hold by
    // construction above).
    if c0.try_mul(2)?.try_sub(c1)? != p[0] {
        return Ok(false);
    }
    let narrowed = [
        T::narrow(c0)?,
        T::narrow(c1)?,
        T::narrow(c2)?,
        T::narrow(c3)?,
        T::narrow(c4)?,
        T::narrow(c5)?,
        T::narrow(c6)?,
        T::narrow(c7)?,
    ];
    scratch.copy_from_slice(&narrowed);
    Ok(true)
}

/// Closed-form coordinate extraction for `2 * e8_generator()`.
fn solve_e8_generator<T: Int>(point: &[T], scratch: &mut [T]) -> Result<bool, LatticeError> {
    let p: [i128; 8] = [
        point[0].widen(),
        point[1].widen(),
        point[2].widen(),
        point[3].widen(),
        point[4].widen(),
        point[5].widen(),
        point[6].widen(),
        point[7].widen(),
    ];
    let c7 = p[7];
    let t6 = p[6].try_sub(c7)?;
    if t6 % 2 != 0 {
        return Ok(false);
    }
    let c6 = t6 / 2;
    let t5 = p[5].try_add(c6.try_mul(2)?)?.try_sub(c7)?;
    if t5 % 2 != 0 {
        return Ok(false);
    }
    let c5 = t5 / 2;
    let t4 = p[4].try_add(c5.try_mul(2)?)?.try_sub(c7)?;
    if t4 % 2 != 0 {
        return Ok(false);
    }
    let c4 = t4 / 2;
    let t3 = p[3].try_add(c4.try_mul(2)?)?.try_sub(c7)?;
    if t3 % 2 != 0 {
        return Ok(false);
    }
    let c3 = t3 / 2;
    let t2 = p[2].try_add(c3.try_mul(2)?)?.try_sub(c7)?;
    if t2 % 2 != 0 {
        return Ok(false);
    }
    let c2 = t2 / 2;
    let t1 = p[1].try_add(c2.try_mul(2)?)?.try_sub(c7)?;
    if t1 % 2 != 0 {
        return Ok(false);
    }
    let c1 = t1 / 2;
    let t0 = p[0].try_add(c1.try_mul(2)?)?.try_sub(c7)?;
    if t0 % 4 != 0 {
        return Ok(false);
    }
    let c0 = t0 / 4;
    let narrowed = [
        T::narrow(c0)?,
        T::narrow(c1)?,
        T::narrow(c2)?,
        T::narrow(c3)?,
        T::narrow(c4)?,
        T::narrow(c5)?,
        T::narrow(c6)?,
        T::narrow(c7)?,
    ];
    scratch.copy_from_slice(&narrowed);
    Ok(true)
}

/// A reusable exact coordinate map for one basis.
///
/// Solves `c · B == point` over the rationals once, at preparation, and
/// answers every later query from the prepared state: specialized closed-form
/// extraction for `Z^n` and `E_8` bases, or pivot extraction, a rational
/// matrix–vector product, an integrality test, and a reconstruction check
/// against the stored original basis for general bases. The solve never forms
/// the Gram matrix, its determinant, or an adjugate, so the covolume is never
/// squared.
///
/// Obtain one from [`Basis::coordinate_map`]; the convenience methods
/// [`Basis::coordinates`] and [`Basis::contains`] prepare a map per query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CoordinateMap<T: Int> {
    /// The original basis, kept for the reconstruction certificate.
    basis: Basis<T>,
    /// Specialized or general coordinate solver.
    kind: MapKind<T>,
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
        let matrix = basis.as_matrix();
        let kind = if is_identity_matrix(matrix) {
            MapKind::Identity
        } else if matches_i8_matrix(matrix, 8, 8, &crate::named::E8_NUMERATORS) {
            MapKind::E8Bourbaki
        } else if matches_i8_matrix(matrix, 8, 8, &crate::named::e8_generator_numerators()) {
            MapKind::E8Generator
        } else {
            let Some(reduced) = eliminate(matrix)? else {
                return Err(LatticeError::Singular);
            };
            MapKind::General {
                pivots: reduced.pivots,
                transform: reduced.transform,
            }
        };
        Ok(Self {
            basis: basis.clone(),
            kind,
        })
    }

    /// Dimension of the ambient space this map expects.
    #[must_use]
    pub const fn ambient_dim(&self) -> usize {
        self.basis.ambient_dim()
    }

    /// Number of basis rows (the coordinate slice length this map produces).
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.basis.count()
    }

    /// Computes integer coordinates into caller-owned `scratch`, returning
    /// `Ok(true)` iff `point` lies in the lattice with certified reconstruction.
    fn solve_into(&self, point: &[T], scratch: &mut [T]) -> Result<bool, LatticeError> {
        let ambient = self.basis.ambient_dim();
        if point.len() != ambient {
            return Err(RangeError::Shape {
                expected: ambient,
                found: point.len(),
            }
            .into());
        }
        let rank = self.basis.count();
        if scratch.len() != rank {
            return Err(RangeError::Shape {
                expected: rank,
                found: scratch.len(),
            }
            .into());
        }
        match &self.kind {
            MapKind::Identity => {
                scratch.copy_from_slice(point);
                Ok(true)
            }
            MapKind::E8Bourbaki => solve_e8_bourbaki(point, scratch),
            MapKind::E8Generator => solve_e8_generator(point, scratch),
            MapKind::General { pivots, transform } => {
                // Pivot coordinates of `point` in the reduced rows: the pivot
                // columns of the reduced basis form an identity, so each pivot
                // coordinate is read straight off `point`.
                for (column, slot) in scratch.iter_mut().enumerate() {
                    let mut accumulated = Rat::zero();
                    for row in 0..rank {
                        let value = Rat::from_int(point[pivots[row]]);
                        accumulated = accumulated.add(transform[row][column].mul(value)?)?;
                    }
                    let Some(value) = accumulated.to_int() else {
                        return Ok(false);
                    };
                    *slot = value;
                }
                // The reconstruction certificate against the original basis.
                let rows = self.basis.as_matrix();
                for (k, &expected) in point.iter().enumerate() {
                    let mut reconstructed = 0i128;
                    for (j, &coefficient) in scratch.iter().enumerate() {
                        if coefficient.is_zero() {
                            continue;
                        }
                        reconstructed = reconstructed
                            .try_add(coefficient.widen().try_mul(rows.get(j, k).widen())?)?;
                    }
                    if reconstructed != expected.widen() {
                        // Outside the span of the rows.
                        return Ok(false);
                    }
                }
                Ok(true)
            }
        }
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
        let mut integers = vec![T::ZERO; self.rank()];
        if self.solve_into(point, &mut integers)? {
            Ok(Some(integers))
        } else {
            Ok(None)
        }
    }

    /// Computes integer coordinates of `point` into caller-owned `scratch` with
    /// zero heap allocation after preparation.
    ///
    /// Returns `Ok(Some(coords))` referencing the certified coordinates inside
    /// `scratch` when `point` lies in the lattice, or `Ok(None)` when `point` is
    /// non-integral or outside the row span.
    ///
    /// # Errors
    ///
    /// [`LatticeError::Range`] with [`RangeError::Shape`] if `point.len()` is
    /// not [`ambient_dim`](Self::ambient_dim) or `scratch.len()` is not
    /// [`rank`](Self::rank) — shape errors leave `scratch` untouched.
    /// [`LatticeError::Range`] with [`RangeError::Overflow`] if an exact
    /// intermediate or reconstruction check overflows; `scratch` contents are
    /// unspecified after `Ok(None)` or an arithmetic error, while the map stays
    /// reusable.
    pub fn coordinates_in<'a>(
        &self,
        point: &[T],
        scratch: &'a mut [T],
    ) -> Result<Option<&'a [T]>, LatticeError> {
        if self.solve_into(point, scratch)? {
            Ok(Some(scratch))
        } else {
            Ok(None)
        }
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

    #[test]
    fn coordinates_in_matches_coordinates_and_preserves_shape_errors() {
        let rect = Basis::<i64>::from_rows(2, 3, &[2, 0, 1, 0, 2, 1]).unwrap();
        let rect_map = rect.coordinate_map().unwrap();
        assert_eq!(rect_map.ambient_dim(), 3);
        assert_eq!(rect_map.rank(), 2);

        let mut scratch = [99i64; 2];
        assert_eq!(
            rect_map.coordinates_in(&[2, 2, 2], &mut scratch),
            Ok(Some([1, 1].as_slice()))
        );
        assert_eq!(scratch, [1, 1]);
        assert_eq!(rect_map.coordinates_in(&[2, 2, 1], &mut scratch), Ok(None));
        assert_eq!(rect_map.coordinates_in(&[1, 1, 1], &mut scratch), Ok(None));
        // Scratch stays reusable after `Ok(None)`.
        assert_eq!(
            rect_map.coordinates_in(&[4, -2, 1], &mut scratch),
            Ok(Some([2, -1].as_slice()))
        );
        assert_eq!(
            rect_map.coordinates(&[4, -2, 1]).unwrap().as_deref(),
            Some([2, -1].as_slice())
        );

        // Shape rejections on both `point` and `scratch` leave `scratch` untouched.
        let mut guarded = [77i64; 2];
        assert_eq!(
            rect_map.coordinates_in(&[1, 2], &mut guarded),
            Err(LatticeError::Range(RangeError::Shape {
                expected: 3,
                found: 2,
            }))
        );
        assert_eq!(guarded, [77, 77]);

        let mut short = [55i64; 1];
        assert_eq!(
            rect_map.coordinates_in(&[2, 2, 2], &mut short),
            Err(LatticeError::Range(RangeError::Shape {
                expected: 2,
                found: 1,
            }))
        );
        assert_eq!(short, [55]);

        // Zero-row basis supports only zero-length scratch.
        let zero = Basis::<i64>::from_rows(0, 3, &[]).unwrap();
        let zero_map = zero.coordinate_map().unwrap();
        assert_eq!(zero_map.ambient_dim(), 3);
        assert_eq!(zero_map.rank(), 0);
        let mut empty = [];
        assert_eq!(
            zero_map.coordinates_in(&[0, 0, 0], &mut empty),
            Ok(Some([].as_slice()))
        );
        assert_eq!(zero_map.coordinates_in(&[0, 1, 0], &mut empty), Ok(None));
        let mut wrong_empty = [88i64; 1];
        assert_eq!(
            zero_map.coordinates_in(&[0, 0, 0], &mut wrong_empty),
            Err(LatticeError::Range(RangeError::Shape {
                expected: 0,
                found: 1,
            }))
        );
        assert_eq!(wrong_empty, [88]);
    }

    #[test]
    fn coordinates_in_reports_rational_and_reconstruction_overflows() {
        // Rational solve overflow: `U = [[1, -1], [0, 1]]` applied to `[i64::MIN, 0]`
        // negates `i64::MIN` in column 1.
        let unit_upper = Basis::<i64>::from_rows(2, 2, &[1, 1, 0, 1]).unwrap();
        let map = unit_upper.coordinate_map().unwrap();
        let mut scratch = [0i64; 2];
        assert!(matches!(
            map.coordinates_in(&[i64::MIN, 0], &mut scratch),
            Err(LatticeError::Range(RangeError::Overflow {
                op: Op::Mul,
                ..
            }))
        ));
        // Still reusable after arithmetic failure: [3, 1] = 3*[1, 1] - 2*[0, 1].
        assert_eq!(
            map.coordinates_in(&[3, 1], &mut scratch),
            Ok(Some([3, -2].as_slice()))
        );

        // Reconstruction overflow: `1 x 2` basis `[1, 2^126]` has `transform = [[1]]`,
        // so `coordinates_in` resolves coordinate `[4]` without overflow, then catches
        // `4 * 2^126` overflowing `i128` during reconstruction certification.
        let big = 1i128 << 126;
        let wide = Basis::<i128>::from_rows(1, 2, &[1, big]).unwrap();
        let wide_map = wide.coordinate_map().unwrap();
        let mut wide_scratch = [0i128; 1];
        assert!(matches!(
            wide_map.coordinates_in(&[4, 0], &mut wide_scratch),
            Err(LatticeError::Range(RangeError::Overflow {
                op: Op::Mul,
                ..
            }))
        ));
        assert_eq!(
            wide_map.coordinates_in(&[1, big], &mut wide_scratch),
            Ok(Some([1].as_slice()))
        );
    }

    #[test]
    fn specialized_zn_and_e8_maps_match_generic_elimination() {
        use super::{MapKind, eliminate};
        use crate::named::{E8_NUMERATORS, e8_generator_numerators, zn_basis};

        // Z^n uses the Identity specialization.
        let zn = zn_basis::<i64>(8).unwrap();
        let zn_map = zn.coordinate_map().unwrap();
        assert!(matches!(zn_map.kind, MapKind::Identity));
        let pt = [3i64, -7, 0, 12, 5, -1, 8, -4];
        assert_eq!(zn_map.coordinates(&pt).unwrap(), Some(pt.to_vec()));

        // Both E_8 bases match generic rational elimination across in-lattice,
        // non-integral, and perturbed points.
        for (expected_is_bourbaki, raw) in
            [(true, E8_NUMERATORS), (false, e8_generator_numerators())]
        {
            let data: Vec<i64> = raw.into_iter().map(i64::from).collect();
            let basis = Basis::<i64>::from_rows(8, 8, &data).unwrap();
            let map = basis.coordinate_map().unwrap();
            assert!(if expected_is_bourbaki {
                matches!(map.kind, MapKind::E8Bourbaki)
            } else {
                matches!(map.kind, MapKind::E8Generator)
            });
            let generic = eliminate(basis.as_matrix()).unwrap().unwrap();
            let general_map = super::CoordinateMap {
                basis: basis.clone(),
                kind: MapKind::General {
                    pivots: generic.pivots,
                    transform: generic.transform,
                },
            };
            for sample in 0..32i64 {
                let coords: Vec<i64> = (0..8).map(|j| ((sample * 7 + j * 3) % 9) - 4).collect();
                let mut point = vec![0i64; 8];
                for c in 0..8 {
                    for r in 0..8 {
                        point[c] += coords[r] * data[r * 8 + c];
                    }
                }
                assert_eq!(map.coordinates(&point).unwrap(), Some(coords.clone()));
                assert_eq!(general_map.coordinates(&point).unwrap(), Some(coords));
                // Perturb each coordinate by +1 (breaks divisibility / col-0 check).
                for k in 0..8 {
                    let mut bad = point.clone();
                    bad[k] += 1;
                    assert_eq!(
                        map.coordinates(&bad).unwrap(),
                        general_map.coordinates(&bad).unwrap(),
                        "bourbaki={expected_is_bourbaki} sample={sample} k={k}"
                    );
                }
            }
        }
    }
}
