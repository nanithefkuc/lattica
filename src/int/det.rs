//! Exact determinants by fraction-free elimination with certified modular recovery.

use super::{Int, IntMatrix, ff_update};
use crate::error::RangeError;

mod modular;

/// The exact determinant of a square integer matrix.
///
/// Uses Bareiss's multistep integer-preserving elimination. Every division in
/// the inner loop is exact by Sylvester's determinant identity — the quotient
/// is itself a minor of the original matrix — so the computation stays in the
/// integers with no rational intermediates, and the stored entries never grow
/// beyond the minors themselves. The pre-division operands `a * b` and
/// `c * d` of each update are products of two minors, so they can exceed the
/// entry width even when the quotient fits; they are evaluated at a wider
/// transient, and an overflow there names that transient width.
///
/// If a fraction-free update overflows, a bounded modular recovery first
/// extracts row gcds and computes an integer Hadamard bound for the remaining
/// determinant. CRT reconstruction returns a value only after its modulus
/// exceeds twice that bound. All reconstruction arithmetic fits native
/// `u128`; restoring row factors and narrowing the signed answer are checked
/// separately. Failure to certify within this budget preserves the original
/// overflow. No arbitrary-precision arithmetic is used.
///
/// The determinant of the empty matrix is `1`, the empty product.
///
/// # Errors
///
/// - [`RangeError::Shape`] if the matrix is not square.
/// - [`RangeError::Overflow`] if an intermediate exceeds its width budget: the
///   stored entries and the final determinant are minors of the input and
///   report the element width, while the pre-division operands of each update
///   report the transient width. Either way this depends on entry magnitude
///   as much as on dimension. Modular recovery can remove a transient limit,
///   but a loose Hadamard bound or oversized reconstruction still reports a
///   range error even when the determinant itself fits.
///
/// # Examples
///
/// ```
/// use lattica::int::{IntMatrix, det};
///
/// let m = IntMatrix::<i64>::from_rows(3, 3, &[2, 0, 0, 0, 3, 0, 0, 0, 5])?;
/// assert_eq!(det(&m)?, 30);
/// # Ok::<(), lattica::RangeError>(())
/// ```
pub fn det<T: Int>(a: &IntMatrix<T>) -> Result<T, RangeError> {
    let n = a.rows();
    if a.cols() != n {
        return Err(RangeError::Shape {
            expected: n,
            found: a.cols(),
        });
    }
    if n == 0 {
        return Ok(T::ONE);
    }

    let mut upper_triangular = true;
    let mut lower_triangular = true;
    'triangularity: for row in 1..n {
        for column in 0..row {
            if !a.get(row, column).is_zero() {
                upper_triangular = false;
            }
            if !a.get(column, row).is_zero() {
                lower_triangular = false;
            }
            if !upper_triangular && !lower_triangular {
                break 'triangularity;
            }
        }
    }
    if upper_triangular || lower_triangular {
        let mut determinant = T::ONE;
        for diagonal in 0..n {
            determinant = determinant.try_mul(a.get(diagonal, diagonal))?;
        }
        return Ok(determinant);
    }

    match bareiss(a) {
        Err(error @ RangeError::Overflow { .. }) => match modular::recover(a)? {
            Some(value) => Ok(value),
            None => Err(error),
        },
        result => result,
    }
}

fn bareiss<T: Int>(a: &IntMatrix<T>) -> Result<T, RangeError> {
    let n = a.rows();
    let mut m: Vec<T> = a.as_slice().to_vec();
    let mut negated = false;
    let mut prev = T::ONE;

    for k in 0..n - 1 {
        if m[k * n + k].is_zero() {
            let Some(swap) = (k + 1..n).find(|&i| !m[i * n + k].is_zero()) else {
                // A zero column below the diagonal means a zero determinant;
                // the remaining elimination would divide by that zero pivot.
                return Ok(T::ZERO);
            };
            for j in 0..n {
                m.swap(k * n + j, swap * n + j);
            }
            negated = !negated;
        }

        let pivot = m[k * n + k];
        for i in k + 1..n {
            let leading = m[i * n + k];
            if leading.is_zero() && pivot == prev {
                continue;
            }
            for j in k + 1..n {
                m[i * n + j] = ff_update(m[i * n + j], pivot, leading, m[k * n + j], prev)?;
            }
            m[i * n + k] = T::ZERO;
        }
        prev = pivot;
    }

    let d = m[(n - 1) * n + (n - 1)];
    if negated { d.try_neg() } else { Ok(d) }
}

/// The adjugate: the transpose of the cofactor matrix, satisfying
/// `adj(A) · A == det(A) · I`.
///
/// For an invertible `A` this is `det(A) · A⁻¹`, which is how an exact inverse
/// is represented in this crate: the pair `(adj(A), det(A))` carries the same
/// information as `A⁻¹` with no rationals, so identities that would otherwise
/// need fractions stay checkable in integers.
///
/// Uses fraction-free Gauss–Jordan elimination, sharing one decomposition
/// across every identity right-hand side. Singular inputs and fixed-width
/// recurrences that exceed their budget fall back to direct cofactors so the
/// accepted input domain does not shrink.
///
/// # Errors
///
/// [`RangeError::Shape`] if the matrix is not square, and
/// [`RangeError::Overflow`] if a cofactor exceeds the element width.
pub fn adjugate<T: Int>(a: &IntMatrix<T>) -> Result<IntMatrix<T>, RangeError> {
    Ok(adjugate_observed(a)?.0)
}

/// Which elimination path [`adjugate`] took.
///
/// The variants name the two branches of the fallback in [`adjugate`]: the
/// fraction-free elimination shared across every identity right-hand side,
/// and the direct cofactors used for a singular pivot column or a fixed-width
/// recurrence that exceeded its budget. Trivial shapes report
/// [`AdjugatePath::FractionFree`]: they compute no cofactors.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdjugatePath {
    /// Fraction-free Gauss–Jordan elimination.
    FractionFree,
    /// Direct cofactors.
    Cofactors,
}

/// As [`adjugate`], also reporting which elimination path ran.
///
/// Reachable only through the `internals` facade; not a compatibility promise.
///
/// # Errors
///
/// As [`adjugate`].
// Reachable only through the `internals` facade.
#[allow(dead_code)]
pub fn adjugate_profiled<T: Int>(
    a: &IntMatrix<T>,
) -> Result<(IntMatrix<T>, AdjugatePath), RangeError> {
    adjugate_observed(a)
}

fn adjugate_observed<T: Int>(a: &IntMatrix<T>) -> Result<(IntMatrix<T>, AdjugatePath), RangeError> {
    let n = a.rows();
    if a.cols() != n {
        return Err(RangeError::Shape {
            expected: n,
            found: a.cols(),
        });
    }
    if n == 0 {
        return Ok((IntMatrix::<T>::zeros(0, 0)?, AdjugatePath::FractionFree));
    }
    if n == 1 {
        return Ok((IntMatrix::<T>::identity(1)?, AdjugatePath::FractionFree));
    }
    match fraction_free_adjugate(a) {
        Ok(Some(out)) => Ok((out, AdjugatePath::FractionFree)),
        // Only a width overflow falls back to cofactors. `InexactDivision`
        // documents a broken Bareiss invariant, so it propagates as a bug.
        Ok(None) | Err(RangeError::Overflow { .. }) => {
            Ok((adjugate_cofactors(a)?, AdjugatePath::Cofactors))
        }
        Err(other) => Err(other),
    }
}

fn fraction_free_adjugate<T: Int>(a: &IntMatrix<T>) -> Result<Option<IntMatrix<T>>, RangeError> {
    let n = a.rows();
    let mut left = a.clone();
    let mut right = IntMatrix::<T>::identity(n)?;
    let mut previous = T::ONE;
    let mut negated = false;

    for k in 0..n {
        let Some(pivot_row) = (k..n).find(|&row| !left.get(row, k).is_zero()) else {
            return Ok(None);
        };
        if pivot_row != k {
            left.swap_rows(k, pivot_row);
            right.swap_rows(k, pivot_row);
            negated = !negated;
        }
        let pivot = left.get(k, k);
        for row in 0..n {
            if row == k {
                continue;
            }
            let leading = left.get(row, k);
            for column in 0..n {
                if column != k {
                    left.set(
                        row,
                        column,
                        ff_update(
                            left.get(row, column),
                            pivot,
                            leading,
                            left.get(k, column),
                            previous,
                        )?,
                    );
                }
                right.set(
                    row,
                    column,
                    ff_update(
                        right.get(row, column),
                        pivot,
                        leading,
                        right.get(k, column),
                        previous,
                    )?,
                );
            }
            left.set(row, k, T::ZERO);
        }
        previous = pivot;
    }

    if negated {
        for row in 0..n {
            right.negate_row(row)?;
        }
    }
    Ok(Some(right))
}

fn adjugate_cofactors<T: Int>(a: &IntMatrix<T>) -> Result<IntMatrix<T>, RangeError> {
    let n = a.rows();
    let mut out = IntMatrix::<T>::zeros(n, n)?;
    let mut minor = IntMatrix::<T>::zeros(n - 1, n - 1)?;
    for i in 0..n {
        for j in 0..n {
            // Entry (i, j) of the adjugate is the (j, i) cofactor.
            for (r, row) in (0..n).filter(|&r| r != j).enumerate() {
                for (c, col) in (0..n).filter(|&c| c != i).enumerate() {
                    minor.set(r, c, a.get(row, col));
                }
            }
            let value = det(&minor)?;
            out.set(
                i,
                j,
                if (i + j) % 2 == 0 {
                    value
                } else {
                    value.try_neg()?
                },
            );
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{adjugate, det};
    use crate::error::{Op, RangeError};
    use crate::int::IntMatrix;

    #[test]
    fn empty_determinant_is_the_empty_product() {
        let m = IntMatrix::<i64>::zeros(0, 0).unwrap();
        assert_eq!(det(&m).unwrap(), 1);
    }

    #[test]
    fn known_small_determinants() {
        let m = IntMatrix::<i64>::from_rows(2, 2, &[1, 2, 3, 4]).unwrap();
        assert_eq!(det(&m).unwrap(), -2);

        // Singular: the third row is the sum of the first two.
        let m = IntMatrix::<i64>::from_rows(3, 3, &[1, 2, 3, 4, 5, 6, 5, 7, 9]).unwrap();
        assert_eq!(det(&m).unwrap(), 0);

        // Requires a pivot swap on the very first column.
        let m = IntMatrix::<i64>::from_rows(3, 3, &[0, 1, 0, 1, 0, 0, 0, 0, 1]).unwrap();
        assert_eq!(det(&m).unwrap(), -1);
    }

    #[test]
    fn rejects_a_non_square_matrix() {
        let m = IntMatrix::<i64>::zeros(2, 3).unwrap();
        assert!(det(&m).is_err());
    }
    #[test]
    fn adjugate_handles_shared_solve_fallbacks_and_small_shapes() {
        let nonsquare = IntMatrix::<i64>::zeros(2, 3).unwrap();
        assert!(matches!(
            adjugate(&nonsquare),
            Err(RangeError::Shape {
                expected: 2,
                found: 3
            })
        ));
        assert_eq!(
            adjugate(&IntMatrix::<i64>::zeros(0, 0).unwrap()).unwrap(),
            IntMatrix::zeros(0, 0).unwrap()
        );
        assert_eq!(
            adjugate(&IntMatrix::<i64>::from_rows(1, 1, &[7]).unwrap()).unwrap(),
            IntMatrix::identity(1).unwrap()
        );

        let matrix =
            IntMatrix::<i64>::from_rows(4, 4, &[0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 2, 1, 0, 0, 1, 1])
                .unwrap();
        let determinant = det(&matrix).unwrap();
        let product = adjugate(&matrix).unwrap().mul(&matrix).unwrap();
        for row in 0..4 {
            for column in 0..4 {
                assert_eq!(
                    product.get(row, column),
                    if row == column { determinant } else { 0 }
                );
            }
        }

        let singular = IntMatrix::<i64>::from_rows(3, 3, &[1, 2, 3, 2, 4, 6, 0, 1, 1]).unwrap();
        let adj = adjugate(&singular).unwrap();
        assert_eq!(adj.mul(&singular).unwrap(), IntMatrix::zeros(3, 3).unwrap());
    }
    /// The profiled path computes the public adjugate and names the branch.
    #[test]
    fn profiled_path_matches_the_public_adjugate() {
        use super::{AdjugatePath, adjugate_profiled};

        let matrix =
            IntMatrix::<i64>::from_rows(4, 4, &[0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 2, 1, 0, 0, 1, 1])
                .unwrap();
        let (adj, path) = adjugate_profiled(&matrix).unwrap();
        assert_eq!(adj, adjugate(&matrix).unwrap());
        assert_eq!(path, AdjugatePath::FractionFree);

        let singular = IntMatrix::<i64>::from_rows(3, 3, &[1, 2, 3, 2, 4, 6, 0, 1, 1]).unwrap();
        let (adj, path) = adjugate_profiled(&singular).unwrap();
        assert_eq!(adj, adjugate(&singular).unwrap());
        assert_eq!(path, AdjugatePath::Cofactors);
    }

    #[test]
    fn representable_determinant_with_predivision_operands_above_the_width() {
        // det = 2^64 - (2^64 - 1) = 1, but each Bareiss product is 2^64,
        // above i64::MAX: only the companion-width transient decides it.
        let p = 1i64 << 32;
        let m = IntMatrix::<i64>::from_rows(2, 2, &[p, p - 1, p + 1, p]).unwrap();
        assert_eq!(det(&m).unwrap(), 1);

        // The same shape at i32 width, where the transient is i64.
        let p = 1i32 << 16;
        let m = IntMatrix::<i32>::from_rows(2, 2, &[p, p - 1, p + 1, p]).unwrap();
        assert_eq!(det(&m).unwrap(), 1);

        // i128 has no wider transient: the product 2^128 is reported, not
        // decided.
        let p = 1i128 << 64;
        let m = IntMatrix::<i128>::from_rows(2, 2, &[p, p - 1, p + 1, p]).unwrap();
        assert_eq!(
            det(&m),
            Err(RangeError::Overflow {
                op: Op::Mul,
                width_bits: 128
            })
        );
    }
}
