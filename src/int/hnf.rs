//! Row-style Hermite Normal Form with a retained unimodular transform.

use super::{Int, IntMatrix, det, div_nearest};
use crate::error::{Op, RangeError, ReduceError};

/// A Hermite Normal Form together with the transform that produced it.
///
/// The identity `u * a == h` holds exactly and `|det u| == 1`, so the row space
/// over the integers — the lattice — is provably unchanged. That pair of facts
/// is a complete correctness certificate for the reduction, checkable without
/// reference to how it was computed, which is why the transform is a product
/// rather than an option.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct Hnf<T: Int> {
    /// The reduced matrix in row Hermite Normal Form.
    pub h: IntMatrix<T>,
    /// The unimodular transform, with `u * a == h`.
    pub u: IntMatrix<T>,
    /// Number of nonzero rows, which is the rank of the input.
    pub rank: usize,
}

/// Reduces an integer matrix to row Hermite Normal Form.
///
/// The result satisfies:
///
/// - rows `0..rank` are nonzero and rows `rank..` are zero;
/// - pivots move strictly right as the row index increases;
/// - every pivot is strictly positive;
/// - every entry *above* a pivot lies in `[0, pivot)`.
///
/// Elimination is Euclidean rather than Bézout-based: the pivot is repeatedly
/// replaced by the smallest remainder in its column, using
/// nearest-integer quotients. Each round at least halves the pivot magnitude,
/// which keeps intermediates far smaller than the textbook two-by-two
/// extended-gcd formulation on the same input.
///
/// # Errors
///
/// [`RangeError::Overflow`] if an intermediate exceeds the element width.
/// Hermite reduction is subject to coefficient explosion — entries can grow far
/// beyond those of the input even when the final form is small — so this is a
/// real outcome on adversarial input, not a formality. The input is never
/// modified.
///
/// # Examples
///
/// ```
/// use lattica::int::{IntMatrix, hnf};
///
/// // Two bases of the same lattice reduce to the same Hermite form.
/// let a = IntMatrix::<i64>::from_rows(2, 2, &[2, 0, 0, 3])?;
/// let b = IntMatrix::<i64>::from_rows(2, 2, &[2, 3, 2, 6])?;
/// assert_eq!(hnf(&a)?.h, hnf(&b)?.h);
/// # Ok::<(), lattica::RangeError>(())
/// ```
pub fn hnf<T: Int>(a: &IntMatrix<T>) -> Result<Hnf<T>, RangeError> {
    let mut h = a.clone();
    let mut u = IntMatrix::<T>::identity(a.rows())?;
    let rank = eliminate(&mut h, Some(&mut u))?;
    Ok(Hnf { h, u, rank })
}

/// Reduces an integer matrix to its row Hermite Normal Form without the
/// unimodular transform.
///
/// The form, pivot structure, and rank are identical to [`hnf`] — the two
/// functions share one elimination sequence — but the `rows`-by-`rows`
/// transform matrix is never allocated or updated. Callers that use only the
/// form or the rank (generator constructions, rank queries) pay for the form;
/// anyone who needs the certificate keeps [`hnf`].
///
/// # Errors
///
/// As [`hnf`]; a rejected call leaves the input untouched, and on this path
/// there is no partially updated transform to leave behind at all.
///
/// # Examples
///
/// ```
/// use lattica::int::{IntMatrix, hnf, hnf_form};
///
/// let a = IntMatrix::<i64>::from_rows(2, 2, &[3, 5, 1, 2])?;
/// let (form, rank) = hnf_form(&a)?;
/// let certified = hnf(&a)?;
/// // One elimination sequence: the forms agree entry for entry.
/// assert_eq!(form, certified.h);
/// assert_eq!(rank, certified.rank);
/// # Ok::<(), lattica::RangeError>(())
/// ```
pub fn hnf_form<T: Int>(a: &IntMatrix<T>) -> Result<(IntMatrix<T>, usize), RangeError> {
    let mut h = a.clone();
    let rank = eliminate(&mut h, None)?;
    Ok((h, rank))
}

/// The shared Euclidean elimination: drives each column below its pivot to a
/// single smallest entry, then reduces above the pivot into its range. `u`,
/// when supplied, receives every row operation, which is what makes `hnf`'s
/// transform a certificate for the form `hnf_form` returns.
fn eliminate<T: Int>(
    h: &mut IntMatrix<T>,
    mut u: Option<&mut IntMatrix<T>>,
) -> Result<usize, RangeError> {
    let rows = h.rows();
    let cols = h.cols();
    let mut pivot_row = 0usize;

    for col in 0..cols {
        if pivot_row >= rows {
            break;
        }

        // Drive the column below `pivot_row` to a single nonzero entry. Each
        // pass either finishes the column or strictly reduces the pivot.
        while let Some(smallest) = smallest_nonzero(h, pivot_row, rows, col)? {
            h.swap_rows(pivot_row, smallest);
            if let Some(u) = u.as_mut() {
                u.swap_rows(pivot_row, smallest);
            }

            let pivot = h.get(pivot_row, col);
            let mut cleared = true;
            for i in pivot_row + 1..rows {
                let entry = h.get(i, col);
                if entry.is_zero() {
                    continue;
                }
                let q = div_nearest(entry, pivot)?;
                h.row_sub_mul(i, pivot_row, q)?;
                if let Some(u) = u.as_mut() {
                    u.row_sub_mul(i, pivot_row, q)?;
                }
                if !h.get(i, col).is_zero() {
                    cleared = false;
                }
            }
            if cleared {
                break;
            }
        }

        if h.get(pivot_row, col).is_zero() {
            continue;
        }

        if h.get(pivot_row, col).is_negative() {
            h.negate_row(pivot_row)?;
            if let Some(u) = u.as_mut() {
                u.negate_row(pivot_row)?;
            }
        }

        // Reduce above the pivot into `[0, pivot)`. Rows above have zeros in
        // every earlier pivot column, so this cannot disturb them.
        let pivot = h.get(pivot_row, col);
        for i in 0..pivot_row {
            let entry = h.get(i, col);
            if entry.is_zero() {
                continue;
            }
            let q = entry.try_div_floor(pivot)?;
            h.row_sub_mul(i, pivot_row, q)?;
            if let Some(u) = u.as_mut() {
                u.row_sub_mul(i, pivot_row, q)?;
            }
        }

        pivot_row += 1;
    }

    Ok(pivot_row)
}

/// Index of the row in `start..end` whose entry in `col` is nonzero and
/// smallest in absolute value.
fn smallest_nonzero<T: Int>(
    m: &IntMatrix<T>,
    start: usize,
    end: usize,
    col: usize,
) -> Result<Option<usize>, RangeError> {
    let mut best: Option<(usize, T)> = None;
    for i in start..end {
        let v = m.get(i, col);
        if v.is_zero() {
            continue;
        }
        let magnitude = v.try_abs()?;
        if best.is_none_or(|(_, b)| magnitude < b) {
            best = Some((i, magnitude));
        }
    }
    Ok(best.map(|(i, _)| i))
}

/// Hermite Normal Form of a square nonsingular matrix, computed modulo its
/// determinant.
///
/// Returns `h` only — there is no transform on this path, which is the whole
/// point. The elimination is shared with [`hnf_mod_exponent`]: the
/// determinant is the modulus the augmentation can always supply.
///
/// # Why this exists next to [`hnf`]
///
/// Euclidean Hermite reduction suffers a well-known coefficient explosion: on a
/// random 8-by-8 basis with entries below 10, intermediates already exceed
/// `i64`, and by dimension 12 they exceed `i128` — even though the *answer*
/// stays small. Carrying the unimodular transform is what forces those
/// intermediates to be materialized.
///
/// Dropping the transform admits a much better algorithm. Since
/// `d·Z^n ⊆ Λ` whenever `d` is the lattice determinant, the rows of `d·I` are
/// themselves lattice vectors, so *every intermediate entry may be reduced
/// modulo `d` at any time* without changing the lattice. Entries stay in
/// `[0, d)` and intermediates below `d²`, independent of dimension. For the
/// lattices this crate exists to serve — `Z^n`, `D_n`, `A_n`, `E_8`, with
/// determinants of 1, 4, `n+1`, and 1 — that bound is trivial at any dimension.
///
/// This is the Domich–Kannan–Trotter modular approach, in the stacked form
/// `[A; d·I]`.
///
/// # Errors
///
/// - [`ReduceError::Singular`] if the matrix is not invertible over the
///   rationals, since there is then no determinant to reduce by.
/// - [`ReduceError::Range`] carrying [`RangeError::Shape`] if the matrix is not
///   square, or [`RangeError::Overflow`] if `d²` does not fit the element
///   width. That is a far weaker requirement than [`hnf`]'s.
///
/// # Examples
///
/// ```
/// use lattica::int::{IntMatrix, hnf_mod_det};
///
/// // The D_2 lattice: {x in Z^2 : x0 + x1 even}, determinant 2.
/// let a = IntMatrix::<i64>::from_rows(2, 2, &[1, 1, 1, -1])?;
/// let h = hnf_mod_det(&a)?;
/// assert_eq!(h.row(0), &[1, 1]);
/// assert_eq!(h.row(1), &[0, 2]);
/// # Ok::<(), lattica::ReduceError>(())
/// ```
pub fn hnf_mod_det<T: Int>(a: &IntMatrix<T>) -> Result<IntMatrix<T>, ReduceError> {
    let dim = a.rows();
    if a.cols() != dim {
        return Err(RangeError::Shape {
            expected: dim,
            found: a.cols(),
        }
        .into());
    }
    if dim == 0 {
        return Ok(a.clone());
    }

    let modulus = det(a)?.try_abs().map_err(ReduceError::from)?;
    if modulus.is_zero() {
        return Err(ReduceError::Singular);
    }

    // Stack `A` over `d·I` where `d` is the determinant. The added rows are
    // lattice vectors, so they change nothing, and their presence is what
    // licenses reduction modulo `d`.
    let mut work = IntMatrix::<T>::zeros(2 * dim, dim).map_err(ReduceError::from)?;
    // Those rows carry `d` itself, not `d mod d`: a zero row would contribute
    // nothing, and `d` is precisely the generator being added.
    for i in 0..dim {
        for j in 0..dim {
            work.set(i, j, reduce_mod(a.get(i, j), modulus)?);
        }
        work.set(dim + i, i, modulus);
    }

    modular_eliminate(&mut work, modulus, dim).map_err(|error| match error {
        // A zero column would contradict `d * e_col` being in the row space:
        // the same tripwire the inline loop used to carry, reported here as
        // the singular case it stands for.
        RangeError::InexactDivision => ReduceError::Singular,
        other => ReduceError::from(other),
    })?;

    IntMatrix::<T>::from_rows(dim, dim, &work.as_slice()[..dim * dim]).map_err(ReduceError::from)
}

/// Hermite Normal Form of the row space augmented by `exponent * I`,
/// computed modulo `exponent`.
///
/// The result is the square upper-triangular Hermite form of
/// `rowspan([a; exponent * I])` — the integer row space of `a` with
/// `exponent * Z^n` added — as an `n`-by-`n` matrix where `n` is the number
/// of columns of `a`. Like [`hnf_mod_det`], this path drops the transform and
/// reduces every intermediate entry modulo the exponent: the appended rows put
/// `exponent * e_j` in the row space, which licenses that reduction at every
/// step and keeps entries in `[0, exponent)` and intermediates below
/// `exponent²`, independent of the generator count.
///
/// # Augmentation semantics
///
/// The augmented row space is generally *larger* than `rowspan(a)`: it equals
/// it exactly when `exponent * Z^n` is contained in `rowspan(a)`, that is,
/// when every row of `exponent * I` is an integer combination of the rows of
/// `a`. The augmentation is not free. A caller who needs the Hermite form of
/// `rowspan(a)` alone must supply an exponent whose lattice sits inside it —
/// for square nonsingular `a`, `|det a|` does, and then this function and
/// [`hnf_mod_det`] return the same form.
///
/// # Errors
///
/// - [`RangeError::Overflow`] with [`Op::Div`] if `exponent` is not positive:
///   the reduction takes representatives in `[0, exponent)`, a residue system
///   that exists only for a positive modulus, so a non-positive exponent is
///   reported as the division overflow the reduction would raise.
/// - [`RangeError::Dimension`] if the stacked generator matrix exceeds the
///   maximum dimension.
/// - [`RangeError::Overflow`] if an intermediate exceeds the element width;
///   intermediates are bounded by `exponent²`, a far weaker requirement than
///   [`hnf`]'s.
/// - [`RangeError::InexactDivision`] is unreachable on valid input: it marks
///   the internal-invariant violation of a column going empty despite the
///   augmentation rows, which would mean `exponent * Z^n` was not in the row
///   space after all.
///
/// # Examples
///
/// ```
/// use lattica::int::{IntMatrix, hnf_mod_exponent};
///
/// // 2Z^2 augmented by 3Z^2 is all of Z^2: coordinatewise gcd(2, 3) = 1.
/// let a = IntMatrix::<i64>::from_rows(2, 2, &[2, 0, 0, 2])?;
/// assert_eq!(hnf_mod_exponent(&a, 3)?, IntMatrix::identity(2)?);
/// # Ok::<(), lattica::RangeError>(())
/// ```
pub fn hnf_mod_exponent<T: Int>(a: &IntMatrix<T>, exponent: T) -> Result<IntMatrix<T>, RangeError> {
    if exponent <= T::ZERO {
        return Err(RangeError::Overflow {
            op: Op::Div,
            width_bits: T::WIDTH_BITS,
        });
    }

    let rows = a.rows();
    let cols = a.cols();
    let mut work = IntMatrix::<T>::zeros(rows + cols, cols)?;
    for i in 0..rows {
        for j in 0..cols {
            work.set(i, j, reduce_mod(a.get(i, j), exponent)?);
        }
    }
    // The augmentation rows carry `exponent` itself, not `exponent mod
    // exponent`: they are precisely the generators being added.
    for i in 0..cols {
        work.set(rows + i, i, exponent);
    }

    modular_eliminate(&mut work, exponent, cols)?;

    IntMatrix::<T>::from_rows(cols, cols, &work.as_slice()[..cols * cols])
}

/// The shared modular elimination behind [`hnf_mod_det`] and
/// [`hnf_mod_exponent`].
///
/// `work` holds the stacked generators, with the first `pivots` columns driven
/// to upper-triangular form. Every entry is expected to sit in `[0, modulus)`
/// except the appended `modulus * I` rows, which carry `modulus` itself. Each
/// pass of a column swaps the column's smallest nonzero entry up to the pivot
/// row, reduces every entry below it to a remainder modulo the pivot, and
/// re-normalizes the whole row into `[0, modulus)`. That normalization
/// subtracts a multiple of `modulus` from single entries and preserves the
/// row space exactly, because `modulus * e_j` is in it — that is what the
/// augmentation rows supply.
///
/// Rows `pivots..` end zero, so the leading `pivots`-by-`pivots` block is the
/// complete form. A column going entirely empty contradicts
/// `modulus * e_col` being in the row space and is reported as
/// [`RangeError::InexactDivision`], the crate's internal-invariant violation;
/// each entry point translates it into its own error vocabulary.
fn modular_eliminate<T: Int>(
    work: &mut IntMatrix<T>,
    modulus: T,
    pivots: usize,
) -> Result<(), RangeError> {
    let total = work.rows();
    for col in 0..pivots {
        loop {
            let Some(smallest) = smallest_nonzero(work, col, total, col)? else {
                return Err(RangeError::InexactDivision);
            };
            work.swap_rows(col, smallest);

            let pivot = work.get(col, col);
            let mut cleared = true;
            for i in col + 1..total {
                let entry = work.get(i, col);
                if entry.is_zero() {
                    continue;
                }
                // Entries are non-negative here, so truncation is the floor and
                // the remainder descends in `[0, pivot)`.
                let q = entry.try_div_trunc(pivot)?;
                work.row_sub_mul(i, col, q)?;
                reduce_row_mod(work, i, modulus)?;
                if !work.get(i, col).is_zero() {
                    cleared = false;
                }
            }
            if cleared {
                break;
            }
        }

        let pivot = work.get(col, col);
        for i in 0..col {
            let entry = work.get(i, col);
            if entry.is_zero() {
                continue;
            }
            let q = entry.try_div_floor(pivot)?;
            work.row_sub_mul(i, col, q)?;
            reduce_row_mod(work, i, modulus)?;
        }
    }
    Ok(())
}

/// The representative of `v` modulo `d` in `[0, d)`.
fn reduce_mod<T: Int>(v: T, d: T) -> Result<T, RangeError> {
    let r = v.try_rem_trunc(d)?;
    if r.is_negative() { r.try_add(d) } else { Ok(r) }
}

/// Reduces every entry of one row into `[0, d)`.
fn reduce_row_mod<T: Int>(m: &mut IntMatrix<T>, row: usize, d: T) -> Result<(), RangeError> {
    for j in 0..m.cols() {
        let v = m.get(row, j);
        if v.is_negative() || v >= d {
            m.set(row, j, reduce_mod(v, d)?);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{Int, hnf, hnf_form, hnf_mod_det, hnf_mod_exponent};
    use crate::error::{Op, RangeError, ReduceError};
    use crate::int::{IntMatrix, MAX_DIM};

    #[test]
    fn identity_is_its_own_hermite_form() {
        let a = IntMatrix::<i64>::identity(4).unwrap();
        let r = hnf(&a).unwrap();
        assert_eq!(r.h, a);
        assert_eq!(r.rank, 4);
    }

    #[test]
    fn a_unimodular_basis_reduces_to_the_identity() {
        // det = 1, so this generates all of Z^2.
        let a = IntMatrix::<i64>::from_rows(2, 2, &[3, 5, 1, 2]).unwrap();
        let r = hnf(&a).unwrap();
        assert_eq!(r.h, IntMatrix::identity(2).unwrap());
        assert_eq!(r.u.mul(&a).unwrap(), r.h);
        assert_eq!(r.u.det().unwrap().abs(), 1);
    }

    #[test]
    fn rank_deficient_input_leaves_trailing_zero_rows() {
        // Row 2 is row 0 plus row 1.
        let a = IntMatrix::<i64>::from_rows(3, 3, &[1, 2, 3, 4, 5, 6, 5, 7, 9]).unwrap();
        let r = hnf(&a).unwrap();
        assert_eq!(r.rank, 2);
        assert_eq!(r.h.row(2), &[0, 0, 0]);
        assert_eq!(r.u.mul(&a).unwrap(), r.h);
    }

    #[test]
    fn entries_above_a_pivot_are_reduced_into_range() {
        let a = IntMatrix::<i64>::from_rows(2, 2, &[1, 17, 0, 5]).unwrap();
        let r = hnf(&a).unwrap();
        // Pivots are (0,0) = 1 and (1,1) = 5; 17 reduces to 17 mod 5 = 2.
        assert_eq!(r.h.row(0), &[1, 2]);
        assert_eq!(r.h.row(1), &[0, 5]);
    }

    /// The explicit stack `[a; m * I]` that the modular functions build
    /// internally.
    fn stack_modulus<T: Int>(a: &IntMatrix<T>, m: T) -> IntMatrix<T> {
        let n = a.cols();
        let mut stacked = IntMatrix::zeros(a.rows() + n, n).unwrap();
        for i in 0..a.rows() {
            for j in 0..n {
                stacked.set(i, j, a.get(i, j));
            }
        }
        for i in 0..n {
            stacked.set(a.rows() + i, i, m);
        }
        stacked
    }

    /// The leading `n`-by-`n` block of a stacked form.
    fn top_square<T: Int>(m: &IntMatrix<T>, n: usize) -> IntMatrix<T> {
        IntMatrix::from_rows(n, n, &m.as_slice()[..n * n]).unwrap()
    }

    #[test]
    fn modular_exponent_agrees_with_the_euclidean_form_of_the_same_stack() {
        // Rectangular, zero-row, composite-exponent, negative-entry, and
        // non-dividing inputs, each checked against the independent Euclidean
        // reduction of the explicit stack.
        let cases: Vec<(IntMatrix<i64>, i64)> = vec![
            (IntMatrix::from_rows(1, 2, &[3, 1]).unwrap(), 2),
            (IntMatrix::from_rows(2, 3, &[1, 2, 3, 4, 5, 6]).unwrap(), 5),
            (IntMatrix::from_rows(0, 3, &[]).unwrap(), 4),
            (IntMatrix::from_rows(3, 1, &[2, 4, 6]).unwrap(), 3),
            (IntMatrix::from_rows(2, 2, &[3, 0, 0, 3]).unwrap(), 6),
            (IntMatrix::from_rows(2, 2, &[-4, 5, 2, -3]).unwrap(), 5),
            (IntMatrix::from_rows(1, 3, &[4, 6, 8]).unwrap(), 7),
            (
                IntMatrix::from_rows(4, 2, &[1, 0, 0, 1, 1, 1, 2, -1]).unwrap(),
                4,
            ),
        ];
        for (a, m) in cases {
            let modular = hnf_mod_exponent(&a, m).unwrap();
            let (form, rank) = hnf_form(&stack_modulus(&a, m)).unwrap();
            assert_eq!(rank, a.cols(), "stack must have full rank");
            assert_eq!(
                modular,
                top_square(&form, a.cols()),
                "a = {:?}",
                a.as_slice()
            );
        }
    }

    #[test]
    fn modular_exponent_augments_instead_of_preserving_the_row_space() {
        // The augmented row space coincides with rowspan(a) only when
        // exponent * Z^n sits inside it; otherwise the augmentation strictly
        // enlarges the lattice.
        let a = IntMatrix::<i64>::from_rows(1, 2, &[3, 1]).unwrap();
        // rowspan(a) = Z(3, 1), whose Hermite form is [[3, 1]].
        assert_eq!(
            hnf(&a).unwrap().h,
            IntMatrix::from_rows(1, 2, &[3, 1]).unwrap()
        );
        // Augmenting by 2Z^2 adds (1, 1) = (3, 1) - (2, 0).
        assert_eq!(
            hnf_mod_exponent(&a, 2).unwrap(),
            IntMatrix::from_rows(2, 2, &[1, 1, 0, 2]).unwrap()
        );
        // 2Z^2 + 3Z^2 = Z^2: the augmentation collapses to the full lattice.
        let scaled = IntMatrix::<i64>::from_rows(2, 2, &[2, 0, 0, 2]).unwrap();
        assert_eq!(
            hnf_mod_exponent(&scaled, 3).unwrap(),
            IntMatrix::identity(2).unwrap()
        );
    }

    #[test]
    fn modular_exponent_rejects_a_non_positive_exponent() {
        let a = IntMatrix::<i64>::from_rows(1, 2, &[3, 1]).unwrap();
        let overflow = RangeError::Overflow {
            op: Op::Div,
            width_bits: 64,
        };
        assert_eq!(hnf_mod_exponent(&a, 0), Err(overflow));
        assert_eq!(hnf_mod_exponent(&a, -1), Err(overflow));
    }

    #[test]
    fn modular_exponent_rejects_a_stack_beyond_the_maximum_dimension() {
        // 1024 generator rows plus the identity rows exceed MAX_DIM.
        let a = IntMatrix::<i64>::zeros(MAX_DIM, 1).unwrap();
        assert_eq!(
            hnf_mod_exponent(&a, 2),
            Err(RangeError::Dimension {
                requested: MAX_DIM + 1,
                max: MAX_DIM
            })
        );
    }

    #[test]
    fn modular_det_and_modular_exponent_agree_at_the_determinant() {
        // For square nonsingular a, |det a| is exactly the modulus that makes
        // the augmentation redundant, so the two entry points must coincide.
        let a = IntMatrix::<i64>::from_rows(2, 2, &[1, 1, 1, -1]).unwrap();
        let modulus = a.det().unwrap().abs();
        assert_eq!(
            hnf_mod_det(&a).unwrap(),
            hnf_mod_exponent(&a, modulus).unwrap()
        );
        // The singular case stays singular on the determinant path only.
        let singular = IntMatrix::<i64>::from_rows(3, 3, &[1, 2, 3, 4, 5, 6, 5, 7, 9]).unwrap();
        assert_eq!(hnf_mod_det(&singular), Err(ReduceError::Singular));
    }
}
