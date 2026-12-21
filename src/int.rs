//! Exact fixed-width integer arithmetic and integer linear algebra.
//!
//! # Why there are no operators
//!
//! [`Int`] deliberately does not require `Add`, `Sub`, or `Mul`. In release
//! builds those wrap silently, and a wrapped intermediate in a determinant or a
//! Hermite normal form yields a *plausible* wrong answer: the shape is right,
//! the unimodularity check may even pass, and the lattice it describes is not
//! the one the caller has. Every arithmetic method here returns
//! `Result<_, RangeError>` so that outcome is unrepresentable rather than
//! merely discouraged.
//!
//! The cost is verbose implementation code. That is the correct trade for a
//! layer whose entire value is being exactly right.
//!
//! # Growth
//!
//! Fraction-free elimination and Hermite reduction grow intermediates roughly
//! with the subdeterminants of the input, so entry magnitude — not dimension
//! alone — decides whether a problem fits. Stored elements keep their declared
//! width; there is no arbitrary-precision or floating-point fallback. An
//! overflow is a [`RangeError::Overflow`] naming the width it exceeded.
//!
//! The fraction-free updates carry a private width companion: in an update
//! `(a * b - c * d) / den` the pre-division operands `a * b` and `c * d` are
//! products of minors and can exceed the stored width even when the quotient —
//! itself a minor — fits, so the products are evaluated one width step above
//! the coordinate type: `i64` for `i32`, `i128` for `i64`. `i128` has no
//! wider transient; its checked arithmetic is the whole budget.

pub(crate) mod det;
mod hnf;
mod matrix;
mod snf;

pub use det::{adjugate, det};
pub use hnf::{Hnf, hnf, hnf_form, hnf_mod_det, hnf_mod_exponent};
pub use matrix::{IntMatrix, MAX_DIM};
pub use snf::invariant_factors;

use crate::error::{Op, RangeError};

mod sealed {
    /// Prevents third-party implementations of [`super::Int`].
    pub trait Sealed {}
    impl Sealed for i32 {}
    impl Sealed for i64 {}
    impl Sealed for i128 {}
}

/// A signed fixed-width integer usable as an exact lattice coordinate.
///
/// Implemented for `i32`, `i64`, and `i128`, and sealed: this is a closed set
/// describing the widths this crate supports, not an extensible numeric tower.
///
/// Every fallible operation returns [`RangeError`] rather than wrapping,
/// saturating, or panicking. See the [module documentation](self) for why.
pub trait Int:
    sealed::Sealed
    + Copy
    + Eq
    + Ord
    + core::fmt::Debug
    + core::fmt::Display
    + core::hash::Hash
    + Send
    + Sync
    + 'static
{
    /// The additive identity.
    const ZERO: Self;
    /// The multiplicative identity.
    const ONE: Self;
    /// Width of this type in bits.
    const WIDTH_BITS: u32;

    /// Converts from a small signed constant.
    fn from_i8(value: i8) -> Self;

    /// Widens to `i128` without loss.
    fn widen(self) -> i128;

    /// Narrows from `i128`, or reports the overflow.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] if `value` does not fit this type.
    fn narrow(value: i128) -> Result<Self, RangeError>;

    /// Checked addition.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] on overflow.
    fn try_add(self, rhs: Self) -> Result<Self, RangeError>;

    /// Checked subtraction.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] on overflow.
    fn try_sub(self, rhs: Self) -> Result<Self, RangeError>;

    /// Checked multiplication.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] on overflow.
    fn try_mul(self, rhs: Self) -> Result<Self, RangeError>;

    /// Checked negation.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] for the type minimum, which has no positive
    /// counterpart.
    fn try_neg(self) -> Result<Self, RangeError>;

    /// Checked absolute value.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] for the type minimum.
    fn try_abs(self) -> Result<Self, RangeError>;

    /// Truncating division, rounding the quotient toward zero.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] on division by zero or on `MIN / -1`.
    fn try_div_trunc(self, rhs: Self) -> Result<Self, RangeError>;

    /// Remainder of [`try_div_trunc`](Int::try_div_trunc), taking the sign of
    /// the dividend.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] on division by zero or on `MIN % -1`.
    fn try_rem_trunc(self, rhs: Self) -> Result<Self, RangeError>;

    /// Division rounding the quotient toward negative infinity, for either
    /// sign of divisor.
    ///
    /// With a positive divisor this is the map that puts the corresponding
    /// remainder in `[0, rhs)`, which is what Hermite reduction above a pivot
    /// requires.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] on division by zero or on `MIN / -1`.
    fn try_div_floor(self, rhs: Self) -> Result<Self, RangeError>;

    /// Division that is required to leave no remainder.
    ///
    /// # Errors
    ///
    /// [`RangeError::Overflow`] on division by zero, and
    /// [`RangeError::InexactDivision`] if the division is not exact.
    fn try_div_exact(self, rhs: Self) -> Result<Self, RangeError>;

    /// Returns `true` if this is zero.
    fn is_zero(self) -> bool;

    /// Returns `true` if this is strictly negative.
    fn is_negative(self) -> bool;
}

macro_rules! impl_int {
    ($($t:ty),* $(,)?) => {$(
        impl Int for $t {
            const ZERO: Self = 0;
            const ONE: Self = 1;
            const WIDTH_BITS: u32 = <$t>::BITS;

            #[inline]
            fn from_i8(value: i8) -> Self {
                Self::from(value)
            }

            #[inline]
            fn widen(self) -> i128 {
                i128::from(self)
            }

            #[inline]
            fn narrow(value: i128) -> Result<Self, RangeError> {
                Self::try_from(value).map_err(|_| RangeError::Overflow {
                    op: Op::Mul,
                    width_bits: <$t>::BITS,
                })
            }

            #[inline]
            fn try_add(self, rhs: Self) -> Result<Self, RangeError> {
                self.checked_add(rhs).ok_or(RangeError::Overflow {
                    op: Op::Add,
                    width_bits: <$t>::BITS,
                })
            }

            #[inline]
            fn try_sub(self, rhs: Self) -> Result<Self, RangeError> {
                self.checked_sub(rhs).ok_or(RangeError::Overflow {
                    op: Op::Sub,
                    width_bits: <$t>::BITS,
                })
            }

            #[inline]
            fn try_mul(self, rhs: Self) -> Result<Self, RangeError> {
                self.checked_mul(rhs).ok_or(RangeError::Overflow {
                    op: Op::Mul,
                    width_bits: <$t>::BITS,
                })
            }

            #[inline]
            fn try_neg(self) -> Result<Self, RangeError> {
                self.checked_neg().ok_or(RangeError::Overflow {
                    op: Op::Neg,
                    width_bits: <$t>::BITS,
                })
            }

            #[inline]
            fn try_abs(self) -> Result<Self, RangeError> {
                self.checked_abs().ok_or(RangeError::Overflow {
                    op: Op::Neg,
                    width_bits: <$t>::BITS,
                })
            }

            #[inline]
            fn try_div_trunc(self, rhs: Self) -> Result<Self, RangeError> {
                self.checked_div(rhs).ok_or(RangeError::Overflow {
                    op: Op::Div,
                    width_bits: <$t>::BITS,
                })
            }

            #[inline]
            fn try_rem_trunc(self, rhs: Self) -> Result<Self, RangeError> {
                self.checked_rem(rhs).ok_or(RangeError::Overflow {
                    op: Op::Div,
                    width_bits: <$t>::BITS,
                })
            }

            #[inline]
            fn try_div_floor(self, rhs: Self) -> Result<Self, RangeError> {
                let q = self.try_div_trunc(rhs)?;
                let r = self.try_rem_trunc(rhs)?;
                // Truncation rounds toward zero; when the remainder is nonzero
                // and disagrees in sign with the divisor, that is one step
                // above the floor.
                if r != 0 && (r < 0) != (rhs < 0) {
                    q.try_sub(1)
                } else {
                    Ok(q)
                }
            }

            #[inline]
            fn try_div_exact(self, rhs: Self) -> Result<Self, RangeError> {
                if self.try_rem_trunc(rhs)? != 0 {
                    return Err(RangeError::InexactDivision);
                }
                self.try_div_trunc(rhs)
            }

            #[inline]
            fn is_zero(self) -> bool {
                self == 0
            }

            #[inline]
            fn is_negative(self) -> bool {
                self < 0
            }
        }
    )*};
}

impl_int!(i32, i64, i128);

/// Fraction-free update `(a * b - c * d) / den`: the one arithmetic shape
/// every fraction-free elimination in this module reduces to.
///
/// The division is required to be exact — by Sylvester's identity the
/// quotient is itself a minor of the input — so a nonzero remainder is
/// [`RangeError::InexactDivision`], which names a broken invariant rather
/// than bad input. The quotient is narrowed back to `T`; a quotient that does
/// not fit reports [`RangeError::Overflow`] at `T`'s width.
///
/// The products are evaluated at a transient width chosen by `T`: `i64` for
/// `i32`, `i128` for `i64` and `i128`. The pre-division operands are products
/// of minors, so they can exceed the stored width even when the quotient
/// fits; a transient failure reports the transient width. `i128` has no wider
/// transient, so for it the checked `i128` arithmetic is the whole budget and
/// reports `Overflow` at 128 bits. A zero divisor reports
/// [`RangeError::Overflow`] with [`Op::Div`] at the transient width, and a
/// `MIN / -1` quotient fails the same way through the checked division.
#[inline]
pub(crate) fn ff_update<T: Int>(a: T, b: T, c: T, d: T, den: T) -> Result<T, RangeError> {
    if T::WIDTH_BITS == 32 {
        return ff_update_i32(a, b, c, d, den);
    }
    if let (Ok(a64), Ok(b64), Ok(c64), Ok(d64), Ok(den64)) = (
        i64::try_from(a.widen()),
        i64::try_from(b.widen()),
        i64::try_from(c.widen()),
        i64::try_from(d.widen()),
        i64::try_from(den.widen()),
    ) && den64 != 0
        && let Some(product) = a64.checked_mul(b64)
        && let Some(other) = c64.checked_mul(d64)
        && let Some(numerator) = product.checked_sub(other)
    {
        if den64 == 1 {
            return T::narrow(i128::from(numerator));
        }
        if let Some(remainder) = numerator.checked_rem(den64) {
            if remainder != 0 {
                return Err(RangeError::InexactDivision);
            }
            // A successful `checked_rem` rules out `(i64::MIN, -1)`, so
            // division cannot overflow `i64`.
            return T::narrow(i128::from(numerator / den64));
        }
    }
    ff_update_at_width(a, b, c, d, den, 128)
}

/// Exact `i64`-transient body of [`ff_update`] for 32-bit coordinates.
#[inline]
fn ff_update_i32<T: Int>(a: T, b: T, c: T, d: T, den: T) -> Result<T, RangeError> {
    // Widening an `i32` to `i64` is lossless, and `i32 * i32` always fits `i64`.
    let a64 = i64::try_from(a.widen()).expect("i32 fits in i64");
    let b64 = i64::try_from(b.widen()).expect("i32 fits in i64");
    let c64 = i64::try_from(c.widen()).expect("i32 fits in i64");
    let d64 = i64::try_from(d.widen()).expect("i32 fits in i64");
    let den64 = i64::try_from(den.widen()).expect("i32 fits in i64");
    let product = a64.checked_mul(b64).ok_or(RangeError::Overflow {
        op: Op::Mul,
        width_bits: 64,
    })?;
    let other = c64.checked_mul(d64).ok_or(RangeError::Overflow {
        op: Op::Mul,
        width_bits: 64,
    })?;
    let numerator = product.checked_sub(other).ok_or(RangeError::Overflow {
        op: Op::Sub,
        width_bits: 64,
    })?;
    if den64 == 0 {
        return Err(RangeError::Overflow {
            op: Op::Div,
            width_bits: 64,
        });
    }
    if den64 == 1 {
        return T::narrow(i128::from(numerator));
    }
    let remainder = numerator.checked_rem(den64).ok_or(RangeError::Overflow {
        op: Op::Div,
        width_bits: 64,
    })?;
    if remainder != 0 {
        return Err(RangeError::InexactDivision);
    }
    let quotient = numerator.checked_div(den64).ok_or(RangeError::Overflow {
        op: Op::Div,
        width_bits: 64,
    })?;
    T::narrow(i128::from(quotient))
}

/// The body of [`ff_update`] at an explicit transient width.
fn ff_update_at_width<T: Int>(
    a: T,
    b: T,
    c: T,
    d: T,
    den: T,
    transient_bits: u32,
) -> Result<T, RangeError> {
    let (a, b, c, d, den) = (a.widen(), b.widen(), c.widen(), d.widen(), den.widen());

    // The products and their difference are formed exactly in `i128` and each
    // step verified to fit the transient; that verification is exactly what
    // checked arithmetic at the transient width would decide.
    let product = transient_mul(a, b, transient_bits)?;
    let other = transient_mul(c, d, transient_bits)?;
    let numerator = transient_sub(product, other, transient_bits)?;

    // A zero divisor is an explicit overflow, never a panic or an inexact
    // division.
    if den.is_zero() {
        return Err(RangeError::Overflow {
            op: Op::Div,
            width_bits: transient_bits,
        });
    }
    if den == 1 {
        return T::narrow(numerator);
    }
    let remainder = numerator.checked_rem(den).ok_or(RangeError::Overflow {
        op: Op::Div,
        width_bits: transient_bits,
    })?;
    if remainder != 0 {
        return Err(RangeError::InexactDivision);
    }
    // `checked_div` catches `MIN / -1` for the `i128` transient; the range
    // check catches the same failure for the `i64` transient, where the
    // quotient `2^63` fits `i128` but not `i64`.
    let quotient = numerator.checked_div(den).ok_or(RangeError::Overflow {
        op: Op::Div,
        width_bits: 128,
    })?;
    if !fits_transient(quotient, transient_bits) {
        return Err(RangeError::Overflow {
            op: Op::Div,
            width_bits: transient_bits,
        });
    }
    T::narrow(quotient)
}

/// `true` when a widened value fits the transient width chosen for `T`.
fn fits_transient(value: i128, transient_bits: u32) -> bool {
    match transient_bits {
        64 => value >= i128::from(i64::MIN) && value <= i128::from(i64::MAX),
        _ => true,
    }
}

/// Checked product of two widened values, verified to fit the transient.
fn transient_mul(a: i128, b: i128, transient_bits: u32) -> Result<i128, RangeError> {
    let product = a.checked_mul(b).ok_or(RangeError::Overflow {
        op: Op::Mul,
        width_bits: 128,
    })?;
    if !fits_transient(product, transient_bits) {
        return Err(RangeError::Overflow {
            op: Op::Mul,
            width_bits: transient_bits,
        });
    }
    Ok(product)
}

/// Checked difference of two widened values, verified to fit the transient.
fn transient_sub(a: i128, b: i128, transient_bits: u32) -> Result<i128, RangeError> {
    let difference = a.checked_sub(b).ok_or(RangeError::Overflow {
        op: Op::Sub,
        width_bits: 128,
    })?;
    if !fits_transient(difference, transient_bits) {
        return Err(RangeError::Overflow {
            op: Op::Sub,
            width_bits: transient_bits,
        });
    }
    Ok(difference)
}

/// Greatest common divisor, always non-negative.
///
/// `gcd(0, 0)` is `0`.
///
/// # Errors
///
/// [`RangeError::Overflow`] if an intermediate absolute value does not fit,
/// which can only happen for the type minimum.
///
/// # Examples
///
/// ```
/// use lattica::int::gcd;
///
/// assert_eq!(gcd(-12i64, 18)?, 6);
/// assert_eq!(gcd(0i64, 0)?, 0);
/// # Ok::<(), lattica::RangeError>(())
/// ```
pub fn gcd<T: Int>(a: T, b: T) -> Result<T, RangeError> {
    // Checked absolute values preserve the exact `Overflow` error on `T::MIN`
    // and ensure both magnitudes fit in `0..=T::MAX`.
    let abs_a = a.try_abs()?.widen().unsigned_abs();
    let abs_b = b.try_abs()?.widen().unsigned_abs();
    let result = if let (Ok(left), Ok(right)) = (u64::try_from(abs_a), u64::try_from(abs_b)) {
        u128::from(binary_gcd_u64(left, right))
    } else {
        binary_gcd_u128(abs_a, abs_b)
    };
    let signed = i128::try_from(result).map_err(|_| RangeError::Overflow {
        op: Op::Neg,
        width_bits: 128,
    })?;
    T::narrow(signed)
}

/// Division-free binary gcd (Stein's algorithm) over `u64`.
#[inline]
pub(crate) fn binary_gcd_u64(mut x: u64, mut y: u64) -> u64 {
    if x == 0 {
        return y;
    }
    if y == 0 {
        return x;
    }
    if x == 1 || y == 1 {
        return 1;
    }
    let shift = (x | y).trailing_zeros();
    x >>= x.trailing_zeros();
    loop {
        y >>= y.trailing_zeros();
        if x > y {
            core::mem::swap(&mut x, &mut y);
        }
        y -= x;
        if y == 0 {
            return x << shift;
        }
    }
}

/// Division-free binary gcd (Stein's algorithm) over `u128`.
#[inline]
pub(crate) fn binary_gcd_u128(mut x: u128, mut y: u128) -> u128 {
    if x == 0 {
        return y;
    }
    if y == 0 {
        return x;
    }
    if x == 1 || y == 1 {
        return 1;
    }
    let shift = (x | y).trailing_zeros();
    x >>= x.trailing_zeros();
    loop {
        y >>= y.trailing_zeros();
        if x > y {
            core::mem::swap(&mut x, &mut y);
        }
        y -= x;
        if y == 0 {
            return x << shift;
        }
    }
}

/// Least common multiple, always non-negative.
///
/// `lcm(x, 0)` is `0`.
///
/// # Errors
///
/// [`RangeError::Overflow`] if the result does not fit.
pub fn lcm<T: Int>(a: T, b: T) -> Result<T, RangeError> {
    if a.is_zero() || b.is_zero() {
        return Ok(T::ZERO);
    }
    let g = gcd(a, b)?;
    a.try_div_exact(g)?.try_mul(b)?.try_abs()
}

/// Division rounding the quotient to the nearest integer, ties away from zero.
///
/// # Errors
///
/// [`RangeError::Overflow`] on division by zero or on an overflowing quotient.
///
/// The remainder `a - q * b` then satisfies `2|r| <= |b|`, which is what makes
/// the Euclidean elimination in [`hnf`] and [`invariant_factors`] halve their
/// pivot each round instead of stepping down by one. Growth control, not
/// aesthetics: it is the difference between terminating and overflowing.
pub fn div_nearest<T: Int>(a: T, b: T) -> Result<T, RangeError> {
    let q = a.try_div_trunc(b)?;
    let r = a.try_sub(q.try_mul(b)?)?;
    if r.is_zero() {
        return Ok(q);
    }
    let abs_r = r.try_abs()?;
    let abs_b = b.try_abs()?;
    // `2 * abs_r > abs_b` without forming the product, which could overflow.
    if abs_r > abs_b.try_sub(abs_r)? {
        if r.is_negative() == b.is_negative() {
            q.try_add(T::ONE)
        } else {
            q.try_sub(T::ONE)
        }
    } else {
        Ok(q)
    }
}

/// Output of the extended Euclidean algorithm.
///
/// The identity `g == s * a + t * b` holds exactly, with `g >= 0`. That makes
/// the pair `(s, t)` usable to build a unimodular elimination step, which is
/// how [`hnf`] keeps its transform provably determinant-preserving.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Xgcd<T: Int> {
    /// The greatest common divisor, non-negative.
    pub g: T,
    /// Bézout coefficient of the first argument.
    pub s: T,
    /// Bézout coefficient of the second argument.
    pub t: T,
}

/// Extended Euclidean algorithm.
///
/// # Errors
///
/// [`RangeError::Overflow`] if an intermediate does not fit.
///
/// # Examples
///
/// ```
/// use lattica::int::xgcd;
///
/// let r = xgcd(240i64, 46)?;
/// assert_eq!(r.g, 2);
/// assert_eq!(r.s * 240 + r.t * 46, r.g);
/// # Ok::<(), lattica::RangeError>(())
/// ```
// `g`, `s`, `t`, `q`, `r` are the canonical names for the extended Euclidean
// quantities; expanding them would obscure the algorithm, not clarify it.
#[allow(clippy::many_single_char_names)]
pub fn xgcd<T: Int>(a: T, b: T) -> Result<Xgcd<T>, RangeError> {
    let (mut old_r, mut r) = (a, b);
    let (mut old_s, mut s) = (T::ONE, T::ZERO);
    let (mut old_t, mut t) = (T::ZERO, T::ONE);

    while !r.is_zero() {
        let q = old_r.try_div_trunc(r)?;

        let next_r = old_r.try_sub(q.try_mul(r)?)?;
        old_r = r;
        r = next_r;

        let next_s = old_s.try_sub(q.try_mul(s)?)?;
        old_s = s;
        s = next_s;

        let next_t = old_t.try_sub(q.try_mul(t)?)?;
        old_t = t;
        t = next_t;
    }

    if old_r.is_negative() {
        old_r = old_r.try_neg()?;
        old_s = old_s.try_neg()?;
        old_t = old_t.try_neg()?;
    }

    Ok(Xgcd {
        g: old_r,
        s: old_s,
        t: old_t,
    })
}

#[cfg(test)]
mod tests {
    // The oracle here is `f64::floor` on values far below 2^53, where the
    // conversion is exact in both directions.
    #![allow(clippy::as_conversions, clippy::cast_possible_truncation)]
    use super::{Int, ff_update, gcd, lcm, xgcd};
    use crate::error::{Op, RangeError};

    #[test]
    fn floor_division_matches_the_mathematical_floor() {
        // Truncation and floor disagree exactly when the remainder is nonzero
        // and the operands differ in sign.
        for a in -20i64..=20 {
            for b in -20i64..=20 {
                if b == 0 {
                    continue;
                }
                let q = a.try_div_floor(b).unwrap();
                #[allow(clippy::cast_precision_loss)]
                let expected = ((a as f64) / (b as f64)).floor() as i64;
                assert_eq!(q, expected, "floor({a}/{b})");
                // The defining property: a - q*b lands in [0, |b|) for b > 0.
                if b > 0 {
                    let r = a - q * b;
                    assert!((0..b).contains(&r), "remainder {r} for {a}/{b}");
                }
            }
        }
    }

    #[test]
    fn exact_division_rejects_a_remainder() {
        assert_eq!(12i64.try_div_exact(4), Ok(3));
        assert_eq!(12i64.try_div_exact(5), Err(RangeError::InexactDivision));
    }

    #[test]
    fn type_minimum_has_no_absolute_value() {
        assert_eq!(
            i32::MIN.try_abs(),
            Err(RangeError::Overflow {
                op: Op::Neg,
                width_bits: 32
            })
        );
        assert_eq!(
            i64::MAX.try_add(1),
            Err(RangeError::Overflow {
                op: Op::Add,
                width_bits: 64
            })
        );
    }

    #[test]
    fn division_by_zero_is_an_error_not_a_panic() {
        assert!(1i64.try_div_trunc(0).is_err());
        assert!(1i64.try_rem_trunc(0).is_err());
        assert!(1i64.try_div_floor(0).is_err());
    }

    #[test]
    fn gcd_is_non_negative_and_divides_both() {
        for a in -30i64..=30 {
            for b in -30i64..=30 {
                let g = gcd(a, b).unwrap();
                assert!(g >= 0);
                if a == 0 && b == 0 {
                    assert_eq!(g, 0);
                    continue;
                }
                assert!(g > 0);
                assert_eq!(a % g, 0);
                assert_eq!(b % g, 0);
            }
        }
    }

    #[test]
    fn bezout_identity_holds_exactly() {
        for a in -40i64..=40 {
            for b in -40i64..=40 {
                let r = xgcd(a, b).unwrap();
                assert!(r.g >= 0);
                assert_eq!(r.s * a + r.t * b, r.g, "xgcd({a}, {b})");
                assert_eq!(r.g, gcd(a, b).unwrap());
            }
        }
    }

    #[test]
    fn lcm_agrees_with_the_product_over_the_gcd() {
        for a in 1i64..=40 {
            for b in 1i64..=40 {
                assert_eq!(lcm(a, b).unwrap(), a / gcd(a, b).unwrap() * b);
            }
        }
        assert_eq!(lcm(7i64, 0).unwrap(), 0);
    }

    #[test]
    fn fraction_free_update_matches_the_defining_identity() {
        // Oracle: direct i128 arithmetic over a small signed range.
        for a in -6i64..=6 {
            for b in -6..=6 {
                for c in -6..=6 {
                    for d in -6..=6 {
                        for den in [-3i64, -2, -1, 1, 2, 3] {
                            let numerator =
                                i128::from(a) * i128::from(b) - i128::from(c) * i128::from(d);
                            if numerator % i128::from(den) != 0 {
                                assert_eq!(
                                    ff_update(a, b, c, d, den),
                                    Err(RangeError::InexactDivision),
                                    "({a} * {b} - {c} * {d}) / {den}"
                                );
                            } else {
                                let expected = i64::try_from(numerator / i128::from(den)).unwrap();
                                assert_eq!(ff_update(a, b, c, d, den), Ok(expected));
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fraction_free_update_widens_per_coordinate_type() {
        // i32: the pre-division product 2^32 exceeds the element width while
        // the quotient 1 fits; the transient is i64.
        let p = 1i32 << 16;
        assert_eq!(ff_update(p, p, p - 1, p + 1, 1), Ok(1));
        // i64: the pre-division product 2^64 exceeds the element width; the
        // transient is i128.
        let p = 1i64 << 32;
        assert_eq!(ff_update(p, p, p - 1, p + 1, 1), Ok(1));
        // i128: no wider transient exists, so the product 2^128 is reported.
        let p = 1i128 << 64;
        assert_eq!(
            ff_update(p, p, p - 1, p + 1, 1),
            Err(RangeError::Overflow {
                op: Op::Mul,
                width_bits: 128
            })
        );
    }

    #[test]
    fn fraction_free_update_cancellation_and_divisor_edges() {
        // Exact cancellation: a * b == c * d, so the quotient is zero.
        assert_eq!(ff_update(4i64, 5, 10, 2, 3), Ok(0));
        // A quotient past the element width narrows with an error at T's width.
        assert_eq!(
            ff_update(1i32 << 20, 1i32 << 20, 0, 0, 1),
            Err(RangeError::Overflow {
                op: Op::Mul,
                width_bits: 32
            })
        );
        // Zero divisor: overflow at the transient width.
        assert_eq!(
            ff_update(1i32, 1, 0, 0, 0),
            Err(RangeError::Overflow {
                op: Op::Div,
                width_bits: 64
            })
        );
        assert_eq!(
            ff_update(1i64, 1, 0, 0, 0),
            Err(RangeError::Overflow {
                op: Op::Div,
                width_bits: 128
            })
        );
        // The i128 quotient fits the companion but not the final i64 element.
        assert_eq!(
            ff_update(1i64, i64::MIN, 0, 0, -1),
            Err(RangeError::Overflow {
                op: Op::Mul,
                width_bits: 64
            })
        );
        // i128::MIN / -1: the checked i128 division reports 128 bits.
        assert_eq!(
            ff_update(1i128, i128::MIN, 0, 0, -1),
            Err(RangeError::Overflow {
                op: Op::Div,
                width_bits: 128
            })
        );
        // Binary gcd edge cases across u64 and u128 paths.
        assert_eq!(super::binary_gcd_u64(0, 12), 12);
        assert_eq!(super::binary_gcd_u64(12, 0), 12);
        assert_eq!(super::binary_gcd_u64(1, 99), 1);
        assert_eq!(super::binary_gcd_u64(48, 18), 6);
        assert_eq!(super::binary_gcd_u128(0, 1u128 << 80), 1u128 << 80);
        assert_eq!(super::binary_gcd_u128(1u128 << 80, 0), 1u128 << 80);
        assert_eq!(super::binary_gcd_u128(1, 1u128 << 80), 1);
        assert_eq!(
            super::binary_gcd_u128(3 * (1u128 << 70), 5 * (1u128 << 70)),
            1u128 << 70
        );
        assert_eq!(gcd(3 * (1i128 << 70), 5 * (1i128 << 70)), Ok(1i128 << 70));
        // i32 fast path preserves inexact division and zero divisor errors.
        assert_eq!(
            ff_update(3i32, 3, 1, 1, 3),
            Err(RangeError::InexactDivision)
        );
        assert_eq!(ff_update(5i32, 6, 1, 2, 1), Ok(28));
    }
}
