//! Certified native-width determinant recovery after a Bareiss overflow.
//!
//! Row gcds factor out exactly. Hadamard bounds the remaining determinant by
//! the product of the rounded-up Euclidean row norms. Only a bound below half
//! the available CRT modulus is accepted; agreement across primes alone is
//! never a certificate. This bound may fail even when the answer fits.
//!
//! Each prime is below 2^32, so modular products fit u64. Four distinct primes
//! have a product below 2^128. During reconstruction, 0 <= x < M and
//! 0 <= correction < p imply x + M*correction < M*p < 2^128. Signed recovery
//! happens only once M > 2*bound, which puts the recovered magnitude below
//! 2^127. Restoring the extracted row factors is separately checked in u128,
//! including the asymmetric `i128::MIN` endpoint, before narrowing to `T`.

use crate::error::{Op, RangeError};
use crate::int::{Int, IntMatrix};

const PRIMES: [u32; 4] = [4_294_967_291, 4_294_967_279, 4_294_967_231, 4_294_967_197];

/// None means that the fixed reconstruction budget cannot certify an answer.
pub(super) fn recover<T: Int>(matrix: &IntMatrix<T>) -> Result<Option<T>, RangeError> {
    let n = matrix.rows();
    let mut divisors = Vec::with_capacity(n);
    for row in 0..n {
        let divisor = matrix.row(row).iter().fold(0, |common, value| {
            magnitude_gcd(common, value.widen().unsigned_abs())
        });
        if divisor == 0 {
            return Ok(Some(T::ZERO));
        }
        divisors.push(divisor);
    }
    let mut scale = 1u128;
    for &divisor in &divisors {
        let Some(product) = scale.checked_mul(divisor) else {
            return Ok(None);
        };
        scale = product;
    }

    let mut normalized = Vec::with_capacity(n * n);
    let mut bound = 1u128;
    for (row, &divisor) in divisors.iter().enumerate() {
        let mut squared_norm = 0u128;
        for value in matrix.row(row) {
            let value = value.widen();
            // A larger magnitude already makes its square exceed u128.
            let Ok(magnitude) = u64::try_from(value.unsigned_abs() / divisor) else {
                return Ok(None);
            };
            let square = u128::from(magnitude) * u128::from(magnitude);
            let Some(sum) = squared_norm.checked_add(square) else {
                return Ok(None);
            };
            squared_norm = sum;
            let signed = i128::from(magnitude);
            normalized.push(if value < 0 { -signed } else { signed });
        }
        let root = squared_norm.isqrt();
        let rounded_norm = root + u128::from(root * root != squared_norm);
        let Some(product) = bound.checked_mul(rounded_norm) else {
            return Ok(None);
        };
        bound = product;
    }
    // Every prefix product is below 2^128 because there are at most four
    // factors, each strictly below 2^32.
    let available = PRIMES.iter().fold(1u128, |m, &p| m * u128::from(p));
    if bound > available / 2 {
        return Ok(None);
    }

    let mut workspace = vec![0u64; n * n];
    let mut residue = 0u128;
    let mut modulus = 1u128;
    for prime in PRIMES {
        let prime = u64::from(prime);
        let observed = residue_det(&normalized, n, prime, &mut workspace);
        let old_residue =
            u64::try_from(residue % u128::from(prime)).expect("a residue is below its u32 prime");
        let old_modulus =
            u64::try_from(modulus % u128::from(prime)).expect("a residue is below its u32 prime");
        // Distinct primes make old_modulus nonzero; Fermat gives its inverse.
        let difference = (observed + prime - old_residue) % prime;
        let correction = difference * power_mod(old_modulus, prime - 2, prime) % prime;
        residue += modulus * u128::from(correction);
        modulus *= u128::from(prime);
        if bound <= modulus / 2 {
            let negative = residue > modulus / 2;
            let magnitude = if negative { modulus - residue } else { residue };
            return restore::<T>(magnitude, negative, scale).map(Some);
        }
    }
    unreachable!("the accepted bound fits the complete CRT modulus")
}

fn magnitude_gcd(mut left: u128, mut right: u128) -> u128 {
    while right != 0 {
        (left, right) = (right, left % right);
    }
    left
}

fn restore<T: Int>(magnitude: u128, negative: bool, scale: u128) -> Result<T, RangeError> {
    let overflow = || RangeError::Overflow {
        op: Op::Mul,
        width_bits: T::WIDTH_BITS,
    };
    let magnitude = magnitude.checked_mul(scale).ok_or_else(overflow)?;
    if negative && magnitude == 1u128 << 127 {
        return T::narrow(i128::MIN);
    }
    let magnitude = i128::try_from(magnitude).map_err(|_| overflow())?;
    T::narrow(if negative { -magnitude } else { magnitude })
}

fn power_mod(mut base: u64, mut exponent: u64, prime: u64) -> u64 {
    let mut result = 1;
    while exponent != 0 {
        if exponent & 1 != 0 {
            result = result * base % prime;
        }
        exponent >>= 1;
        base = base * base % prime;
    }
    result
}

/// Gaussian elimination in a prime field; a zero residue is not an integer
/// singularity claim, and merely contributes zero to CRT reconstruction.
fn residue_det(input: &[i128], n: usize, prime: u64, work: &mut [u64]) -> u64 {
    for (slot, &value) in work.iter_mut().zip(input) {
        *slot = u64::try_from(value.rem_euclid(i128::from(prime)))
            .expect("a residue is below its u32 prime");
    }
    let mut determinant = 1;
    for column in 0..n {
        let Some(pivot_row) = (column..n).find(|&row| work[row * n + column] != 0) else {
            return 0;
        };
        if pivot_row != column {
            for j in column..n {
                work.swap(column * n + j, pivot_row * n + j);
            }
            determinant = (prime - determinant) % prime;
        }
        let pivot = work[column * n + column];
        determinant = determinant * pivot % prime;
        let inverse = power_mod(pivot, prime - 2, prime);
        for row in column + 1..n {
            let leading = work[row * n + column];
            if leading == 0 {
                continue;
            }
            let factor = leading * inverse % prime;
            for j in column + 1..n {
                let product = factor * work[column * n + j] % prime;
                let slot = &mut work[row * n + j];
                *slot = (*slot + prime - product) % prime;
            }
            work[row * n + column] = 0;
        }
    }
    determinant
}

#[cfg(test)]
mod tests {
    use super::{PRIMES, recover};
    use crate::int::IntMatrix;

    #[test]
    fn reconstruction_primes_have_independent_trial_division_certificates() {
        for (index, &prime) in PRIMES.iter().enumerate() {
            assert!(PRIMES[..index].iter().all(|&other| other != prime));
            let prime = u64::from(prime);
            assert_ne!(prime % 2, 0);
            for divisor in (3..=prime.isqrt()).step_by(2) {
                assert_ne!(prime % divisor, 0);
            }
        }
    }

    #[test]
    fn prime_residues_agree_with_independent_cofactor_expansion() {
        let mut state = 0x54ab_9012_7743_ee19u64;
        for _ in 0..128 {
            let mut entries = [0i128; 9];
            for slot in &mut entries {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                *slot = i128::from(state % 25) - 12;
            }
            let top = &entries[..3];
            let middle = &entries[3..6];
            let bottom = &entries[6..];
            let expected = top[0] * (middle[1] * bottom[2] - middle[2] * bottom[1])
                - top[1] * (middle[0] * bottom[2] - middle[2] * bottom[0])
                + top[2] * (middle[0] * bottom[1] - middle[1] * bottom[0]);
            let matrix = IntMatrix::from_rows(3, 3, &entries).unwrap();
            assert_eq!(recover(&matrix).unwrap(), Some(expected));
        }
    }
    #[test]
    fn an_uncertifiable_bound_never_becomes_a_guessed_residue() {
        let high = 1i128 << 63;
        let matrix = IntMatrix::from_rows(2, 2, &[high, high - 1, high + 1, high]).unwrap();
        assert_eq!(recover(&matrix).unwrap(), None);
    }
}
