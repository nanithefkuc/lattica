//! Exact enumeration of short lattice vectors over an integral Gram matrix.
//!
//! # What makes this exact
//!
//! Enumeration needs a triangular factorization to prune with, and the obvious
//! one — a floating-point Cholesky — makes completeness a numerical argument
//! rather than a proof: a bound that is slightly too tight silently drops
//! vectors, and a dropped vector is a wrong kissing number that looks like a
//! plausible one.
//!
//! Instead this uses the fraction-free (Bareiss) factorization, which is
//! integral. Writing `D_k` for the `k`-by-`k` leading principal minor of the
//! block being factored, with `D_0 = 1`, and `U` for the Bareiss
//! upper-triangular form, the quadratic form separates exactly:
//!
//! ```text
//! c G cᵀ  =  Σ_k  S_k² / w_k,    S_k = Σ_{j ≥ k} U[k][j] · c_j
//! ```
//!
//! with every `S_k`, `U[k][j]` and `w_k` an integer. Two structures keep the
//! numbers small enough to matter. The Gram is first split along its zero
//! couplings into orthogonal connected components and each component is
//! factored on its own, so Bareiss minors never multiply across blocks that
//! cannot interact. Then every factorization row is divided by the greatest
//! common divisor of its own coefficients and its two adjacent minors, which
//! cancels the shared growth of scalar diagonals and structured blocks before
//! any denominator is formed.
//!
//! The walk carries the partial norm as a reduced nonnegative rational
//! `(num, den)` rather than one globally scaled integer. Each term is reduced
//! independently, cancelling factors before a square that would exceed the
//! working width; fraction addition cancels common denominator factors before
//! forming their product. There is no rounding, and completeness follows from
//! the exact arithmetic rather than an error budget.
//!
//! # What the ceiling does not cover
//!
//! Before row cancellation the last raw denominator is
//! `D_{n-1} · D_n = det(G)² · (G⁻¹)[n,n]`, and a skewed lattice still drives
//! tails, coordinates, and intermediate products toward the `i128` output
//! budget. Component splitting and row cancellation remove avoidable growth;
//! they do not make every intermediate fit for every radius. An irreducible
//! overflow is reported explicitly as [`EnumerationError::Range`], possibly
//! after some vectors were already emitted.
//!
//! Positive-definiteness falls out of the same factorization: `G` is positive
//! definite exactly when every pivot is positive (Sylvester), which the
//! factorization computes on the way past.
//!
//! # Relationship to the decoder
//!
//! This is not the decoder. It is exact, complete, integral, and enumerates a
//! *coordinate* ball; the Schnorr–Euchner enumeration that decoding needs works
//! over a real basis against a received vector and trades completeness for a
//! bounded node count. They solve different problems, and this one is the
//! oracle the other will be tested against.

use crate::basis::Gram;
use crate::error::{EnumerationError, Op, RangeError};
use crate::int::{Int, binary_gcd_u64, binary_gcd_u128, ff_update};

/// Default ceiling on nodes visited by one enumeration.
///
/// Generous enough that no well-conditioned lattice of interest approaches it,
/// low enough that a mistaken radius fails in seconds instead of hanging
/// (invariant I6).
pub const DEFAULT_NODE_BUDGET: u64 = 1 << 28;

/// A count of the short vectors of a lattice.
///
/// "Short" means nonzero with squared norm at most the enumeration radius. Each
/// vector and its negation are counted separately, matching the usual
/// convention for the kissing number.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct Census<T: Int> {
    /// Smallest nonzero squared norm found, or `None` for the zero lattice.
    pub min_norm_sq: Option<T>,
    /// Number of vectors attaining `min_norm_sq`: the kissing number.
    pub kissing_number: u64,
    /// Number of nonzero vectors within the enumeration radius.
    pub total: u64,
    /// Nodes visited, for cost reporting.
    pub nodes: u64,
}

/// Enumerates every nonzero lattice vector of squared norm at most
/// `radius_sq`, calling `visit` with its coordinate vector and exact squared
/// norm.
///
/// The enumeration is complete: no vector within the radius is skipped.
/// # Errors
/// - [`EnumerationError::NotALattice`] if `G` is not positive definite, which
///   means it does not describe a lattice.
/// - [`EnumerationError::InvalidRadius`] if `radius_sq` is negative.
/// - [`EnumerationError::EnumerationBudget`] if the node budget is exhausted.
/// - [`EnumerationError::Range`] if an intermediate exceeds `i128`.
///
/// Enumeration is not atomic: `visit` may already have run when a budget or
/// range error returns. Only a success return proves the count complete.
///
/// # Examples
///
/// ```
/// use lattica::basis::Gram;
/// use lattica::shortvec::{DEFAULT_NODE_BUDGET, for_each_short};
///
/// let g = Gram::<i64>::from_rows(2, &[2, -1, -1, 2]).unwrap();
/// let mut count = 0;
/// for_each_short(&g, 2, DEFAULT_NODE_BUDGET, |_coords, norm_sq| {
///     assert_eq!(norm_sq, 2);
///     count += 1;
/// }).unwrap();
/// assert_eq!(count, 6);
/// ```
pub fn for_each_short<T, F>(
    gram: &Gram<T>,
    radius_sq: i128,
    budget: u64,
    visit: F,
) -> Result<u64, EnumerationError>
where
    T: Int,
    F: FnMut(&[i128], i128),
{
    for_each_short_observed(gram, radius_sq, budget, visit, &mut Unobserved)
}

trait EnumerationObserver {
    fn node(&mut self) {}
    fn leaf(&mut self) {}
    fn tail_term(&mut self) {}
    fn leaf_norm(&mut self) {}
}

struct Unobserved;

impl EnumerationObserver for Unobserved {}

impl<O: EnumerationObserver> EnumerationObserver for &mut O {
    fn node(&mut self) {
        (**self).node();
    }

    fn leaf(&mut self) {
        (**self).leaf();
    }

    fn tail_term(&mut self) {
        (**self).tail_term();
    }

    fn leaf_norm(&mut self) {
        (**self).leaf_norm();
    }
}

/// Reusable enumeration buffers: the widened Gram factored in place into
/// normalized per-component triangular coefficients, the positive row
/// denominators, the optional common-denominator multipliers, the depth-first
/// coordinates, and the component bookkeeping (one label slot per index plus
/// a reusable member queue).
struct Buffers {
    upper: Vec<i128>,
    weights: Vec<i128>,
    multipliers_u64: Vec<u64>,
    multipliers_u128: Vec<u128>,
    coords: Vec<i128>,
    labels: Vec<usize>,
    members: Vec<usize>,
}

impl Buffers {
    fn new(n: usize) -> Self {
        Self {
            upper: vec![0i128; n * n],
            weights: vec![0i128; n],
            multipliers_u64: vec![0u64; n],
            multipliers_u128: vec![0u128; n],
            coords: vec![0i128; n],
            labels: vec![usize::MAX; n],
            members: Vec::with_capacity(n),
        }
    }
}

/// Enumerates nonzero vectors in one central half-space (`+v` only, never `-v`):
/// the highest-indexed nonzero coordinate is strictly positive.
pub(crate) fn for_each_half_space<T, F>(
    gram: &Gram<T>,
    radius_sq: i128,
    budget: u64,
    visit: F,
) -> Result<u64, EnumerationError>
where
    T: Int,
    F: FnMut(&[i128], i128),
{
    let n = gram.dim();
    if radius_sq < 0 {
        return Err(EnumerationError::InvalidRadius { radius_sq });
    }
    if n == 0 {
        return Ok(0);
    }
    let mut buffers = Buffers::new(n);
    enumerate_with_mode(
        &mut buffers,
        gram,
        radius_sq,
        budget,
        true,
        visit,
        &mut Unobserved,
    )
}

fn for_each_short_observed<T, F, O>(
    gram: &Gram<T>,
    radius_sq: i128,
    budget: u64,
    visit: F,
    observer: &mut O,
) -> Result<u64, EnumerationError>
where
    T: Int,
    F: FnMut(&[i128], i128),
    O: EnumerationObserver,
{
    let n = gram.dim();
    if radius_sq < 0 {
        // A negative squared radius is caller error. Answering it with an
        // empty enumeration would present nonsense as a proved fact, even
        // for the empty lattice.
        return Err(EnumerationError::InvalidRadius { radius_sq });
    }
    if n == 0 {
        return Ok(0);
    }
    let mut buffers = Buffers::new(n);
    enumerate_with_mode(
        &mut buffers,
        gram,
        radius_sq,
        budget,
        false,
        visit,
        observer,
    )
}

/// Depth-first enumeration over caller-owned buffers, sized at least for
/// `gram.dim()`: only the leading entries are read and written.
///
/// The Gram's dimension, the empty lattice, and the radius are validated by
/// the caller before any buffer is written.
fn enumerate_with<T, F, O>(
    buffers: &mut Buffers,
    gram: &Gram<T>,
    radius_sq: i128,
    budget: u64,
    visit: F,
    observer: &mut O,
) -> Result<u64, EnumerationError>
where
    T: Int,
    F: FnMut(&[i128], i128),
    O: EnumerationObserver,
{
    enumerate_with_mode(buffers, gram, radius_sq, budget, false, visit, observer)
}

fn enumerate_with_mode<T, F, O>(
    buffers: &mut Buffers,
    gram: &Gram<T>,
    radius_sq: i128,
    budget: u64,
    half_space: bool,
    visit: F,
    observer: &mut O,
) -> Result<u64, EnumerationError>
where
    T: Int,
    F: FnMut(&[i128], i128),
    O: EnumerationObserver,
{
    let n = gram.dim();
    if n == 0 {
        return Ok(0);
    }
    factor_into(buffers, gram, n)?;

    // When `lcm(weights) * radius_sq` fits in a single unsigned word (`u64`,
    // or `i128`), carry the partial norm as one integer scaled by `common_den`
    // and avoid per-node `gcd` calls altogether. Every child satisfies
    // `s^2 * mult[k] <= target - acc`, so intermediates never overflow.
    let common = common_denominator(&buffers.weights[..n], radius_sq);
    let Buffers {
        upper,
        weights,
        multipliers_u64,
        multipliers_u128,
        coords,
        ..
    } = buffers;

    if let Some((common_den, target)) = common {
        if let (Ok(common_u64), Ok(target_u64)) = (u64::try_from(common_den), u64::try_from(target))
        {
            for k in 0..n {
                let w = u64::try_from(weights[k]).expect("positive weight divides common_u64");
                multipliers_u64[k] = common_u64 / w;
            }
            let mut walk = Walk {
                upper,
                weights,
                n,
                radius: radius_sq,
                coords: &mut coords[..],
                budget,
                nodes: 0,
                observer,
                visit,
            };
            walk.descend_common_u64(
                n,
                0,
                0,
                half_space,
                common_den,
                target_u64,
                &multipliers_u64[..n],
            )?;
            return Ok(walk.nodes);
        }
        let target_u128 = u128::try_from(target).expect("nonnegative target fits in u128");
        let common_u128 = u128::try_from(common_den).expect("positive common_den fits in u128");
        for k in 0..n {
            let w = u128::try_from(weights[k]).expect("positive weight divides common_u128");
            multipliers_u128[k] = common_u128 / w;
        }
        let mut walk = Walk {
            upper,
            weights,
            n,
            radius: radius_sq,
            coords: &mut coords[..],
            budget,
            nodes: 0,
            observer,
            visit,
        };
        walk.descend_common_u128(
            n,
            0,
            0,
            half_space,
            common_den,
            target_u128,
            &multipliers_u128[..n],
        )?;
        return Ok(walk.nodes);
    }

    let mut walk = Walk {
        upper,
        weights,
        n,
        radius: radius_sq,
        coords: &mut coords[..],
        budget,
        nodes: 0,
        observer,
        visit,
    };
    // The root partial norm is zero over one.
    walk.descend(n, (0, 1), 0, half_space)?;
    Ok(walk.nodes)
}

/// Computes `lcm(weights)` and `lcm(weights) * radius_sq` when both fit in
/// positive `i128`, enabling the division-free integer partial-norm walk.
fn common_denominator(weights: &[i128], radius_sq: i128) -> Option<(i128, i128)> {
    let mut lcm = 1i128;
    for &w in weights {
        if w <= 0 {
            return None;
        }
        let g = gcd(lcm, w);
        lcm = lcm.checked_mul(w / g)?;
    }
    let target = radius_sq.checked_mul(lcm)?;
    if target < 0 {
        return None;
    }
    Some((lcm, target))
}
/// Finds the minimal squared norm and the kissing number of a lattice.
///
/// The enumeration radius is the smallest diagonal entry of `G`, which is the
/// squared norm of an actual basis vector and therefore an upper bound on the
/// minimal distance. Nothing is supplied by the caller and nothing is assumed
/// about the lattice: the constants come out of the enumeration.
///
/// # Errors
///
/// As [`for_each_short`].
///
/// # Panics
///
/// Never: the only `expect` is guarded by the zero-dimension early return
/// immediately above it.
pub fn census<T: Int>(gram: &Gram<T>, budget: u64) -> Result<Census<T>, EnumerationError> {
    census_core(&mut Buffers::new(gram.dim()), gram, budget, &mut Unobserved)
}

/// The census tally over caller-owned buffers: the diagonal-radius prologue
/// shared by [`census`], [`census_profiled`], and the reusable scratch.
///
/// Radius selection reads only the Gram; buffers are first written by the
/// factorization inside, which is also where a non-lattice is rejected.
fn census_core<T: Int, O: EnumerationObserver>(
    buffers: &mut Buffers,
    gram: &Gram<T>,
    budget: u64,
    observer: &mut O,
) -> Result<Census<T>, EnumerationError> {
    let n = gram.dim();
    if n == 0 {
        return Ok(Census {
            min_norm_sq: None,
            kissing_number: 0,
            total: 0,
            nodes: 0,
        });
    }

    let radius_sq = (0..n)
        .map(|i| gram.entry(i, i).widen())
        .min()
        .expect("dimension is nonzero");

    // Each diagonal entry is the squared norm of a basis vector, so a
    // positive-definite form has a strictly positive minimum. A nonpositive
    // one proves the input is not a lattice before a walk could report a
    // vacuous census for it.
    if radius_sq <= 0 {
        return Err(EnumerationError::NotALattice);
    }

    let mut best = i128::MAX;
    let mut at_best = 0u64;
    let mut total = 0u64;
    let nodes = enumerate_with(
        buffers,
        gram,
        radius_sq,
        budget,
        |_, norm_sq| {
            total += 1;
            if norm_sq < best {
                best = norm_sq;
                at_best = 1;
            } else if norm_sq == best {
                at_best += 1;
            }
        },
        observer,
    )?;

    let min_norm_sq = if total == 0 {
        None
    } else {
        Some(T::narrow(best)?)
    };
    Ok(Census {
        min_norm_sq,
        kissing_number: if total == 0 { 0 } else { at_best },
        total,
        nodes,
    })
}

/// Factors the widened Gram into caller-owned buffers, rejecting a
/// non-positive-definite form before any callback can run: `upper` holds the
/// Gram on entry and the component-wise normalized Bareiss upper-triangular
/// coefficients on success, and `weights` holds the positive row
/// denominators `w_k`.
///
/// The Gram is split along its zero couplings into orthogonal connected
/// components; each component's principal submatrix is factored with Bareiss
/// in place, strided over the component's ascending member list, and each
/// finished row is divided by the greatest common divisor of its
/// coefficients and its two adjacent minors. That divisor divides both
/// minors, so the row denominator stays an exact integer while the shared
/// growth cancels before any product forms.
///
/// Only the leading `n`-by-`n` entries of `upper`, the leading `n` entries
/// of `weights` and `labels`, and at most `n` slots of `members` are
/// written; the caller sizes them at least so, and no step allocates.
fn factor_into<T: Int>(
    buffers: &mut Buffers,
    gram: &Gram<T>,
    n: usize,
) -> Result<(), EnumerationError> {
    let Buffers {
        upper,
        weights,
        labels,
        members,
        ..
    } = buffers;
    for i in 0..n {
        for j in 0..n {
            upper[i * n + j] = gram.entry(i, j).widen();
        }
    }

    // Label the orthogonal connected components: indices joined by a chain
    // of nonzero off-diagonal entries. Labels restart from the sentinel each
    // call; the member queue keeps its capacity across calls.
    for slot in labels.iter_mut().take(n) {
        *slot = usize::MAX;
    }
    let mut components = 0;
    for seed in 0..n {
        if labels[seed] != usize::MAX {
            continue;
        }
        labels[seed] = components;
        members.clear();
        members.push(seed);
        let mut head = 0;
        while head < members.len() {
            let i = members[head];
            head += 1;
            for (j, label) in labels.iter_mut().enumerate().take(n) {
                if i != j && !gram.entry(i, j).is_zero() && *label == usize::MAX {
                    *label = components;
                    members.push(j);
                }
            }
        }
        components += 1;
    }

    // Factor each component over its ascending member list, normalizing
    // every finished row before moving on. A later step never revisits an
    // eliminated row, so in-place normalization cannot corrupt a pivot.
    for component in 0..components {
        members.clear();
        for (j, &label) in labels.iter().enumerate().take(n) {
            if label == component {
                members.push(j);
            }
        }
        factor_component(upper, weights, n, members)?;
    }
    Ok(())
}

/// Bareiss-factorizes one component's principal submatrix in place and
/// normalizes each row.
///
/// `members` lists the component's indices in ascending order. On success
/// the rows hold the normalized coefficients and `weights` the positive row
/// denominators; a nonpositive pivot rejects the form with
/// [`EnumerationError::NotALattice`] before any walk starts.
fn factor_component(
    upper: &mut [i128],
    weights: &mut [i128],
    n: usize,
    members: &[usize],
) -> Result<(), EnumerationError> {
    let mut previous_minor = 1i128;
    for (position, &row) in members.iter().enumerate() {
        let pivot = upper[row * n + row];
        // Sylvester: a symmetric matrix is positive definite exactly when
        // every leading principal minor is positive. Bareiss produces them
        // on the diagonal, so the check is free here.
        if pivot <= 0 {
            return Err(EnumerationError::NotALattice);
        }
        for &other in &members[position + 1..] {
            let leading = upper[other * n + row];
            for &column in &members[position + 1..] {
                upper[other * n + column] = ff_update(
                    upper[other * n + column],
                    pivot,
                    leading,
                    upper[row * n + column],
                    previous_minor,
                )?;
            }
            upper[other * n + row] = 0;
        }

        // Normalize the finished row by the common divisor of its
        // coefficients and both adjacent minors. The divisor divides each
        // minor, so the denominator `D_prev · D_curr / g²` stays an exact
        // integer, formed here as the product of the two quotients.
        let mut divisor = gcd(previous_minor, pivot);
        for &column in &members[position..] {
            divisor = gcd(divisor, upper[row * n + column]);
        }
        for &column in &members[position..] {
            upper[row * n + column] = exact_div(upper[row * n + column], divisor)?;
        }
        weights[row] = mul(previous_minor / divisor, pivot / divisor)?;
        previous_minor = pivot;
    }
    Ok(())
}

/// Depth-first traversal state.
struct Walk<'a, F, O> {
    upper: &'a [i128],
    weights: &'a [i128],
    n: usize,
    radius: i128,
    coords: &'a mut [i128],
    budget: u64,
    nodes: u64,
    observer: O,
    visit: F,
}

impl<F: FnMut(&[i128], i128), O: EnumerationObserver> Walk<'_, F, O> {
    /// Common-denominator `u64` traversal: `acc` and `target` represent
    /// `common_den * (partial norm)` and `common_den * radius_sq`, avoiding all
    /// `gcd` calls and 128-bit divisions in the inner loop.
    #[allow(clippy::too_many_arguments)]
    fn descend_common_u64(
        &mut self,
        remaining: usize,
        acc: u64,
        tail: i128,
        half_space: bool,
        common_den: i128,
        target: u64,
        multipliers: &[u64],
    ) -> Result<(), EnumerationError> {
        self.nodes += 1;
        self.observer.node();
        if self.nodes > self.budget {
            return Err(EnumerationError::EnumerationBudget { nodes: self.nodes });
        }

        if remaining == 0 {
            self.observer.leaf();
            let coords = &self.coords[..self.n];
            if coords.iter().all(|&c| c == 0) {
                return Ok(());
            }
            self.observer.leaf_norm();
            let norm_sq = exact_div(i128::from(acc), common_den)?;
            (self.visit)(coords, norm_sq);
            return Ok(());
        }

        let k = remaining - 1;
        let n = self.n;
        let diagonal = self.upper[k * n + k];
        let room = target - acc;
        let mult = multipliers[k];
        let bound = i128::from((room / mult).isqrt());

        let mut lo = ceil_div(sub(neg(bound)?, tail)?, diagonal);
        let hi = floor_div(sub(bound, tail)?, diagonal);
        if half_space {
            let start = i128::from(k == 0);
            if lo < start {
                lo = start;
            }
        }
        if lo > hi {
            self.coords[k] = 0;
            return Ok(());
        }

        let child_base = if k > 0 && !half_space {
            let mut base = 0i128;
            let row = &self.upper[(k - 1) * n..k * n];
            for j in k + 1..n {
                let c = self.coords[j];
                if c != 0 {
                    self.observer.tail_term();
                    base = add(base, mul(row[j], c)?)?;
                }
            }
            base
        } else {
            0
        };
        let child_diagonal = if k > 0 {
            self.upper[(k - 1) * n + k]
        } else {
            0
        };

        let mut value = lo;
        let mut s = add(mul(diagonal, value)?, tail)?;
        let mut child_tail = add(mul(child_diagonal, value)?, child_base)?;
        loop {
            let child_acc = if s != 0 {
                // `|s| <= bound <= sqrt(room / mult) <= u32::MAX`, so the
                // product fits in `u64` and `child_acc <= target`.
                let s_abs = u64::try_from(s.unsigned_abs()).expect("bounded by u32::MAX");
                acc + s_abs * s_abs * mult
            } else {
                acc
            };
            self.coords[k] = value;
            self.descend_common_u64(
                k,
                child_acc,
                child_tail,
                half_space && value == 0,
                common_den,
                target,
                multipliers,
            )?;
            if value == hi {
                break;
            }
            value = match value.checked_add(1) {
                Some(next) => next,
                None => break,
            };
            s = add(s, diagonal)?;
            child_tail = add(child_tail, child_diagonal)?;
        }
        self.coords[k] = 0;
        Ok(())
    }

    /// Common-denominator `u128` traversal for cases where `common_den * radius`
    /// fits in `i128` but exceeds `u64`.
    #[allow(clippy::too_many_arguments)]
    fn descend_common_u128(
        &mut self,
        remaining: usize,
        acc: u128,
        tail: i128,
        half_space: bool,
        common_den: i128,
        target: u128,
        multipliers: &[u128],
    ) -> Result<(), EnumerationError> {
        self.nodes += 1;
        self.observer.node();
        if self.nodes > self.budget {
            return Err(EnumerationError::EnumerationBudget { nodes: self.nodes });
        }

        if remaining == 0 {
            self.observer.leaf();
            let coords = &self.coords[..self.n];
            if coords.iter().all(|&c| c == 0) {
                return Ok(());
            }
            self.observer.leaf_norm();
            let acc_i128 = i128::try_from(acc).expect("bounded by nonnegative i128 target");
            let norm_sq = exact_div(acc_i128, common_den)?;
            (self.visit)(coords, norm_sq);
            return Ok(());
        }

        let k = remaining - 1;
        let n = self.n;
        let diagonal = self.upper[k * n + k];
        let room = target - acc;
        let mult = multipliers[k];
        let bound = i128::try_from((room / mult).isqrt()).expect("isqrt of u128 fits in i128");

        let mut lo = ceil_div(sub(neg(bound)?, tail)?, diagonal);
        let hi = floor_div(sub(bound, tail)?, diagonal);
        if half_space {
            let start = i128::from(k == 0);
            if lo < start {
                lo = start;
            }
        }
        if lo > hi {
            self.coords[k] = 0;
            return Ok(());
        }

        let child_base = if k > 0 && !half_space {
            let mut base = 0i128;
            let row = &self.upper[(k - 1) * n..k * n];
            for j in k + 1..n {
                let c = self.coords[j];
                if c != 0 {
                    self.observer.tail_term();
                    base = add(base, mul(row[j], c)?)?;
                }
            }
            base
        } else {
            0
        };
        let child_diagonal = if k > 0 {
            self.upper[(k - 1) * n + k]
        } else {
            0
        };

        let mut value = lo;
        let mut s = add(mul(diagonal, value)?, tail)?;
        let mut child_tail = add(mul(child_diagonal, value)?, child_base)?;
        loop {
            let child_acc = if s != 0 {
                let s_abs = s.unsigned_abs();
                acc + s_abs * s_abs * mult
            } else {
                acc
            };
            self.coords[k] = value;
            self.descend_common_u128(
                k,
                child_acc,
                child_tail,
                half_space && value == 0,
                common_den,
                target,
                multipliers,
            )?;
            if value == hi {
                break;
            }
            value = match value.checked_add(1) {
                Some(next) => next,
                None => break,
            };
            s = add(s, diagonal)?;
            child_tail = add(child_tail, child_diagonal)?;
        }
        self.coords[k] = 0;
        Ok(())
    }

    /// Chooses coordinate `remaining - 1`, with `acc` the reduced
    /// nonnegative rational partial norm `(num, den)` and `tail` the exact
    /// suffix sum of the coordinates already fixed.
    ///
    /// The caller forms that suffix sum once for the whole sibling group, so
    /// no node recomputes a dot product that its parent could amortize.
    fn descend(
        &mut self,
        remaining: usize,
        acc: (i128, i128),
        tail: i128,
        half_space: bool,
    ) -> Result<(), EnumerationError> {
        self.nodes += 1;
        self.observer.node();
        if self.nodes > self.budget {
            return Err(EnumerationError::EnumerationBudget { nodes: self.nodes });
        }

        if remaining == 0 {
            self.observer.leaf();
            // Only the leading entries belong to this walk: oversized
            // scratch buffers keep stale coordinates past them.
            let coords = &self.coords[..self.n];
            if coords.iter().all(|&c| c == 0) {
                return Ok(());
            }
            // Every level contributed `S_k² / w_k` on the way down, so
            // `acc` now holds exactly `c G cᵀ`, and the form is integral:
            // the division is exact for every emitted vector.
            self.observer.leaf_norm();
            let norm_sq = exact_div(acc.0, acc.1)?;
            (self.visit)(coords, norm_sq);
            return Ok(());
        }
        let k = remaining - 1;
        let n = self.n;
        let diagonal = self.upper[k * n + k];

        // Room for row `k` is `radius - acc` as a fraction; the bound on
        // `|S_k|` follows from `S_k² / w_k ≤ room` after cancelling the gcds
        // that keep the product inside the width.
        let room_num = if acc.1 == 1 {
            sub(self.radius, acc.0)?
        } else {
            sub(mul(self.radius, acc.1)?, acc.0)?
        };
        if room_num < 0 {
            return Ok(());
        }
        let bound = if acc.1 == 1 {
            isqrt(mul(room_num, self.weights[k])?)
        } else {
            let reduced = gcd(room_num, acc.1);
            let numerator = room_num / reduced;
            let denominator = acc.1 / reduced;
            let cancelled = gcd(self.weights[k], denominator);
            let product = mul(numerator, self.weights[k] / cancelled)?;
            isqrt(floor_div(product, denominator / cancelled))
        };

        let mut lo = ceil_div(sub(neg(bound)?, tail)?, diagonal);
        let hi = floor_div(sub(bound, tail)?, diagonal);
        if half_space {
            let start = i128::from(k == 0);
            if lo < start {
                lo = start;
            }
        }
        if lo > hi {
            self.coords[k] = 0;
            return Ok(());
        }

        // Every child at level `k - 1` needs the row-`k - 1` suffix sum over
        // the coordinates above `k`, which are frozen throughout this value
        // loop. Form it once; each child's own tail is then one rank-one
        // update with its chosen value.
        let child_base = if k > 0 && !half_space {
            let mut base = 0i128;
            let row = &self.upper[(k - 1) * n..k * n];
            for j in k + 1..n {
                if self.coords[j] != 0 {
                    self.observer.tail_term();
                    base = add(base, mul(row[j], self.coords[j])?)?;
                }
            }
            base
        } else {
            0
        };
        let child_diagonal = if k > 0 {
            self.upper[(k - 1) * n + k]
        } else {
            0
        };

        let mut value = lo;
        while value <= hi {
            let s = add(mul(diagonal, value)?, tail)?;
            // Each candidate adds its own term to the inherited partial
            // norm; the sum is formed fresh so siblings never accumulate
            // into one another. A zero suffix skips the fraction entirely.
            let child_acc = if s != 0 {
                frac_add_square_over(acc, s, self.weights[k])?
            } else {
                acc
            };
            // The interval was derived from this exact rational inequality;
            // a second cross-product comparison would only add overflow risk.
            self.coords[k] = value;
            let child_tail = add(mul(child_diagonal, value)?, child_base)?;
            self.descend(k, child_acc, child_tail, half_space && value == 0)?;
            value = match value.checked_add(1) {
                Some(next) => next,
                None => break,
            };
        }
        self.coords[k] = 0;
        Ok(())
    }
}

fn overflow(op: Op) -> RangeError {
    RangeError::Overflow {
        op,
        width_bits: 128,
    }
}

fn add(a: i128, b: i128) -> Result<i128, RangeError> {
    a.checked_add(b).ok_or_else(|| overflow(Op::Add))
}

fn sub(a: i128, b: i128) -> Result<i128, RangeError> {
    a.checked_sub(b).ok_or_else(|| overflow(Op::Sub))
}

fn mul(a: i128, b: i128) -> Result<i128, RangeError> {
    a.checked_mul(b).ok_or_else(|| overflow(Op::Mul))
}

fn neg(a: i128) -> Result<i128, RangeError> {
    a.checked_neg().ok_or_else(|| overflow(Op::Neg))
}

fn exact_div(a: i128, b: i128) -> Result<i128, RangeError> {
    if b == 0 {
        return Err(overflow(Op::Div));
    }
    if b == -1 {
        // `i128::MIN / -1` leaves the width; the negation reports it instead
        // of letting the machine panic.
        return a.checked_neg().ok_or_else(|| overflow(Op::Div));
    }
    if a % b != 0 {
        return Err(RangeError::InexactDivision);
    }
    Ok(a / b)
}

/// Greatest common divisor over magnitudes. Every call has a positive
/// denominator or minor, so the result is representable even for a minimum
/// signed numerator.
fn gcd(a: i128, b: i128) -> i128 {
    let x = a.unsigned_abs();
    let y = b.unsigned_abs();
    if let (Ok(left), Ok(right)) = (u64::try_from(x), u64::try_from(y)) {
        return i128::from(binary_gcd_u64(left, right));
    }
    i128::try_from(binary_gcd_u128(x, y))
        .expect("gcd is bounded by a positive denominator or minor")
}

/// `S² / w` as a reduced pair. A square that fits is reduced directly;
/// otherwise common factors cancel before multiplication.
///
/// `w` is positive on every path. `S == 0` yields the reduced zero, which
/// lets the walk skip the fraction addition entirely.
fn square_over(s: i128, w: i128) -> Result<(i128, i128), RangeError> {
    if w == 1 {
        return Ok((mul(s, s)?, 1));
    }
    if let Some(square) = s.checked_mul(s) {
        if square % w == 0 {
            return Ok((square / w, 1));
        }
        let divisor = gcd(square, w);
        return Ok((square / divisor, w / divisor));
    }
    let divisor = gcd(s, w);
    let quotient = s / divisor;
    let rest = w / divisor;
    let shared = gcd(divisor, rest);
    let numerator = mul(mul(divisor / shared, quotient)?, quotient)?;
    Ok((numerator, rest / shared))
}

/// Adds `s² / w` to the reduced nonnegative fraction `acc`, avoiding
/// redundant `gcd` calls when denominators match or divide cleanly.
fn frac_add_square_over(acc: (i128, i128), s: i128, w: i128) -> Result<(i128, i128), RangeError> {
    let (acc_num, acc_den) = acc;
    if acc_num == 0 {
        return square_over(s, w);
    }
    if w == 1 {
        let sq = mul(s, s)?;
        return if acc_den == 1 {
            Ok((add(acc_num, sq)?, 1))
        } else {
            Ok((add(acc_num, mul(sq, acc_den)?)?, acc_den))
        };
    }
    if let Some(sq) = s.checked_mul(s) {
        if acc_den == w {
            if let Some(num) = acc_num.checked_add(sq) {
                if num % w == 0 {
                    return Ok((num / w, 1));
                }
                let g = gcd(num, w);
                return Ok((num / g, w / g));
            }
        } else if w % acc_den == 0 {
            let scale = w / acc_den;
            if let Some(scaled) = acc_num.checked_mul(scale)
                && let Some(num) = scaled.checked_add(sq)
            {
                if num % w == 0 {
                    return Ok((num / w, 1));
                }
                let g = gcd(num, w);
                return Ok((num / g, w / g));
            }
        } else if acc_den % w == 0 {
            let scale = acc_den / w;
            if let Some(scaled) = sq.checked_mul(scale)
                && let Some(num) = acc_num.checked_add(scaled)
            {
                if num % acc_den == 0 {
                    return Ok((num / acc_den, 1));
                }
                // `gcd(acc_num, acc_den) == 1` implies `gcd(num, scale) == 1`,
                // so any factor shared with `acc_den = w * scale` divides `w`.
                let g = gcd(num, w);
                return Ok((num / g, acc_den / g));
            }
        }
    }
    frac_add(acc, square_over(s, w)?)
}

/// Sum of two reduced nonnegative fractions, cancelling the gcd of the
/// denominators before the cross products and reducing the result.
///
/// A reduced zero short-circuits: the walk adds many zero terms on the way
/// down, and a zero operand would otherwise degrade the cancellations into
/// truncating divisions.
fn frac_add(left: (i128, i128), right: (i128, i128)) -> Result<(i128, i128), RangeError> {
    let (left_num, left_den) = left;
    let (right_num, right_den) = right;
    if right_num == 0 {
        return Ok((left_num, left_den));
    }
    if left_num == 0 {
        return Ok((right_num, right_den));
    }
    if left_den == 1 && right_den == 1 {
        return Ok((add(left_num, right_num)?, 1));
    }
    if left_den == 1 {
        return Ok((add(mul(left_num, right_den)?, right_num)?, right_den));
    }
    if right_den == 1 {
        return Ok((add(left_num, mul(right_num, left_den)?)?, left_den));
    }
    if left_den == right_den {
        let numerator = add(left_num, right_num)?;
        if numerator % left_den == 0 {
            return Ok((numerator / left_den, 1));
        }
        let divisor = gcd(numerator, left_den);
        return Ok((numerator / divisor, left_den / divisor));
    }
    if right_den % left_den == 0 {
        let scale = right_den / left_den;
        let numerator = add(mul(left_num, scale)?, right_num)?;
        let divisor = gcd(numerator, left_den);
        return Ok((numerator / divisor, right_den / divisor));
    }
    if left_den % right_den == 0 {
        let scale = left_den / right_den;
        let numerator = add(left_num, mul(right_num, scale)?)?;
        let divisor = gcd(numerator, right_den);
        return Ok((numerator / divisor, left_den / divisor));
    }
    let shared = gcd(left_den, right_den);
    let numerator = add(
        mul(left_num, right_den / shared)?,
        mul(right_num, left_den / shared)?,
    )?;
    // For reduced operands only a factor of `shared` can cancel from the
    // numerator. Remove it before forming the new denominator.
    let divisor = gcd(numerator, shared);
    Ok((
        numerator / divisor,
        mul(left_den / shared, right_den / divisor)?,
    ))
}

fn isqrt(value: i128) -> i128 {
    let magnitude = u128::try_from(value).unwrap_or(0);
    i128::try_from(magnitude.isqrt()).unwrap_or(i128::MAX)
}

/// Floor division. Every divisor on the enumeration path is positive (a
/// pivot, a row denominator, or a fraction denominator), which is also the
/// only regime in which Rust's `/` and `%` cannot panic on `(i128::MIN,
/// -1)`; the truncation adjust below is exact for any dividend.
fn floor_div(a: i128, b: i128) -> i128 {
    let quotient = a / b;
    if a % b != 0 && ((a < 0) != (b < 0)) {
        quotient - 1
    } else {
        quotient
    }
}

/// Ceiling division for a positive divisor, written without negating the
/// dividend so `a == i128::MIN` cannot overflow.
fn ceil_div(a: i128, b: i128) -> i128 {
    let quotient = a / b;
    if a >= 0 && a % b != 0 {
        quotient + 1
    } else {
        quotient
    }
}
/// Unstable short-vector enumeration surface: benchmark counters and reusable
/// buffers. Reachable externally only through the `internals` facade.
// Unstable items are reachable only through the `internals` facade, so the
// library target without that feature reports them as unused.
#[allow(dead_code)]
pub(crate) mod unstable {
    use super::{
        Buffers, Census, EnumerationError, EnumerationObserver, Gram, Int, RangeError, Unobserved,
        census_core, enumerate_with, for_each_short_observed,
    };
    /// Enumerates while returning unstable benchmark counters.
    ///
    /// Reachable only through the `internals` facade; counters are not a compatibility promise.
    /// The returned node count matches [`for_each_short`](super::for_each_short); allocation counts are
    /// measured externally by the benchmark harness, not here.
    ///
    /// # Errors
    ///
    /// As [`for_each_short`](super::for_each_short).
    pub fn for_each_short_profiled<T, F>(
        gram: &Gram<T>,
        radius_sq: i128,
        budget: u64,
        visit: F,
    ) -> Result<(u64, EnumerationStats), EnumerationError>
    where
        T: Int,
        F: FnMut(&[i128], i128),
    {
        let mut stats = EnumerationStats::default();
        let nodes = for_each_short_observed(gram, radius_sq, budget, visit, &mut stats)?;
        Ok((nodes, stats))
    }
    /// Internal operation counters for exact short-vector enumeration benchmarks.
    ///
    /// Reachable only through the `internals` facade; counters are not a compatibility promise.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
    pub struct EnumerationStats {
        /// Depth-first nodes visited: every recursion entry of the walk.
        pub nodes: u64,
        /// Complete coordinate assignments evaluated, including the all-zero one.
        pub leaves: u64,
        /// Exact multiply-add terms formed by the amortized per-level tail sums.
        pub tail_terms: u64,
        /// Exact norms derived at leaves from the accumulated partial norm.
        pub leaf_norms: u64,
    }

    impl EnumerationObserver for EnumerationStats {
        fn node(&mut self) {
            self.nodes += 1;
        }

        fn leaf(&mut self) {
            self.leaves += 1;
        }

        fn tail_term(&mut self) {
            self.tail_terms += 1;
        }

        fn leaf_norm(&mut self) {
            self.leaf_norms += 1;
        }
    }
    /// Counts short vectors while returning unstable benchmark counters.
    ///
    /// Reachable only through the `internals` facade; counters are not a compatibility promise.
    /// The [`Census`] matches [`census`](super::census) exactly on the same input.
    ///
    /// # Errors
    ///
    /// As [`census`](super::census).
    ///
    /// # Panics
    ///
    /// Never: the only `expect` is guarded by the zero-dimension early return
    /// immediately above it.
    pub fn census_profiled<T: Int>(
        gram: &Gram<T>,
        budget: u64,
    ) -> Result<(Census<T>, EnumerationStats), EnumerationError> {
        let mut buffers = Buffers::new(gram.dim());
        let mut stats = EnumerationStats::default();
        let census = census_core(&mut buffers, gram, budget, &mut stats)?;
        Ok((census, stats))
    }
    /// Reusable exact-enumeration buffers for one dimension.
    ///
    /// The scratch holds the factored form's working storage across calls:
    /// the widened Gram factored in place into normalized per-component
    /// coefficients, the positive row denominators, the depth-first
    /// coordinates, and the component bookkeeping. Each call re-factors its
    /// Gram, so the scratch carries no lattice between calls — only the
    /// allocation.
    ///
    /// A rejected call leaves the scratch reusable, though not untouched: the
    /// factorization's positive-definiteness test, fallible narrowing, i128
    /// overflow, and budget exhaustion can all fire after buffers are written.
    /// None of that state is observable — only [`dim`](Self::dim) is exposed —
    /// and no later call can read it: every coordinates read follows a write
    /// on the current walk.
    ///
    /// Reachable only through the `internals` facade; not a compatibility promise.
    pub struct EnumerationScratch {
        dim: usize,
        buffers: Buffers,
    }

    impl EnumerationScratch {
        /// Allocates enumeration buffers for `dimension`.
        ///
        /// # Errors
        ///
        /// [`RangeError::Dimension`] if `dimension` exceeds the crate's maximum
        /// matrix dimension.
        pub fn new(dimension: usize) -> Result<Self, EnumerationError> {
            if dimension > crate::int::MAX_DIM {
                return Err(RangeError::Dimension {
                    requested: dimension,
                    max: crate::int::MAX_DIM,
                }
                .into());
            }
            Ok(Self {
                dim: dimension,
                buffers: Buffers::new(dimension),
            })
        }

        /// The dimension this scratch was sized for.
        #[must_use]
        pub const fn dim(&self) -> usize {
            self.dim
        }

        /// Enumerates short vectors over reused buffers, identical to
        /// [`for_each_short`](super::for_each_short) on the input.
        ///
        /// # Errors
        ///
        /// [`RangeError::Shape`] if `gram.dim()` does not equal
        /// [`Self::dim`]; otherwise as [`for_each_short`](super::for_each_short).
        pub fn for_each<T, F>(
            &mut self,
            gram: &Gram<T>,
            radius_sq: i128,
            budget: u64,
            visit: F,
        ) -> Result<u64, EnumerationError>
        where
            T: Int,
            F: FnMut(&[i128], i128),
        {
            if gram.dim() != self.dim {
                return Err(RangeError::Shape {
                    expected: self.dim,
                    found: gram.dim(),
                }
                .into());
            }
            if radius_sq < 0 {
                return Err(EnumerationError::InvalidRadius { radius_sq });
            }
            if gram.dim() == 0 {
                return Ok(0);
            }
            enumerate_with(
                &mut self.buffers,
                gram,
                radius_sq,
                budget,
                visit,
                &mut Unobserved,
            )
        }

        /// Counts short vectors over reused buffers, identical to [`census`](super::census) on
        /// the input.
        ///
        /// # Errors
        ///
        /// [`RangeError::Shape`] if `gram.dim()` does not equal
        /// [`Self::dim`]; otherwise as [`census`](super::census).
        pub fn census<T: Int>(
            &mut self,
            gram: &Gram<T>,
            budget: u64,
        ) -> Result<Census<T>, EnumerationError> {
            if gram.dim() != self.dim {
                return Err(RangeError::Shape {
                    expected: self.dim,
                    found: gram.dim(),
                }
                .into());
            }
            census_core(&mut self.buffers, gram, budget, &mut Unobserved)
        }

        /// Enumerates over the leading entries of oversized buffers: the
        /// component case of a decomposed lattice, where the stride is the
        /// component dimension rather than the scratch dimension.
        ///
        /// Crate-internal: the caller guarantees `gram.dim()` fits the buffers.
        /// Only the relevant-vector scratch calls this, which sizes its buffers
        /// for the whole lattice.
        ///
        /// # Errors
        ///
        /// As [`for_each`](EnumerationScratch::for_each).
        pub(crate) fn for_each_half_space_prefix<T, F>(
            &mut self,
            gram: &Gram<T>,
            radius_sq: i128,
            budget: u64,
            visit: F,
        ) -> Result<u64, EnumerationError>
        where
            T: Int,
            F: FnMut(&[i128], i128),
        {
            if gram.dim() > self.dim {
                return Err(RangeError::Shape {
                    expected: self.dim,
                    found: gram.dim(),
                }
                .into());
            }
            if radius_sq < 0 {
                return Err(EnumerationError::InvalidRadius { radius_sq });
            }
            super::enumerate_with_mode(
                &mut self.buffers,
                gram,
                radius_sq,
                budget,
                true,
                visit,
                &mut Unobserved,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_NODE_BUDGET, census, for_each_short};
    use crate::basis::Gram;
    use crate::error::EnumerationError;
    use crate::error::RangeError;

    #[test]
    fn the_integer_lattice_has_two_minimal_vectors_per_axis() {
        for n in 1..=6 {
            let mut data = vec![0i64; n * n];
            for i in 0..n {
                data[i * n + i] = 1;
            }
            let g = Gram::from_rows(n, &data).unwrap();
            let c = census(&g, DEFAULT_NODE_BUDGET).unwrap();
            assert_eq!(c.min_norm_sq, Some(1));
            assert_eq!(c.kissing_number, 2 * u64::try_from(n).unwrap());
        }
    }

    #[test]
    fn hexagonal_lattice_has_six_minimal_vectors() {
        let g = Gram::<i64>::from_rows(2, &[2, -1, -1, 2]).unwrap();
        let c = census(&g, DEFAULT_NODE_BUDGET).unwrap();
        assert_eq!(c.min_norm_sq, Some(2));
        assert_eq!(c.kissing_number, 6);
        assert_eq!(c.total, 6);
    }

    #[test]
    fn every_emitted_vector_has_the_norm_it_reports() {
        let g = Gram::<i64>::from_rows(2, &[2, -1, -1, 2]).unwrap();
        for_each_short(&g, 6, DEFAULT_NODE_BUDGET, |coords, norm_sq| {
            let narrow: Vec<i64> = coords.iter().map(|&v| i64::try_from(v).unwrap()).collect();
            assert_eq!(g.norm_sq(&narrow).unwrap(), i64::try_from(norm_sq).unwrap());
            assert!(norm_sq > 0 && norm_sq <= 6);
        })
        .unwrap();
    }

    #[test]
    fn an_indefinite_form_is_not_a_lattice() {
        let g = Gram::<i64>::from_rows(2, &[1, 2, 2, 1]).unwrap();
        assert_eq!(
            census(&g, DEFAULT_NODE_BUDGET),
            Err(EnumerationError::NotALattice)
        );
    }

    #[test]
    fn a_nonpositive_diagonal_is_not_a_vacuous_census() {
        // Before the guard, the negative minimum diagonal flowed through as a
        // negative radius and produced `Ok` with an empty census.
        let negative = Gram::<i64>::from_rows(1, &[-1]).unwrap();
        assert_eq!(
            census(&negative, DEFAULT_NODE_BUDGET),
            Err(EnumerationError::NotALattice)
        );
        let zero = Gram::<i64>::from_rows(2, &[0, 0, 0, 1]).unwrap();
        assert_eq!(
            census(&zero, DEFAULT_NODE_BUDGET),
            Err(EnumerationError::NotALattice)
        );
    }

    #[test]
    fn a_negative_radius_is_an_error_not_an_empty_enumeration() {
        let g = Gram::<i64>::from_rows(2, &[2, -1, -1, 2]).unwrap();
        assert_eq!(
            for_each_short(&g, -1, DEFAULT_NODE_BUDGET, |_, _| {}),
            Err(EnumerationError::InvalidRadius { radius_sq: -1 })
        );
    }

    #[test]
    fn a_negative_radius_is_an_error_on_the_empty_lattice() {
        let empty = Gram::<i64>::from_rows(0, &[]).unwrap();
        assert_eq!(
            for_each_short(&empty, -1, DEFAULT_NODE_BUDGET, |_, _| {}),
            Err(EnumerationError::InvalidRadius { radius_sq: -1 })
        );
    }

    #[test]
    fn the_node_budget_is_enforced() {
        let g = Gram::<i64>::from_rows(2, &[2, -1, -1, 2]).unwrap();
        let r = for_each_short(&g, 10_000, 16, |_, _| {});
        assert!(matches!(r, Err(EnumerationError::EnumerationBudget { .. })));
    }

    #[test]
    fn a_zero_radius_finds_nothing() {
        let g = Gram::<i64>::from_rows(2, &[2, -1, -1, 2]).unwrap();
        let mut seen = 0;
        for_each_short(&g, 0, DEFAULT_NODE_BUDGET, |_, _| seen += 1).unwrap();
        assert_eq!(seen, 0);
    }

    #[test]
    fn profiled_counters_partition_the_walk() {
        use super::unstable::{EnumerationStats, census_profiled, for_each_short_profiled};
        use crate::named::{e8, zn};

        // A zero-dimensional Gram short-circuits every entry point.
        let empty = Gram::<i64>::from_rows(0, &[]).unwrap();
        let public = census(&empty, DEFAULT_NODE_BUDGET).unwrap();
        assert_eq!(public.total, 0);
        assert_eq!(public.min_norm_sq, None);
        let (census, stats) = census_profiled(&empty, DEFAULT_NODE_BUDGET).unwrap();
        assert_eq!(census.total, 0);
        assert_eq!(stats, EnumerationStats::default());
        assert_eq!(
            for_each_short_profiled(&empty, 4, 8, |_, _| {}).unwrap(),
            (0, stats)
        );

        // Z^4's census runs at the minimal diagonal, radius one: exactly the
        // axis vectors ±e_i survive.
        let g = zn::<i64>(4).unwrap();
        let (census, stats) = census_profiled(&g, DEFAULT_NODE_BUDGET).unwrap();
        assert_eq!(census.total, 8);
        assert_eq!(census.kissing_number, 8);
        assert_eq!(census.nodes, stats.nodes);
        // One leaf per emitted vector plus the rejected all-zero assignment,
        // and one carried norm per emitted vector.
        assert_eq!(stats.leaves, census.total + 1);
        assert_eq!(stats.leaf_norms, census.total);
        assert!(stats.nodes > stats.leaves);
        assert!(stats.tail_terms > 0);

        // E8's root shell: the published kissing number, recovered.
        let (census, stats) = census_profiled(&e8::<i64>().unwrap(), DEFAULT_NODE_BUDGET).unwrap();
        assert_eq!(census.kissing_number, 240);
        assert_eq!(stats.leaf_norms, census.total);
        assert_eq!(stats.leaves, census.total + 1);

        // The radius-controlled profiled path reports the same partition.
        let (nodes, stats) =
            for_each_short_profiled(&e8::<i64>().unwrap(), 2, DEFAULT_NODE_BUDGET, |_, _| {})
                .unwrap();
        assert_eq!(nodes, stats.nodes);
        assert_eq!(stats.leaves, 241);
    }

    #[test]
    fn carried_norms_match_the_direct_quadratic_form() {
        use super::{Unobserved, for_each_short_observed};
        use crate::named::{a_n, d_n};

        // The direct `O(n²)` evaluation through `Gram::norm_sq` is the oracle
        // for every carried norm, across lattices whose factorizations clear
        // denominators differently. Radius three times the minimal diagonal
        // reaches beyond the root shell.
        for gram in [
            crate::named::zn::<i64>(5).unwrap(),
            a_n::<i64>(7).unwrap(),
            d_n::<i64>(6).unwrap(),
            crate::named::e8::<i64>().unwrap(),
            Gram::<i64>::from_rows(2, &[2, -1, -1, 2]).unwrap(),
        ] {
            let n = gram.dim();
            let radius_sq = 3
                * (0..n)
                    .map(|i| <i64 as crate::Int>::widen(gram.entry(i, i)))
                    .min()
                    .unwrap();
            let mut checked = 0u64;
            for_each_short_observed(
                &gram,
                radius_sq,
                DEFAULT_NODE_BUDGET,
                |coords, norm_sq| {
                    let narrow: Vec<i64> =
                        coords.iter().map(|&v| i64::try_from(v).unwrap()).collect();
                    assert_eq!(
                        Ok(i64::try_from(norm_sq).unwrap()),
                        gram.norm_sq(&narrow),
                        "coords {coords:?}"
                    );
                    checked += 1;
                },
                &mut Unobserved,
            )
            .unwrap();
            assert!(checked > 10, "only {checked} vectors were exercised");
        }
    }

    /// The reusable scratch visits the same vectors with the same norms and
    /// counts the same census as the one-shots, twice in a row over the
    /// same buffers.
    #[test]
    fn scratch_matches_the_one_shots() {
        use super::unstable::EnumerationScratch;
        use crate::named::{d_n, e8, zn};

        let cases: Vec<(Gram<i64>, i128)> = vec![
            (zn(4).unwrap(), 2),
            (e8().unwrap(), 2),
            (d_n(6).unwrap(), 4),
        ];
        for (gram, radius) in &cases {
            let mut plain = Vec::new();
            for_each_short(gram, *radius, DEFAULT_NODE_BUDGET, |coords, norm| {
                plain.push((coords.to_vec(), norm));
            })
            .unwrap();
            let mut scratch = EnumerationScratch::new(gram.dim()).unwrap();
            for _ in 0..2 {
                let mut reused = Vec::new();
                scratch
                    .for_each(gram, *radius, DEFAULT_NODE_BUDGET, |coords, norm| {
                        reused.push((coords.to_vec(), norm));
                    })
                    .unwrap();
                assert_eq!(reused, plain);
                assert_eq!(
                    scratch.census(gram, DEFAULT_NODE_BUDGET).unwrap(),
                    census(gram, DEFAULT_NODE_BUDGET).unwrap()
                );
            }
        }

        // A dimension mismatch and a negative radius are rejected before
        // any walk runs.
        let mut scratch = EnumerationScratch::new(4).unwrap();
        let small = zn::<i64>(2).unwrap();
        assert!(matches!(
            scratch.for_each(&small, 2, DEFAULT_NODE_BUDGET, |_, _| {}),
            Err(EnumerationError::Range(RangeError::Shape { .. }))
        ));
        assert!(matches!(
            scratch.census(&small, DEFAULT_NODE_BUDGET),
            Err(EnumerationError::Range(RangeError::Shape { .. }))
        ));
        let big = zn::<i64>(4).unwrap();
        assert!(matches!(
            scratch.for_each(&big, -1, DEFAULT_NODE_BUDGET, |_, _| {}),
            Err(EnumerationError::InvalidRadius { .. })
        ));
    }

    /// 2·I₆₄: sixty-four mutually orthogonal axes of squared length two. The
    /// census radius is the minimal diagonal, two, so the survivors are
    /// exactly the ±unit coordinate vectors, each of squared norm two. The
    /// form is also the extreme case of the component split: sixty-four
    /// singleton blocks.
    #[test]
    fn doubled_axes_of_sixty_four_census_every_unit_pair() {
        let mut data = vec![0i128; 64 * 64];
        for i in 0..64 {
            data[i * 64 + i] = 2;
        }
        let g = Gram::<i128>::from_rows(64, &data).unwrap();

        let counted = census(&g, DEFAULT_NODE_BUDGET).unwrap();
        assert_eq!(counted.min_norm_sq, Some(2));
        assert_eq!(counted.kissing_number, 128);
        assert_eq!(counted.total, 128);

        let mut seen = 0u64;
        for_each_short(&g, 2, DEFAULT_NODE_BUDGET, |coords, norm_sq| {
            assert_eq!(norm_sq, 2);
            assert_eq!(coords.iter().filter(|&&value| value != 0).count(), 1);
            assert!(coords.iter().any(|&value| value == 1 || value == -1));
            seen += 1;
        })
        .unwrap();
        assert_eq!(seen, 128);
    }

    /// A connected two-dimensional Gram whose Bareiss minors share huge
    /// powers of two: the hexagonal form scaled by 2³². The global-scale
    /// predecessor formed `radius · lcm(weights)` = 2³³ · 3·2⁹⁷ = 3·2¹³⁰,
    /// past `i128`; per-row cancellation keeps every intermediate near 2⁶⁶
    /// and the walk finishes with exactly the six scaled minimal vectors.
    #[test]
    fn connected_gram_with_huge_common_factors_survives_the_walk() {
        let scale = 1i128 << 32;
        let g = Gram::<i128>::from_rows(2, &[2 * scale, -scale, -scale, 2 * scale]).unwrap();

        let counted = census(&g, DEFAULT_NODE_BUDGET).unwrap();
        assert_eq!(counted.min_norm_sq, Some(1i128 << 33));
        assert_eq!(counted.kissing_number, 6);
        assert_eq!(counted.total, 6);

        let mut found = Vec::new();
        for_each_short(&g, 1i128 << 33, DEFAULT_NODE_BUDGET, |coords, norm_sq| {
            assert_eq!(g.norm_sq(coords).unwrap(), norm_sq);
            found.push((coords.to_vec(), norm_sq));
        })
        .unwrap();
        assert_eq!(found.len(), 6);
        for (_, norm_sq) in &found {
            assert_eq!(*norm_sq, 1i128 << 33);
        }
        let mut coordinates: Vec<Vec<i128>> = found.into_iter().map(|(coords, _)| coords).collect();
        coordinates.sort();
        let mut expected = vec![
            vec![-1, -1],
            vec![-1, 0],
            vec![0, -1],
            vec![0, 1],
            vec![1, 0],
            vec![1, 1],
        ];
        expected.sort();
        assert_eq!(coordinates, expected);
    }

    /// Construction A over RM(1,5): the generator rows are the constant word
    /// and the five coordinate functions on the 32 points of F₂⁵, built
    /// deterministically. The lattice {x : x mod 2 ∈ C} has minimum distance
    /// 4 — the code's minimum weight is 16, so no lighter parity pattern
    /// occurs, and 2eᵢ attains four — with exactly 64 shortest vectors ±2eᵢ.
    #[test]
    fn reed_muller_construction_a_recovers_min_norm_and_kissing() {
        const POINTS: usize = 32;
        let mut generator = vec![0i128; 6 * POINTS];
        for row in 0..6 {
            for point in 0..POINTS {
                let bit = if row == 0 {
                    1
                } else {
                    i128::from((point >> (row - 1)) & 1 != 0)
                };
                generator[row * POINTS + point] = bit;
            }
        }
        let codes = crate::int::IntMatrix::from_rows(6, POINTS, &generator).unwrap();
        let basis = crate::construct::construction_a_basis(2, &codes).unwrap();
        let g = basis.gram().unwrap();

        let counted = census(&g, DEFAULT_NODE_BUDGET).unwrap();
        assert_eq!(counted.min_norm_sq, Some(4));
        assert_eq!(counted.kissing_number, 64);

        // Radius four isolates the shortest shell: every emitted vector has
        // squared norm exactly four.
        let mut total = 0u64;
        for_each_short(&g, 4, DEFAULT_NODE_BUDGET, |_, norm_sq| {
            assert_eq!(norm_sq, 4);
            total += 1;
        })
        .unwrap();
        assert_eq!(total, 64);
    }

    /// `G_N = [[N²+1, N], [N, 1]]` is positive definite with determinant one
    /// for every N — a skewed unimodular basis of Z². At N = 2⁴³ and radius
    /// 2⁴¹ the first bound product `radius · weight` needs 2¹²⁷ + 2⁴¹, past
    /// `i128`: the walk reports it explicitly, having visited no vector yet,
    /// and the rejected work leaves the scratch reusable.
    #[test]
    fn skewed_family_overflow_returns_range_and_keeps_the_scratch() {
        let n = 1i128 << 43;
        let g = Gram::<i128>::from_rows(2, &[n * n + 1, n, n, 1]).unwrap();

        let mut visited = 0u64;
        let result = for_each_short(&g, 1i128 << 41, DEFAULT_NODE_BUDGET, |_, _| visited += 1);
        assert!(matches!(result, Err(EnumerationError::Range(_))));
        assert_eq!(visited, 0);

        // The same buffers factor a fresh Gram afterwards.
        let mut scratch = super::unstable::EnumerationScratch::new(2).unwrap();
        let healthy = Gram::<i128>::from_rows(2, &[2, -1, -1, 2]).unwrap();
        let mut reused = Vec::new();
        scratch
            .for_each(&healthy, 2, DEFAULT_NODE_BUDGET, |coords, norm_sq| {
                reused.push((coords.to_vec(), norm_sq));
            })
            .unwrap();
        assert_eq!(reused.len(), 6);
    }

    /// The independent oracle for small positive-definite forms: an
    /// exhaustive coordinate-box sweep evaluated through `Gram::norm_sq`,
    /// compared against the emitted set after sorting. The box bound
    /// |cᵢ| ≤ isqrt(radius · (G⁻¹)ᵢᵢ) + 2 follows from Cauchy–Schwarz in
    /// the G metric, with (G⁻¹)ᵢᵢ = adj(G)ᵢᵢ / det(G), so it provably
    /// contains every vector the enumeration can emit.
    #[test]
    fn brute_force_agrees_on_small_positive_definite_forms() {
        fn brute_force(gram: &Gram<i128>, radius: i128, bounds: &[i128]) -> Vec<(Vec<i128>, i128)> {
            fn recurse(
                gram: &Gram<i128>,
                radius: i128,
                bounds: &[i128],
                coords: &mut Vec<i128>,
                depth: usize,
                out: &mut Vec<(Vec<i128>, i128)>,
            ) {
                if depth == gram.dim() {
                    let norm = gram.norm_sq(coords).unwrap();
                    if norm > 0 && norm <= radius {
                        out.push((coords.clone(), norm));
                    }
                    return;
                }
                for value in -bounds[depth]..=bounds[depth] {
                    coords[depth] = value;
                    recurse(gram, radius, bounds, coords, depth + 1, out);
                }
            }
            let mut out = Vec::new();
            let mut coords = vec![0i128; gram.dim()];
            recurse(gram, radius, bounds, &mut coords, 0, &mut out);
            out
        }

        let cases: [(Gram<i128>, i128); 6] = [
            (Gram::from_rows(1, &[5]).unwrap(), 6),
            (Gram::from_rows(2, &[2, 1, 1, 2]).unwrap(), 5),
            (Gram::from_rows(2, &[3, -2, -2, 3]).unwrap(), 6),
            (Gram::from_rows(2, &[2, 0, 0, 3]).unwrap(), 4),
            (
                Gram::from_rows(3, &[2, -1, 0, -1, 2, -1, 0, -1, 2]).unwrap(),
                6,
            ),
            (Gram::from_rows(3, &[1, 1, 0, 1, 3, 1, 0, 1, 2]).unwrap(), 8),
        ];
        for (gram, radius) in cases {
            let determinant = gram.det().unwrap();
            // (G⁻¹)ᵢᵢ = det(G without row and column i) / det(G).
            let principal_minors: Vec<i128> = (0..gram.dim())
                .map(|skip| {
                    let m = gram.dim() - 1;
                    if m == 0 {
                        return 1;
                    }
                    let mut data = vec![0i128; m * m];
                    let mut r = 0;
                    for i in 0..gram.dim() {
                        if i == skip {
                            continue;
                        }
                        let mut c = 0;
                        for j in 0..gram.dim() {
                            if j == skip {
                                continue;
                            }
                            data[r * m + c] = gram.entry(i, j);
                            c += 1;
                        }
                        r += 1;
                    }
                    let matrix = crate::int::IntMatrix::from_rows(m, m, &data).unwrap();
                    crate::int::det(&matrix).unwrap()
                })
                .collect();
            let bounds: Vec<i128> = (0..gram.dim())
                .map(|i| super::isqrt(radius * principal_minors[i] / determinant) + 2)
                .collect();
            let mut emitted = Vec::new();
            for_each_short(&gram, radius, DEFAULT_NODE_BUDGET, |coords, norm_sq| {
                emitted.push((coords.to_vec(), norm_sq));
            })
            .unwrap();
            let mut expected = brute_force(&gram, radius, &bounds);
            emitted.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            expected.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
            assert_eq!(emitted, expected, "radius {radius}");
        }
    }
    #[test]
    fn partial_norm_addition_cancels_before_forming_the_denominator() {
        let power = 1i128 << 124;
        assert_eq!(
            super::frac_add((1, 3 * power), (1, 5 * power)).unwrap(),
            (1, 15 * (1i128 << 121)),
        );
    }

    #[test]
    fn an_overflowing_square_cancels_before_multiplication() {
        assert_eq!(
            super::square_over(1i128 << 100, 1i128 << 120).unwrap(),
            (1i128 << 80, 1),
        );
    }

    #[test]
    fn frac_add_and_square_over_fast_paths_match_reduced_form() {
        // Equal denominators with reduction and with exact integer collapse.
        assert_eq!(super::frac_add((1, 6), (2, 6)).unwrap(), (1, 2));
        assert_eq!(super::frac_add((1, 6), (5, 6)).unwrap(), (1, 1));
        // Dividing denominators in both directions.
        assert_eq!(super::frac_add((1, 3), (1, 6)).unwrap(), (1, 2));
        assert_eq!(super::frac_add((1, 6), (1, 3)).unwrap(), (1, 2));
        // `frac_add_square_over`: zero acc, w=1, matching/dividing dens, and collapse.
        // Inputs `acc` are reduced fractions (`gcd(num, den) == 1`).
        assert_eq!(super::frac_add_square_over((0, 1), 3, 9).unwrap(), (1, 1));
        assert_eq!(super::frac_add_square_over((1, 2), 3, 1).unwrap(), (19, 2));
        assert_eq!(super::frac_add_square_over((1, 1), 3, 1).unwrap(), (10, 1));
        assert_eq!(super::frac_add_square_over((5, 6), 1, 6).unwrap(), (1, 1));
        assert_eq!(super::frac_add_square_over((1, 6), 1, 6).unwrap(), (1, 3));
        assert_eq!(super::frac_add_square_over((1, 3), 2, 6).unwrap(), (1, 1));
        assert_eq!(super::frac_add_square_over((1, 3), 1, 6).unwrap(), (1, 2));
        assert_eq!(super::frac_add_square_over((5, 6), 1, 3).unwrap(), (7, 6));
        assert_eq!(super::frac_add_square_over((1, 6), 5, 3).unwrap(), (17, 2));
        assert_eq!(super::frac_add_square_over((5, 6), 4, 3).unwrap(), (37, 6));
        assert_eq!(super::frac_add_square_over((1, 6), 1, 3).unwrap(), (1, 2));
        assert_eq!(super::frac_add_square_over((1, 2), 1, 3).unwrap(), (5, 6));
        // `square_over` exact collapse.
        assert_eq!(super::square_over(6, 9).unwrap(), (4, 1));
        // Rational fallback when `lcm(weights) * radius_sq` exceeds `i128`.
        assert_eq!(
            super::common_denominator(&[1i128 << 100, 3], 1i128 << 30),
            None
        );
        assert_eq!(super::common_denominator(&[0, 2], 4), None);
    }

    #[test]
    fn half_space_enumeration_pairs_with_negations() {
        use crate::named::d_n;
        let g = d_n::<i64>(6).unwrap();
        let mut full = Vec::new();
        for_each_short(&g, 4, DEFAULT_NODE_BUDGET, |c, norm| {
            full.push((c.to_vec(), norm));
        })
        .unwrap();
        let mut doubled = Vec::new();
        super::for_each_half_space(&g, 4, DEFAULT_NODE_BUDGET, |c, norm| {
            doubled.push((c.to_vec(), norm));
            doubled.push((c.iter().map(|&x| -x).collect(), norm));
        })
        .unwrap();
        full.sort();
        doubled.sort();
        assert_eq!(doubled, full);
        assert_eq!(
            super::for_each_half_space(&g, -1, DEFAULT_NODE_BUDGET, |_, _| {}),
            Err(EnumerationError::InvalidRadius { radius_sq: -1 })
        );
        let empty = Gram::<i64>::from_rows(0, &[]).unwrap();
        assert_eq!(super::for_each_half_space(&empty, 1, 8, |_, _| {}), Ok(0));
    }

    #[test]
    fn rational_fallback_and_u128_common_den_paths_match_oracle() {
        // Orthogonal prime-sized block forces `lcm(weights) * radius_sq` past
        // `i128`, exercising the reduced-rational `descend` path with non-unit
        // denominators in both full-space and half-space modes.
        let huge_diag = (1i128 << 120) + 1;
        let g_rat = Gram::<i128>::from_rows(3, &[3, -1, 0, -1, 3, 0, 0, 0, huge_diag]).unwrap();
        let mut full = Vec::new();
        for_each_short(&g_rat, 10, DEFAULT_NODE_BUDGET, |c, norm| {
            assert_eq!(g_rat.norm_sq(c).unwrap(), norm);
            full.push((c.to_vec(), norm));
        })
        .unwrap();
        let mut doubled = Vec::new();
        super::for_each_half_space(&g_rat, 10, DEFAULT_NODE_BUDGET, |c, norm| {
            doubled.push((c.to_vec(), norm));
            doubled.push((c.iter().map(|&x| -x).collect(), norm));
        })
        .unwrap();
        full.sort();
        doubled.sort();
        assert_eq!(doubled, full);
        assert!(matches!(
            for_each_short(&g_rat, 10, 2, |_, _| {}),
            Err(EnumerationError::EnumerationBudget { .. })
        ));

        // 3D `A_3` scaled by `2^30` keeps Bareiss products inside `i128` while
        // forcing `target = 24 * 2^60 > u64::MAX`, exercising
        // `descend_common_u128` (including budget & half-space).
        let scale = 1i128 << 30;
        let g_u128 = Gram::<i128>::from_rows(
            3,
            &[
                2 * scale,
                -scale,
                0,
                -scale,
                2 * scale,
                -scale,
                0,
                -scale,
                2 * scale,
            ],
        )
        .unwrap();
        let mut full_u128 = Vec::new();
        for_each_short(&g_u128, 2 * scale, DEFAULT_NODE_BUDGET, |c, norm| {
            assert_eq!(norm, 2 * scale);
            full_u128.push((c.to_vec(), norm));
        })
        .unwrap();
        let mut doubled_u128 = Vec::new();
        super::for_each_half_space(&g_u128, 2 * scale, DEFAULT_NODE_BUDGET, |c, norm| {
            doubled_u128.push((c.to_vec(), norm));
            doubled_u128.push((c.iter().map(|&x| -x).collect(), norm));
        })
        .unwrap();
        full_u128.sort();
        doubled_u128.sort();
        assert_eq!(doubled_u128, full_u128);
        assert_eq!(full_u128.len(), 12);
        assert!(matches!(
            for_each_short(&g_u128, 2 * scale, 2, |_, _| {}),
            Err(EnumerationError::EnumerationBudget { .. })
        ));

        // Trigger `lo > hi` pruning cleanly on both integer and rational walks.
        let skewed = Gram::<i128>::from_rows(2, &[1, 1, 1, 3]).unwrap();
        let mut count = 0u64;
        for_each_short(&skewed, 2, DEFAULT_NODE_BUDGET, |c, norm| {
            assert_eq!(skewed.norm_sq(c).unwrap(), norm);
            count += 1;
        })
        .unwrap();
        assert_eq!(count, 4);
    }
}
