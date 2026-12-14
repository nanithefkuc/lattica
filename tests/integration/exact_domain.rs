//! Regressions for exact-domain headroom and inverse lattice maps.
use lattica::basis::{Basis, Gram};
use lattica::construct::{construction_a_basis, construction_b_basis};
use lattica::int::{IntMatrix, det, hnf_mod_exponent};
use lattica::nested::Nested;
use lattica::shortvec::{census, for_each_short};
use lattica::{EnumerationError, LatticeError};

#[test]
fn exact_solve_does_not_square_the_covolume() {
    let coding = Basis::<i64>::from_rows(2, 2, &[65536, 0, 0, 65536]).unwrap();
    let map = coding.coordinate_map().unwrap();
    assert_eq!(
        map.coordinates(&[65536, -131_072]).unwrap(),
        Some(vec![1, -2])
    );
    assert_eq!(map.coordinates(&[1, 0]).unwrap(), None);
    assert_eq!(Nested::from_bases(&coding, &coding).unwrap().index(), 1);
    let rectangular = Basis::<i64>::from_rows(1, 2, &[2, 0]).unwrap();
    assert_eq!(rectangular.coordinates(&[4, 0]).unwrap(), Some(vec![2]));
    assert_eq!(rectangular.coordinates(&[4, 1]).unwrap(), None);
}

#[test]
fn quotient_inversion_uses_the_offdiagonal_hermite_entries() {
    let coding = Gram::from_rows(2, &[1i64, 0, 0, 1]).unwrap();
    let transform = IntMatrix::from_rows(2, 2, &[2, 1, 0, 3]).unwrap();
    let nested = Nested::new(coding, transform).unwrap();
    for first in -5..=5 {
        for second in -5..=5 {
            let point = [first, second];
            let index = nested.coset_index(&point).unwrap();
            let mut representative = [0; 2];
            nested
                .coset_representative_u128(index, &mut representative)
                .unwrap();
            assert_eq!(nested.reduce(&point).unwrap(), representative);
            assert!(
                nested
                    .contains(&[point[0] - representative[0], point[1] - representative[1]])
                    .unwrap()
            );
            assert_eq!(nested.coset_index(&[first + 2, second + 1]).unwrap(), index);
        }
    }
}

#[test]
fn modular_hnf_augments_instead_of_assuming_inclusion() {
    let generators = IntMatrix::from_rows(1, 2, &[3i64, 1]).unwrap();
    let form = hnf_mod_exponent(&generators, 2).unwrap();
    assert_eq!(form, IntMatrix::from_rows(2, 2, &[1, 1, 0, 2]).unwrap());
}

#[test]
fn construction_b_obeys_the_unscaled_congruence_definition() {
    let generator = IntMatrix::from_rows(1, 2, &[1i64, 1]).unwrap();
    let basis = construction_b_basis(&generator).unwrap();
    let map = basis.coordinate_map().unwrap();
    for x in -4i64..=4 {
        for y in -4i64..=4 {
            let expected = (x - y).rem_euclid(2) == 0 && (x + y).rem_euclid(4) == 0;
            assert_eq!(
                map.coordinates(&[x, y]).unwrap().is_some(),
                expected,
                "({x}, {y})"
            );
        }
    }
    for modulus in [0, 1] {
        assert_eq!(
            construction_a_basis(modulus, &generator),
            Err(LatticeError::BadModulus)
        );
    }
}

#[test]
fn representable_bareiss_answers_use_a_companion_width() {
    let a = IntMatrix::from_rows(3, 3, &[1i64 << 20, 0, 0, 0, 1 << 20, 0, 0, 0, 1 << 20]).unwrap();
    assert_eq!(det(&a).unwrap(), 1i64 << 60);
}

#[test]
fn orthogonal_census_and_skew_cancellation_keep_exact_norms() {
    let mut entries = vec![0i128; 64 * 64];
    for i in 0..64 {
        entries[i * 64 + i] = 2;
    }
    let g = Gram::from_rows(64, &entries).unwrap();
    let counts = census(&g, 100_000).unwrap();
    assert_eq!(counts.min_norm_sq, Some(2));
    assert_eq!(counts.kissing_number, 128);
    assert_eq!(counts.total, 128);
    let n = 1i128 << 43;
    let g = Gram::from_rows(2, &[1, n, n, n * n + 1]).unwrap();
    let mut vectors = Vec::new();
    for_each_short(&g, 1, 100, |coordinates, norm| {
        assert_eq!(norm, 1);
        vectors.push(coordinates.to_vec());
    })
    .unwrap();
    vectors.sort();
    let mut expected = vec![vec![-1, 0], vec![1, 0], vec![-n, 1], vec![n, -1]];
    expected.sort();
    assert_eq!(vectors, expected);
}

#[test]
fn skew_output_domain_failure_is_a_clean_error() {
    let n = 1i128 << 43;
    let basis = Basis::from_rows(4, 4, &[1, 0, 0, 0, n, 1, 0, 0, 0, n, 1, 0, 0, 0, n, 1]).unwrap();
    let result = for_each_short(&basis.gram().unwrap(), 1, 100, |_, _| {});
    assert!(
        matches!(result, Err(EnumerationError::Range(_))),
        "{result:?}"
    );
}

#[test]
fn rm_one_five_census_survives_denominator_cancellation() {
    let gram = rm_one_gram(5);
    let counts = census(&gram, 500_000).unwrap();
    assert_eq!(counts.min_norm_sq, Some(4));
    assert_eq!(counts.kissing_number, 64);
    assert_eq!(counts.total, 64);
}

#[test]
fn quotient_reduction_accepts_the_minimum_coordinate() {
    let pair = Nested::new(
        Gram::from_rows(1, &[1i128]).unwrap(),
        IntMatrix::from_rows(1, 1, &[3]).unwrap(),
    )
    .unwrap();
    assert_eq!(
        pair.reduce(&[i128::MIN]).unwrap(),
        vec![i128::MIN.rem_euclid(3)]
    );
}

#[test]
fn scaled_gram_divides_before_narrowing_the_inner_product() {
    let numerator = Basis::from_rows(1, 1, &[1i64 << 32]).unwrap();
    let scaled = lattica::basis::ScaledBasis::new(numerator, 1i64 << 32).unwrap();
    assert_eq!(scaled.gram().unwrap().entry(0, 0), 1i64 << 32);
}

fn rm_one_gram(order: usize) -> Gram<i128> {
    let n = 1usize << order;
    let mut data = vec![0i128; (order + 1) * n];
    for coordinate in 0..n {
        data[coordinate] = 1;
        for bit in 0..order {
            data[(bit + 1) * n + coordinate] = i128::from((coordinate >> bit) & 1 != 0);
        }
    }
    let generator = IntMatrix::from_rows(order + 1, n, &data).unwrap();
    construction_a_basis(2, &generator).unwrap().gram().unwrap()
}

#[test]
fn modular_recovery_certifies_a_representable_rm_one_six_determinant() {
    let gram = rm_one_gram(6);
    // Construction A has index 2^(n-k), so its Gram determinant is 2^(2(n-k)).
    assert_eq!(gram.det().unwrap(), 1i128 << 114);
    let entries: Vec<i64> = gram
        .as_matrix()
        .as_slice()
        .iter()
        .map(|&value| i64::try_from(value).unwrap())
        .collect();
    let narrow = IntMatrix::from_rows(64, 64, &entries).unwrap();
    assert!(matches!(
        det(&narrow),
        Err(lattica::RangeError::Overflow { width_bits: 64, .. })
    ));
}

#[test]
fn modular_recovery_restores_sign_factors_and_the_signed_minimum() {
    let mut entries = [2i128, 1, 1, 1, 2, 1, 1, 1, 2].map(|value| value * (1i128 << 40));
    // The unscaled matrix is I+J, with eigenvalues 4,1,1 and determinant four.
    assert_eq!(
        det(&IntMatrix::from_rows(3, 3, &entries).unwrap()).unwrap(),
        1i128 << 122
    );
    for entry in &mut entries[..3] {
        *entry = -*entry;
    }
    assert_eq!(
        det(&IntMatrix::from_rows(3, 3, &entries).unwrap()).unwrap(),
        -(1i128 << 122)
    );
    let mut entries = [1i128, 1, 0, 1, 2, 1, 0, 1, 2];
    for (row, exponent) in entries.as_chunks_mut::<3>().0.iter_mut().zip([43, 42, 42]) {
        for value in row {
            *value *= 1i128 << exponent;
        }
    }
    assert!(matches!(
        det(&IntMatrix::from_rows(3, 3, &entries).unwrap()),
        Err(lattica::RangeError::Overflow {
            width_bits: 128,
            ..
        })
    ));
    for entry in &mut entries[..3] {
        *entry = -*entry;
    }
    assert_eq!(
        det(&IntMatrix::from_rows(3, 3, &entries).unwrap()).unwrap(),
        i128::MIN
    );
    let minimum_row = IntMatrix::from_rows(2, 2, &[i128::MIN, i128::MIN, 1, 2]).unwrap();
    assert_eq!(det(&minimum_row).unwrap(), i128::MIN);
    // The normalized determinant fits, but restoring factors needs 2^128.
    let entries = [2i128, 1, 1, 1, 2, 1, 1, 1, 2].map(|value| value * (1i128 << 42));
    assert!(matches!(
        det(&IntMatrix::from_rows(3, 3, &entries).unwrap()),
        Err(lattica::RangeError::Overflow {
            width_bits: 128,
            ..
        })
    ));
}

#[test]
fn modular_recovery_does_not_confuse_a_zero_prime_residue_with_singularity() {
    let prime = 4_294_967_291i128;
    let entries = [prime, 1, 1, 0, 1, 1, 1, 0, 1].map(|value| value * (1i128 << 30));
    assert_eq!(
        det(&IntMatrix::from_rows(3, 3, &entries).unwrap()).unwrap(),
        prime * (1i128 << 90)
    );
    let entries = [2i128, 1, 1, 1, 2, 1, 3, 3, 2].map(|value| value * (1i128 << 40));
    assert_eq!(
        det(&IntMatrix::from_rows(3, 3, &entries).unwrap()).unwrap(),
        0
    );
    let huge = 1i128 << 126;
    let zero_row = IntMatrix::from_rows(
        3,
        3,
        &[i128::MAX, i128::MAX, i128::MAX, huge, huge, huge, 0, 0, 0],
    )
    .unwrap();
    assert_eq!(det(&zero_row).unwrap(), 0);
}

#[test]
fn exceptional_and_glued_companions_recover_published_invariants() {
    use lattica::named::{d_n_plus, e6, e7};
    // Conway & Sloane: E6 det 3, kissing 72; E7 det 2, kissing 126;
    // D8+ is E8: det 1, kissing 240.
    for (gram, det_expected, kissing) in [
        (e6::<i64>().unwrap(), 3, 72),
        (e7::<i64>().unwrap(), 2, 126),
        (d_n_plus::<i64>(8).unwrap().gram().unwrap(), 1, 240),
    ] {
        assert_eq!(gram.det().unwrap(), det_expected);
        let counts = census(&gram, 1 << 24).unwrap();
        assert_eq!(counts.min_norm_sq, Some(2));
        assert_eq!(counts.kissing_number, kissing);
    }
    assert_eq!(
        d_n_plus::<i64>(6).unwrap().gram(),
        Err(LatticeError::InvalidScale)
    );
    assert_eq!(d_n_plus::<i64>(5), Err(LatticeError::Degenerate));
    assert_eq!(d_n_plus::<i64>(2), Err(LatticeError::Degenerate));
}

#[test]
fn error_contract_distinguishes_condition_classes() {
    let mut out = [0u32; 2];
    assert_eq!(
        lattica::Zq::new(core::num::NonZeroU32::new(7).unwrap())
            .unwrap()
            .reduce_slice(&[1, 2, 3], &mut out),
        Err(LatticeError::Range(lattica::RangeError::Shape {
            expected: 3,
            found: 2
        }))
    );
    assert_eq!(out, [0, 0]);
    assert_eq!(
        Gram::from_rows(2, &[1i64, 2, 3, 4]),
        Err(LatticeError::NotSymmetric)
    );
    assert_eq!(lattica::Delta::new(1, 4), Err(LatticeError::InvalidDelta));
    let singular = Basis::from_rows(2, 2, &[1i64, 0, 2, 0]).unwrap();
    assert_eq!(singular.coordinate_map(), Err(LatticeError::Singular));
}
