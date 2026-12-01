use numerica::domains::float::{Constructible, DoubleFloat, Real, RealLike};
use numerica::numerical_integration::cubature::{
    AdaptiveCubature, CubatureOutcome, CubatureResult, CubatureSettings, CubatureStatus,
};

fn settings(absolute: f64, relative: f64, max_evaluations: u64, min_side: f64) -> CubatureSettings {
    CubatureSettings {
        absolute_tolerance: absolute,
        relative_tolerance: relative,
        max_evaluations,
        min_side,
    }
}

/// The caller-driven loop. With `reverse`, the points of each batch are evaluated last to first
/// and the values are submitted in the order of the points.
fn drive<T, F>(
    dimension: usize,
    components: usize,
    settings: CubatureSettings,
    mut f: F,
    reverse: bool,
) -> CubatureResult<T>
where
    T: Real + Constructible + Copy + RealLike + PartialOrd,
    F: FnMut(&[T], &mut [T]),
{
    let mut cubature = AdaptiveCubature::new(dimension, components, settings).unwrap();
    let mut values = vec![];
    while cubature.status() == CubatureStatus::NeedsEvaluations {
        assert!(cubature.result().is_none());
        let points: Vec<&[T]> = cubature.next_batch().chunks(dimension).collect();
        values.clear();
        values.resize(points.len() * components, T::new_zero());
        let mut order: Vec<usize> = (0..points.len()).collect();
        if reverse {
            order.reverse();
        }
        for i in order {
            f(points[i], &mut values[i * components..(i + 1) * components]);
        }
        cubature.submit(&values).unwrap();
    }
    assert!(cubature.next_batch().is_empty());
    cubature.result().unwrap()
}

/// The bits of the values and errors.
fn bits(r: &CubatureResult<f64>) -> Vec<u64> {
    r.values
        .iter()
        .chain(&r.errors)
        .map(|v| v.to_bits())
        .collect()
}

/// (a + 1) (b + 1) ... x^a y^b ..., whose integral over the unit hypercube is 1.
fn monomials(degrees: &[Vec<i32>]) -> impl Fn(&[f64], &mut [f64]) + '_ {
    move |x, out| {
        for (o, powers) in out.iter_mut().zip(degrees) {
            *o = x
                .iter()
                .zip(powers)
                .map(|(x, &k)| f64::from(k + 1) * x.powi(k))
                .product();
        }
    }
}

/// One box of `15^d` points: the budget does not allow a split.
fn one_box(degrees: &[Vec<i32>]) -> CubatureResult<f64> {
    let d = degrees[0].len();
    let points = 15u64.pow(d as u32);
    let r = AdaptiveCubature::integrate(
        d,
        degrees.len(),
        settings(1e-300, 0., points, 0.),
        monomials(degrees),
    )
    .unwrap();
    assert_eq!((r.evaluations, r.regions), (points, 1));
    r
}

/// K15 integrates polynomials up to degree 22 in each variable exactly: one box gives them to
/// rounding.
#[test]
fn kronrod_rule_is_exact_to_degree_22() {
    let cases: [Vec<Vec<i32>>; 3] = [
        (0..=22).map(|k| vec![k]).collect(),
        [0, 5, 13, 17, 22]
            .iter()
            .flat_map(|&a| [0, 6, 14, 22].map(|b| vec![a, b]))
            .collect(),
        vec![
            vec![22, 22, 22],
            vec![0, 13, 22],
            vec![7, 3, 19],
            vec![22, 1, 0],
        ],
    ];
    for degrees in &cases {
        let r = one_box(degrees);
        for (v, k) in r.values.iter().zip(degrees) {
            assert!((v - 1.).abs() <= 1e-14, "{k:?}: {v}");
        }
    }
}

/// G7 is exact up to degree 13, so the error estimate |Q_K - Q_G| of such polynomials is at
/// rounding. At degree 14 it is the G7 error (7!)^4 / (14!)^2 of 15 x^14.
#[test]
fn gauss_error_estimate_is_exact_to_degree_13() {
    let g7_error = 5040f64.powi(4) / ((1..=14).product::<u64>() as f64).powi(2);
    let r = one_box(&(0..=14).map(|k| vec![k]).collect::<Vec<_>>());
    for (k, e) in r.errors.iter().enumerate() {
        let expected = if k <= 13 { 0. } else { g7_error };
        assert!((e - expected).abs() <= 1e-15, "x^{k}: {e}");
    }
    let r = one_box(&[vec![13, 13], vec![14, 0]]);
    assert!(r.errors[0] <= 1e-15, "{}", r.errors[0]);
    assert!((r.errors[1] - g7_error).abs() <= 1e-15, "{}", r.errors[1]);
}

/// x^(-1/2) and ln x, with integrals 2 and -1 over [0, 1].
fn endpoint_singular<T: Real + RealLike>(x: &[T], out: &mut [T]) {
    out[0] = x[0].sqrt().inv();
    out[1] = x[0].log();
}

/// exp(x + y + z), 1 / ((1 + x)(1 + y)(1 + z)), cos x · y · sqrt(1 + z) and (x - y) z.
fn smooth_3d<T: Real + Constructible + Copy>(x: &[T], out: &mut [T]) {
    let one = T::new_one();
    out[0] = (x[0] + x[1] + x[2]).exp();
    out[1] = ((one + x[0]) * (one + x[1]) * (one + x[2])).inv();
    out[2] = x[0].cos() * x[1] * (one + x[2]).sqrt();
    out[3] = (x[0] - x[1]) * x[2];
}

/// The integrals of [`smooth_3d`]: (e - 1)^3, (ln 2)^3, sin(1) (2 sqrt 2 - 1) / 3 and 0.
fn smooth_3d_exact<T: Real + Constructible + Copy>() -> [T; 4] {
    let one = T::new_one();
    let two = T::new_from_usize(2);
    let three = T::new_from_usize(3);
    [
        (one.exp() - one).pow(3),
        two.log().pow(3),
        one.sin() * (two * two.sqrt() - one) / three,
        T::new_zero(),
    ]
}

/// |value - exact| <= bound * max(1, |exact|) for every component.
fn assert_close<T: Real + RealLike + Copy>(r: &CubatureResult<T>, exact: &[T], bound: f64) {
    assert_eq!(r.outcome, CubatureOutcome::Converged);
    for (v, x) in r.values.iter().zip(exact) {
        let deviation = (*v - *x).norm().to_f64();
        assert!(deviation <= bound * x.to_f64().abs().max(1.), "{v} vs {x}");
    }
}

#[test]
fn known_integrals_f64() {
    let r: CubatureResult<f64> = AdaptiveCubature::integrate(
        1,
        2,
        settings(1e-14, 1e-14, 1_000_000, 1e-100),
        endpoint_singular,
    )
    .unwrap();
    assert_close(&r, &[2., -1.], 1e-13);

    let r: CubatureResult<f64> =
        AdaptiveCubature::integrate(3, 4, settings(1e-14, 1e-13, 1_000_000, 1e-12), smooth_3d)
            .unwrap();
    assert_close(&r, &smooth_3d_exact(), 1e-13);
}

/// The same integrals in double-double arithmetic (106 bits): the rule is read from the 60-digit
/// table at that precision, and the results are far more accurate than binary64 allows.
#[test]
fn known_integrals_double_float() {
    let r: CubatureResult<DoubleFloat> = AdaptiveCubature::integrate(
        1,
        2,
        settings(1e-30, 1e-30, 1_000_000, 1e-200),
        endpoint_singular,
    )
    .unwrap();
    assert_close(&r, &[DoubleFloat::from(2.), DoubleFloat::from(-1.)], 1e-30);

    let r: CubatureResult<DoubleFloat> =
        AdaptiveCubature::integrate(3, 4, settings(1e-18, 1e-18, 1_000_000, 1e-30), smooth_3d)
            .unwrap();
    assert_close(&r, &smooth_3d_exact(), 1e-18);
}

/// A two-dimensional vector integrand that needs adaptation.
fn adaptive_2d(x: &[f64], out: &mut [f64]) {
    out[0] = (10. * x[0] * x[1]).ln_1p() / (0.01 + (x[0] - 0.5).powi(2));
    out[1] = x[0].sqrt() * (10. * x[1]).cos();
    out[2] = (1. - x[0]).powi(3) * (-x[1]).exp();
}

/// The caller-driven loop, the closure, a repeated run and a batch evaluated in reverse order all
/// give the same bits.
#[test]
fn runs_are_deterministic() {
    let s = settings(1e-13, 1e-11, 10_000_000, 1e-12);
    let closure = AdaptiveCubature::integrate(2, 3, s, adaptive_2d).unwrap();
    assert_eq!(closure.outcome, CubatureOutcome::Converged);
    assert!(closure.regions > 10);
    for other in [
        AdaptiveCubature::integrate(2, 3, s, adaptive_2d).unwrap(),
        drive(2, 3, s, adaptive_2d, false),
        drive(2, 3, s, adaptive_2d, true),
    ] {
        assert_eq!(other, closure);
        assert_eq!(bits(&other), bits(&closure));
    }
}

/// A component with a vanishing integral converges only with an absolute tolerance, while a
/// large component converges on its relative tolerance.
#[test]
fn absolute_and_relative_tolerances() {
    let f = |x: &[f64], out: &mut [f64]| {
        out[0] = (2. * std::f64::consts::PI * x[0]).sin() * x[1].exp();
        out[1] = 1e6 * (x[0] + x[1]).exp();
    };
    let exact = 1e6 * (1f64.exp() - 1.).powi(2);

    let r = AdaptiveCubature::integrate(2, 2, settings(0., 1e-10, 200_000, 1e-12), f).unwrap();
    assert_eq!(r.outcome, CubatureOutcome::BudgetExhausted);
    assert!(r.evaluations <= 200_000);

    let r = AdaptiveCubature::integrate(2, 2, settings(1e-10, 1e-10, 1_000_000, 1e-12), f).unwrap();
    assert_eq!(r.outcome, CubatureOutcome::Converged);
    assert!(r.errors[0] <= 1e-10 && r.values[0].abs() <= 1e-10);
    assert!(r.errors[1] <= 1e-10 * r.values[1] && r.errors[1] > 1e-10);
    assert!((r.values[1] - exact).abs() <= 1e-10 * exact);
}

#[test]
fn budget_exhausted() {
    let f = |x: &[f64], out: &mut [f64]| out[0] = (x[0] - 0.3).abs().sqrt().recip();
    let r = AdaptiveCubature::integrate(1, 1, settings(0., 1e-14, 300, 1e-12), f).unwrap();
    assert_eq!(r.outcome, CubatureOutcome::BudgetExhausted);
    assert!(r.evaluations <= 300 && r.regions > 1);
}

/// A discontinuity along x = 1/3: the boxes about it are halved down to `min_side`, and their
/// error alone stays above the target.
#[test]
fn stalled_at_min_side() {
    let f = |x: &[f64], out: &mut [f64]| out[0] = if x[0] < 1. / 3. { 1. + x[1] } else { 0. };
    let r = AdaptiveCubature::integrate(2, 1, settings(1e-10, 1e-10, 10_000_000, 1e-6), f).unwrap();
    assert_eq!(r.outcome, CubatureOutcome::Stalled);
    assert!(r.evaluations < 100_000);
    assert!((r.values[0] - 0.5).abs() <= 1e-5);
}

#[test]
fn non_finite_values() {
    let nan = |_: &[f64], out: &mut [f64]| out[0] = f64::NAN;
    let r = AdaptiveCubature::integrate(1, 1, settings(0., 1e-10, 1000, 0.), nan).unwrap();
    assert_eq!(r.outcome, CubatureOutcome::NonFinite);
    assert_eq!((r.evaluations, r.regions), (15, 0));

    // An infinity once the boxes reach x < 10^-3; the earlier boxes stay in the result.
    let f = |x: &[f64], out: &mut [f64]| {
        out[0] = if x[0] < 1e-3 {
            f64::INFINITY
        } else {
            x[0].sqrt()
        }
    };
    let r = AdaptiveCubature::integrate(1, 1, settings(0., 1e-12, 100_000, 0.), f).unwrap();
    assert_eq!(r.outcome, CubatureOutcome::NonFinite);
    assert!(r.regions > 1 && r.values[0].is_finite());
}

#[test]
fn invalid_settings_are_rejected() {
    let valid = settings(1e-10, 1e-10, 1000, 1e-12);
    assert!(AdaptiveCubature::<f64>::new(1, 1, valid).is_ok());
    assert!(AdaptiveCubature::<f64>::new(0, 1, valid).is_err());
    assert!(AdaptiveCubature::<f64>::new(1, 0, valid).is_err());
    // The budget must cover one box, and 15^17 does not fit in 64 bits.
    assert!(AdaptiveCubature::<f64>::new(1, 1, settings(1e-10, 1e-10, 14, 1e-12)).is_err());
    assert!(AdaptiveCubature::<f64>::new(3, 1, settings(1e-10, 1e-10, 3374, 1e-12)).is_err());
    assert!(AdaptiveCubature::<f64>::new(17, 1, settings(1e-10, 1e-10, u64::MAX, 0.)).is_err());
    for (absolute, relative, min_side) in [
        (-1e-10, 1e-10, 1e-12),
        (1e-10, f64::NAN, 1e-12),
        (f64::INFINITY, 1e-10, 1e-12),
        (0., 0., 1e-12),
        (1e-10, 1e-10, -1.),
        (1e-10, 1e-10, f64::NAN),
    ] {
        let s = settings(absolute, relative, 1000, min_side);
        assert!(AdaptiveCubature::<f64>::new(1, 1, s).is_err(), "{s:?}");
    }
}

#[test]
fn submit_checks_the_batch() {
    let mut cubature =
        AdaptiveCubature::<f64>::new(2, 2, settings(1e-10, 1e-10, 1000, 0.)).unwrap();
    assert_eq!(cubature.next_batch().len(), 225 * 2);
    assert!(cubature.submit(&[0.; 225]).is_err());
    assert_eq!(cubature.status(), CubatureStatus::NeedsEvaluations);
    cubature.submit(&[1.; 450]).unwrap();
    assert_eq!(
        cubature.status(),
        CubatureStatus::Finished(CubatureOutcome::Converged)
    );
    let r = cubature.result().unwrap();
    assert!(r.values.iter().all(|v| (v - 1.).abs() <= 1e-15));
    assert!(cubature.submit(&[1.; 450]).is_err());
}
