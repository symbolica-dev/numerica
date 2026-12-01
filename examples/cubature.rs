use numerica::numerical_integration::cubature::{
    AdaptiveCubature, CubatureOutcome, CubatureSettings, CubatureStatus,
};
use rayon::prelude::*;

/// Three functions on the unit square: a peak, a square-root edge and an oscillation.
fn integrand(x: &[f64], out: &mut [f64]) {
    out[0] = 1. / (0.01 + (x[0] - 0.5).powi(2) + (x[1] - 0.5).powi(2));
    out[1] = (x[0] * x[1]).sqrt();
    out[2] = (20. * x[0]).sin() * (5. * x[1]).cos();
}

fn main() {
    let (dimension, components) = (2, 3);
    let settings = CubatureSettings {
        absolute_tolerance: 1e-12,
        relative_tolerance: 1e-10,
        max_evaluations: 10_000_000,
        min_side: 1e-12,
    };

    let mut cubature = AdaptiveCubature::<f64>::new(dimension, components, settings).unwrap();
    let mut values = vec![];
    while cubature.status() == CubatureStatus::NeedsEvaluations {
        // Evaluate the batch in parallel. The values are submitted in the order of the points,
        // so the result does not depend on the scheduling.
        let points = cubature.next_batch();
        values.resize(points.len() / dimension * components, 0.);
        points
            .par_chunks(dimension)
            .zip(values.par_chunks_mut(components))
            .for_each(|(x, out)| integrand(x, out));
        cubature.submit(&values).unwrap();
    }

    // The values are an integral estimate only if the run converged.
    let result = cubature.result().unwrap();
    assert_eq!(result.outcome, CubatureOutcome::Converged);
    let exact = [
        None,
        Some(4. / 9.),
        Some((1. - 20f64.cos()) / 20. * 5f64.sin() / 5.),
    ];
    for (c, ((value, error), exact)) in result
        .values
        .iter()
        .zip(&result.errors)
        .zip(exact)
        .enumerate()
    {
        match exact {
            Some(exact) => println!("component {c}: {value:.15} ± {error:.1e} (exact {exact:.15})"),
            None => println!("component {c}: {value:.15} ± {error:.1e}"),
        }
    }
    println!(
        "{} evaluations in {} boxes",
        result.evaluations, result.regions
    );

    // The closure-driven function evaluates the same points and gives the same bits.
    let serial = AdaptiveCubature::integrate(dimension, components, settings, integrand).unwrap();
    assert_eq!(serial, result);
}
