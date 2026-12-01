//! Deterministic adaptive Gauss–Kronrod cubature for smooth, low-dimensional vector integrands.
//!
//! [`AdaptiveCubature`] integrates `components` functions at once over the unit hypercube
//! `[0, 1]^d` until every component meets its tolerance. Unlike the Monte Carlo grids of the
//! parent module, the method is deterministic: the same integrand gives the same points and the
//! same result, bit for bit, and the error estimate is not statistical.
//!
//! # Rule
//!
//! A region is an axis-aligned box. It is integrated with the tensor product of the 15-point
//! Kronrod rule (K15), which uses `15^d` points, and the error of each component is estimated as
//! `|Q_K - Q_G|`, where `Q_G` is the tensor product of the embedded 7-point Gauss rule (G7) on the
//! same points. K15 integrates polynomials up to degree 22 in each variable exactly, and G7 up to
//! degree 13. Because a box costs `15^d` evaluations, the method is meant for `d <= 3` or `4`.
//!
//! # Adaptation
//!
//! With the running integral `I_c` of component `c`, its target is
//! `tau_c = max(absolute_tolerance, relative_tolerance * |I_c|)`. The boxes wait in a priority
//! queue on their normalised error `max_c e_c / tau_c` (the targets at the time the box was made),
//! with ties broken by creation order. The box at the top is halved along the axis with the
//! largest one-dimensional error indicator `max_c |Q_K - Q_a| / tau_c`, where `Q_a` uses G7 along
//! axis `a` and K15 along the others. If that side is shorter than
//! [`CubatureSettings::min_side`], or cannot be halved at the precision of `T`, the box is not
//! split: it is kept as a final box, and its value and error stay in the totals.
//!
//! The totals are compensated (Neumaier) sums. They are recomputed from all boxes in creation
//! order every 1024 splits and when the run ends.
//!
//! # Stopping
//!
//! The run ends with a [`CubatureOutcome`]:
//! - [`Converged`](CubatureOutcome::Converged): the summed error of every component is at most
//!   its target;
//! - [`BudgetExhausted`](CubatureOutcome::BudgetExhausted): the next split would exceed
//!   [`CubatureSettings::max_evaluations`];
//! - [`Stalled`](CubatureOutcome::Stalled): the final boxes alone have a larger error than a
//!   target, or no box can be split any more;
//! - [`NonFinite`](CubatureOutcome::NonFinite): the integrand returned a non-finite value, or the
//!   rule overflowed.
//!
//! The values of a [`CubatureResult`] estimate the integral only for `Converged`.
//!
//! The Gauss–Kronrod error is an estimate, not a guaranteed bound. It is usually pessimistic for
//! smooth integrands, but it can underestimate the error, for example when a narrow feature is
//! missed by all the nodes of a box. Request a tolerance below the accuracy you need.
//!
//! # Precision
//!
//! The nodes and weights are stored as decimals with 60 significant digits (about 199 bits). They
//! are read as exact rationals and rounded once to the precision of `T`.
//!
//! # Example
//!
//! The caller evaluates the points of each batch, possibly in parallel, and submits the values in
//! the order of the points:
//!
//! ```
//! use numerica::numerical_integration::cubature::{
//!     AdaptiveCubature, CubatureOutcome, CubatureSettings, CubatureStatus,
//! };
//!
//! // The integrals of x y and cos(x + y) over the unit square.
//! let settings = CubatureSettings {
//!     absolute_tolerance: 1e-14,
//!     relative_tolerance: 1e-12,
//!     max_evaluations: 1_000_000,
//!     min_side: 1e-12,
//! };
//! let mut cubature = AdaptiveCubature::<f64>::new(2, 2, settings).unwrap();
//!
//! let mut values = vec![];
//! while cubature.status() == CubatureStatus::NeedsEvaluations {
//!     values.clear();
//!     for x in cubature.next_batch().chunks(2) {
//!         values.extend([x[0] * x[1], (x[0] + x[1]).cos()]);
//!     }
//!     cubature.submit(&values).unwrap();
//! }
//!
//! let result = cubature.result().unwrap();
//! assert_eq!(result.outcome, CubatureOutcome::Converged);
//! let exact = [0.25, 2. * 1f64.cos() - 2f64.cos() - 1.];
//! for (value, exact) in result.values.iter().zip(exact) {
//!     assert!((value - exact).abs() < 1e-12);
//! }
//! ```
//!
//! [`AdaptiveCubature::integrate`] runs the same loop with a closure.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::domains::float::{Constructible, Real, RealLike};
use crate::domains::integer::Integer;
use crate::domains::rational::Rational;

/// The nodes `x >= 0` of the 15-point Kronrod rule on `[-1, 1]`, largest first. The odd entries
/// are the nodes of the 7-point Gauss rule.
const KRONROD_NODES: [&str; 8] = [
    "0.991455371120812639206854697526328516642044338370334701291087",
    "0.949107912342758524526189684047851262400770937670617783548769",
    "0.864864423359769072789712788640926201210972307074088148601458",
    "0.741531185599394439863864773280788407074147647141390260119955",
    "0.586087235467691130294144838258729598436780750604360951304993",
    "0.405845151377397166906606412076961463347382014099370126387043",
    "0.207784955007898467600689403773244913479784407145170649713846",
    "0.0",
];

/// The Kronrod weights of [`KRONROD_NODES`].
const KRONROD_WEIGHTS: [&str; 8] = [
    "0.0229353220105292249637320080589695919935608112757469922675074",
    "0.0630920926299785532907006631892042866650711572115507071136055",
    "0.104790010322250183839876322541518017443756654213830611893391",
    "0.140653259715525918745189590510237920399889757247998575561745",
    "0.169004726639267902826583426598550284106244900302944241497340",
    "0.190350578064785409913256402421013682826078075455358355885441",
    "0.204432940075298892414161999234649084716517604180718357424471",
    "0.209482141084727828012999174891714263697762080223704316712998",
];

/// The Gauss weights of the odd entries of [`KRONROD_NODES`].
const GAUSS_WEIGHTS: [&str; 4] = [
    "0.129484966168869693270611432679082018328587402259946663977209",
    "0.279705391489276667901467771423779582486925065226598764537014",
    "0.381830050505118944950369775488975133878365083533862734751083",
    "0.417959183673469387755102040816326530612244897959183673469388",
];

/// The number of nodes of the one-dimensional rule.
const NODES: usize = 15;

/// The running totals are recomputed from all boxes after this many splits.
const RECOMPUTE_INTERVAL: u64 = 1024;

/// The settings of an [`AdaptiveCubature`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubatureSettings {
    /// The absolute error that every component may have. It lets components whose integral
    /// vanishes converge.
    pub absolute_tolerance: f64,
    /// The error relative to its integral that every component may have.
    pub relative_tolerance: f64,
    /// The maximum number of integrand evaluations. A split costs `2 * 15^d` evaluations.
    pub max_evaluations: u64,
    /// Boxes whose side along the chosen axis is shorter than this are not split. Zero splits
    /// boxes down to the precision of the float type.
    pub min_side: f64,
}

/// How a cubature run ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubatureOutcome {
    /// Every component met its target.
    Converged,
    /// The evaluations would exceed the budget before every component met its target.
    BudgetExhausted,
    /// The boxes that cannot be split have a larger error than a target, or no box can be split.
    Stalled,
    /// The integrand returned a non-finite value, or the rule overflowed.
    NonFinite,
}

/// The state of an [`AdaptiveCubature`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubatureStatus {
    /// The points of [`AdaptiveCubature::next_batch`] must be evaluated and submitted.
    NeedsEvaluations,
    /// The run has ended and [`AdaptiveCubature::result`] is available.
    Finished(CubatureOutcome),
}

/// The result of a cubature run. The values estimate the integral only if the outcome is
/// [`CubatureOutcome::Converged`].
#[derive(Debug, Clone, PartialEq)]
pub struct CubatureResult<T> {
    /// The integral estimate of each component.
    pub values: Vec<T>,
    /// The error estimate of each component (not a guaranteed bound).
    pub errors: Vec<T>,
    /// The number of integrand evaluations.
    pub evaluations: u64,
    /// The number of boxes that partition the unit hypercube.
    pub regions: usize,
    /// How the run ended.
    pub outcome: CubatureOutcome,
}

/// A compensated sum (Neumaier's variant of Kahan summation).
#[derive(Debug, Clone, Copy)]
struct NeumaierSum<T> {
    sum: T,
    compensation: T,
}

impl<T: Real + Constructible + Copy + RealLike + PartialOrd> NeumaierSum<T> {
    fn new() -> Self {
        Self {
            sum: T::new_zero(),
            compensation: T::new_zero(),
        }
    }

    fn add(&mut self, x: T) {
        let t = self.sum + x;
        if self.sum.norm() >= x.norm() {
            self.compensation += (self.sum - t) + x;
        } else {
            self.compensation += (x - t) + self.sum;
        }
        self.sum = t;
    }

    fn value(&self) -> T {
        self.sum + self.compensation
    }
}

/// A box with the integral and error estimate of every component.
#[derive(Debug, Clone)]
struct Region<T> {
    lower: Vec<T>,
    upper: Vec<T>,
    values: Vec<T>,
    errors: Vec<T>,
    /// The normalised one-dimensional error indicator of each axis.
    axis_errors: Vec<f64>,
}

/// A queue entry: the normalised error of a box and its index in creation order.
#[derive(Debug, Clone, Copy)]
struct QueueEntry {
    priority: f64,
    index: usize,
}

impl PartialEq for QueueEntry {
    fn eq(&self, other: &Self) -> bool {
        self.cmp(other) == Ordering::Equal
    }
}

impl Eq for QueueEntry {}

impl PartialOrd for QueueEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for QueueEntry {
    /// The larger error first and, for equal errors, the older box. This is a total order, so
    /// the sequence of boxes depends on the integrand alone.
    fn cmp(&self, other: &Self) -> Ordering {
        self.priority
            .total_cmp(&other.priority)
            .then_with(|| other.index.cmp(&self.index))
    }
}

/// `e / target`, with `0 / 0 = 0`.
fn normalise(error: f64, target: f64) -> f64 {
    if error == 0. { 0. } else { error / target }
}

/// Read a decimal `0.ddd...` as an exact rational and round it to the precision of `T`.
fn from_decimal<T: RealLike>(decimal: &str) -> T {
    let digits = decimal
        .strip_prefix("0.")
        .expect("The rule table holds decimals in [0, 1)");
    let numerator: Integer = match digits.trim_start_matches('0') {
        "" => Integer::zero(),
        significant => significant
            .parse()
            .expect("The rule table holds decimal digits"),
    };
    let denominator = Integer::from(10).pow(digits.len() as u64);
    T::new_zero().from_rational(&Rational::from((numerator, denominator)))
}

/// A deterministic adaptive cubature of a vector integrand over `[0, 1]^d`, driven by the caller.
///
/// Create it with [`Self::new`], then evaluate the points of [`Self::next_batch`] and pass the
/// values to [`Self::submit`] while [`Self::status`] is
/// [`CubatureStatus::NeedsEvaluations`]. [`Self::result`] gives the result. See the
/// [module documentation](crate::numerical_integration::cubature) for the method and an example,
/// and [`Self::integrate`] for a closure-driven run.
#[derive(Debug, Clone)]
pub struct AdaptiveCubature<T> {
    dimension: usize,
    components: usize,
    settings: CubatureSettings,
    points_per_region: usize,
    /// The 15 nodes on `[-1, 1]` in increasing order, with their Kronrod and Gauss weights (zero
    /// off the Gauss nodes).
    nodes: [T; NODES],
    kronrod_weights: [T; NODES],
    gauss_weights: [T; NODES],
    /// All boxes in creation order; split boxes are `None`.
    regions: Vec<Option<Region<T>>>,
    queue: BinaryHeap<QueueEntry>,
    /// The boxes whose points are in the current batch, and the box they replace.
    pending: Vec<(Vec<T>, Vec<T>)>,
    parent: Option<usize>,
    batch: Vec<T>,
    totals: Vec<NeumaierSum<T>>,
    error_totals: Vec<NeumaierSum<T>>,
    /// The summed errors of the boxes that cannot be split.
    final_errors: Vec<NeumaierSum<T>>,
    evaluations: u64,
    splits: u64,
    status: CubatureStatus,
}

impl<T: Real + Constructible + Copy + RealLike + PartialOrd> AdaptiveCubature<T> {
    /// Create a cubature of `components` functions over `[0, 1]^dimension`. The first batch
    /// holds the `15^dimension` points of the unit hypercube.
    ///
    /// Returns an error if the dimension or the number of components is zero, a tolerance is
    /// negative or not finite, both tolerances are zero, `min_side` is negative or not finite,
    /// or `max_evaluations` is smaller than the `15^dimension` evaluations of one box.
    pub fn new(
        dimension: usize,
        components: usize,
        settings: CubatureSettings,
    ) -> Result<AdaptiveCubature<T>, String> {
        if dimension == 0 || components == 0 {
            return Err("A cubature must have at least one dimension and one component".to_owned());
        }
        let tolerances = [settings.absolute_tolerance, settings.relative_tolerance];
        if tolerances.iter().any(|t| !t.is_finite() || *t < 0.) {
            return Err("The tolerances must be finite and non-negative".to_owned());
        }
        if tolerances.iter().all(|t| *t == 0.) {
            return Err("At least one tolerance must be positive".to_owned());
        }
        if !settings.min_side.is_finite() || settings.min_side < 0. {
            return Err("The minimum side must be finite and non-negative".to_owned());
        }
        let points_per_region = u32::try_from(dimension)
            .ok()
            .and_then(|d| NODES.checked_pow(d))
            .filter(|&n| n as u64 <= settings.max_evaluations)
            .ok_or_else(|| {
                format!("The budget must allow the 15^{dimension} evaluations of one box")
            })?;

        // The nodes in increasing order: -x_0, -x_1, ..., -x_6, 0, x_6, ..., x_0. The Gauss
        // nodes are the odd entries.
        let zero = T::new_zero();
        let mut nodes = [zero; NODES];
        let mut kronrod_weights = [zero; NODES];
        let mut gauss_weights = [zero; NODES];
        for (j, (x, wk)) in KRONROD_NODES.iter().zip(KRONROD_WEIGHTS).enumerate() {
            let (x, wk): (T, T) = (from_decimal(x), from_decimal(wk));
            let wg = if j % 2 == 1 {
                from_decimal(GAUSS_WEIGHTS[j / 2])
            } else {
                zero
            };
            let mirror = NODES - 1 - j;
            (nodes[j], nodes[mirror]) = (-x, x);
            (kronrod_weights[j], kronrod_weights[mirror]) = (wk, wk);
            (gauss_weights[j], gauss_weights[mirror]) = (wg, wg);
        }

        let mut cubature = AdaptiveCubature {
            dimension,
            components,
            settings,
            points_per_region,
            nodes,
            kronrod_weights,
            gauss_weights,
            regions: vec![],
            queue: BinaryHeap::new(),
            pending: vec![],
            parent: None,
            batch: vec![],
            totals: vec![NeumaierSum::new(); components],
            error_totals: vec![NeumaierSum::new(); components],
            final_errors: vec![NeumaierSum::new(); components],
            evaluations: 0,
            splits: 0,
            status: CubatureStatus::NeedsEvaluations,
        };
        cubature.schedule(vec![(vec![zero; dimension], vec![T::new_one(); dimension])]);
        Ok(cubature)
    }

    /// Integrate `integrand` over `[0, 1]^dimension` by evaluating every batch in order.
    /// `integrand(x, out)` must write the `components` values at the point `x` into `out`.
    ///
    /// The result is identical to that of the caller-driven loop. Check its outcome: the values
    /// estimate the integral only if it is [`CubatureOutcome::Converged`].
    pub fn integrate<F: FnMut(&[T], &mut [T])>(
        dimension: usize,
        components: usize,
        settings: CubatureSettings,
        mut integrand: F,
    ) -> Result<CubatureResult<T>, String> {
        let mut cubature = Self::new(dimension, components, settings)?;
        let mut values = vec![];
        while cubature.status == CubatureStatus::NeedsEvaluations {
            let points = cubature.next_batch();
            values.resize(points.len() / dimension * components, T::new_zero());
            for (x, out) in points.chunks(dimension).zip(values.chunks_mut(components)) {
                integrand(x, out);
            }
            cubature.submit(&values)?;
        }
        Ok(cubature.result().expect("The cubature has finished"))
    }

    /// The state of the run.
    pub fn status(&self) -> CubatureStatus {
        self.status
    }

    /// The points to evaluate next: `dimension` coordinates per point, one point after the other.
    /// The batch is the same until [`Self::submit`] is called, and empty once the run has ended.
    pub fn next_batch(&self) -> &[T] {
        &self.batch
    }

    /// Submit the integrand values at the points of [`Self::next_batch`]: `components` values per
    /// point, in the order of the points. The points may be evaluated in any order or in parallel.
    ///
    /// A non-finite value ends the run with [`CubatureOutcome::NonFinite`]. Returns an error if no
    /// evaluations are pending or the number of values does not match the batch.
    pub fn submit(&mut self, values: &[T]) -> Result<(), String> {
        if self.status != CubatureStatus::NeedsEvaluations {
            return Err("No evaluations are pending: the cubature has finished".to_owned());
        }
        let points = self.batch.len() / self.dimension;
        if values.len() != points * self.components {
            return Err(format!(
                "Expected {} values ({points} points with {} components), received {}",
                points * self.components,
                self.components,
                values.len()
            ));
        }
        self.evaluations += points as u64;
        if values.iter().any(|v| !v.is_finite()) {
            self.finish(CubatureOutcome::NonFinite);
            return Ok(());
        }

        let mut children = vec![];
        let region_values = values.chunks(self.points_per_region * self.components);
        for ((lower, upper), values) in std::mem::take(&mut self.pending)
            .into_iter()
            .zip(region_values)
        {
            children.push(self.apply_rule(lower, upper, values));
        }
        if children.iter().any(|(region, _)| {
            region
                .values
                .iter()
                .chain(&region.errors)
                .any(|v| !v.is_finite())
        }) {
            self.finish(CubatureOutcome::NonFinite);
            return Ok(());
        }

        // Replace the parent by its children in the totals.
        if let Some(parent) = self.parent.take() {
            let parent = self.regions[parent]
                .take()
                .expect("A split box is live until its children are submitted");
            for c in 0..self.components {
                self.totals[c].add(-parent.values[c]);
                self.error_totals[c].add(-parent.errors[c]);
            }
            self.splits += 1;
        }
        for (region, _) in &children {
            for c in 0..self.components {
                self.totals[c].add(region.values[c]);
                self.error_totals[c].add(region.errors[c]);
            }
        }
        if self.splits > 0 && self.splits.is_multiple_of(RECOMPUTE_INTERVAL) {
            self.recompute_totals();
        }

        // Normalise with the updated targets and queue the children.
        for (mut region, axis_differences) in children {
            region.axis_errors = axis_differences
                .chunks(self.components)
                .map(|differences| self.normalised_error(differences))
                .collect();
            self.queue.push(QueueEntry {
                priority: self.normalised_error(&region.errors),
                index: self.regions.len(),
            });
            self.regions.push(Some(region));
        }

        self.advance();
        Ok(())
    }

    /// The result, once the run has ended.
    pub fn result(&self) -> Option<CubatureResult<T>> {
        let CubatureStatus::Finished(outcome) = self.status else {
            return None;
        };
        Some(CubatureResult {
            values: self.totals.iter().map(NeumaierSum::value).collect(),
            errors: self.error_totals.iter().map(|e| e.value().norm()).collect(),
            evaluations: self.evaluations,
            regions: self.regions.iter().flatten().count(),
            outcome,
        })
    }

    /// Split boxes until the next batch is ready or the run ends.
    fn advance(&mut self) {
        let half = T::new_one() / T::new_from_usize(2);
        loop {
            if (0..self.components).all(|c| self.error_totals[c].value().to_f64() <= self.target(c))
            {
                return self.finish(CubatureOutcome::Converged);
            }
            let Some(top) = self.queue.pop() else {
                return self.finish(CubatureOutcome::Stalled);
            };
            let region = self.regions[top.index]
                .as_ref()
                .expect("A queued box is live");

            // The first axis with the largest indicator.
            let mut axis = 0;
            for (a, e) in region.axis_errors.iter().enumerate() {
                if *e > region.axis_errors[axis] {
                    axis = a;
                }
            }
            let (low, high) = (region.lower[axis], region.upper[axis]);
            let middle = (low + high) * half;
            if (high - low).to_f64() < self.settings.min_side || !(low < middle && middle < high) {
                // A final box: if its error and those of the other final boxes exceed a target,
                // no split can meet it.
                for (total, e) in self.final_errors.iter_mut().zip(&region.errors) {
                    total.add(*e);
                }
                if (0..self.components)
                    .any(|c| self.final_errors[c].value().to_f64() > self.target(c))
                {
                    return self.finish(CubatureOutcome::Stalled);
                }
                continue;
            }

            let cost = 2 * self.points_per_region as u64;
            if self.evaluations.saturating_add(cost) > self.settings.max_evaluations {
                return self.finish(CubatureOutcome::BudgetExhausted);
            }
            let (mut first_upper, mut second_lower) = (region.upper.clone(), region.lower.clone());
            first_upper[axis] = middle;
            second_lower[axis] = middle;
            let children = vec![
                (region.lower.clone(), first_upper),
                (second_lower, region.upper.clone()),
            ];
            self.parent = Some(top.index);
            return self.schedule(children);
        }
    }

    /// Make the batch of the K15 points of `boxes`, with axis 0 varying fastest.
    fn schedule(&mut self, boxes: Vec<(Vec<T>, Vec<T>)>) {
        let half = T::new_one() / T::new_from_usize(2);
        self.batch.clear();
        for (lower, upper) in &boxes {
            let centre: Vec<T> = lower
                .iter()
                .zip(upper)
                .map(|(l, u)| (*l + *u) * half)
                .collect();
            let radius: Vec<T> = lower
                .iter()
                .zip(upper)
                .map(|(l, u)| (*u - *l) * half)
                .collect();
            for point in 0..self.points_per_region {
                let mut index = point;
                for (c, r) in centre.iter().zip(&radius) {
                    self.batch.push(*c + *r * self.nodes[index % NODES]);
                    index /= NODES;
                }
            }
        }
        self.pending = boxes;
    }

    /// Apply the rules to the values of a box. Returns the box and, for each axis, the differences
    /// `|Q_K - Q_a|` of the components.
    fn apply_rule(&self, lower: Vec<T>, upper: Vec<T>, values: &[T]) -> (Region<T>, Vec<T>) {
        let (d, n) = (self.dimension, self.components);
        let zero = T::new_zero();
        let mut kronrod = vec![zero; n];
        let mut gauss = vec![zero; n];
        let mut axis = vec![zero; d * n];
        let mut node = vec![0; d];
        for (point, f) in values.chunks(n).enumerate() {
            let mut index = point;
            for j in &mut node {
                *j = index % NODES;
                index /= NODES;
            }
            let mut wk = T::new_one();
            let mut wg = T::new_one();
            for &j in &node {
                wk *= self.kronrod_weights[j];
                wg *= self.gauss_weights[j];
            }
            for ((k, g), f) in kronrod.iter_mut().zip(&mut gauss).zip(f) {
                *k += wk * *f;
                *g += wg * *f;
            }
            // Q_a: the Gauss weight along axis a, the Kronrod weights along the others.
            for a in 0..d {
                if self.gauss_weights[node[a]].is_zero() {
                    continue;
                }
                let mut w = self.gauss_weights[node[a]];
                for (b, &j) in node.iter().enumerate() {
                    if b != a {
                        w *= self.kronrod_weights[j];
                    }
                }
                for (q, f) in axis[a * n..(a + 1) * n].iter_mut().zip(f) {
                    *q += w * *f;
                }
            }
        }

        let half = T::new_one() / T::new_from_usize(2);
        let mut volume = T::new_one();
        for (low, high) in lower.iter().zip(&upper) {
            volume *= (*high - *low) * half;
        }
        let errors = kronrod
            .iter()
            .zip(&gauss)
            .map(|(k, g)| volume * (*k - *g).norm())
            .collect();
        for (i, q) in axis.iter_mut().enumerate() {
            *q = volume * (kronrod[i % n] - *q).norm();
        }
        let region = Region {
            lower,
            upper,
            values: kronrod.into_iter().map(|q| volume * q).collect(),
            errors,
            axis_errors: vec![],
        };
        (region, axis)
    }

    /// The target `max(absolute_tolerance, relative_tolerance * |I_c|)` of component `c`.
    fn target(&self, c: usize) -> f64 {
        let integral = self.totals[c].value().to_f64().abs();
        self.settings
            .absolute_tolerance
            .max(self.settings.relative_tolerance * integral)
    }

    /// `max_c errors[c] / target(c)`.
    fn normalised_error(&self, errors: &[T]) -> f64 {
        errors
            .iter()
            .enumerate()
            .map(|(c, e)| normalise(e.to_f64(), self.target(c)))
            .fold(0., f64::max)
    }

    /// Recompute the totals from all boxes in creation order.
    fn recompute_totals(&mut self) {
        self.totals = vec![NeumaierSum::new(); self.components];
        self.error_totals = vec![NeumaierSum::new(); self.components];
        for region in self.regions.iter().flatten() {
            for c in 0..self.components {
                self.totals[c].add(region.values[c]);
                self.error_totals[c].add(region.errors[c]);
            }
        }
    }

    fn finish(&mut self, outcome: CubatureOutcome) {
        self.recompute_totals();
        self.batch.clear();
        self.pending.clear();
        self.parent = None;
        self.status = CubatureStatus::Finished(outcome);
    }
}

#[cfg(test)]
mod test {
    use super::{GAUSS_WEIGHTS, KRONROD_NODES, KRONROD_WEIGHTS};
    use crate::domains::{integer::Integer, rational::Rational};

    /// The decimal as an exact rational.
    fn exact(decimal: &str) -> Rational {
        let digits = decimal.strip_prefix("0.").unwrap();
        let numerator: Integer = digits.parse().unwrap();
        Rational::from((numerator, Integer::from(10).pow(digits.len() as u64)))
    }

    /// Sum w x^k over the symmetric rule with the given positive nodes (the last one zero).
    fn moment(nodes: &[Rational], weights: &[Rational], k: u64) -> Rational {
        let last = nodes.len() - 1;
        let mut sum = Rational::from(0);
        for (j, (x, w)) in nodes.iter().zip(weights).enumerate() {
            let term = w * &x.pow(k);
            let copies = if j == last { 1 } else { 2 };
            for _ in 0..copies {
                sum = &sum + &term;
            }
        }
        sum
    }

    /// The 60-digit table integrates the monomials exactly up to degree 22 (K15) and 13 (G7),
    /// to within the rounding of 60 significant digits, and not degree 24 and 14.
    #[test]
    fn rule_table_has_sixty_digits() {
        let x: Vec<_> = KRONROD_NODES.iter().map(|s| exact(s)).collect();
        let wk: Vec<_> = KRONROD_WEIGHTS.iter().map(|s| exact(s)).collect();
        let xg: Vec<_> = x.iter().skip(1).step_by(2).cloned().collect();
        let wg: Vec<_> = GAUSS_WEIGHTS.iter().map(|s| exact(s)).collect();
        let bound = Rational::from((1, 10)).pow(58);

        for (nodes, weights, degree) in [(&x, &wk, 22), (&xg, &wg, 13)] {
            for k in (0..=degree).step_by(2) {
                let deviation = moment(nodes, weights, k) - Rational::from((2, k as i64 + 1));
                assert!(deviation.abs() < bound, "degree {k}");
            }
            let k = degree + 2 - degree % 2;
            let deviation = moment(nodes, weights, k) - Rational::from((2, k as i64 + 1));
            assert!(
                deviation.abs() > Rational::from((1, 10)).pow(10),
                "degree {k}"
            );
        }
    }
}
