//! Pure, WASM-safe performance statistics, budget gating, and deterministic
//! paired A/B benchmarking primitives (`scrim perf`).
//!
//! Zero I/O, zero environment-variable reads, zero mutable globals, and zero
//! `HashMap`/`HashSet`. All order statistics use `f64::total_cmp`, all float
//! clamping uses [`scrim_math::dmath`], and bootstrap resampling uses a seeded
//! [`scrim_math::rng::SplitMix`] stream so statistical reports are bit-exact
//! across Linux, macOS, and Windows given the same input timings.

use crate::Error;
use scrim_math::dmath::{max_f64, min_f64};
use scrim_math::rng::SplitMix;
use scrim_math::stats::{median, percentile};
use serde::{Deserialize, Serialize};

/// Minimum number of paired blocks supported by [`compare_ab`].
pub const MIN_AB_BLOCKS: usize = 2;
/// Maximum number of paired blocks supported by [`compare_ab`] (keeps the exact
/// Wilcoxon signed-rank DP table bounded to ~132 KiB).
pub const MAX_AB_BLOCKS: usize = 128;
/// Minimum paired bootstrap iterations accepted by [`AbOpts`].
pub const MIN_BOOT_ITERS: usize = 100;
/// Maximum paired bootstrap iterations accepted by [`AbOpts`].
pub const MAX_BOOT_ITERS: usize = 20_000;

/// Controls whether wall-clock timing thresholds fail the gate (`Strict`) or
/// report non-blocking diagnostics (`Advisory`).
///
/// Deterministic budgets (entity counts, snapshot bytes, canonical hashes) are
/// always judged regardless of lane.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TimingLane {
    #[default]
    Advisory,
    Strict,
}

impl TimingLane {
    /// Canonical lowercase lane label.
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Advisory => "advisory",
            Self::Strict => "strict",
        }
    }
}

/// Robust summary statistics over finite `f64` samples.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct SampleStats {
    pub n: usize,
    pub dropped_non_finite: u64,
    pub min: f64,
    pub max: f64,
    pub mean: f64,
    pub median: f64,
    pub mad: f64,
    pub iqr: f64,
    pub p50: f64,
    pub p95: f64,
    pub p99: f64,
    pub stddev: f64,
    pub cv: f64,
}

/// Optional deterministic and wall-clock budgets evaluated by [`check_budget`].
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct PerfBudget {
    pub max_median_ms: Option<f64>,
    pub max_p95_ms: Option<f64>,
    pub max_p99_ms: Option<f64>,
    pub min_ticks_per_s: Option<f64>,
    pub max_entities: Option<u64>,
    pub max_snapshot_bytes: Option<usize>,
}

impl PerfBudget {
    /// Returns `true` if any deterministic budget constraint is configured.
    #[inline]
    pub fn has_deterministic_bounds(&self) -> bool {
        self.max_entities.is_some() || self.max_snapshot_bytes.is_some()
    }

    /// Returns `true` if any wall-clock timing budget constraint is configured.
    #[inline]
    pub fn has_timing_bounds(&self) -> bool {
        self.max_median_ms.is_some()
            || self.max_p95_ms.is_some()
            || self.max_p99_ms.is_some()
            || self.min_ticks_per_s.is_some()
    }
}

/// Structured budget evaluation result.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct BudgetReport {
    pub pass: bool,
    pub judged: bool,
    pub breaches: Vec<String>,
    pub advisory_breaches: Vec<String>,
}

/// Configuration for [`compare_ab`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AbOpts {
    /// Two-sided significance threshold in `(0.0, 0.5)` (default `0.05`).
    pub alpha: f64,
    /// Practical equivalence / minimum meaningful percent delta (`>= 0.0`, default `5.0`).
    pub min_effect_pct: f64,
    /// Optional minimum absolute delta in ms required to call `Faster`/`Slower`
    /// (and symmetric equivalence envelope bound).
    pub max_abs_delta_ms: Option<f64>,
    /// Optional strict-lane regression ceiling in percent (`None` fails on any `Slower`).
    pub max_regress_pct: Option<f64>,
    /// Number of paired bootstrap resamples (`100..=20_000`, default `2000`).
    pub boot_iters: usize,
    /// Deterministic `SplitMix64` seed for bootstrap resampling (default `0`).
    pub stat_seed: u64,
    /// Gating lane (`Advisory` or `Strict`).
    pub lane: TimingLane,
}

impl Default for AbOpts {
    fn default() -> Self {
        Self {
            alpha: 0.05,
            min_effect_pct: 5.0,
            max_abs_delta_ms: None,
            max_regress_pct: None,
            boot_iters: 2000,
            stat_seed: 0,
            lane: TimingLane::Advisory,
        }
    }
}

/// Statistical decision returned by [`compare_ab`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbVerdict {
    Faster,
    Slower,
    Equivalent,
    Inconclusive,
}

/// Detailed paired A/B comparison result produced by [`compare_ab`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct AbComparison {
    pub verdict: AbVerdict,
    pub power_sufficient: bool,
    pub n_eff: usize,
    pub zero_baseline_pairs: usize,
    pub median_delta_ms: f64,
    pub median_ratio: Option<f64>,
    pub paired_median_delta_ms: f64,
    pub paired_median_pct: Option<f64>,
    pub ci_delta_95: [f64; 2],
    pub ci_pct_95: Option<[f64; 2]>,
    pub wilcoxon_w_plus2: usize,
    pub wilcoxon_p: f64,
    pub min_possible_p: f64,
    pub cliff_delta: f64,
    pub welch_t: Option<f64>,
    pub welch_df: Option<f64>,
    pub reason: String,
}

impl AbComparison {
    /// Returns `true` iff this comparison breaches the strict-lane regression gate.
    pub fn is_strict_failure(&self, opts: &AbOpts) -> bool {
        if opts.lane != TimingLane::Strict || self.verdict != AbVerdict::Slower {
            return false;
        }
        match opts.max_regress_pct {
            None => true,
            Some(cap) => self.paired_median_pct.is_some_and(|pct| pct > cap),
        }
    }
}

#[inline]
fn canon_zero(v: f64) -> f64 {
    if v == 0.0 { 0.0 } else { v }
}

#[inline]
fn math_err(msg: impl Into<String>) -> Error {
    Error::new("E-MATH", msg)
}

#[inline]
fn sample_index(rng: &mut SplitMix, len: usize) -> usize {
    debug_assert!(len > 0);
    ((u128::from(rng.next_u64()) * (len as u128)) >> 64) as usize
}

/// Computes Welford `(mean, sample_variance)` over a non-empty finite slice.
fn welford_mean_var(xs: &[f64]) -> Result<(f64, f64), Error> {
    let mut mean = 0.0_f64;
    let mut m2 = 0.0_f64;
    for (k, &x) in xs.iter().enumerate() {
        let count = (k + 1) as f64;
        let delta = x - mean;
        mean += delta / count;
        let delta2 = x - mean;
        m2 += delta * delta2;
    }
    if !mean.is_finite() || !m2.is_finite() {
        return Err(math_err("sample mean or variance overflowed f64"));
    }
    let var = if xs.len() > 1 {
        max_f64(m2, 0.0) / ((xs.len() - 1) as f64)
    } else {
        0.0
    };
    if !var.is_finite() {
        return Err(math_err("sample variance overflowed f64"));
    }
    Ok((canon_zero(mean), canon_zero(var)))
}

/// Computes robust summary statistics over finite values in `raw`.
///
/// Non-finite entries (`NaN`, `±inf`) are excluded and counted in
/// `dropped_non_finite`; `-0.0` is canonicalized to `+0.0`. Returns `E-MATH`
/// when zero finite samples remain.
pub fn compute_stats(raw: &[f64]) -> Result<SampleStats, Error> {
    let mut clean: Vec<f64> = Vec::with_capacity(raw.len());
    let mut dropped: u64 = 0;
    for &v in raw {
        if v.is_finite() {
            clean.push(canon_zero(v));
        } else {
            dropped = dropped.saturating_add(1);
        }
    }
    let n = clean.len();
    if n == 0 {
        return Err(math_err(
            "cannot compute performance statistics from 0 finite samples",
        ));
    }

    let (mean, var) = welford_mean_var(&clean)?;
    let stddev = canon_zero(var.sqrt());
    let cv = if mean == 0.0 {
        0.0
    } else {
        let ratio = stddev / mean.abs();
        if ratio.is_finite() {
            canon_zero(ratio)
        } else {
            return Err(math_err("coefficient of variation overflowed f64"));
        }
    };

    clean.sort_by(f64::total_cmp);
    let min = clean[0];
    let max = clean[n - 1];
    let med = canon_zero(median(&mut clean).ok_or_else(|| math_err("empty median input"))?);
    let p25 = canon_zero(percentile(&clean, 0.25).ok_or_else(|| math_err("p25 failed"))?);
    let p50 = canon_zero(percentile(&clean, 0.50).ok_or_else(|| math_err("p50 failed"))?);
    let p75 = canon_zero(percentile(&clean, 0.75).ok_or_else(|| math_err("p75 failed"))?);
    let p95 = canon_zero(percentile(&clean, 0.95).ok_or_else(|| math_err("p95 failed"))?);
    let p99 = canon_zero(percentile(&clean, 0.99).ok_or_else(|| math_err("p99 failed"))?);
    let iqr_raw = p75 - p25;
    let iqr = if iqr_raw.is_finite() {
        canon_zero(max_f64(iqr_raw, 0.0))
    } else {
        return Err(math_err("interquartile range overflowed f64"));
    };

    let mut devs: Vec<f64> = clean
        .iter()
        .map(|&x| {
            let d = (x - med).abs();
            if d.is_finite() {
                Ok(canon_zero(d))
            } else {
                Err(math_err("MAD deviation overflowed f64"))
            }
        })
        .collect::<Result<_, _>>()?;
    let mad = canon_zero(median(&mut devs).ok_or_else(|| math_err("empty MAD input"))?);

    Ok(SampleStats {
        n,
        dropped_non_finite: dropped,
        min,
        max,
        mean,
        median: med,
        mad,
        iqr,
        p50,
        p95,
        p99,
        stddev,
        cv,
    })
}

fn validate_non_neg_bound(val: Option<f64>, name: &str) -> Result<(), Error> {
    if let Some(v) = val
        && (!v.is_finite() || v < 0.0)
    {
        return Err(math_err(format!(
            "budget `{name}` must be finite and >= 0.0, got {v}"
        )));
    }
    Ok(())
}

/// Evaluates deterministic and wall-clock budgets against run statistics.
///
/// Deterministic constraints (`max_entities`, `max_snapshot_bytes`) are always
/// enforced in `breaches`. Wall-clock constraints (`max_median_ms`,
/// `max_p95_ms`, `max_p99_ms`, `min_ticks_per_s`) fail the gate in
/// [`TimingLane::Strict`] and populate `advisory_breaches` in
/// [`TimingLane::Advisory`].
pub fn check_budget(
    step: &SampleStats,
    tps: &SampleStats,
    entities: u64,
    snapshot_bytes: Option<usize>,
    budget: &PerfBudget,
    lane: TimingLane,
) -> Result<BudgetReport, Error> {
    validate_non_neg_bound(budget.max_median_ms, "max_median_ms")?;
    validate_non_neg_bound(budget.max_p95_ms, "max_p95_ms")?;
    validate_non_neg_bound(budget.max_p99_ms, "max_p99_ms")?;
    validate_non_neg_bound(budget.min_ticks_per_s, "min_ticks_per_s")?;

    let mut breaches = Vec::new();
    let mut advisory_breaches = Vec::new();

    if let Some(max_e) = budget.max_entities
        && entities > max_e
    {
        breaches.push(format!("entities {entities} exceeds max_entities {max_e}"));
    }

    if let Some(max_bytes) = budget.max_snapshot_bytes {
        match snapshot_bytes {
            Some(bytes) if bytes > max_bytes => {
                breaches.push(format!(
                    "snapshot_bytes {bytes} exceeds max_snapshot_bytes {max_bytes}"
                ));
            }
            Some(_) => {}
            None => {
                return Err(math_err(
                    "budget `max_snapshot_bytes` requires snapshot_bytes measurement",
                ));
            }
        }
    }

    let timing_target = match lane {
        TimingLane::Strict => &mut breaches,
        TimingLane::Advisory => &mut advisory_breaches,
    };

    if let Some(cap) = budget.max_median_ms
        && step.median > cap
    {
        timing_target.push(format!(
            "step_ms.median {:.4} ms exceeds max_median_ms {:.4} ms",
            step.median, cap
        ));
    }
    if let Some(cap) = budget.max_p95_ms
        && step.p95 > cap
    {
        timing_target.push(format!(
            "step_ms.p95 {:.4} ms exceeds max_p95_ms {:.4} ms",
            step.p95, cap
        ));
    }
    if let Some(cap) = budget.max_p99_ms
        && step.p99 > cap
    {
        timing_target.push(format!(
            "step_ms.p99 {:.4} ms exceeds max_p99_ms {:.4} ms",
            step.p99, cap
        ));
    }
    if let Some(floor) = budget.min_ticks_per_s
        && tps.median < floor
    {
        timing_target.push(format!(
            "ticks_per_s.median {:.2} is below min_ticks_per_s {:.2}",
            tps.median, floor
        ));
    }

    let judged = budget.has_deterministic_bounds()
        || (lane == TimingLane::Strict && budget.has_timing_bounds());
    let pass = breaches.is_empty();

    Ok(BudgetReport {
        pass,
        judged,
        breaches,
        advisory_breaches,
    })
}

/// Exact two-sided Wilcoxon signed-rank test via probability dynamic
/// programming (supports ties with exact doubled midranks, zero `libm`, zero
/// integer overflow up to `MAX_AB_BLOCKS`).
///
/// Returns `(n_eff, w_plus2, two_sided_p, min_possible_p)`.
fn exact_wilcoxon_signed_rank(diffs: &[f64]) -> (usize, usize, f64, f64) {
    let mut nonzero: Vec<(f64, bool)> = diffs
        .iter()
        .filter(|&&d| d != 0.0)
        .map(|&d| (d.abs(), d > 0.0))
        .collect();
    let n_eff = nonzero.len();
    if n_eff == 0 {
        return (0, 0, 1.0, 1.0);
    }

    nonzero.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut r2_list: Vec<usize> = Vec::with_capacity(n_eff);
    let mut w_plus2: usize = 0;
    let mut i = 0;
    while i < n_eff {
        let mut j = i + 1;
        while j < n_eff && nonzero[j].0 == nonzero[i].0 {
            j += 1;
        }
        // 1-indexed ranks are (i+1)..=j; their exact doubled average is (i+1)+j.
        let r2 = (i + 1) + j;
        for &(_, pos) in &nonzero[i..j] {
            r2_list.push(r2);
            if pos {
                w_plus2 += r2;
            }
        }
        i = j;
    }

    let total_r2 = n_eff * (n_eff + 1);
    let mut dp = vec![0.0_f64; total_r2 + 1];
    dp[0] = 1.0;
    let mut cur_max = 0usize;
    for r2 in r2_list {
        for s in (0..=cur_max).rev() {
            let p = dp[s] * 0.5;
            dp[s] = p;
            dp[s + r2] += p;
        }
        cur_max += r2;
    }

    let min_possible_p = min_f64(1.0, 2.0 * dp[0]);
    let w_tail = w_plus2.min(total_r2 - w_plus2);
    let mut tail_prob = 0.0_f64;
    for &p in &dp[..=w_tail] {
        tail_prob += p;
    }
    let two_sided_p = min_f64(1.0, 2.0 * tail_prob);
    (
        n_eff,
        w_plus2,
        canon_zero(two_sided_p),
        canon_zero(min_possible_p),
    )
}

/// Tie-exact `O(n log n)` Cliff's delta (`P(B > A) - P(B < A)`).
fn cliffs_delta(a: &[f64], b: &[f64]) -> f64 {
    let mut sa = a.to_vec();
    let mut sb = b.to_vec();
    sa.sort_by(f64::total_cmp);
    sb.sort_by(f64::total_cmp);

    let n = sa.len();
    let mut lt = 0usize;
    let mut le = 0usize;
    let mut more: u128 = 0;
    let mut less: u128 = 0;

    for &xb in &sb {
        while lt < n && sa[lt] < xb {
            lt += 1;
        }
        while le < n && sa[le] <= xb {
            le += 1;
        }
        more += lt as u128;
        less += (n - le) as u128;
    }

    let denom = (n as f64) * (n as f64);
    let num = (more as i128 - less as i128) as f64;
    canon_zero(num / denom)
}

fn bootstrap_median_ci_95(
    values: &[f64],
    iters: usize,
    rng: &mut SplitMix,
) -> Result<[f64; 2], Error> {
    let n = values.len();
    let mut draws = Vec::with_capacity(iters);
    let mut sample = vec![0.0_f64; n];
    for _ in 0..iters {
        for slot in &mut sample {
            *slot = values[sample_index(rng, n)];
        }
        let m = median(&mut sample).ok_or_else(|| math_err("empty bootstrap sample"))?;
        draws.push(canon_zero(m));
    }
    draws.sort_by(f64::total_cmp);
    let lo = canon_zero(percentile(&draws, 0.025).ok_or_else(|| math_err("bootstrap lo failed"))?);
    let hi = canon_zero(percentile(&draws, 0.975).ok_or_else(|| math_err("bootstrap hi failed"))?);
    Ok([lo, hi])
}

/// Compares paired interleaved timing blocks `a` (baseline) and `b` (candidate).
///
/// Uses an exact two-sided Wilcoxon signed-rank test, deterministic paired
/// bootstrap 95% confidence intervals, Cliff's delta, and Welch's `t`/`df`.
/// Positive deltas mean `b` is slower than `a`.
pub fn compare_ab(a: &[f64], b: &[f64], opts: &AbOpts) -> Result<AbComparison, Error> {
    if a.len() != b.len() {
        return Err(math_err(format!(
            "paired A/B comparison requires equal sample counts, got {} vs {}",
            a.len(),
            b.len()
        )));
    }
    let n = a.len();
    if !(MIN_AB_BLOCKS..=MAX_AB_BLOCKS).contains(&n) {
        return Err(math_err(format!(
            "paired A/B blocks must be in {MIN_AB_BLOCKS}..={MAX_AB_BLOCKS}, got {n}"
        )));
    }
    if !opts.alpha.is_finite() || opts.alpha <= 0.0 || opts.alpha >= 0.5 {
        return Err(math_err(format!(
            "`alpha` must be in (0.0, 0.5), got {}",
            opts.alpha
        )));
    }
    if !opts.min_effect_pct.is_finite() || opts.min_effect_pct < 0.0 {
        return Err(math_err(format!(
            "`min_effect_pct` must be finite and >= 0.0, got {}",
            opts.min_effect_pct
        )));
    }
    validate_non_neg_bound(opts.max_abs_delta_ms, "max_abs_delta_ms")?;
    validate_non_neg_bound(opts.max_regress_pct, "max_regress_pct")?;
    if !(MIN_BOOT_ITERS..=MAX_BOOT_ITERS).contains(&opts.boot_iters) {
        return Err(math_err(format!(
            "`boot_iters` must be in {MIN_BOOT_ITERS}..={MAX_BOOT_ITERS}, got {}",
            opts.boot_iters
        )));
    }

    let mut clean_a = Vec::with_capacity(n);
    let mut clean_b = Vec::with_capacity(n);
    for (idx, (&va, &vb)) in a.iter().zip(b.iter()).enumerate() {
        if !va.is_finite() || va < 0.0 {
            return Err(math_err(format!(
                "baseline sample a[{idx}] must be finite and >= 0.0, got {va}"
            )));
        }
        if !vb.is_finite() || vb < 0.0 {
            return Err(math_err(format!(
                "candidate sample b[{idx}] must be finite and >= 0.0, got {vb}"
            )));
        }
        clean_a.push(canon_zero(va));
        clean_b.push(canon_zero(vb));
    }

    // Zero-clock guard: never misclassify a missing/zero-resolution host clock as Equivalent.
    if clean_a.iter().all(|&x| x == 0.0) && clean_b.iter().all(|&x| x == 0.0) {
        return Ok(AbComparison {
            verdict: AbVerdict::Inconclusive,
            power_sufficient: false,
            n_eff: 0,
            zero_baseline_pairs: n,
            median_delta_ms: 0.0,
            median_ratio: None,
            paired_median_delta_ms: 0.0,
            paired_median_pct: None,
            ci_delta_95: [0.0, 0.0],
            ci_pct_95: None,
            wilcoxon_w_plus2: 0,
            wilcoxon_p: 1.0,
            min_possible_p: 1.0,
            cliff_delta: 0.0,
            welch_t: None,
            welch_df: None,
            reason: "no monotonic host clock or zero resolution".to_string(),
        });
    }

    let mut a_sorted = clean_a.clone();
    let mut b_sorted = clean_b.clone();
    let med_a = canon_zero(median(&mut a_sorted).ok_or_else(|| math_err("empty a"))?);
    let med_b = canon_zero(median(&mut b_sorted).ok_or_else(|| math_err("empty b"))?);
    let median_delta_ms = canon_zero(med_b - med_a);
    let median_ratio = if med_a > 0.0 {
        let r = med_b / med_a;
        r.is_finite().then_some(canon_zero(r))
    } else {
        None
    };

    let mut diffs = Vec::with_capacity(n);
    let mut pcts = Vec::new();
    let mut zero_baseline_pairs = 0usize;
    for (&va, &vb) in clean_a.iter().zip(clean_b.iter()) {
        let d = canon_zero(vb - va);
        diffs.push(d);
        if va == 0.0 {
            zero_baseline_pairs += 1;
        } else {
            let p = 100.0 * d / va;
            if p.is_finite() {
                pcts.push(canon_zero(p));
            }
        }
    }

    let mut diffs_copy = diffs.clone();
    let paired_median_delta_ms =
        canon_zero(median(&mut diffs_copy).ok_or_else(|| math_err("empty diffs"))?);
    let paired_median_pct = if pcts.is_empty() {
        None
    } else {
        let mut pcts_copy = pcts.clone();
        Some(canon_zero(
            median(&mut pcts_copy).ok_or_else(|| math_err("empty pcts"))?,
        ))
    };

    let (n_eff, wilcoxon_w_plus2, wilcoxon_p, min_possible_p) = exact_wilcoxon_signed_rank(&diffs);
    let power_sufficient = n_eff > 0 && min_possible_p < opts.alpha;

    let mut rng = SplitMix::new(opts.stat_seed);
    let ci_delta_95 = bootstrap_median_ci_95(&diffs, opts.boot_iters, &mut rng)?;
    let ci_pct_95 = if pcts.is_empty() {
        None
    } else {
        Some(bootstrap_median_ci_95(&pcts, opts.boot_iters, &mut rng)?)
    };

    let cliff_delta = cliffs_delta(&clean_a, &clean_b);

    let (mean_a, var_a) = welford_mean_var(&clean_a)?;
    let (mean_b, var_b) = welford_mean_var(&clean_b)?;
    let nf = n as f64;
    let se_a = var_a / nf;
    let se_b = var_b / nf;
    let se2 = se_a + se_b;
    let (welch_t, welch_df) = if se2 > 0.0 && se2.is_finite() {
        let t = (mean_b - mean_a) / se2.sqrt();
        let denom = (se_a * se_a + se_b * se_b) / ((n - 1) as f64);
        let df = if denom > 0.0 && denom.is_finite() {
            let v = (se2 * se2) / denom;
            v.is_finite().then_some(canon_zero(v))
        } else {
            None
        };
        (t.is_finite().then_some(canon_zero(t)), df)
    } else {
        (None, None)
    };

    let ci_pos = ci_delta_95[0] > 0.0;
    let ci_neg = ci_delta_95[1] < 0.0;
    let pct_exceeds = paired_median_pct.is_some_and(|p| p.abs() >= opts.min_effect_pct);
    let abs_exceeds = opts
        .max_abs_delta_ms
        .is_none_or(|thr| paired_median_delta_ms.abs() >= thr);

    let pct_within_equiv =
        ci_pct_95.is_some_and(|[lo, hi]| lo >= -opts.min_effect_pct && hi <= opts.min_effect_pct);
    let abs_within_equiv = opts
        .max_abs_delta_ms
        .is_none_or(|thr| ci_delta_95[0] >= -thr && ci_delta_95[1] <= thr);

    let (verdict, reason) = if power_sufficient
        && wilcoxon_p < opts.alpha
        && ci_pos
        && paired_median_delta_ms > 0.0
        && pct_exceeds
        && abs_exceeds
    {
        (
            AbVerdict::Slower,
            format!(
                "candidate is statistically slower: paired median +{paired_median_delta_ms:.4} ms (+{:.2}%), p={wilcoxon_p:.5} < alpha={}",
                paired_median_pct.unwrap_or(0.0),
                opts.alpha
            ),
        )
    } else if power_sufficient
        && wilcoxon_p < opts.alpha
        && ci_neg
        && paired_median_delta_ms < 0.0
        && pct_exceeds
        && abs_exceeds
    {
        (
            AbVerdict::Faster,
            format!(
                "candidate is statistically faster: paired median {paired_median_delta_ms:.4} ms ({:.2}%), p={wilcoxon_p:.5} < alpha={}",
                paired_median_pct.unwrap_or(0.0),
                opts.alpha
            ),
        )
    } else if pct_within_equiv && abs_within_equiv {
        (
            AbVerdict::Equivalent,
            format!(
                "95% CI lies within practical equivalence band (+/-{}%)",
                opts.min_effect_pct
            ),
        )
    } else if n_eff == 0 {
        (
            AbVerdict::Inconclusive,
            "all paired differences are zero (no finite baseline ratio for equivalence)"
                .to_string(),
        )
    } else if !power_sufficient {
        (
            AbVerdict::Inconclusive,
            format!(
                "insufficient non-zero pairs (n_eff={n_eff}) for alpha={} (min_possible_p={min_possible_p:.5})",
                opts.alpha
            ),
        )
    } else {
        (
            AbVerdict::Inconclusive,
            format!(
                "effect does not satisfy significance and minimum effect thresholds (p={wilcoxon_p:.5}, paired_median_delta_ms={paired_median_delta_ms:.4})"
            ),
        )
    };

    Ok(AbComparison {
        verdict,
        power_sufficient,
        n_eff,
        zero_baseline_pairs,
        median_delta_ms,
        median_ratio,
        paired_median_delta_ms,
        paired_median_pct,
        ci_delta_95,
        ci_pct_95,
        wilcoxon_w_plus2,
        wilcoxon_p,
        min_possible_p,
        cliff_delta,
        welch_t,
        welch_df,
        reason,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compute_stats_rejects_empty_and_all_non_finite() {
        let err = compute_stats(&[]).unwrap_err();
        assert_eq!(err.code, "E-MATH");
        let err = compute_stats(&[f64::NAN, f64::INFINITY, f64::NEG_INFINITY]).unwrap_err();
        assert_eq!(err.code, "E-MATH");
    }

    #[test]
    fn compute_stats_single_sample_and_negative_zero() {
        let st = compute_stats(&[-0.0, f64::NAN]).unwrap();
        assert_eq!(st.n, 1);
        assert_eq!(st.dropped_non_finite, 1);
        assert_eq!(st.min.to_bits(), 0.0_f64.to_bits());
        assert_eq!(st.median.to_bits(), 0.0_f64.to_bits());
        assert_eq!(st.stddev, 0.0);
        assert_eq!(st.cv, 0.0);
        assert_eq!(st.mad, 0.0);
        assert_eq!(st.iqr, 0.0);
    }

    #[test]
    fn compute_stats_welford_stability_on_large_offset() {
        let base = 1e9_f64;
        let st = compute_stats(&[base + 1.0, base + 2.0, base + 3.0]).unwrap();
        assert!((st.mean - (base + 2.0)).abs() < 1e-6);
        assert!((st.stddev - 1.0).abs() < 1e-12, "stddev={}", st.stddev);
        assert_eq!(st.median, base + 2.0);
        assert_eq!(st.mad, 1.0);
    }

    #[test]
    fn wilcoxon_textbook_exact_p_values_and_ties() {
        // n_eff = 6, all positive => p = 2 / 2^6 = 0.03125
        let (n_eff, w2, p, min_p) = exact_wilcoxon_signed_rank(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        assert_eq!(n_eff, 6);
        assert_eq!(w2, 42);
        assert!((p - 0.03125).abs() < 1e-15);
        assert!((min_p - 0.03125).abs() < 1e-15);

        // With zero diffs dropped and exact ties: diffs = [0, 1, 1, -2, 3]
        // |d| sorted: [1(+), 1(+), 2(-), 3(+)]
        // doubled midranks: 1+2=3, 1+2=3, 3+3=6, 4+4=8 => total_r2 = 20, w_plus2 = 14, w_tail = 6.
        // Subsets of {3, 3, 6, 8} with sum <= 6: {}, {3}(a), {3}(b), {3,3}, {6} => 5/16 -> two-sided 10/16 = 0.625.
        let (n_eff, w2, p, min_p) = exact_wilcoxon_signed_rank(&[0.0, 1.0, 1.0, -2.0, 3.0]);
        assert_eq!(n_eff, 4);
        assert_eq!(w2, 14);
        assert!((p - 0.625).abs() < 1e-15, "p={p}");
        assert!((min_p - 0.125).abs() < 1e-15, "min_p={min_p}");
    }

    #[test]
    fn compare_ab_power_insufficient_when_n_eff_below_six() {
        let a = [10.0; 5];
        let b = [20.0; 5];
        let cmp = compare_ab(&a, &b, &AbOpts::default()).unwrap();
        assert!(!cmp.power_sufficient);
        assert_eq!(cmp.verdict, AbVerdict::Inconclusive);
        assert!((cmp.min_possible_p - 0.0625).abs() < 1e-15);
    }

    #[test]
    fn compare_ab_zero_clock_is_inconclusive_never_equivalent() {
        let a = [0.0; 12];
        let b = [0.0; 12];
        let cmp = compare_ab(&a, &b, &AbOpts::default()).unwrap();
        assert_eq!(cmp.verdict, AbVerdict::Inconclusive);
        assert!(!cmp.power_sufficient);
        assert_eq!(cmp.zero_baseline_pairs, 12);
        assert!(cmp.reason.contains("zero resolution"));
    }

    #[test]
    fn compare_ab_identical_positive_timings_are_equivalent() {
        let a = [10.0; 12];
        let b = [10.0; 12];
        let cmp = compare_ab(&a, &b, &AbOpts::default()).unwrap();
        assert_eq!(cmp.verdict, AbVerdict::Equivalent);
        assert_eq!(cmp.wilcoxon_p, 1.0);
        assert_eq!(cmp.ci_delta_95, [0.0, 0.0]);
        assert_eq!(cmp.ci_pct_95, Some([0.0, 0.0]));
        assert_eq!(cmp.cliff_delta, 0.0);
    }

    #[test]
    fn compare_ab_detects_slowdown_and_speedup_deterministically() {
        let a = [
            10.0, 10.2, 9.9, 10.1, 10.0, 9.8, 10.3, 10.0, 10.1, 9.9, 10.0, 10.2,
        ];
        let b: Vec<f64> = a.iter().map(|&x| x * 2.0).collect();
        let opts = AbOpts {
            lane: TimingLane::Strict,
            ..AbOpts::default()
        };
        let c1 = compare_ab(&a, &b, &opts).unwrap();
        let c2 = compare_ab(&a, &b, &opts).unwrap();
        assert_eq!(c1, c2);
        assert_eq!(c1.verdict, AbVerdict::Slower);
        assert!(c1.power_sufficient);
        assert_eq!(c1.cliff_delta, 1.0);
        assert!(c1.is_strict_failure(&opts));

        let fast = compare_ab(&b, &a, &opts).unwrap();
        assert_eq!(fast.verdict, AbVerdict::Faster);
        assert_eq!(fast.cliff_delta, -1.0);
        assert!(!fast.is_strict_failure(&opts));
    }

    #[test]
    fn compare_ab_max_blocks_128_no_overflow() {
        let a: Vec<f64> = (0..128).map(|i| 10.0 + (i as f64) * 0.01).collect();
        let b: Vec<f64> = a.iter().map(|&x| x * 1.25).collect();
        let cmp = compare_ab(&a, &b, &AbOpts::default()).unwrap();
        assert_eq!(cmp.verdict, AbVerdict::Slower);
        assert!(cmp.wilcoxon_p < 1e-12);
        assert!(cmp.wilcoxon_p.is_finite());
    }

    #[test]
    fn check_budget_separates_advisory_and_strict_lanes() {
        let step = compute_stats(&[12.0, 13.0, 14.0]).unwrap();
        let tps = compute_stats(&[80.0, 82.0, 84.0]).unwrap();
        let budget = PerfBudget {
            max_median_ms: Some(10.0),
            max_p95_ms: None,
            max_p99_ms: None,
            min_ticks_per_s: Some(100.0),
            max_entities: Some(50),
            max_snapshot_bytes: Some(4096),
        };

        // Timing breaches only -> pass in Advisory, fail in Strict.
        let adv = check_budget(&step, &tps, 20, Some(1024), &budget, TimingLane::Advisory).unwrap();
        assert!(adv.pass);
        assert!(adv.judged);
        assert!(adv.breaches.is_empty());
        assert_eq!(adv.advisory_breaches.len(), 2);

        let strict =
            check_budget(&step, &tps, 20, Some(1024), &budget, TimingLane::Strict).unwrap();
        assert!(!strict.pass);
        assert!(strict.judged);
        assert_eq!(strict.breaches.len(), 2);
        assert!(strict.advisory_breaches.is_empty());

        // Deterministic breach fails even in Advisory!
        let det_fail =
            check_budget(&step, &tps, 60, Some(8192), &budget, TimingLane::Advisory).unwrap();
        assert!(!det_fail.pass);
        assert_eq!(det_fail.breaches.len(), 2);
    }
}
