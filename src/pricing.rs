use serde::{Deserialize, Serialize};
use std::collections::VecDeque;
use std::fs;

/// Platt Scaling offline calibration parameters:
/// P_true = sigmoid(a * logit(P_fair) + b)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CalibrationModel {
    pub version_id: String,
    pub method: String,
    pub a: f64,
    pub b: f64,
}

impl Default for CalibrationModel {
    fn default() -> Self {
        Self {
            version_id: "identity-v0".to_string(),
            method: "IDENTITY".to_string(),
            a: 1.0,
            b: 0.0,
        }
    }
}

impl CalibrationModel {
    pub fn load_or_default(path: &str) -> Self {
        match fs::read_to_string(path) {
            Ok(content) => serde_json::from_str::<Self>(&content).unwrap_or_default(),
            Err(_) => Self::default(),
        }
    }

    pub fn apply(&self, p_fair: f64) -> f64 {
        if self.method == "IDENTITY" || ((self.a - 1.0).abs() < 1e-12 && self.b.abs() < 1e-12) {
            return p_fair.clamp(1e-6, 1.0 - 1e-6);
        }
        let p = p_fair.clamp(1e-6, 1.0 - 1e-6);
        let logit = (p / (1.0 - p)).ln();
        let z = self.a * logit + self.b;
        1.0 / (1.0 + (-z).exp())
    }
}

/// 1-second grid EWMA + fast defensive EWMA + 10m realized volatility tracker.
/// Blending eliminates tick-level bid-ask bounce noise; the fast defensive max prevents
/// lagging during sudden volatility spikes (toxic-flow breakouts).
#[derive(Debug, Clone)]
pub struct EwmaVolTracker {
    lambda: f64,
    lambda_fast: f64,
    sigma_min: f64,
    ewma_var: f64,
    fast_ewma_var: f64,
    last_bar_sec: Option<i64>,
    last_bar_price: Option<f64>,
    ret_sq_1s: VecDeque<f64>, // rolling 600s of 1s log-return^2
    history: VecDeque<f64>,   // rolling sigma history for quantile regime [0, 1]
    max_history: usize,
    pub updates: usize,
}

impl EwmaVolTracker {
    pub fn new(lambda: f64, sigma_min: f64) -> Self {
        let init_sigma = 0.00008_f64.max(sigma_min);
        Self {
            lambda,
            lambda_fast: 0.82,
            sigma_min,
            ewma_var: init_sigma * init_sigma,
            fast_ewma_var: init_sigma * init_sigma,
            last_bar_sec: None,
            last_bar_price: None,
            ret_sq_1s: VecDeque::with_capacity(600),
            history: VecDeque::with_capacity(900),
            max_history: 900,
            updates: 0,
        }
    }

    /// Seeds volatility and quantile distribution from historical 1-minute close prices
    /// (oldest -> newest) so the engine has realistic vol regimes from second 0.
    pub fn seed_from_1m_closes(&mut self, closes: &[f64]) {
        let floor_var = self.sigma_min * self.sigma_min;
        let mut vars_per_sec = Vec::new();
        for w in closes.windows(2) {
            if w[0] > 0.0 && w[1] > 0.0 {
                let r = (w[1] / w[0]).ln();
                let v_sec = ((r * r) / 60.0).max(floor_var);
                vars_per_sec.push(v_sec);
            }
        }
        if vars_per_sec.is_empty() {
            return;
        }
        // Populate quantile history from rolling 5-minute windows
        for i in 0..vars_per_sec.len() {
            let start = i.saturating_sub(4);
            let slice = &vars_per_sec[start..=i];
            let avg_v = slice.iter().sum::<f64>() / slice.len() as f64;
            let sig = avg_v.sqrt().max(self.sigma_min);
            if self.history.len() >= self.max_history {
                self.history.pop_front();
            }
            self.history.push_back(sig);
        }
        // Set initial EWMA & 10m realized proxy from last 10 minutes
        let recent_start = vars_per_sec.len().saturating_sub(10);
        let recent = &vars_per_sec[recent_start..];
        let avg_recent = (recent.iter().sum::<f64>() / recent.len() as f64).max(floor_var);
        self.ewma_var = avg_recent;
        self.fast_ewma_var = avg_recent;
        for _ in 0..60 {
            if self.ret_sq_1s.len() >= 600 {
                self.ret_sq_1s.pop_front();
            }
            self.ret_sq_1s.push_back(avg_recent);
        }
        self.updates = self.updates.max(recent.len());
    }

    /// Updates once per 1-second bucket with basis-neutral USD composite spot price.
    /// IMPORTANT: Never overwrite `last_bar_price` within the same second, otherwise
    /// only the tiny millisecond gap across the second boundary gets measured.
    pub fn update_1s(&mut self, price: f64, sec: i64) {
        if price <= 0.0 {
            return;
        }
        if let (Some(prev_sec), Some(prev_p)) = (self.last_bar_sec, self.last_bar_price) {
            if sec <= prev_sec {
                return;
            }
            let dt = (sec - prev_sec).clamp(1, 30) as f64;
            let r = (price / prev_p).ln();
            let var_per_sec = (r * r) / dt;
            let floor_var = self.sigma_min * self.sigma_min;
            let next_ewma = self.lambda * self.ewma_var + (1.0 - self.lambda) * var_per_sec;
            let next_fast =
                self.lambda_fast * self.fast_ewma_var + (1.0 - self.lambda_fast) * var_per_sec;
            self.ewma_var = next_ewma.max(floor_var);
            self.fast_ewma_var = next_fast.max(floor_var);

            if self.ret_sq_1s.len() >= 600 {
                self.ret_sq_1s.pop_front();
            }
            self.ret_sq_1s.push_back(var_per_sec);

            let sig = self.current_sigma();
            if self.history.len() >= self.max_history {
                self.history.pop_front();
            }
            self.history.push_back(sig);
            self.updates += 1;
        }
        self.last_bar_sec = Some(sec);
        self.last_bar_price = Some(price);
    }

    pub fn baseline_10m_sigma(&self) -> f64 {
        let floor_var = self.sigma_min * self.sigma_min;
        let realized_var = if self.ret_sq_1s.len() >= 20 {
            self.ret_sq_1s.iter().sum::<f64>() / self.ret_sq_1s.len() as f64
        } else {
            self.ewma_var
        };
        realized_var.max(floor_var).sqrt()
    }

    pub fn fast_sigma(&self) -> f64 {
        let floor_var = self.sigma_min * self.sigma_min;
        self.fast_ewma_var.max(floor_var).sqrt()
    }

    /// Asymmetric defensive sigma: never lags behind a sudden multi-second vol spike.
    pub fn current_sigma(&self) -> f64 {
        let floor_var = self.sigma_min * self.sigma_min;
        let realized_var = if self.ret_sq_1s.len() >= 20 {
            self.ret_sq_1s.iter().sum::<f64>() / self.ret_sq_1s.len() as f64
        } else {
            self.ewma_var
        };
        let blended = 0.30 * self.ewma_var + 0.70 * realized_var;
        blended.max(self.fast_ewma_var).max(floor_var).sqrt()
    }

    /// Ratio of fast defensive sigma (~5s) to 10m baseline sigma.
    /// Values >> 2.0 indicate an active volatility shock.
    pub fn vol_shock_ratio(&self) -> f64 {
        if self.ret_sq_1s.len() < 30 {
            return 1.0;
        }
        let base = self.baseline_10m_sigma();
        if base <= 0.0 {
            return 1.0;
        }
        self.fast_sigma() / base
    }

    /// Empirical quantile [0, 1] of current sigma within recent window history.
    pub fn current_quantile(&self) -> f64 {
        if self.history.len() < 10 {
            return 0.50;
        }
        let cur = self.current_sigma();
        let le = self.history.iter().filter(|&&v| v <= cur).count();
        (le as f64) / (self.history.len() as f64)
    }

    pub fn is_warmed_up(&self) -> bool {
        self.updates >= 5
    }
}

/// Exact Polymarket 60-second TWAP Asian-option pricing using variance-matched Student-t CDF.
/// Settlement is Up (1) iff TWAP60(close_ts) >= TWAP60(open_ts).
///
/// Key v4 fixes:
/// - Variance-matched scaling `sqrt(df / (df - 2))` so Student-t introduces fat tails
///   without artificially inflating standard deviation by ~29% at df=5.
/// - Proportional oracle noise (`max(oracle_noise_usd, spot * oracle_noise_bps / 10000)`)
///   plus live cross-venue basis drift variance.
///
/// Returns (mu_twap, t_eff_s, d2, p_fair_up).
#[allow(clippy::too_many_arguments)]
pub fn twap60_fair_prob_with_basis(
    spot: f64,
    strike_k: f64,
    twap_so_far: Option<f64>,
    sigma_per_sqrt_sec: f64,
    time_remaining_s: f64,
    oracle_noise_usd: f64,
    oracle_noise_bps: f64,
    basis_drift_usd: f64,
    df: f64,
) -> (f64, f64, f64, f64) {
    const W: f64 = 60.0;
    let t = time_remaining_s.max(0.5);
    let sigma = sigma_per_sqrt_sec.max(1e-7);

    let (mu_twap, t_eff) = if t < W {
        let elapsed = (W - t).clamp(0.0, W);
        let realized = twap_so_far.unwrap_or(spot);
        let mu = (elapsed / W) * realized + (t / W) * spot;
        let te = (t * t * t) / (3.0 * W * W);
        (mu, te)
    } else {
        (spot, (t - W) + (W / 3.0))
    };

    let eff_oracle_usd = oracle_noise_usd
        .max(spot.max(0.0) * (oracle_noise_bps.max(0.0) / 10_000.0))
        .hypot(basis_drift_usd.abs() * 0.5);
    let oracle_var = if spot > 0.0 {
        (eff_oracle_usd / spot).powi(2)
    } else {
        0.0
    };
    let var_total = (sigma * sigma * t_eff + oracle_var).max(1e-16);
    let std_total = var_total.sqrt();
    let d2 = ((mu_twap / strike_k).ln() - 0.5 * sigma * sigma * t_eff) / std_total;

    // Variance-matched Student-t: Var(t_df) = df / (df - 2) for df > 2
    let t_scale = if df > 2.0 {
        (df / (df - 2.0)).sqrt()
    } else {
        1.0
    };
    let p_up = student_t_cdf(d2 * t_scale, df);
    (mu_twap, t_eff, d2, p_up)
}

#[allow(dead_code)]
pub fn twap60_fair_prob(
    spot: f64,
    strike_k: f64,
    twap_so_far: Option<f64>,
    sigma_per_sqrt_sec: f64,
    time_remaining_s: f64,
    oracle_noise_usd: f64,
    df: f64,
) -> (f64, f64, f64, f64) {
    twap60_fair_prob_with_basis(
        spot,
        strike_k,
        twap_so_far,
        sigma_per_sqrt_sec,
        time_remaining_s,
        oracle_noise_usd,
        0.0,
        0.0,
        df,
    )
}

/// Shrinks calibrated model probability toward Polymarket L2 midpoint when a healthy
/// two-sided book is present (spread <= 0.12), cutting false-EV entries caused by
/// unobserved market information or oracle basis lag.
pub fn apply_market_prior_shrinkage(
    p_model: f64,
    p_mkt_mid: Option<f64>,
    market_spread: Option<f64>,
    alpha: f64,
) -> f64 {
    let p_m = p_model.clamp(1e-6, 1.0 - 1e-6);
    let a = alpha.clamp(0.0, 1.0);
    if a >= 0.999 {
        return p_m;
    }
    match (p_mkt_mid, market_spread) {
        (Some(mid), Some(sp)) if mid > 0.01 && mid < 0.99 && (0.0..=0.12).contains(&sp) => {
            (a * p_m + (1.0 - a) * mid).clamp(1e-6, 1.0 - 1e-6)
        }
        _ => p_m,
    }
}

/// Dynamic Polymarket Taker Fee (verified Nov 2026 schedule for BTC 5m/15m):
/// Fee = 0.05 * P_mkt * (1 - P_mkt)
pub fn dynamic_taker_fee(price: f64) -> f64 {
    let p = price.clamp(0.0, 1.0);
    0.05 * p * (1.0 - p)
}

/// Net expected value per share.
pub fn net_ev(p_true: f64, p_mkt: f64, fee: f64, est_slippage: f64) -> f64 {
    p_true - p_mkt - fee - est_slippage
}

/// Conservative fractional Kelly stake sizing with hard exposure cap and W_k^2 throttle.
pub fn kelly_stake_usd(
    bankroll: f64,
    p_true: f64,
    all_in_cost: f64,
    kelly_multiplier: f64,
    max_exposure_pct: f64,
    w_k_throttle_factor: f64,
) -> (f64, f64) {
    if all_in_cost <= 0.0 || all_in_cost >= 1.0 || p_true <= all_in_cost {
        return (0.0, 0.0);
    }
    let f_star = (p_true - all_in_cost) / (1.0 - all_in_cost);
    let scaled_f = (f_star * kelly_multiplier * w_k_throttle_factor).clamp(0.0, max_exposure_pct);
    let notional = (bankroll * scaled_f).max(0.0);
    (scaled_f, notional)
}

/// Student-t CDF F_{t, nu}(x) computed via regularized incomplete beta function.
pub fn student_t_cdf(x: f64, df: f64) -> f64 {
    if x == 0.0 {
        return 0.5;
    }
    let t2 = x * x;
    let ib = regularized_incomplete_beta(df / (df + t2), 0.5 * df, 0.5);
    if x > 0.0 {
        1.0 - 0.5 * ib
    } else {
        0.5 * ib
    }
}

fn ln_gamma(z: f64) -> f64 {
    const COEFFS: [f64; 9] = [
        0.9999999999998099,
        676.5203681218851,
        -1259.1392167224028,
        771.3234287776531,
        -176.6150291621406,
        12.507343278686905,
        -0.13857109526572012,
        9.984369578019572e-6,
        1.5056327351493116e-7,
    ];
    if z < 0.5 {
        let pi = std::f64::consts::PI;
        return (pi / (pi * z).sin()).ln() - ln_gamma(1.0 - z);
    }
    let z = z - 1.0;
    let mut x = COEFFS[0];
    for (i, &c) in COEFFS.iter().enumerate().skip(1) {
        x += c / (z + i as f64);
    }
    let t = z + 7.5;
    0.5 * (2.0 * std::f64::consts::PI).ln() + (z + 0.5) * t.ln() - t + x.ln()
}

fn regularized_incomplete_beta(x: f64, a: f64, b: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    let bt = (ln_gamma(a + b) - ln_gamma(a) - ln_gamma(b) + a * x.ln() + b * (1.0 - x).ln()).exp();
    if x < (a + 1.0) / (a + b + 2.0) {
        bt * beta_cf(x, a, b) / a
    } else {
        1.0 - bt * beta_cf(1.0 - x, b, a) / b
    }
}

fn beta_cf(x: f64, a: f64, b: f64) -> f64 {
    const MAX_ITER: usize = 200;
    const EPS: f64 = 1e-12;
    const FPMIN: f64 = 1e-30;

    let qab = a + b;
    let qap = a + 1.0;
    let qam = a - 1.0;
    let mut c = 1.0;
    let mut d = 1.0 - qab * x / qap;
    if d.abs() < FPMIN {
        d = FPMIN;
    }
    d = 1.0 / d;
    let mut h = d;

    for m in 1..=MAX_ITER {
        let m_f = m as f64;
        let m2 = 2.0 * m_f;

        let aa = m_f * (b - m_f) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        h *= d * c;

        let aa = -(a + m_f) * (qab + m_f) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if d.abs() < FPMIN {
            d = FPMIN;
        }
        c = 1.0 + aa / c;
        if c.abs() < FPMIN {
            c = FPMIN;
        }
        d = 1.0 / d;
        let del = d * c;
        h *= del;
        if (del - 1.0).abs() < EPS {
            break;
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn student_t_cdf_symmetry_and_known_values() {
        assert!((student_t_cdf(0.0, 4.0) - 0.5).abs() < 1e-10);
        let p = student_t_cdf(2.131847, 4.0);
        assert!((p - 0.95).abs() < 1e-4, "expected ~0.95 got {p}");
        assert!((student_t_cdf(1.5, 4.0) + student_t_cdf(-1.5, 4.0) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn twap60_variance_reduction_inside_final_minute() {
        let (_, t_eff_30, _, p_twap) = twap60_fair_prob(49060.0, 49000.0, Some(49050.0), 0.00010, 30.0, 4.5, 4.0);
        assert!((t_eff_30 - 2.5).abs() < 1e-6);
        assert!(p_twap > 0.95);

        let (_, t_eff_75, _, _) = twap60_fair_prob(49060.0, 49000.0, None, 0.00010, 75.0, 4.5, 4.0);
        assert!((t_eff_75 - 35.0).abs() < 1e-6);
    }

    #[test]
    fn taker_fee_and_ev_math() {
        let fee = dynamic_taker_fee(0.85);
        assert!((fee - 0.05 * 0.85 * 0.15).abs() < 1e-12);
        let ev = net_ev(0.90, 0.85, fee, 0.003);
        assert!(ev > 0.038);
    }

    #[test]
    fn kelly_respects_hard_cap_and_throttle() {
        let (f, stake) = kelly_stake_usd(200.0, 0.95, 0.80, 0.20, 0.04, 1.0);
        assert!(f <= 0.04 + 1e-12);
        assert!(stake <= 8.0 + 1e-12);

        let (f_throt, stake_throt) = kelly_stake_usd(200.0, 0.90, 0.85, 0.20, 0.04, 0.25);
        assert!(f_throt < f);
        assert!(stake_throt < stake);
    }

    #[test]
    fn update_1s_preserves_full_second_return() {
        let mut vt = EwmaVolTracker::new(0.96, 0.000035);
        // Simulate intra-second drift from 50000 -> 50050 across 20 sub-second ticks
        vt.update_1s(50000.0, 100);
        for i in 1..20 {
            vt.update_1s(50000.0 + i as f64 * 2.5, 100);
        }
        vt.update_1s(50050.0, 101);
        // Full 1s move is 0.1% -> sigma must be far above SIGMA_MIN=0.000035
        let sig = vt.current_sigma();
        assert!(sig > 0.00018, "expected elevated sigma from 0.1%/1s jump, got {sig}");
    }

    #[test]
    fn calibration_identity_and_platt() {
        let id = CalibrationModel::default();
        assert!((id.apply(0.88) - 0.88).abs() < 1e-12);
        let platt = CalibrationModel {
            version_id: "test".to_string(),
            method: "PLATT".to_string(),
            a: 1.0,
            b: -0.5,
        };
        assert!(platt.apply(0.88) < 0.88);
    }

    #[test]
    fn market_prior_shrinkage_blends_healthy_book_and_ignores_wide_book() {
        let shrunk = apply_market_prior_shrinkage(0.70, Some(0.50), Some(0.02), 0.70);
        assert!((shrunk - 0.64).abs() < 1e-9);
        // Wide spread (> 0.12) leaves model untouched
        let untouched = apply_market_prior_shrinkage(0.70, Some(0.50), Some(0.20), 0.70);
        assert!((untouched - 0.70).abs() < 1e-9);
    }

    #[test]
    fn vol_shock_ratio_detects_sudden_breakout() {
        let mut vt = EwmaVolTracker::new(0.96, 0.000035);
        // Calm 60s baseline
        let mut px = 95000.0;
        for s in 1..=60 {
            px += if s % 2 == 0 { 2.0 } else { -2.0 };
            vt.update_1s(px, s);
        }
        assert!(vt.vol_shock_ratio() < 1.5);
        // Sudden 5s breakout (~0.25% moves)
        for s in 61..=65 {
            px += 240.0;
            vt.update_1s(px, s);
        }
        assert!(vt.vol_shock_ratio() > 2.2);
    }
}
