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

/// EWMA ultra-short-term volatility tracker with rolling quantile estimation.
#[derive(Debug, Clone)]
pub struct EwmaVolTracker {
    lambda: f64,
    sigma_min: f64,
    var: f64,
    last_price: Option<f64>,
    last_ts: Option<f64>,
    history: VecDeque<f64>,
    max_history: usize,
    pub updates: usize,
}

impl EwmaVolTracker {
    pub fn new(lambda: f64, sigma_min: f64) -> Self {
        Self {
            lambda,
            sigma_min,
            var: sigma_min * sigma_min,
            last_price: None,
            last_ts: None,
            history: VecDeque::with_capacity(600),
            max_history: 600,
            updates: 0,
        }
    }

    /// Updates EWMA variance normalized per second (using log return^2 / dt).
    pub fn update(&mut self, price: f64, ts_sec: f64) {
        if price <= 0.0 {
            return;
        }
        if let (Some(prev_p), Some(prev_ts)) = (self.last_price, self.last_ts) {
            let dt = (ts_sec - prev_ts).max(0.25);
            let r = (price / prev_p).ln();
            let inst_var_per_sec = (r * r) / dt;
            let floor_var = self.sigma_min * self.sigma_min;
            let next_var = self.lambda * self.var + (1.0 - self.lambda) * inst_var_per_sec;
            self.var = next_var.max(floor_var);

            let sigma = self.var.sqrt();
            if self.history.len() >= self.max_history {
                self.history.pop_front();
            }
            self.history.push_back(sigma);
            self.updates += 1;
        }
        self.last_price = Some(price);
        self.last_ts = Some(ts_sec);
    }

    pub fn current_sigma(&self) -> f64 {
        self.var.sqrt().max(self.sigma_min)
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

/// Digital option standardized distance:
/// d2 = (ln(S_t / K) - (sigma^2 / 2) * T) / (sigma * sqrt(T))
pub fn digital_d2(spot: f64, strike_k: f64, sigma_per_sqrt_sec: f64, time_remaining_s: f64) -> f64 {
    let t = time_remaining_s.max(1e-6);
    let sigma = sigma_per_sqrt_sec.max(1e-9);
    let ln_moneyness = (spot / strike_k).ln();
    let drift = 0.5 * sigma * sigma * t;
    (ln_moneyness - drift) / (sigma * t.sqrt())
}

/// Dynamic Polymarket Taker Fee:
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
    w_k_throttle_factor: f64, // 1.0 for ALLOW, w_k^2 for THROTTLE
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
/// Exact for nu > 0, no external heavy dependencies.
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

/// Lanczos approximation for ln(Gamma(z))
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

/// Lentz continued fraction for regularized incomplete beta I_x(a, b)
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

        // Even step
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

        // Odd step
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
        // For df=4, t=2.131847 -> 0.95
        let p = student_t_cdf(2.131847, 4.0);
        assert!((p - 0.95).abs() < 1e-4, "expected ~0.95 got {p}");
        assert!((student_t_cdf(1.5, 4.0) + student_t_cdf(-1.5, 4.0) - 1.0).abs() < 1e-10);
    }

    #[test]
    fn taker_fee_and_ev_math() {
        let fee = dynamic_taker_fee(0.85);
        assert!((fee - 0.05 * 0.85 * 0.15).abs() < 1e-12);
        let ev = net_ev(0.90, 0.85, fee, 0.004);
        assert!(ev > 0.035);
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
}
