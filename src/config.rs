use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::env;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub port: u16,
    pub initial_bankroll: f64,
    pub data_dir: String,
    pub calibration_file: String,

    // Late-Window & price bounds
    pub window_min_secs: f64,
    pub window_max_secs: f64,
    pub price_min: f64,
    pub price_max: f64,

    // Math pricing (TWAP60 v3 + Student-t)
    pub ewma_lambda: f64,
    pub sigma_min: f64,
    pub student_t_df: f64,
    pub oracle_noise_usd: f64,
    pub base_edge: f64,
    pub est_slippage_base: f64,
    pub kelly_multiplier: f64,
    pub max_exposure_pct: f64,
    pub max_value_exposure_pct: f64, // Conservative cap when P_mkt < 0.70

    // Virtual Fill Simulator latency
    pub latency_min_ms: u64,
    pub latency_max_ms: u64,

    // Hard Watchdog
    pub watchdog_max_daily_drawdown_pct: f64,
    pub watchdog_max_consec_losses: u32,

    // Fail-Closed Feed protection
    pub feed_heartbeat_timeout_ms: u64,
    pub feed_max_clock_lag_ms: u64,

    // CORS
    pub cors_allowed_origins: String,
}

fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<T>().ok())
        .unwrap_or(default)
}

impl AppConfig {
    pub fn from_env() -> Result<Self> {
        let cfg = Self {
            port: env_parse("PORT", 8080),
            initial_bankroll: env_parse("SHADOW_INITIAL_BANKROLL", 200.0),
            data_dir: env::var("DATA_DIR").unwrap_or_else(|_| "./data".to_string()),
            calibration_file: env::var("CALIBRATION_FILE")
                .unwrap_or_else(|_| "./data/calibration.json".to_string()),

            // Hard no-entry zone T <= 15s preserved; scan Late-Window [16, 90]s
            window_min_secs: env_parse("WINDOW_MIN_SECS", 16.0),
            window_max_secs: env_parse("WINDOW_MAX_SECS", 90.0),
            // v3 research finding: favorites [$0.80, $0.94] are frequently overpriced (-2% to -7% EV),
            // while TWAP60 lock-in mispricings appear strongly across [$0.15, $0.94] (+3% to +10% EV).
            price_min: env_parse("PRICE_MIN", 0.15),
            price_max: env_parse("PRICE_MAX", 0.94),

            // 1s EWMA (lambda=0.96) blended 30/70 with 10m realized vol; df=5.0 beat df=4.0 on 600-window ECE
            ewma_lambda: env_parse("EWMA_LAMBDA", 0.96),
            sigma_min: env_parse("SIGMA_MIN", 0.000035),
            student_t_df: env_parse("STUDENT_T_DF", 5.0),
            oracle_noise_usd: env_parse("ORACLE_NOISE_USD", 4.5),
            base_edge: env_parse("BASE_EDGE", 0.03),
            est_slippage_base: env_parse("EST_SLIPPAGE_BASE", 0.004),
            kelly_multiplier: env_parse("KELLY_MULTIPLIER", 0.18),
            max_exposure_pct: env_parse("MAX_EXPOSURE_PCT", 0.04),
            max_value_exposure_pct: env_parse("MAX_VALUE_EXPOSURE_PCT", 0.02),

            latency_min_ms: env_parse("LATENCY_MIN_MS", 150),
            latency_max_ms: env_parse("LATENCY_MAX_MS", 250),

            // Daily drawdown hard kill-switch (3.5% = $7 on $200, safely under $8 launch gate)
            watchdog_max_daily_drawdown_pct: env_parse("WATCHDOG_MAX_DAILY_DRAWDOWN_PCT", 0.035),
            watchdog_max_consec_losses: env_parse("WATCHDOG_MAX_CONSEC_LOSSES", 5),

            feed_heartbeat_timeout_ms: env_parse("FEED_HEARTBEAT_TIMEOUT_MS", 5000),
            feed_max_clock_lag_ms: env_parse("FEED_MAX_CLOCK_LAG_MS", 1500),

            cors_allowed_origins: env::var("CORS_ALLOWED_ORIGINS")
                .unwrap_or_else(|_| "*".to_string()),
        };

        cfg.validate_invariants()?;
        Ok(cfg)
    }

    /// Hard safety invariants enforced at startup.
    pub fn validate_invariants(&self) -> Result<()> {
        if self.initial_bankroll <= 0.0 {
            bail!("SHADOW_INITIAL_BANKROLL must be positive");
        }
        if self.window_min_secs <= 15.0 {
            bail!("WINDOW_MIN_SECS must be > 15s (hard no-entry zone T <= 15s)");
        }
        if self.window_max_secs > 120.0 || self.window_max_secs < self.window_min_secs {
            bail!(
                "Invalid late-window bounds: [{}, {}]",
                self.window_min_secs,
                self.window_max_secs
            );
        }
        if self.price_min < 0.10 || self.price_max > 0.94 || self.price_min >= self.price_max {
            bail!("PRICE bounds must stay inside [0.10, 0.94]");
        }
        if !(0.90..=0.97).contains(&self.ewma_lambda) {
            bail!("EWMA_LAMBDA must be in [0.90, 0.97]");
        }
        if self.sigma_min < 0.00001 || self.sigma_min > 0.0005 {
            bail!("SIGMA_MIN must be in [0.00001, 0.0005]");
        }
        if !(3.0..=5.0).contains(&self.student_t_df) {
            bail!("STUDENT_T_DF must be in [3.0, 5.0]");
        }
        if self.oracle_noise_usd < 0.0 || self.oracle_noise_usd > 50.0 {
            bail!("ORACLE_NOISE_USD must be in [0.0, 50.0]");
        }
        if !(0.02..=0.06).contains(&self.base_edge) {
            bail!("BASE_EDGE must be in [0.02, 0.06]");
        }
        if !(0.125..=0.25).contains(&self.kelly_multiplier) {
            bail!("KELLY_MULTIPLIER must be in [0.125, 0.25] (1/8 to 1/4 Kelly)");
        }
        if !(0.01..=0.05).contains(&self.max_exposure_pct) {
            bail!("MAX_EXPOSURE_PCT must be in [0.01, 0.05] (1% to 5% hard cap)");
        }
        if !(0.005..=self.max_exposure_pct).contains(&self.max_value_exposure_pct) {
            bail!("MAX_VALUE_EXPOSURE_PCT must be in [0.005, MAX_EXPOSURE_PCT]");
        }
        if self.latency_min_ms < 100
            || self.latency_max_ms > 300
            || self.latency_min_ms > self.latency_max_ms
        {
            bail!("LATENCY bounds must stay inside [100, 300] ms");
        }
        Ok(())
    }

    pub fn db_path(&self) -> String {
        format!("{}/shadow.db", self.data_dir)
    }

    pub fn raw_dir(&self) -> String {
        format!("{}/raw", self.data_dir)
    }
}
