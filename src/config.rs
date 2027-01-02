use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::env;

/// Secret wrapper that redacts values in `Debug` output so credentials never leak to logs.
#[derive(Clone, Deserialize)]
#[serde(transparent)]
pub struct RedactedSecret(String);

impl RedactedSecret {
    pub fn new(value: String) -> Self {
        Self(value)
    }

    pub fn expose(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for RedactedSecret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

/// Static per-asset metadata for Polymarket 5m crypto binary markets.
#[derive(Debug, Clone, Copy)]
pub struct AssetProfile {
    pub code: &'static str,
    pub upper: &'static str,
    pub slug_prefix: &'static str,
    pub usdt_stream: &'static str,
    pub usdc_stream: &'static str,
    pub binance_streams: &'static str,
    pub perp_stream: &'static str,
    pub coinbase_product: &'static str,
    pub default_fee_rate: f64,
    pub default_oracle_usd: f64,
    pub default_oracle_bps: f64,
}

pub fn asset_profile(asset: &str) -> Option<AssetProfile> {
    match asset.trim().to_ascii_lowercase().as_str() {
        "eth" => Some(AssetProfile {
            code: "eth",
            upper: "ETH",
            slug_prefix: "eth-updown-5m",
            usdt_stream: "ethusdt@bookTicker",
            usdc_stream: "ethusdc@bookTicker",
            binance_streams: "ethusdt@bookTicker/ethusdc@bookTicker",
            perp_stream: "ethusdt@bookTicker",
            coinbase_product: "ETH-USD",
            default_fee_rate: 0.01,
            default_oracle_usd: 0.04,
            default_oracle_bps: 0.35,
        }),
        "btc" => Some(AssetProfile {
            code: "btc",
            upper: "BTC",
            slug_prefix: "btc-updown-5m",
            usdt_stream: "btcusdt@bookTicker",
            usdc_stream: "btcusdc@bookTicker",
            binance_streams: "btcusdt@bookTicker/btcusdc@bookTicker",
            perp_stream: "btcusdt@bookTicker",
            coinbase_product: "BTC-USD",
            default_fee_rate: 0.05,
            default_oracle_usd: 2.20,
            default_oracle_bps: 0.50,
        }),
        "sol" => Some(AssetProfile {
            code: "sol",
            upper: "SOL",
            slug_prefix: "sol-updown-5m",
            usdt_stream: "solusdt@bookTicker",
            usdc_stream: "solusdc@bookTicker",
            binance_streams: "solusdt@bookTicker/solusdc@bookTicker",
            perp_stream: "solusdt@bookTicker",
            coinbase_product: "SOL-USD",
            default_fee_rate: 0.01,
            default_oracle_usd: 0.002,
            default_oracle_bps: 0.35,
        }),
        "xrp" => Some(AssetProfile {
            code: "xrp",
            upper: "XRP",
            slug_prefix: "xrp-updown-5m",
            usdt_stream: "xrpusdt@bookTicker",
            usdc_stream: "xrpusdc@bookTicker",
            binance_streams: "xrpusdt@bookTicker/xrpusdc@bookTicker",
            perp_stream: "xrpusdt@bookTicker",
            coinbase_product: "XRP-USD",
            default_fee_rate: 0.01,
            default_oracle_usd: 0.0002,
            default_oracle_bps: 0.35,
        }),
        _ => None,
    }
}

/// Parses a comma-separated list of extra 5m assets (e.g. `"btc,sol"`), filtering to supported
/// profiles, excluding `primary`, and deduplicating while preserving order.
pub fn parse_extra_market_assets(raw: &str, primary: &str) -> Vec<String> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        let s = part.trim().to_ascii_lowercase();
        if s.is_empty() || s == "none" || s == "off" || s == primary {
            continue;
        }
        if let Some(prof) = asset_profile(&s) {
            if !out.iter().any(|existing: &String| existing == prof.code) {
                out.push(prof.code.to_string());
            }
        }
    }
    out
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    pub port: u16,
    pub initial_bankroll: f64,
    pub ledger_epoch: String,
    pub data_dir: String,
    pub calibration_file: String,

    // Primary Polymarket 5m crypto asset + optional simultaneous secondary assets ("btc,sol")
    pub market_asset: String,
    pub extra_market_assets: Vec<String>,
    pub taker_fee_rate: f64, // Default 0.01 for ETH/SOL 5m, 0.05 for BTC 5m (live-overridden by Gamma feeSchedule.rate)

    // Entry window & price bounds
    pub window_min_secs: f64,
    pub window_max_secs: f64,
    pub price_min: f64,
    pub price_max: f64,

    // Math pricing (TWAP60 + unbiased HAR-RV + IQR-t + Bayesian logit shrinkage + tight spread gate)
    pub ewma_lambda: f64,
    pub sigma_min: f64,
    pub student_t_df: f64,
    pub student_t_scale_mode: String,     // "variance" (v6 core) or "iqr" (v7-v11)
    pub pricing_dist: String,             // "normal" (v12 TWAP lock-in default) or "student_t"
    pub vol_model: String,                // "short_term" (v12.1+ default), "rv_60m", "har_unbiased", or "har_floor"
    pub har_rv_floor: bool,               // Legacy override: true = max(HAR, short, fast)
    pub oracle_noise_usd: f64,
    pub oracle_noise_bps: f64,            // Proportional oracle noise bps (0.35bps verified on ETH 5m)
    pub oracle_noise_bps_unanchored: f64, // Fallback bps before official priceToBeat arrives
    pub base_edge: f64,
    pub pre_twap_min_edge: f64,           // Minimum net EV when T > 60s
    pub value_min_edge: f64,              // Minimum net EV in lower-price band (< $0.65)
    pub min_roi_pct: f64,                 // Minimum edge-to-cost ROI = EV / best_ask
    pub market_prior_alpha: f64,          // Weight on model vs Polymarket midpoint [0.10, 1.0]
    pub market_prior_mode: String,        // "logit" (v11 Bayesian log-odds pooling) or "linear" (legacy)
    pub max_model_market_divergence: f64, // Fail-closed when |p_cal - market_mid| exceeds threshold
    pub max_entry_spread: f64,            // Maximum Polymarket L2 spread allowed for Taker entry (v12.2 default $0.06)
    pub entry_confirm_secs: f64,          // Consecutive seconds edge must persist before entry (v12 default 2.0s)
    pub entry_min_obi: f64,               // Minimum top-of-book imbalance (bid-ask)/(bid+ask) to allow Taker entry (default -0.75)
    pub entry_obi_min_depth: f64,         // Minimum combined top-of-book depth (shares) before enforcing OBI gate (default 10.0)
    pub max_ask_drop_2s: f64,             // Skip entry if target best_ask plunged > this in last 2s
    pub max_adverse_fill_drop: f64,       // Reject delayed fill if vwap crashed > this below best_ask_at_sig
    pub max_adverse_fill_slippage: f64,   // Reject delayed fill if vwap jumped > this above best_ask_at_sig (no chasing)
    pub vol_shock_ratio_max: f64,         // Pause new entries when fast/10m sigma spikes above this ratio
    pub require_exact_strike: bool,       // Fail-closed when strike_k came from OHLC/spot fallback
    pub require_official_strike: bool,    // Optional strict lock waiting for Gamma eventMetadata.priceToBeat
    pub high_price_max_secs: f64,         // Max remaining seconds allowed for high-price skew contracts (>= $0.82)
    pub retry_cooldown_secs: f64,         // Cooldown before re-evaluating same window:dir after skip
    pub est_slippage_base: f64,
    pub kelly_multiplier: f64,
    pub max_exposure_pct: f64,            // Per-trade risk-parity cap for core band [$0.70, $0.80)
    pub max_value_exposure_pct: f64,      // Per-trade risk-parity cap for value band [< $0.70)
    pub max_high_price_exposure_pct: f64, // Per-trade risk-parity cap for high-skew band [>= $0.80]
    pub max_bucket_exposure_pct: f64,     // Cross-asset concurrent exposure cap per 5m bucket (v12.5 default 1.5%)
    pub max_trades_per_bucket: usize,     // Max concurrent Plan C/B trades per 5m candle across all assets (v12.5 default 1)

    // Post-Only Maker Shadow Ledger parameters (v10.4: paused by default via MAKER_ENABLED=false; history preserved)
    pub maker_enabled: bool,              // Master switch for passive Maker shadow quotes (false = zero quotes/latency noise)
    pub maker_min_margin: f64,            // Minimum passive discount below p_true (one-sided legacy mode)
    pub maker_max_secs: f64,              // Only rest passive Maker bids inside final N seconds
    pub maker_min_p_true: f64,            // Minimum confidence required for one-sided Maker bids
    pub maker_price_min: f64,             // Min passive bid price
    pub maker_price_max: f64,             // Max passive bid price
    pub maker_rebate_rate: f64,           // Polymarket maker fee rebate share (verified 0.20)
    pub maker_min_spread: f64,            // Minimum L2 spread required to quote Maker (default $0.03)
    pub maker_two_sided: bool,            // true = inventory-balanced UP+DOWN complete-set MM
    pub maker_lot_shares: f64,            // Fixed share size per Maker quote (prevents 5x low-price delta skew)
    pub maker_min_fv_edge: f64,           // Require limit_price <= p_true - maker_min_fv_edge on two-sided quotes
    pub maker_fill_cooldown_secs: f64,    // Minimum post-fill cooldown per window:direction to prevent bursts

    // Binance Futures Perp leading-indicator guard (ETHUSDT + BTCUSDT)
    pub perp_guard_enabled: bool,
    pub perp_cancel_bps_asset: f64,       // Cancel/block threshold in bps for ETH/BTC perp
    pub perp_cancel_bps_btc: f64,         // Cross-asset BTCUSDT perp lead cancel/block threshold in bps

    // Virtual Fill Simulator 3-stage realistic latency
    pub latency_min_ms: u64,
    pub latency_max_ms: u64,
    pub sign_latency_min_ms: u64,
    pub sign_latency_max_ms: u64,
    pub cancel_sign_latency_min_ms: u64,
    pub cancel_sign_latency_max_ms: u64,
    pub submit_latency_min_ms: u64,
    pub submit_latency_max_ms: u64,
    pub post_verify_overhead_min_ms: u64,
    pub post_verify_overhead_max_ms: u64,
    pub queue_latency_min_ms: u64,
    pub queue_latency_max_ms: u64,
    pub tail_spike_prob: f64,
    pub tail_spike_min_ms: u64,
    pub tail_spike_max_ms: u64,
    pub clob_rtt_probe_enabled: bool,

    // Hard Watchdog (disabled by default via WATCHDOG_ENABLED=false; telemetry preserved)
    pub watchdog_enabled: bool,
    pub watchdog_max_daily_drawdown_pct: f64,
    pub watchdog_max_consec_losses: u32,
    pub watchdog_consec_cooldown_mins: u64,

    // Fail-Closed Feed protection
    pub feed_heartbeat_timeout_ms: u64,
    pub feed_max_clock_lag_ms: u64,

    // Optional Live Execution Adapter (plan_c Taker only; strictly disabled by default)
    pub live_trading_enabled: bool,
    pub live_ack_risk: bool,
    pub live_require_gates: bool,
    pub live_allow_minsize_bump: bool,
    pub live_clob_host: String,
    pub live_max_order_usd: f64,
    pub live_max_daily_loss_usd: f64,
    pub live_min_order_shares: f64,
    pub live_order_type: String,
    pub live_signature_type: u8,
    pub live_order_timeout_ms: u64,
    #[serde(skip_serializing)]
    pub pm_private_key: Option<RedactedSecret>,
    #[serde(skip_serializing)]
    pub pm_funder_address: Option<String>,
    #[serde(skip_serializing)]
    pub pm_api_key: Option<RedactedSecret>,
    #[serde(skip_serializing)]
    pub pm_api_secret: Option<RedactedSecret>,
    #[serde(skip_serializing)]
    pub pm_api_passphrase: Option<RedactedSecret>,

    // Push notifications (Discord Webhook / Bark / ntfy.sh; secrets injected via `fly secrets set`)
    #[serde(skip_serializing)]
    pub discord_webhook_url: Option<String>,
    #[serde(skip_serializing)]
    pub admin_token: Option<String>,
    #[serde(skip_serializing)]
    pub bark_url: Option<String>,
    #[serde(skip_serializing)]
    pub ntfy_url: Option<String>,
    #[serde(skip_serializing)]
    pub ntfy_token: Option<String>,
    pub notify_on_fill: bool,
    pub notify_on_settle: bool,
    pub notify_on_alert: bool,
    pub notify_summary_interval_mins: u64,

    // CORS
    pub cors_allowed_origins: String,

    // Cached Student-t scale factor (avoids 32-step bisection on every WS tick)
    #[serde(skip)]
    student_t_scale_cached: f64,
    #[serde(skip)]
    student_t_scale_cached_df: f64,
    #[serde(skip)]
    student_t_scale_cached_mode: String,
}

fn env_parse<T: std::str::FromStr>(key: &str, default: T) -> T {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<T>().ok())
        .unwrap_or(default)
}

fn env_nonempty(key: &str) -> Option<String> {
    env::var(key)
        .ok()
        .map(|v| v.trim().to_string())
        .filter(|v| !v.is_empty())
}

impl AppConfig {
    pub fn from_env() -> Result<Self> {
        let ledger_epoch = env::var("LEDGER_EPOCH")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "v12-5-20270102".to_string());

        let market_asset = env::var("MARKET_ASSET")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .filter(|s| asset_profile(s).is_some())
            .unwrap_or_else(|| "eth".to_string());
        let primary_prof = asset_profile(&market_asset).expect("validated asset profile");
        let default_fee_rate = primary_prof.default_fee_rate;
        let default_oracle_usd = primary_prof.default_oracle_usd;
        let default_oracle_bps = primary_prof.default_oracle_bps;

        let extra_raw =
            env::var("EXTRA_MARKET_ASSETS").unwrap_or_else(|_| "btc,sol,xrp".to_string());
        let extra_market_assets = parse_extra_market_assets(&extra_raw, &market_asset);

        let mut cfg = Self {
            port: env_parse("PORT", 8080),
            initial_bankroll: env_parse("SHADOW_INITIAL_BANKROLL", 200.0),
            ledger_epoch,
            data_dir: env::var("DATA_DIR").unwrap_or_else(|_| "./data".to_string()),
            calibration_file: env::var("CALIBRATION_FILE")
                .unwrap_or_else(|_| "./data/calibration.json".to_string()),

            market_asset,
            extra_market_assets,
            taker_fee_rate: env_parse("TAKER_FEE_RATE", default_fee_rate),

            // v12.5-twap-lock-4asset: strict TWAP60 lock-in window [20, 60]s & [$0.90, $0.96] band
            // Live v12.4 audit proved 9/9 losses entered at T >= 61.1s (pre-TWAP60); across 3,481 real windows
            // [20, 60]s achieved 60/60 (100%, +7.38% ROI, p=0.0143, DD=$0.00) with max 1 trade per 5m bucket.
            window_min_secs: env_parse("WINDOW_MIN_SECS", 20.0),
            window_max_secs: env_parse("WINDOW_MAX_SECS", 60.0),
            // Model-verified [$0.90, $0.96] band (caps payoff skew at <=24:1; eliminates $0.97-$0.98 tail losses)
            price_min: env_parse("PRICE_MIN", 0.90),
            price_max: env_parse("PRICE_MAX", 0.96),

            // Short-term 10m multi-horizon vol + 0.25 bps calm floor (eliminates calm-session sigma clamping) + Normal CDF
            ewma_lambda: env_parse("EWMA_LAMBDA", 0.96),
            sigma_min: env_parse("SIGMA_MIN", 0.000025),
            student_t_df: env_parse("STUDENT_T_DF", 5.0),
            student_t_scale_mode: env::var("STUDENT_T_SCALE_MODE")
                .ok()
                .map(|s| s.trim().to_lowercase())
                .filter(|s| s == "variance" || s == "iqr")
                .unwrap_or_else(|| "iqr".to_string()),
            pricing_dist: env::var("PRICING_DIST")
                .ok()
                .map(|s| s.trim().to_lowercase())
                .filter(|s| s == "normal" || s == "student_t")
                .unwrap_or_else(|| "normal".to_string()),
            vol_model: env::var("VOL_MODEL")
                .ok()
                .map(|s| s.trim().to_lowercase())
                .filter(|s| {
                    s == "rv_60m" || s == "har_unbiased" || s == "short_term" || s == "har_floor"
                })
                .unwrap_or_else(|| "short_term".to_string()),
            har_rv_floor: env_parse("HAR_RV_FLOOR", false),
            // Calibrated ~1.5x RMSE cushion: ETH $0.04 / 0.35bps; BTC $2.20 / 0.50bps; SOL $0.002 / 0.35bps; XRP $0.0002 / 0.35bps
            oracle_noise_usd: env_parse("ORACLE_NOISE_USD", default_oracle_usd),
            oracle_noise_bps: env_parse("ORACLE_NOISE_BPS", default_oracle_bps),
            oracle_noise_bps_unanchored: env_parse("ORACLE_NOISE_BPS_UNANCHORED", default_oracle_bps),
            // 1.0% net EV floor (+ 0.4c est_slippage_base = 1.4% above ask+fee; dominates 0.8% at smin=0.25bp with 35% lower DD)
            base_edge: env_parse("BASE_EDGE", 0.010),
            pre_twap_min_edge: env_parse("PRE_TWAP_MIN_EDGE", 0.010),
            value_min_edge: env_parse("VALUE_MIN_EDGE", 0.010),
            min_roi_pct: env_parse("MIN_ROI_PCT", 0.0),
            // Raw verified model probability vs ask (alpha=1.0; shrinkage pulls $0.93/$0.99 down and kills lock-in edge)
            market_prior_alpha: env_parse("MARKET_PRIOR_ALPHA", 1.0),
            market_prior_mode: env::var("MARKET_PRIOR_MODE")
                .ok()
                .map(|s| s.trim().to_lowercase())
                .filter(|s| s == "logit" || s == "linear")
                .unwrap_or_else(|| "logit".to_string()),
            // Hold-to-settlement [$0.90,$0.96] never pays exit spread -> allow <=6c entry spread (+ 1s persistence + extreme ask-wall OBI gate)
            max_model_market_divergence: env_parse("MAX_MODEL_MARKET_DIVERGENCE", 0.20),
            max_entry_spread: env_parse("MAX_ENTRY_SPREAD", 0.06),
            entry_confirm_secs: env_parse("ENTRY_CONFIRM_SECS", 1.0),
            entry_min_obi: env_parse("ENTRY_MIN_OBI", -0.75),
            entry_obi_min_depth: env_parse("ENTRY_OBI_MIN_DEPTH", 10.0),
            // Relaxed 2s ask-drop cap (20c) so retail liquidity sweeps are not blocked; CEX/Perp guards still stop real falling knives
            max_ask_drop_2s: env_parse("MAX_ASK_DROP_2S", 0.20),
            max_adverse_fill_drop: env_parse("MAX_ADVERSE_FILL_DROP", 0.03),
            max_adverse_fill_slippage: env_parse("MAX_ADVERSE_FILL_SLIPPAGE", 0.04),
            vol_shock_ratio_max: env_parse("VOL_SHOCK_RATIO_MAX", 2.2),
            require_exact_strike: env_parse("REQUIRE_EXACT_STRIKE", true),
            require_official_strike: env_parse("REQUIRE_OFFICIAL_STRIKE", false),
            high_price_max_secs: env_parse("HIGH_PRICE_MAX_SECS", 60.0),
            retry_cooldown_secs: env_parse("RETRY_COOLDOWN_SECS", 5.0),
            est_slippage_base: env_parse("EST_SLIPPAGE_BASE", 0.004),
            kelly_multiplier: env_parse("KELLY_MULTIPLIER", 0.15),
            // 1.5% ($3 max on $200 bankroll) per-trade & cross-asset 5m bucket cap + max 1 trade per 5m candle
            max_exposure_pct: env_parse("MAX_EXPOSURE_PCT", 0.015),
            max_value_exposure_pct: env_parse("MAX_VALUE_EXPOSURE_PCT", 0.015),
            max_high_price_exposure_pct: env_parse("MAX_HIGH_PRICE_EXPOSURE_PCT", 0.015),
            max_bucket_exposure_pct: env_parse("MAX_BUCKET_EXPOSURE_PCT", 0.015),
            max_trades_per_bucket: env_parse("MAX_TRADES_PER_BUCKET", 1),

            // Two-sided wide-spread (>=4c) fixed-share Perp-guarded Post-Only Maker shadow ledger (paused by default)
            maker_enabled: env_parse("MAKER_ENABLED", false),
            maker_min_margin: env_parse("MAKER_MIN_MARGIN", 0.055),
            maker_max_secs: env_parse("MAKER_MAX_SECS", 260.0),
            maker_min_p_true: env_parse("MAKER_MIN_P_TRUE", 0.55),
            maker_price_min: env_parse("MAKER_PRICE_MIN", 0.15),
            maker_price_max: env_parse("MAKER_PRICE_MAX", 0.85),
            maker_rebate_rate: env_parse("MAKER_REBATE_RATE", 0.20),
            maker_min_spread: env_parse("MAKER_MIN_SPREAD", 0.04),
            maker_two_sided: env_parse("MAKER_TWO_SIDED", true),
            maker_lot_shares: env_parse("MAKER_LOT_SHARES", 3.0),
            maker_min_fv_edge: env_parse("MAKER_MIN_FV_EDGE", 0.0),
            maker_fill_cooldown_secs: env_parse("MAKER_FILL_COOLDOWN_SECS", 3.0),

            // Binance Futures Perp lead/cancel guard (empirically saved +0.54c to +1.26c/sh in 6/6 tests)
            perp_guard_enabled: env_parse("PERP_GUARD_ENABLED", true),
            perp_cancel_bps_asset: env_parse("PERP_CANCEL_BPS_ASSET", 0.40),
            perp_cancel_bps_btc: env_parse("PERP_CANCEL_BPS_BTC", 0.35),

            // 3-stage realistic execution latency: EIP-712 sign + live CLOB RTT submit + queue + 10% tail spike
            latency_min_ms: env_parse("LATENCY_MIN_MS", 150),
            latency_max_ms: env_parse("LATENCY_MAX_MS", 650),
            sign_latency_min_ms: env_parse("SIGN_LATENCY_MIN_MS", 3),
            sign_latency_max_ms: env_parse("SIGN_LATENCY_MAX_MS", 10),
            cancel_sign_latency_min_ms: env_parse("CANCEL_SIGN_LATENCY_MIN_MS", 1),
            cancel_sign_latency_max_ms: env_parse("CANCEL_SIGN_LATENCY_MAX_MS", 3),
            submit_latency_min_ms: env_parse("SUBMIT_LATENCY_MIN_MS", 120),
            submit_latency_max_ms: env_parse("SUBMIT_LATENCY_MAX_MS", 220),
            post_verify_overhead_min_ms: env_parse("POST_VERIFY_OVERHEAD_MIN_MS", 75),
            post_verify_overhead_max_ms: env_parse("POST_VERIFY_OVERHEAD_MAX_MS", 125),
            queue_latency_min_ms: env_parse("QUEUE_LATENCY_MIN_MS", 30),
            queue_latency_max_ms: env_parse("QUEUE_LATENCY_MAX_MS", 85),
            tail_spike_prob: env_parse("TAIL_SPIKE_PROB", 0.10),
            tail_spike_min_ms: env_parse("TAIL_SPIKE_MIN_MS", 100),
            tail_spike_max_ms: env_parse("TAIL_SPIKE_MAX_MS", 250),
            clob_rtt_probe_enabled: env_parse("CLOB_RTT_PROBE_ENABLED", true),

            // Daily drawdown hard kill-switch (disabled by default via WATCHDOG_ENABLED=false;
            // daily peak/drawdown and consecutive-loss telemetry remain tracked)
            watchdog_enabled: env_parse("WATCHDOG_ENABLED", false),
            watchdog_max_daily_drawdown_pct: env_parse("WATCHDOG_MAX_DAILY_DRAWDOWN_PCT", 0.035),
            watchdog_max_consec_losses: env_parse("WATCHDOG_MAX_CONSEC_LOSSES", 6),
            watchdog_consec_cooldown_mins: env_parse("WATCHDOG_CONSEC_COOLDOWN_MINS", 60),

            feed_heartbeat_timeout_ms: env_parse("FEED_HEARTBEAT_TIMEOUT_MS", 5000),
            feed_max_clock_lag_ms: env_parse("FEED_MAX_CLOCK_LAG_MS", 1500),

            live_trading_enabled: env_parse("LIVE_TRADING_ENABLED", false),
            live_ack_risk: env::var("LIVE_ACK_RISK")
                .map(|v| v.trim() == "YES_I_ACCEPT_LOSS_RISK")
                .unwrap_or(false),
            live_require_gates: env_parse("LIVE_REQUIRE_GATES", true),
            live_allow_minsize_bump: env_parse("LIVE_ALLOW_MINSIZE_BUMP", false),
            live_clob_host: env::var("LIVE_CLOB_HOST")
                .ok()
                .map(|s| s.trim().trim_end_matches('/').to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "https://clob.polymarket.com".to_string()),
            live_max_order_usd: env_parse("LIVE_MAX_ORDER_USD", 2.50),
            live_max_daily_loss_usd: env_parse("LIVE_MAX_DAILY_LOSS_USD", 6.00),
            live_min_order_shares: env_parse("LIVE_MIN_ORDER_SHARES", 5.0),
            live_order_type: env::var("LIVE_ORDER_TYPE")
                .ok()
                .map(|s| s.trim().to_ascii_uppercase())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "FAK".to_string()),
            live_signature_type: env_parse("PM_SIGNATURE_TYPE", 0),
            live_order_timeout_ms: env_parse("LIVE_ORDER_TIMEOUT_MS", 6000),
            pm_private_key: env_nonempty("PM_PRIVATE_KEY").map(RedactedSecret::new),
            pm_funder_address: env_nonempty("PM_FUNDER_ADDRESS"),
            pm_api_key: env_nonempty("PM_API_KEY").map(RedactedSecret::new),
            pm_api_secret: env_nonempty("PM_API_SECRET").map(RedactedSecret::new),
            pm_api_passphrase: env_nonempty("PM_API_PASSPHRASE").map(RedactedSecret::new),

            discord_webhook_url: env_nonempty("DISCORD_WEBHOOK_URL"),
            admin_token: env_nonempty("ADMIN_TOKEN"),
            bark_url: env_nonempty("BARK_URL"),
            ntfy_url: env_nonempty("NTFY_URL"),
            ntfy_token: env_nonempty("NTFY_TOKEN"),
            notify_on_fill: env_parse("NOTIFY_ON_FILL", true),
            notify_on_settle: env_parse("NOTIFY_ON_SETTLE", true),
            notify_on_alert: env_parse("NOTIFY_ON_ALERT", true),
            notify_summary_interval_mins: env_parse("NOTIFY_SUMMARY_INTERVAL_MINS", 240),

            cors_allowed_origins: env::var("CORS_ALLOWED_ORIGINS")
                .unwrap_or_else(|_| "*".to_string()),

            student_t_scale_cached: 0.0,
            student_t_scale_cached_df: 0.0,
            student_t_scale_cached_mode: String::new(),
        };

        cfg.student_t_scale_cached =
            crate::pricing::student_t_scale_for_mode(&cfg.student_t_scale_mode, cfg.student_t_df);
        cfg.student_t_scale_cached_df = cfg.student_t_df;
        cfg.student_t_scale_cached_mode = cfg.student_t_scale_mode.clone();

        cfg.validate_invariants()?;
        Ok(cfg)
    }

    /// Hard safety invariants enforced at startup.
    pub fn validate_invariants(&self) -> Result<()> {
        if !self.initial_bankroll.is_finite() || self.initial_bankroll <= 0.0 {
            bail!("SHADOW_INITIAL_BANKROLL must be finite and positive");
        }
        if asset_profile(&self.market_asset).is_none() {
            bail!("MARKET_ASSET must be 'eth', 'btc', 'sol', or 'xrp'");
        }
        for ea in &self.extra_market_assets {
            if asset_profile(ea).is_none() {
                bail!("EXTRA_MARKET_ASSETS contains unsupported asset '{ea}'");
            }
            if ea == &self.market_asset {
                bail!("EXTRA_MARKET_ASSETS must not duplicate primary MARKET_ASSET '{ea}'");
            }
        }
        if !(0.0..=0.10).contains(&self.taker_fee_rate) {
            bail!("TAKER_FEE_RATE must be in [0.0, 0.10]");
        }
        if !self.window_min_secs.is_finite() || self.window_min_secs <= 15.0 {
            bail!("WINDOW_MIN_SECS must be finite and > 15s (hard no-entry zone T <= 15s)");
        }
        if !self.window_max_secs.is_finite()
            || self.window_max_secs > 270.0
            || self.window_max_secs < self.window_min_secs
        {
            bail!(
                "Invalid entry-window bounds: [{}, {}]",
                self.window_min_secs,
                self.window_max_secs
            );
        }
        if !self.price_min.is_finite()
            || !self.price_max.is_finite()
            || self.price_min < 0.10
            || self.price_max > 0.98
            || self.price_min >= self.price_max
        {
            bail!("PRICE bounds must stay inside [0.10, 0.98]");
        }
        if !(0.90..=0.97).contains(&self.ewma_lambda) {
            bail!("EWMA_LAMBDA must be in [0.90, 0.97]");
        }
        if !(0.00001..=0.0005).contains(&self.sigma_min) {
            bail!("SIGMA_MIN must be in [0.00001, 0.0005]");
        }
        if !(3.0..=5.0).contains(&self.student_t_df) {
            bail!("STUDENT_T_DF must be in [3.0, 5.0]");
        }
        if self.pricing_dist != "normal" && self.pricing_dist != "student_t" {
            bail!("PRICING_DIST must be 'normal' or 'student_t'");
        }
        if !(0.0..=50.0).contains(&self.oracle_noise_usd) {
            bail!("ORACLE_NOISE_USD must be in [0.0, 50.0]");
        }
        if !(0.0..=20.0).contains(&self.oracle_noise_bps) {
            bail!("ORACLE_NOISE_BPS must be in [0.0, 20.0]");
        }
        if !self.oracle_noise_bps_unanchored.is_finite()
            || self.oracle_noise_bps_unanchored < self.oracle_noise_bps
            || self.oracle_noise_bps_unanchored > 20.0
        {
            bail!("ORACLE_NOISE_BPS_UNANCHORED must be in [ORACLE_NOISE_BPS, 20.0]");
        }
        if !(0.005..=0.06).contains(&self.base_edge) {
            bail!("BASE_EDGE must be in [0.005, 0.06]");
        }
        if !(self.base_edge..=0.12).contains(&self.pre_twap_min_edge) {
            bail!("PRE_TWAP_MIN_EDGE must be in [BASE_EDGE, 0.12]");
        }
        if !(self.base_edge..=0.12).contains(&self.value_min_edge) {
            bail!("VALUE_MIN_EDGE must be in [BASE_EDGE, 0.12]");
        }
        if !(0.0..=0.25).contains(&self.min_roi_pct) {
            bail!("MIN_ROI_PCT must be in [0.0, 0.25]");
        }
        if !(0.10..=1.0).contains(&self.market_prior_alpha) {
            bail!("MARKET_PRIOR_ALPHA must be in [0.10, 1.0]");
        }
        if !(0.05..=0.50).contains(&self.max_model_market_divergence) {
            bail!("MAX_MODEL_MARKET_DIVERGENCE must be in [0.05, 0.50]");
        }
        if !(0.01..=0.12).contains(&self.max_entry_spread) {
            bail!("MAX_ENTRY_SPREAD must be in [0.01, 0.12]");
        }
        if !self.entry_confirm_secs.is_finite() || !(0.0..=15.0).contains(&self.entry_confirm_secs) {
            bail!("ENTRY_CONFIRM_SECS must be finite and in [0.0, 15.0]");
        }
        if !(-1.0..=0.50).contains(&self.entry_min_obi) {
            bail!("ENTRY_MIN_OBI must be in [-1.0, 0.50]");
        }
        if !(0.0..=500.0).contains(&self.entry_obi_min_depth) {
            bail!("ENTRY_OBI_MIN_DEPTH must be in [0.0, 500.0]");
        }
        if !(0.01..=0.25).contains(&self.max_ask_drop_2s) {
            bail!("MAX_ASK_DROP_2S must be in [0.01, 0.25]");
        }
        if !(0.005..=0.15).contains(&self.max_adverse_fill_drop) {
            bail!("MAX_ADVERSE_FILL_DROP must be in [0.005, 0.15]");
        }
        if !(0.005..=0.10).contains(&self.max_adverse_fill_slippage) {
            bail!("MAX_ADVERSE_FILL_SLIPPAGE must be in [0.005, 0.10]");
        }
        if !(1.2..=6.0).contains(&self.vol_shock_ratio_max) {
            bail!("VOL_SHOCK_RATIO_MAX must be in [1.2, 6.0]");
        }
        if self.high_price_max_secs < self.window_min_secs
            || self.high_price_max_secs > self.window_max_secs
        {
            bail!("HIGH_PRICE_MAX_SECS must be within [WINDOW_MIN_SECS, WINDOW_MAX_SECS]");
        }
        if !(1.0..=60.0).contains(&self.retry_cooldown_secs) {
            bail!("RETRY_COOLDOWN_SECS must be in [1.0, 60.0]");
        }
        if !(0.125..=0.25).contains(&self.kelly_multiplier) {
            bail!("KELLY_MULTIPLIER must be in [0.125, 0.25] (1/8 to 1/4 Kelly)");
        }
        if !(0.005..=0.05).contains(&self.max_exposure_pct) {
            bail!("MAX_EXPOSURE_PCT must be in [0.005, 0.05] (0.5% to 5% hard cap)");
        }
        if !(0.005..=self.max_exposure_pct).contains(&self.max_value_exposure_pct) {
            bail!("MAX_VALUE_EXPOSURE_PCT must be in [0.005, MAX_EXPOSURE_PCT]");
        }
        if !(0.005..=self.max_exposure_pct).contains(&self.max_high_price_exposure_pct) {
            bail!("MAX_HIGH_PRICE_EXPOSURE_PCT must be in [0.005, MAX_EXPOSURE_PCT]");
        }
        if !self.max_bucket_exposure_pct.is_finite()
            || self.max_bucket_exposure_pct < self.max_exposure_pct
            || self.max_bucket_exposure_pct > 0.10
        {
            bail!("MAX_BUCKET_EXPOSURE_PCT must be in [MAX_EXPOSURE_PCT, 0.10]");
        }
        if !(1..=10).contains(&self.max_trades_per_bucket) {
            bail!("MAX_TRADES_PER_BUCKET must be in [1, 10]");
        }
        if !(0.005..=0.20).contains(&self.maker_min_margin) {
            bail!("MAKER_MIN_MARGIN must be in [0.005, 0.20]");
        }
        if self.maker_max_secs < self.window_min_secs || self.maker_max_secs > 285.0 {
            bail!("MAKER_MAX_SECS must be within [WINDOW_MIN_SECS, 285.0]");
        }
        if !(0.50..=0.95).contains(&self.maker_min_p_true) {
            bail!("MAKER_MIN_P_TRUE must be in [0.50, 0.95]");
        }
        if self.maker_price_min < 0.05 || self.maker_price_min >= self.maker_price_max {
            bail!("MAKER_PRICE_MIN must be in [0.05, MAKER_PRICE_MAX)");
        }
        if self.maker_price_max > 0.95 {
            bail!("MAKER_PRICE_MAX must be <= 0.95");
        }
        if !(0.0..=0.50).contains(&self.maker_rebate_rate) {
            bail!("MAKER_REBATE_RATE must be in [0.0, 0.50]");
        }
        if !(0.01..=0.10).contains(&self.maker_min_spread) {
            bail!("MAKER_MIN_SPREAD must be in [0.01, 0.10]");
        }
        if !(0.5..=100.0).contains(&self.maker_lot_shares) {
            bail!("MAKER_LOT_SHARES must be in [0.5, 100.0]");
        }
        if !(0.0..=0.20).contains(&self.maker_min_fv_edge) {
            bail!("MAKER_MIN_FV_EDGE must be in [0.0, 0.20]");
        }
        if !(0.0..=60.0).contains(&self.maker_fill_cooldown_secs) {
            bail!("MAKER_FILL_COOLDOWN_SECS must be in [0.0, 60.0]");
        }
        if !(0.10..=10.0).contains(&self.perp_cancel_bps_asset) {
            bail!("PERP_CANCEL_BPS_ASSET must be in [0.10, 10.0]");
        }
        if !(0.10..=10.0).contains(&self.perp_cancel_bps_btc) {
            bail!("PERP_CANCEL_BPS_BTC must be in [0.10, 10.0]");
        }
        if self.latency_min_ms < 100
            || self.latency_max_ms > 2000
            || self.latency_min_ms > self.latency_max_ms
        {
            bail!("LATENCY bounds must stay inside [100, 2000] ms");
        }
        if self.sign_latency_min_ms > self.sign_latency_max_ms || self.sign_latency_max_ms > 250 {
            bail!("SIGN_LATENCY bounds must stay inside [0, 250] ms");
        }
        if self.cancel_sign_latency_min_ms > self.cancel_sign_latency_max_ms
            || self.cancel_sign_latency_max_ms > 100
        {
            bail!("CANCEL_SIGN_LATENCY bounds must stay inside [0, 100] ms");
        }
        if self.submit_latency_min_ms < 20
            || self.submit_latency_max_ms > 1000
            || self.submit_latency_min_ms > self.submit_latency_max_ms
        {
            bail!("SUBMIT_LATENCY bounds must stay inside [20, 1000] ms");
        }
        if self.post_verify_overhead_min_ms > self.post_verify_overhead_max_ms
            || self.post_verify_overhead_max_ms > 500
        {
            bail!("POST_VERIFY_OVERHEAD bounds must stay inside [0, 500] ms");
        }
        if self.queue_latency_min_ms > self.queue_latency_max_ms || self.queue_latency_max_ms > 500
        {
            bail!("QUEUE_LATENCY bounds must stay inside [0, 500] ms");
        }
        if !(0.0..=0.50).contains(&self.tail_spike_prob) {
            bail!("TAIL_SPIKE_PROB must be in [0.0, 0.50]");
        }
        if self.tail_spike_min_ms > self.tail_spike_max_ms || self.tail_spike_max_ms > 1000 {
            bail!("TAIL_SPIKE bounds must stay inside [0, 1000] ms");
        }
        if !(0.005..=0.20).contains(&self.watchdog_max_daily_drawdown_pct) {
            bail!("WATCHDOG_MAX_DAILY_DRAWDOWN_PCT must be in [0.005, 0.20]");
        }
        if !(1..=20).contains(&self.watchdog_max_consec_losses) {
            bail!("WATCHDOG_MAX_CONSEC_LOSSES must be in [1, 20]");
        }
        if self.watchdog_consec_cooldown_mins > 1440 {
            bail!("WATCHDOG_CONSEC_COOLDOWN_MINS must be in [0, 1440]");
        }
        if !(1000..=30000).contains(&self.feed_heartbeat_timeout_ms) {
            bail!("FEED_HEARTBEAT_TIMEOUT_MS must be in [1000, 30000]");
        }
        if !(200..=10000).contains(&self.feed_max_clock_lag_ms) {
            bail!("FEED_MAX_CLOCK_LAG_MS must be in [200, 10000]");
        }
        if !(0.0..=0.05).contains(&self.est_slippage_base) {
            bail!("EST_SLIPPAGE_BASE must be in [0.0, 0.05]");
        }
        if self.notify_summary_interval_mins > 1440 {
            bail!("NOTIFY_SUMMARY_INTERVAL_MINS must be in [0, 1440]");
        }
        if let Some(ref u) = self.discord_webhook_url {
            if u.to_ascii_lowercase().contains("polymarket.com") {
                bail!("DISCORD_WEBHOOK_URL cannot target polymarket.com (SHADOW_READ_ONLY)");
            }
        }
        if let Some(ref u) = self.bark_url {
            if u.to_ascii_lowercase().contains("polymarket.com") {
                bail!("BARK_URL cannot target polymarket.com (SHADOW_READ_ONLY)");
            }
        }
        if let Some(ref u) = self.ntfy_url {
            if u.to_ascii_lowercase().contains("polymarket.com") {
                bail!("NTFY_URL cannot target polymarket.com (SHADOW_READ_ONLY)");
            }
        }
        // Live execution invariants (always validated; credentials strictly required only when enabled)
        if !self.live_max_order_usd.is_finite()
            || self.live_max_order_usd <= 0.0
            || self.live_max_order_usd > 50.0
        {
            bail!("LIVE_MAX_ORDER_USD must be finite and in (0.0, 50.0]");
        }
        if !self.live_max_daily_loss_usd.is_finite()
            || self.live_max_daily_loss_usd <= 0.0
            || self.live_max_daily_loss_usd > 100.0
        {
            bail!("LIVE_MAX_DAILY_LOSS_USD must be finite and in (0.0, 100.0]");
        }
        if !self.live_min_order_shares.is_finite()
            || !(1.0..=100.0).contains(&self.live_min_order_shares)
        {
            bail!("LIVE_MIN_ORDER_SHARES must be finite and in [1.0, 100.0]");
        }
        if self.live_order_type != "FAK" && self.live_order_type != "FOK" {
            bail!("LIVE_ORDER_TYPE must be 'FAK' or 'FOK'");
        }
        if self.live_signature_type > 3 {
            bail!("PM_SIGNATURE_TYPE must be 0 (EOA), 1 (Proxy), 2 (GnosisSafe), or 3 (Poly1271)");
        }
        if !(1500..=30_000).contains(&self.live_order_timeout_ms) {
            bail!("LIVE_ORDER_TIMEOUT_MS must be in [1500, 30000]");
        }
        if !is_allowed_clob_host(&self.live_clob_host) {
            bail!(
                "LIVE_CLOB_HOST must be an HTTPS Polymarket CLOB origin (e.g. https://clob.polymarket.com)"
            );
        }
        let api_creds_count = [
            self.pm_api_key.is_some(),
            self.pm_api_secret.is_some(),
            self.pm_api_passphrase.is_some(),
        ]
        .into_iter()
        .filter(|&x| x)
        .count();
        if api_creds_count != 0 && api_creds_count != 3 {
            bail!("PM_API_KEY, PM_API_SECRET, and PM_API_PASSPHRASE must either all be set or all be omitted");
        }
        if let Some(ref k) = self.pm_api_key {
            if uuid::Uuid::parse_str(k.expose()).is_err() {
                bail!("PM_API_KEY must be a valid UUID");
            }
        }
        if self.live_trading_enabled {
            if !self.live_ack_risk {
                bail!("LIVE_TRADING_ENABLED=true requires LIVE_ACK_RISK=YES_I_ACCEPT_LOSS_RISK");
            }
            if self.admin_token.is_none() {
                bail!("LIVE_TRADING_ENABLED=true requires ADMIN_TOKEN to be set");
            }
            let pk = self.pm_private_key.as_ref().ok_or_else(|| {
                anyhow::anyhow!("LIVE_TRADING_ENABLED=true requires PM_PRIVATE_KEY via environment secret")
            })?;
            if !is_valid_hex_private_key(pk.expose()) {
                bail!("PM_PRIVATE_KEY must be a 64-hex-character secp256k1 private key");
            }
            match self.live_signature_type {
                0 => {
                    if self.pm_funder_address.is_some() {
                        bail!("PM_FUNDER_ADDRESS must not be set when PM_SIGNATURE_TYPE=0 (EOA)");
                    }
                }
                3 => {
                    let funder = self.pm_funder_address.as_deref().ok_or_else(|| {
                        anyhow::anyhow!(
                            "PM_FUNDER_ADDRESS is required when PM_SIGNATURE_TYPE=3 (Poly1271)"
                        )
                    })?;
                    if !is_valid_nonzero_evm_address(funder) {
                        bail!("PM_FUNDER_ADDRESS must be a valid non-zero 0x-prefixed EVM address");
                    }
                }
                _ => {
                    if let Some(ref funder) = self.pm_funder_address {
                        if !is_valid_nonzero_evm_address(funder) {
                            bail!("PM_FUNDER_ADDRESS must be a valid non-zero 0x-prefixed EVM address");
                        }
                    }
                }
            }
        }
        Ok(())
    }

    pub fn asset_profile(&self) -> AssetProfile {
        asset_profile(&self.market_asset)
            .unwrap_or_else(|| asset_profile("eth").expect("eth profile exists"))
    }

    pub fn asset_upper(&self) -> &'static str {
        self.asset_profile().upper
    }

    pub fn slug_prefix(&self) -> &'static str {
        self.asset_profile().slug_prefix
    }

    pub fn binance_streams(&self) -> &'static str {
        self.asset_profile().binance_streams
    }

    pub fn coinbase_product(&self) -> &'static str {
        self.asset_profile().coinbase_product
    }

    /// Resolved Student-t scale factor for the configured mode (`variance` = 1.291 @ df=5, `iqr` = 1.077).
    pub fn student_t_scale(&self) -> f64 {
        if self.student_t_scale_cached > 0.0
            && (self.student_t_scale_cached_df - self.student_t_df).abs() < 1e-12
            && self.student_t_scale_cached_mode == self.student_t_scale_mode
        {
            return self.student_t_scale_cached;
        }
        crate::pricing::student_t_scale_for_mode(&self.student_t_scale_mode, self.student_t_df)
    }

    pub fn db_path(&self) -> String {
        format!("{}/shadow.db", self.data_dir)
    }

    pub fn raw_dir(&self) -> String {
        format!("{}/raw", self.data_dir)
    }

    pub fn notifier_config_path(&self) -> String {
        format!("{}/notifier_config.json", self.data_dir)
    }
}

fn is_allowed_clob_host(raw: &str) -> bool {
    let trimmed = raw.trim().trim_end_matches('/');
    let Some(rest) = trimmed.strip_prefix("https://") else {
        return false;
    };
    if rest.contains('/') || rest.contains('@') || rest.contains('?') || rest.contains('#') {
        return false;
    }
    let host = rest.split(':').next().unwrap_or("").to_ascii_lowercase();
    host == "clob.polymarket.com" || host == "clob-v2.polymarket.com"
}

fn is_valid_hex_private_key(raw: &str) -> bool {
    let hex = raw.trim().strip_prefix("0x").or_else(|| raw.trim().strip_prefix("0X")).unwrap_or(raw.trim());
    hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())
}

fn is_valid_nonzero_evm_address(raw: &str) -> bool {
    let s = raw.trim();
    let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) else {
        return false;
    };
    hex.len() == 40
        && hex.bytes().all(|b| b.is_ascii_hexdigit())
        && hex.bytes().any(|b| b != b'0')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacted_secret_never_prints_value_in_debug() {
        let s = RedactedSecret::new("0xdeadbeef_super_secret".to_string());
        let dbg = format!("{s:?}");
        assert_eq!(dbg, "[REDACTED]");
        assert!(!dbg.contains("deadbeef"));
    }

    #[test]
    fn live_config_fails_closed_on_missing_ack_admin_or_funder() {
        let mut cfg = AppConfig::from_env().expect("default config disabled is valid");
        assert!(!cfg.live_trading_enabled);
        assert!(cfg.live_require_gates);
        assert!(!cfg.live_allow_minsize_bump);

        cfg.live_trading_enabled = true;
        assert!(cfg.validate_invariants().is_err());

        cfg.live_ack_risk = true;
        assert!(cfg.validate_invariants().is_err());

        cfg.admin_token = Some("tok_123".to_string());
        assert!(cfg.validate_invariants().is_err());

        // Dummy test-only hex string (never a real key)
        cfg.pm_private_key = Some(RedactedSecret::new(format!("0x{}", "1".repeat(64))));
        cfg.live_signature_type = 0;
        assert!(cfg.validate_invariants().is_ok());

        // EOA with funder must fail
        cfg.pm_funder_address = Some(format!("0x{}", "2".repeat(40)));
        assert!(cfg.validate_invariants().is_err());

        // Poly1271 with valid non-zero funder passes
        cfg.live_signature_type = 3;
        assert!(cfg.validate_invariants().is_ok());

        // Poly1271 with zero funder fails
        cfg.pm_funder_address = Some(format!("0x{}", "0".repeat(40)));
        assert!(cfg.validate_invariants().is_err());

        // Poly1271 without funder fails
        cfg.pm_funder_address = None;
        assert!(cfg.validate_invariants().is_err());

        // Partial API credentials fail
        cfg.live_signature_type = 0;
        cfg.pm_api_key = Some(RedactedSecret::new(uuid::Uuid::nil().to_string()));
        assert!(cfg.validate_invariants().is_err());

        // Non-Polymarket host fails
        cfg.pm_api_key = None;
        cfg.live_clob_host = "https://evil.example.com".to_string();
        assert!(cfg.validate_invariants().is_err());
    }

    #[test]
    fn multi_asset_config_parsing_and_bucket_cap_invariants() {
        assert_eq!(
            parse_extra_market_assets("BTC, sol, XRP, eth, btc, unknown, none", "eth"),
            vec!["btc".to_string(), "sol".to_string(), "xrp".to_string()]
        );
        assert!(parse_extra_market_assets("", "eth").is_empty());
        assert!(parse_extra_market_assets("none", "eth").is_empty());
        assert!(parse_extra_market_assets("eth", "eth").is_empty());

        let btc = asset_profile("btc").expect("btc profile");
        assert_eq!(btc.slug_prefix, "btc-updown-5m");
        assert!((btc.default_fee_rate - 0.05).abs() < 1e-12);
        let sol = asset_profile("sol").expect("sol profile");
        assert_eq!(sol.slug_prefix, "sol-updown-5m");
        assert!((sol.default_fee_rate - 0.01).abs() < 1e-12);
        let xrp = asset_profile("xrp").expect("xrp profile");
        assert_eq!(xrp.slug_prefix, "xrp-updown-5m");
        assert_eq!(xrp.coinbase_product, "XRP-USD");
        assert!((xrp.default_fee_rate - 0.01).abs() < 1e-12);
        assert!((xrp.default_oracle_usd - 0.0002).abs() < 1e-12);

        let mut cfg = AppConfig::from_env().expect("default config valid");
        assert_eq!(
            cfg.extra_market_assets,
            vec!["btc".to_string(), "sol".to_string(), "xrp".to_string()]
        );
        assert_eq!(cfg.ledger_epoch, "v12-5-20270102");
        assert!((cfg.price_max - 0.96).abs() < 1e-12);
        assert!((cfg.window_min_secs - 20.0).abs() < 1e-12);
        assert!((cfg.window_max_secs - 60.0).abs() < 1e-12);
        assert!((cfg.high_price_max_secs - 60.0).abs() < 1e-12);
        assert!((cfg.max_exposure_pct - 0.015).abs() < 1e-12);
        assert!((cfg.max_bucket_exposure_pct - 0.015).abs() < 1e-12);
        assert_eq!(cfg.max_trades_per_bucket, 1);
        assert!((cfg.entry_confirm_secs - 1.0).abs() < 1e-12);
        // Bucket cap below per-trade cap must fail invariant
        cfg.max_bucket_exposure_pct = 0.010;
        assert!(cfg.validate_invariants().is_err());
        // max_trades_per_bucket = 0 must fail invariant
        cfg.max_bucket_exposure_pct = 0.015;
        cfg.max_trades_per_bucket = 0;
        assert!(cfg.validate_invariants().is_err());
        // Duplicate primary asset in extra_market_assets must fail invariant
        cfg.max_trades_per_bucket = 1;
        cfg.extra_market_assets = vec!["eth".to_string()];
        assert!(cfg.validate_invariants().is_err());
    }
}
