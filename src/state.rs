use crate::config::AppConfig;
use crate::db::{self, init_db_with_epoch};
use crate::defense::{BanditManager, HardWatchdog};
use crate::notifier::{
    load_runtime_config, mask_discord_webhook_url, normalize_bark_url, split_ntfy_url,
    NotificationTelemetry, NotifyMessage, RuntimeNotifyConfig,
};
use crate::pricing::{CalibrationModel, EwmaVolTracker};
use crate::simulator::{BookLevel, ExecutionLatencyBreakdown};
use anyhow::Result;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use tokio::sync::{mpsc, Notify};

pub const STRATEGY_VERSION: &str = "plan-c-v12.5-twap-lock-4asset";
/// Empirically verified Chainlink twap-60s lag vs Binance 1s spot (+5s: BTC RMSE $1.22, ETH RMSE $0.0395)
pub const CHAINLINK_TWAP_LAG_SECS: i64 = 5;
/// Telemetry clamp for diagnostic CEX-to-Chainlink EMA basis (never applied to same-coord pricing)
pub const CHAINLINK_BASIS_MAX_CLAMP_USD: f64 = 50.0;

/// Extracts the canonical lowercase asset code (`"eth" | "btc" | "sol" | "xrp"`) from a Polymarket 5m window ID.
pub fn extract_asset_from_window_id(window_id: &str) -> Option<&'static str> {
    if window_id.starts_with("eth-updown-5m-") {
        Some("eth")
    } else if window_id.starts_with("btc-updown-5m-") {
        Some("btc")
    } else if window_id.starts_with("sol-updown-5m-") {
        Some("sol")
    } else if window_id.starts_with("xrp-updown-5m-") {
        Some("xrp")
    } else {
        None
    }
}

/// Parses the 5-minute bucket open unix timestamp from a slug such as `"btc-updown-5m-1798809000"`.
pub fn bucket_sec_from_window_id(window_id: &str) -> Option<i64> {
    window_id.rsplit('-').next()?.parse::<i64>().ok()
}

/// Lightweight live status summary for each simultaneous secondary 5m asset exposed in `/paper.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExtraAssetSummary {
    pub asset: String,
    pub healthy: bool,
    pub spot_mid: f64,
    pub spot_spread: f64,
    pub sigma_ewma: f64,
    pub vol_quantile: f64,
    pub window_id: Option<String>,
    pub strike_k: Option<f64>,
    pub official_strike_locked: bool,
    pub time_remaining_s: f64,
    pub up_best_ask: Option<f64>,
    pub down_best_ask: Option<f64>,
    pub last_eval: Option<EvalTelemetry>,
}

/// Isolated per-asset spot, volatility, perp, and Polymarket L2 state for simultaneous secondary assets.
pub struct ExtraAssetState {
    pub asset: String,
    pub binance: Option<CexQuote>,
    pub binance_usdc: Option<CexQuote>,
    pub ema_basis_usdt_usdc: Option<f64>,
    pub last_inst_basis_usdt_usdc: Option<f64>,
    pub last_usdt_usdc_basis_sec: Option<i64>,
    pub ema_basis_cex_chainlink: Option<f64>,
    pub last_spot_mid: f64,
    pub last_spot_spread: f64,
    pub price_history_1s: VecDeque<(i64, f64)>,
    pub candle_twap_fallback: BTreeMap<i64, f64>,
    pub vol_tracker: EwmaVolTracker,
    pub perp_hist: VecDeque<(f64, f64)>,
    pub active_window: Option<ActiveWindow>,
    pub last_eval: Option<EvalTelemetry>,
}

impl ExtraAssetState {
    pub fn new(asset: String, ewma_lambda: f64, sigma_min: f64) -> Self {
        Self {
            asset,
            binance: None,
            binance_usdc: None,
            ema_basis_usdt_usdc: None,
            last_inst_basis_usdt_usdc: None,
            last_usdt_usdc_basis_sec: None,
            ema_basis_cex_chainlink: None,
            last_spot_mid: 0.0,
            last_spot_spread: 0.0,
            price_history_1s: VecDeque::with_capacity(1200),
            candle_twap_fallback: BTreeMap::new(),
            vol_tracker: EwmaVolTracker::new(ewma_lambda, sigma_min),
            perp_hist: VecDeque::with_capacity(600),
            active_window: None,
            last_eval: None,
        }
    }

    /// Basis-neutral 50/50 Binance USDT + USDC composite spot update (identical to primary asset).
    pub fn update_spot_composite(&mut self, ts: f64) {
        let sec = ts.floor() as i64;
        if let (Some(bt), Some(bc)) = (&self.binance, &self.binance_usdc) {
            if (ts - bt.recv_ts) < 1.5
                && (ts - bc.recv_ts) < 1.5
                && bt.mid.is_finite()
                && bc.mid.is_finite()
                && bt.mid > 0.0
                && bc.mid > 0.0
            {
                let inst = bt.mid - bc.mid;
                self.last_inst_basis_usdt_usdc = Some(inst);
                if self.last_usdt_usdc_basis_sec.map(|s| sec > s).unwrap_or(true) {
                    let next = match self.ema_basis_usdt_usdc {
                        Some(prev) => 0.9995 * prev + 0.0005 * inst,
                        None => inst,
                    };
                    self.ema_basis_usdt_usdc = Some(next);
                    self.last_usdt_usdc_basis_sec = Some(sec);
                }
            }
        }

        let bt_fresh = self
            .binance
            .as_ref()
            .filter(|q| (ts - q.recv_ts) < 2.5 && q.mid.is_finite() && q.mid > 0.0);
        let bc_fresh = self
            .binance_usdc
            .as_ref()
            .filter(|q| (ts - q.recv_ts) < 2.5 && q.mid.is_finite() && q.mid > 0.0);

        let (mid, spread) = match (bt_fresh, bc_fresh) {
            (Some(bt), Some(bc)) => {
                let slow_b = self.ema_basis_usdt_usdc.unwrap_or(bt.mid - bc.mid);
                let bt_norm = bt.mid - slow_b;
                (0.50 * bt_norm + 0.50 * bc.mid, 0.50 * bt.spread + 0.50 * bc.spread)
            }
            (Some(bt), None) => {
                let basis = self.ema_basis_usdt_usdc.unwrap_or(0.0);
                (bt.mid - basis, bt.spread)
            }
            (None, Some(bc)) => (bc.mid, bc.spread),
            (None, None) => return,
        };

        if !mid.is_finite() || mid <= 0.0 || !spread.is_finite() {
            return;
        }
        self.last_spot_mid = mid;
        self.last_spot_spread = spread.max(0.0);
        self.record_price_1s(sec, mid);
        self.vol_tracker.update_1s(mid, sec);
    }

    pub fn record_price_1s(&mut self, sec: i64, price: f64) {
        if price <= 0.0 || !price.is_finite() {
            return;
        }
        if let Some((last_sec, last_p)) = self.price_history_1s.back_mut() {
            if sec < *last_sec {
                return;
            }
            if *last_sec == sec {
                *last_p = price;
                return;
            }
        }
        self.price_history_1s.push_back((sec, price));
        while self.price_history_1s.len() > 1200 {
            self.price_history_1s.pop_front();
        }
    }

    pub fn recent_adverse_spot_move(
        &self,
        dir: &str,
        now_sec: i64,
        lookback_secs: i64,
        spot_now: f64,
    ) -> f64 {
        if spot_now <= 0.0 || lookback_secs <= 0 {
            return 0.0;
        }
        let target = now_sec - lookback_secs;
        let min_sec = target - 5;
        let mut ref_px: Option<f64> = None;
        for &(ts, px) in self.price_history_1s.iter().rev() {
            if ts > target {
                continue;
            }
            if ts < min_sec {
                break;
            }
            ref_px = Some(px);
            break;
        }
        let Some(past) = ref_px else {
            return 0.0;
        };
        if dir == "UP" {
            (past - spot_now).max(0.0)
        } else {
            (spot_now - past).max(0.0)
        }
    }

    pub fn record_perp_tick(&mut self, ts: f64, mid: f64) {
        if !mid.is_finite() || mid <= 0.0 {
            return;
        }
        let q = &mut self.perp_hist;
        if let Some((last_ts, last_mid)) = q.back_mut() {
            if ts < *last_ts {
                return;
            }
            if (ts - *last_ts) < 0.015 {
                // Keep bucket anchor timestamp fixed so high-frequency bursts still append history samples
                *last_mid = mid;
                return;
            }
        }
        q.push_back((ts, mid));
        while let Some(&(t0, _)) = q.front() {
            if ts - t0 > 5.0 || q.len() > 600 {
                q.pop_front();
            } else {
                break;
            }
        }
    }

    pub fn perp_adverse_move_bps(&self, dir: &str, now_ts: f64, win_s: f64) -> f64 {
        let q = &self.perp_hist;
        let Some(&(t_now, p_now)) = q.back() else {
            return 0.0;
        };
        if now_ts - t_now > 2.0 || p_now <= 0.0 {
            return 0.0;
        }
        let target = t_now - win_s;
        let mut ref_p: Option<f64> = None;
        for &(t, p) in q.iter().rev() {
            if t <= target {
                ref_p = Some(p);
                break;
            }
        }
        let Some(p_old) = ref_p.or_else(|| {
            q.front()
                .filter(|&&(t, _)| t_now - t >= win_s * 0.6)
                .map(|x| x.1)
        }) else {
            return 0.0;
        };
        if p_old <= 0.0 {
            return 0.0;
        }
        let ret_bps = (p_now - p_old) / p_old * 10_000.0;
        if dir == "UP" {
            (-ret_bps).max(0.0)
        } else {
            ret_bps.max(0.0)
        }
    }

    pub fn twap60_at_with_exactness(&self, end_sec: i64) -> (Option<f64>, bool) {
        let aligned_end = end_sec - CHAINLINK_TWAP_LAG_SECS;
        let start = aligned_end - 59;
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &(ts, p) in self.price_history_1s.iter().rev() {
            if ts < start {
                break;
            }
            if ts <= aligned_end {
                sum += p;
                cnt += 1;
            }
        }
        if cnt >= 25 {
            return (Some(sum / cnt as f64), true);
        }
        let minute_key = ((end_sec - 60) / 60) * 60;
        (self.candle_twap_fallback.get(&minute_key).copied(), false)
    }

    pub fn twap60_at(&self, end_sec: i64) -> Option<f64> {
        self.twap60_at_with_exactness(end_sec).0
    }

    pub fn twap_so_far(&self, close_sec: i64, now_sec: i64) -> Option<f64> {
        let aligned_end = close_sec - CHAINLINK_TWAP_LAG_SECS;
        let start = aligned_end - 59;
        let eff_now = now_sec.min(aligned_end);
        if eff_now < start {
            return None;
        }
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &(ts, p) in self.price_history_1s.iter().rev() {
            if ts < start {
                break;
            }
            if ts <= eff_now {
                sum += p;
                cnt += 1;
            }
        }
        if cnt > 0 {
            Some(sum / cnt as f64)
        } else {
            None
        }
    }

    pub fn effective_chainlink_offset(&self) -> f64 {
        self.ema_basis_cex_chainlink
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(-CHAINLINK_BASIS_MAX_CLAMP_USD, CHAINLINK_BASIS_MAX_CLAMP_USD))
            .unwrap_or(0.0)
    }

    pub fn basis_drift_usd(&self) -> f64 {
        match (self.last_inst_basis_usdt_usdc, self.ema_basis_usdt_usdc) {
            (Some(inst), Some(ema)) => (inst - ema).abs() * 0.5,
            _ => 0.0,
        }
    }

    /// Independent fail-closed health check for a secondary asset (Binance spot fresh + Polymarket L2 book fresh).
    pub fn is_healthy(&self, now_ts: f64, timeout_ms: i64, max_lag_ms: i64) -> bool {
        let quote_ok = |q_opt: &Option<CexQuote>| -> bool {
            match q_opt {
                Some(q) => {
                    let age = ((now_ts - q.recv_ts) * 1000.0) as i64;
                    let lag_ok = q
                        .exchange_ts
                        .map(|ex| ((q.recv_ts - ex).abs() * 1000.0) as i64 <= max_lag_ms * 4)
                        .unwrap_or(true);
                    age <= timeout_ms && lag_ok && q.mid.is_finite() && q.mid > 0.0
                }
                None => false,
            }
        };
        let spot_ok = quote_ok(&self.binance) || quote_ok(&self.binance_usdc);
        let book_ok = match &self.active_window {
            Some(w) if w.last_book_ts > 0.0 => {
                let age = ((now_ts - w.last_book_ts) * 1000.0) as i64;
                age <= timeout_ms * 2
            }
            _ => false,
        };
        spot_ok && book_ok && self.last_spot_mid > 0.0
    }

    pub fn summary(&self, now_ts: f64, cfg: &AppConfig) -> ExtraAssetSummary {
        let healthy = self.is_healthy(
            now_ts,
            cfg.feed_heartbeat_timeout_ms as i64,
            cfg.feed_max_clock_lag_ms as i64,
        );
        ExtraAssetSummary {
            asset: self.asset.clone(),
            healthy,
            spot_mid: self.last_spot_mid,
            spot_spread: self.last_spot_spread,
            sigma_ewma: self
                .vol_tracker
                .pricing_sigma_for_mode(&cfg.vol_model, cfg.har_rv_floor),
            vol_quantile: self.vol_tracker.current_quantile(),
            window_id: self.active_window.as_ref().map(|w| w.window_id.clone()),
            strike_k: self.active_window.as_ref().and_then(|w| w.strike_k),
            official_strike_locked: self
                .active_window
                .as_ref()
                .map(|w| w.official_strike_k.is_some())
                .unwrap_or(false),
            time_remaining_s: self
                .active_window
                .as_ref()
                .map(|w| (w.close_ts - now_ts).max(0.0))
                .unwrap_or(0.0),
            up_best_ask: self
                .active_window
                .as_ref()
                .and_then(|w| w.up_asks.first())
                .map(|l| l.price),
            down_best_ask: self
                .active_window
                .as_ref()
                .and_then(|w| w.down_asks.first())
                .map(|l| l.price),
            last_eval: self.last_eval.clone(),
        }
    }
}

#[derive(Clone)]
pub struct CachedApiMetrics {
    pub cached_at_ts: f64,
    pub plan_c: db::LedgerMetrics,
    pub plan_b: db::LedgerMetrics,
    pub probe: db::LedgerMetrics,
    pub maker: db::LedgerMetrics,
    pub trades: Vec<db::RecentTradeRow>,
    pub maker_trades: Vec<db::RecentTradeRow>,
    pub events: Vec<db::SystemEventRow>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CexQuote {
    pub bid: f64,
    pub ask: f64,
    pub mid: f64,
    pub spread: f64,
    pub exchange_ts: Option<f64>,
    pub recv_ts: f64,
    pub alive_ts: f64,
}

/// Resting virtual Post-Only Maker limit bid tracked in memory until realistically
/// filled through on Polymarket L2 CLOB or canceled (with realistic post & cancel latency).
#[derive(Debug, Clone)]
pub struct PendingMakerOrder {
    pub trade_uid: String,
    pub window_id: String,
    pub direction: &'static str,
    pub bucket_id: String,
    pub bucket_state_at_sig: String,
    pub signal_ts: f64,
    pub active_from_ts: f64,
    pub cancel_effective_ts: Option<f64>,
    pub time_remaining_s: f64,
    pub spot_s_at_sig: f64,
    pub cex_spread_at_sig: f64,
    pub strike_k: f64,
    pub sigma_ewma: f64,
    pub vol_quantile: f64,
    pub d2: f64,
    pub p_fair: f64,
    pub p_true: f64,
    pub limit_price: f64,
    pub target_shares: f64,
    pub target_notional_usd: f64,
    pub kelly_fraction: f64,
    pub w_k_at_sig: f64,
    pub latency_ms: u64,
    pub latency_breakdown: ExecutionLatencyBreakdown,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ActiveWindow {
    pub window_id: String,
    pub condition_id: String,
    pub up_token_id: String,
    pub down_token_id: String,
    /// Polymarket V2/V3 position IDs from Gamma `positionIds` (selects Exchange V3 signing when present)
    pub up_position_id: Option<String>,
    pub down_position_id: Option<String>,
    /// Live Gamma `orderMinSize` in shares (5.0 on current ETH 5m markets)
    pub order_min_size: f64,
    /// Live Gamma `orderPriceMinTickSize` (0.001 on current ETH 5m markets)
    pub tick_size: f64,
    /// Live Gamma `negRisk` flag
    pub neg_risk: bool,
    pub open_ts: f64,
    pub close_ts: f64,
    /// Live Gamma feeSchedule.rate for this market (ETH 5m = 0.01, BTC 5m = 0.05)
    pub taker_fee_rate: f64,
    /// Live Gamma feeSchedule.rebateRate for this market (verified 0.20)
    pub maker_rebate_rate: f64,
    pub strike_k: Option<f64>,
    pub strike_k_is_exact: bool,
    /// Official 12-decimal Chainlink priceToBeat from Gamma eventMetadata once published
    pub official_strike_k: Option<f64>,
    /// Local CEX TWAP60(open_ts) - official_strike_k to anchor live spot/TWAP into Chainlink USD space
    pub chainlink_basis_offset: Option<f64>,
    pub up_asks: Vec<BookLevel>,
    pub up_bids: Vec<BookLevel>,
    pub down_asks: Vec<BookLevel>,
    pub down_bids: Vec<BookLevel>,
    #[serde(skip)]
    pub up_ask_hist: VecDeque<(f64, f64)>,
    #[serde(skip)]
    pub down_ask_hist: VecDeque<(f64, f64)>,
    pub last_book_ts: f64,
    pub ws_last_ts: f64,
    pub book_source: String,
}

impl ActiveWindow {
    pub fn record_best_asks(&mut self, ts: f64) {
        if let Some(a) = self.up_asks.first() {
            if a.price.is_finite() && a.price > 0.0 && a.price < 1.0 {
                let skip = self
                    .up_ask_hist
                    .back()
                    .map(|&(last_ts, last_px)| {
                        (last_px - a.price).abs() < 1e-12 && (ts - last_ts) < 0.10
                    })
                    .unwrap_or(false);
                if !skip {
                    self.up_ask_hist.push_back((ts, a.price));
                    while let Some(&(t, _)) = self.up_ask_hist.front() {
                        if ts - t > 3.5 || self.up_ask_hist.len() > 200 {
                            self.up_ask_hist.pop_front();
                        } else {
                            break;
                        }
                    }
                }
            }
        }
        if let Some(a) = self.down_asks.first() {
            if a.price.is_finite() && a.price > 0.0 && a.price < 1.0 {
                let skip = self
                    .down_ask_hist
                    .back()
                    .map(|&(last_ts, last_px)| {
                        (last_px - a.price).abs() < 1e-12 && (ts - last_ts) < 0.10
                    })
                    .unwrap_or(false);
                if !skip {
                    self.down_ask_hist.push_back((ts, a.price));
                    while let Some(&(t, _)) = self.down_ask_hist.front() {
                        if ts - t > 3.5 || self.down_ask_hist.len() > 200 {
                            self.down_ask_hist.pop_front();
                        } else {
                            break;
                        }
                    }
                }
            }
        }
    }

    /// Maximum drop from peak best_ask over the trailing `lookback_s` seconds to `cur_ask`.
    pub fn recent_ask_drop(&self, direction: &str, now_ts: f64, lookback_s: f64, cur_ask: f64) -> f64 {
        let hist = if direction == "UP" {
            &self.up_ask_hist
        } else {
            &self.down_ask_hist
        };
        let mut peak = cur_ask;
        for &(t, px) in hist.iter().rev() {
            if now_ts - t > lookback_s {
                break;
            }
            if px > peak {
                peak = px;
            }
        }
        (peak - cur_ask).max(0.0)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FeedHealth {
    pub binance_ok: bool,
    pub coinbase_ok: bool,
    pub polymarket_ok: bool,
    pub all_healthy: bool,
    pub status: String,
    pub binance_age_ms: i64,
    pub coinbase_age_ms: i64,
    pub polymarket_age_ms: i64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct EvalTelemetry {
    pub eval_ts: f64,
    pub window_id: String,
    pub time_remaining_s: f64,
    pub spot_usd: f64,
    pub basis_bn_cb: f64,
    pub strike_k: f64,
    pub official_strike_locked: bool,
    pub chainlink_basis_offset: Option<f64>,
    pub mu_twap: f64,
    pub t_eff_s: f64,
    pub sigma_eff: f64,
    pub vol_quantile: f64,
    pub up_p_fair: f64,
    pub up_best_ask: Option<f64>,
    pub up_ev: Option<f64>,
    pub dn_p_fair: f64,
    pub dn_best_ask: Option<f64>,
    pub dn_ev: Option<f64>,
    pub status_reason: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClobRttProbeState {
    pub enabled: bool,
    pub status: String, // "LIVE" | "FALLBACK" | "DISABLED"
    pub last_rtt_ms: Option<f64>,
    pub ewma_rtt_ms: Option<f64>,
    pub min_rtt_ms: Option<f64>,
    pub max_rtt_ms: Option<f64>,
    pub samples: u64,
    pub failures: u64,
    pub last_probe_ts: Option<f64>,
}

impl ClobRttProbeState {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            status: if enabled {
                "FALLBACK".to_string()
            } else {
                "DISABLED".to_string()
            },
            last_rtt_ms: None,
            ewma_rtt_ms: None,
            min_rtt_ms: None,
            max_rtt_ms: None,
            samples: 0,
            failures: 0,
            last_probe_ts: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionLatencyTelemetry {
    pub model: String,
    pub probe: ClobRttProbeState,
    pub sample_count: u64,
    pub avg_total_ms: f64,
    pub p50_ms: u64,
    pub p95_ms: u64,
    pub tail_spike_count: u64,
    pub last_order: Option<ExecutionLatencyBreakdown>,
}

pub struct InnerState {
    pub binance: Option<CexQuote>,
    pub binance_usdc: Option<CexQuote>,
    pub coinbase: Option<CexQuote>,
    pub active_window: Option<ActiveWindow>,
    pub vol_tracker: EwmaVolTracker,
    pub calibration: CalibrationModel,
    pub bandit: BanditManager,
    pub watchdog: HardWatchdog,
    pub db: Connection,
    pub last_feed_healthy: bool,
    pub last_spot_mid: f64,
    pub last_spot_spread: f64,
    pub ema_basis_bn_cb: Option<f64>,
    pub last_inst_basis: Option<f64>,
    /// Slow 1Hz EMA of (Binance BTCUSDT - Binance BTCUSDC) for level-neutral 50/50 composite
    pub ema_basis_usdt_usdc: Option<f64>,
    pub last_inst_basis_usdt_usdc: Option<f64>,
    pub last_usdt_usdc_basis_sec: Option<i64>,
    /// Rolling EMA of (local_CEX_TWAP60(open_ts) - official_Chainlink_priceToBeat)
    pub ema_basis_cex_chainlink: Option<f64>,
    pub plan_c_bankroll: f64,
    pub plan_b_bankroll: f64,
    pub maker_bankroll: f64,
    pub active_maker_order: Option<PendingMakerOrder>,
    /// Two-sided wide-spread Post-Only Maker slots (v10 complete-set MM)
    pub active_maker_up: Option<PendingMakerOrder>,
    pub active_maker_dn: Option<PendingMakerOrder>,
    /// Per-window net filled shares for two-sided Maker (+ = long UP, - = long DN)
    pub maker_window_inv: HashMap<String, f64>,
    /// Rolling trailing 5s millisecond Binance Futures Perp mid-price history
    pub perp_asset_hist: VecDeque<(f64, f64)>,
    pub perp_btc_hist: VecDeque<(f64, f64)>,
    pub perp_last_recv_ts: f64,
    /// Tracks settled/filled or in-flight direction per "ledger:window_id" to forbid opposing hedges
    pub filled_window_dir: HashMap<String, String>,
    /// 1-second sampled basis-neutral BTC/USD history (unix_sec, price)
    pub price_history_1s: VecDeque<(i64, f64)>,
    /// Seeded 1-minute Coinbase TWAP proxy keyed by minute start unix_sec
    pub candle_twap_fallback: BTreeMap<i64, f64>,
    pub last_eval: Option<EvalTelemetry>,
    pub last_eval_us: u64,
    pub clob_rtt: ClobRttProbeState,
    pub recent_exec_latencies: VecDeque<ExecutionLatencyBreakdown>,
    pub exec_latency_samples: u64,
    pub exec_latency_tail_spikes: u64,
    pub last_exec_latency: Option<ExecutionLatencyBreakdown>,
    pub notify_sent_count: u64,
    pub notify_failed_count: u64,
    pub runtime_notify: RuntimeNotifyConfig,
    pub last_notify_test_ts: f64,
    pub pending_markouts: bool,
    pub metrics_cache: Option<CachedApiMetrics>,
    pub started_at_ts: f64,
    /// Isolated per-asset state for simultaneous secondary 5m markets (e.g. "btc", "sol")
    pub extra_assets: HashMap<String, ExtraAssetState>,
    /// Committed/in-flight USD exposure per "{ledger_type}:{bucket_open_sec}" across all assets
    pub bucket_exposure_usd: HashMap<String, f64>,
    /// Committed/in-flight trade count per "{ledger_type}:{bucket_open_sec}" across all assets
    pub bucket_trade_count: HashMap<String, usize>,
}

impl InnerState {
    /// Returns live read-only CLOB `GET /time` EWMA RTT in ms when probe is enabled and fresh (<= 120s).
    pub fn fresh_clob_rtt_ms(&self, now_ts: f64) -> Option<f64> {
        if !self.clob_rtt.enabled {
            return None;
        }
        let fresh = self
            .clob_rtt
            .last_probe_ts
            .map(|t| (now_ts - t) <= 120.0)
            .unwrap_or(false);
        if fresh {
            self.clob_rtt.ewma_rtt_ms
        } else {
            None
        }
    }

    pub fn record_exec_latency(&mut self, bd: ExecutionLatencyBreakdown) {
        self.exec_latency_samples += 1;
        if bd.tail_ms > 0 {
            self.exec_latency_tail_spikes += 1;
        }
        self.last_exec_latency = Some(bd.clone());
        self.recent_exec_latencies.push_back(bd);
        while self.recent_exec_latencies.len() > 200 {
            self.recent_exec_latencies.pop_front();
        }
    }

    pub fn execution_latency_snapshot(&self, now_ts: f64) -> ExecutionLatencyTelemetry {
        let mut probe = self.clob_rtt.clone();
        if !probe.enabled {
            probe.status = "DISABLED".to_string();
        } else if self.fresh_clob_rtt_ms(now_ts).is_some() {
            probe.status = "LIVE".to_string();
        } else {
            probe.status = "FALLBACK".to_string();
        }

        let (avg_total_ms, p50_ms, p95_ms) = if self.recent_exec_latencies.is_empty() {
            (0.0, 0, 0)
        } else {
            let mut totals: Vec<u64> = self
                .recent_exec_latencies
                .iter()
                .map(|x| x.total_ms)
                .collect();
            totals.sort_unstable();
            let sum: u64 = totals.iter().sum();
            let avg = sum as f64 / totals.len() as f64;
            let p50 = totals[totals.len() / 2];
            let p95_idx = ((totals.len() * 95) / 100).min(totals.len() - 1);
            let p95 = totals[p95_idx];
            (avg, p50, p95)
        };

        ExecutionLatencyTelemetry {
            model: "3-stage: sign + live_clob_rtt_submit + queue + tail_spike".to_string(),
            probe,
            sample_count: self.exec_latency_samples,
            avg_total_ms,
            p50_ms,
            p95_ms,
            tail_spike_count: self.exec_latency_tail_spikes,
            last_order: self.last_exec_latency.clone(),
        }
    }

    pub fn record_price_1s(&mut self, sec: i64, price: f64) {
        if price <= 0.0 || !price.is_finite() {
            return;
        }
        if let Some((last_sec, last_p)) = self.price_history_1s.back_mut() {
            if sec < *last_sec {
                return;
            }
            if *last_sec == sec {
                *last_p = price;
                return;
            }
        }
        self.price_history_1s.push_back((sec, price));
        while self.price_history_1s.len() > 1200 {
            self.price_history_1s.pop_front();
        }
    }

    /// Net adverse BTC spot move (USD >= 0) against `dir` over the last `lookback_secs`.
    /// For "UP": `max(0, spot(t - lookback) - spot_now)`; for "DOWN": `max(0, spot_now - spot(t - lookback))`.
    pub fn recent_adverse_spot_move(
        &self,
        dir: &str,
        now_sec: i64,
        lookback_secs: i64,
        spot_now: f64,
    ) -> f64 {
        if spot_now <= 0.0 || lookback_secs <= 0 {
            return 0.0;
        }
        let target = now_sec - lookback_secs;
        let min_sec = target - 5;
        let mut ref_px: Option<f64> = None;
        for &(ts, px) in self.price_history_1s.iter().rev() {
            if ts > target {
                continue;
            }
            if ts < min_sec {
                break;
            }
            ref_px = Some(px);
            break;
        }
        let Some(past) = ref_px else {
            return 0.0;
        };
        if dir == "UP" {
            (past - spot_now).max(0.0)
        } else {
            (spot_now - past).max(0.0)
        }
    }

    /// Records a millisecond Binance Futures Perp mid-price tick (trimmed to trailing 5s, capped at 600).
    pub fn record_perp_tick(&mut self, is_btc: bool, ts: f64, mid: f64) {
        if !mid.is_finite() || mid <= 0.0 {
            return;
        }
        if ts > self.perp_last_recv_ts {
            self.perp_last_recv_ts = ts;
        }
        let q = if is_btc {
            &mut self.perp_btc_hist
        } else {
            &mut self.perp_asset_hist
        };
        if let Some((last_ts, last_mid)) = q.back_mut() {
            if ts < *last_ts {
                return;
            }
            if (ts - *last_ts) < 0.015 {
                // Keep bucket anchor timestamp fixed so high-frequency bursts still append history samples
                *last_mid = mid;
                return;
            }
        }
        q.push_back((ts, mid));
        while let Some(&(t0, _)) = q.front() {
            if ts - t0 > 5.0 || q.len() > 600 {
                q.pop_front();
            } else {
                break;
            }
        }
    }

    /// Net adverse Binance Futures Perp move in basis points (>= 0) against `dir` over trailing `win_s`.
    /// Returns `(asset_adv_bps, btc_adv_bps)`; stale feeds (> 2.0s) gracefully return 0.0.
    pub fn perp_adverse_move_bps(&self, dir: &str, now_ts: f64, win_s: f64) -> (f64, f64) {
        let calc = |q: &VecDeque<(f64, f64)>| -> f64 {
            let Some(&(t_now, p_now)) = q.back() else {
                return 0.0;
            };
            if now_ts - t_now > 2.0 || p_now <= 0.0 {
                return 0.0;
            }
            let target = t_now - win_s;
            let mut ref_p: Option<f64> = None;
            for &(t, p) in q.iter().rev() {
                if t <= target {
                    ref_p = Some(p);
                    break;
                }
            }
            let Some(p_old) = ref_p.or_else(|| q.front().filter(|&&(t, _)| t_now - t >= win_s * 0.6).map(|x| x.1)) else {
                return 0.0;
            };
            if p_old <= 0.0 {
                return 0.0;
            }
            let ret_bps = (p_now - p_old) / p_old * 10_000.0;
            if dir == "UP" {
                (-ret_bps).max(0.0)
            } else {
                ret_bps.max(0.0)
            }
        };
        (calc(&self.perp_asset_hist), calc(&self.perp_btc_hist))
    }

    /// Trailing 60s TWAP aligned to Chainlink's empirically verified 5s lag:
    /// average of [end_sec - 64, end_sec - 5] (reduces MAE vs official priceToBeat from $2.17 to $1.34).
    /// Returns `(twap_opt, is_exact)` where `is_exact` is true only when backed by >= 25 real 1s ticks.
    pub fn twap60_at_with_exactness(&self, end_sec: i64) -> (Option<f64>, bool) {
        let aligned_end = end_sec - CHAINLINK_TWAP_LAG_SECS;
        let start = aligned_end - 59;
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &(ts, p) in self.price_history_1s.iter().rev() {
            if ts < start {
                break;
            }
            if ts <= aligned_end {
                sum += p;
                cnt += 1;
            }
        }
        if cnt >= 25 {
            return (Some(sum / cnt as f64), true);
        }
        // Fallback: 1-minute candle covering [end_sec - 60, end_sec)
        let minute_key = ((end_sec - 60) / 60) * 60;
        (self.candle_twap_fallback.get(&minute_key).copied(), false)
    }

    pub fn twap60_at(&self, end_sec: i64) -> Option<f64> {
        self.twap60_at_with_exactness(end_sec).0
    }

    /// Average of realized ticks inside the closing Chainlink-aligned 60s TWAP window
    /// `[close_sec - 64, min(close_sec - 5, now_sec)]`.
    pub fn twap_so_far(&self, close_sec: i64, now_sec: i64) -> Option<f64> {
        let aligned_end = close_sec - CHAINLINK_TWAP_LAG_SECS;
        let start = aligned_end - 59;
        let eff_now = now_sec.min(aligned_end);
        if eff_now < start {
            return None;
        }
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &(ts, p) in self.price_history_1s.iter().rev() {
            if ts < start {
                break;
            }
            if ts <= eff_now {
                sum += p;
                cnt += 1;
            }
        }
        if cnt > 0 {
            Some(sum / cnt as f64)
        } else {
            None
        }
    }

    /// Smooth slow-EMA CEX-to-Chainlink offset (0.85/0.15 EMA, clamped to ±$50).
    /// Applying the smoothed EMA directly removes both the one-sided directional bias inside
    /// [-$2.50, +$2.50] and the discontinuous jump at the deadband cliff.
    pub fn effective_chainlink_offset(&self) -> f64 {
        self.ema_basis_cex_chainlink
            .filter(|v| v.is_finite())
            .map(|v| v.clamp(-CHAINLINK_BASIS_MAX_CLAMP_USD, CHAINLINK_BASIS_MAX_CLAMP_USD))
            .unwrap_or(0.0)
    }

    pub fn basis_drift_usd(&self) -> f64 {
        match (self.last_inst_basis_usdt_usdc, self.ema_basis_usdt_usdc) {
            (Some(inst), Some(ema)) => (inst - ema).abs() * 0.5,
            _ => match (self.last_inst_basis, self.ema_basis_bn_cb) {
                (Some(inst), Some(ema)) => (inst - ema).abs(),
                _ => 0.0,
            },
        }
    }
}

#[derive(Clone)]
pub struct AppState {
    pub cfg: Arc<AppConfig>,
    pub inner: Arc<Mutex<InnerState>>,
    pub live_executor: Arc<crate::live_exec::LiveExecutor>,
    pub eval_notify: Arc<Notify>,
    pub window_notify: Arc<Notify>,
    pub extra_window_notify: Arc<Notify>,
    pub notify_tx: mpsc::Sender<NotifyMessage>,
    pub notify_config_notify: Arc<Notify>,
}

impl AppState {
    pub fn new(cfg: AppConfig) -> Result<(Self, mpsc::Receiver<NotifyMessage>)> {
        let (conn, archived_from) = init_db_with_epoch(
            &cfg.db_path(),
            &cfg.ledger_epoch,
            STRATEGY_VERSION,
            cfg.initial_bankroll,
        )?;
        let mut bandit = BanditManager::new(cfg.base_edge);

        let saved = db::load_buckets(&conn)?;
        let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
        if saved.is_empty() {
            for b in bandit.snapshot_sorted() {
                db::save_bucket(&conn, &b, now_ts)?;
            }
        } else {
            for mut b in saved {
                // Re-sync derived min_edge_k with current configured base_edge & w_k on startup
                let expected_min_edge = bandit.effective_min_edge(b.w_k, b.state);
                if (b.min_edge_k - expected_min_edge).abs() > 1e-9 {
                    b.min_edge_k = expected_min_edge;
                    let _ = db::save_bucket(&conn, &b, now_ts);
                }
                bandit.buckets.insert(b.bucket_id.clone(), b);
            }
        }

        let plan_c_bankroll = db::compute_ledger_metrics(&conn, "plan_c", cfg.initial_bankroll)
            .map(|m| m.bankroll)
            .unwrap_or(cfg.initial_bankroll);
        let plan_b_bankroll = db::compute_ledger_metrics(&conn, "plan_b", cfg.initial_bankroll)
            .map(|m| m.bankroll)
            .unwrap_or(cfg.initial_bankroll);
        let maker_bankroll = db::compute_ledger_metrics(&conn, "maker", cfg.initial_bankroll)
            .map(|m| m.bankroll)
            .unwrap_or(cfg.initial_bankroll);

        let pending_markouts: bool = conn
            .query_row(
                "SELECT EXISTS(SELECT 1 FROM markouts m JOIN paper_trades t ON t.trade_uid = m.trade_uid WHERE t.fill_status = 'FILLED' AND t.won IS NULL AND (m.ts_3s IS NULL OR m.ts_10s IS NULL) AND t.fill_ts >= ?1)",
                rusqlite::params![now_ts - 180.0],
                |r| r.get::<_, i64>(0),
            )
            .map(|v| v != 0)
            .unwrap_or(false);

        let mut filled_window_dir = HashMap::new();
        let mut bucket_exposure_usd: HashMap<String, f64> = HashMap::new();
        let mut bucket_trade_count: HashMap<String, usize> = HashMap::new();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT ledger_type, window_id, direction, COALESCE(notional_usd, 0.0), settled_ts FROM paper_trades WHERE fill_status = 'FILLED' AND ledger_type IN ('plan_b', 'plan_c') AND (settled_ts IS NULL OR signal_ts >= ?1)",
        ) {
            if let Ok(rows) = stmt.query_map(rusqlite::params![now_ts - 3600.0], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, f64>(3)?,
                    r.get::<_, Option<f64>>(4)?,
                ))
            }) {
                for row in rows.flatten() {
                    filled_window_dir.insert(format!("{}:{}", row.0, row.1), row.2);
                    if let Some(open_sec) = bucket_sec_from_window_id(&row.1) {
                        let bkt_key = format!("{}:{}", row.0, open_sec);
                        *bucket_trade_count.entry(bkt_key.clone()).or_insert(0) += 1;
                        if row.4.is_none() && row.3.is_finite() && row.3 > 0.0 {
                            *bucket_exposure_usd.entry(bkt_key).or_insert(0.0) += row.3;
                        }
                    }
                }
            }
        }

        let calibration = CalibrationModel::load_or_default(&cfg.calibration_file);
        let mut watchdog = match db::load_watchdog(&conn) {
            Some(mut saved_wd) => {
                if !saved_wd.enabled_overridden {
                    saved_wd.enabled = cfg.watchdog_enabled;
                }
                saved_wd.max_daily_drawdown_pct = cfg.watchdog_max_daily_drawdown_pct;
                saved_wd.max_consec_losses = cfg.watchdog_max_consec_losses;
                saved_wd.consec_cooldown_mins = cfg.watchdog_consec_cooldown_mins;
                saved_wd.daily_peak_bankroll = saved_wd
                    .daily_peak_bankroll
                    .max(saved_wd.daily_start_bankroll)
                    .max(plan_c_bankroll);
                saved_wd.maybe_rollover_day(plan_c_bankroll);
                if !saved_wd.enabled {
                    saved_wd.disable();
                } else if saved_wd.kill_switch_active
                    && saved_wd.is_consec_limit_trip()
                    && saved_wd.triggered_at_ts.is_none()
                {
                    saved_wd.triggered_at_ts =
                        Some(chrono::Utc::now().timestamp_millis() as f64 / 1000.0);
                }
                saved_wd
            }
            None => {
                let mut wd = HardWatchdog::new(
                    plan_c_bankroll,
                    cfg.watchdog_max_daily_drawdown_pct,
                    cfg.watchdog_max_consec_losses,
                );
                wd.consec_cooldown_mins = cfg.watchdog_consec_cooldown_mins;
                if !cfg.watchdog_enabled {
                    wd.disable();
                }
                wd
            }
        };
        let _ = db::save_watchdog(&conn, &watchdog);
        // Ensure peak never sits below current bankroll on clean boot
        if watchdog.daily_peak_bankroll <= 0.0 {
            watchdog.daily_peak_bankroll = plan_c_bankroll;
            let _ = db::save_watchdog(&conn, &watchdog);
        }
        let vol_tracker = EwmaVolTracker::new(cfg.ewma_lambda, cfg.sigma_min);

        let mut extra_assets = HashMap::new();
        for asset_code in &cfg.extra_market_assets {
            extra_assets.insert(
                asset_code.clone(),
                ExtraAssetState::new(asset_code.clone(), cfg.ewma_lambda, cfg.sigma_min),
            );
        }

        if let Some(ref arch) = archived_from {
            db::log_event(
                &conn,
                "LEDGER_EPOCH_RESET",
                "INFO",
                &format!(
                    "Archived legacy DB -> {} | Reset ledgers & bankroll to ${:.2} (epoch={})",
                    arch, cfg.initial_bankroll, cfg.ledger_epoch
                ),
                None,
            );
        }

        let extra_label = if cfg.extra_market_assets.is_empty() {
            "none".to_string()
        } else {
            cfg.extra_market_assets
                .iter()
                .map(|a| a.to_ascii_uppercase())
                .collect::<Vec<_>>()
                .join("+")
        };

        db::log_event(
            &conn,
            "FEED_RECOVERED",
            "INFO",
            &format!(
                "Shadow engine {} (asset={}, extra={}, fee={:.2}%, epoch={}, 50/50 BN USDT+USDC + +{}s Chainlink TWAP60 lag + vol={} + smin={:.2}bp + dist={}({}) + CEX 5s/15s reversal guard + 3-stage exec latency sign=[{},{}]ms/probe={}/queue=[{},{}]ms/tail={:.0}%+[{},{}]ms) started (READ-ONLY). Bankroll=${:.2}, win=[{:.0},{:.0}]s, price=[{:.2},{:.2}], hi_max_s={:.0}s, edge={:.3}/{:.3}(>60s), alpha={:.2}, sp<={:.2}, confirm={:.1}s, max_slip={:.2}, cap={:.2}%/{:.2}%/{:.2}% (5m_bkt<={:.2}%, max_n={}), maker=[{:.2},{:.2}]<={:.0}s",
                STRATEGY_VERSION,
                cfg.asset_upper(),
                extra_label,
                cfg.taker_fee_rate * 100.0,
                cfg.ledger_epoch,
                CHAINLINK_TWAP_LAG_SECS,
                cfg.vol_model,
                cfg.sigma_min * 10_000.0,
                cfg.pricing_dist,
                cfg.student_t_scale_mode,
                cfg.sign_latency_min_ms,
                cfg.sign_latency_max_ms,
                cfg.clob_rtt_probe_enabled,
                cfg.queue_latency_min_ms,
                cfg.queue_latency_max_ms,
                cfg.tail_spike_prob * 100.0,
                cfg.tail_spike_min_ms,
                cfg.tail_spike_max_ms,
                plan_c_bankroll,
                cfg.window_min_secs,
                cfg.window_max_secs,
                cfg.price_min,
                cfg.price_max,
                cfg.high_price_max_secs,
                cfg.base_edge,
                cfg.pre_twap_min_edge,
                cfg.market_prior_alpha,
                cfg.max_entry_spread,
                cfg.entry_confirm_secs,
                cfg.max_adverse_fill_slippage,
                cfg.max_exposure_pct * 100.0,
                cfg.max_value_exposure_pct * 100.0,
                cfg.max_high_price_exposure_pct * 100.0,
                cfg.max_bucket_exposure_pct * 100.0,
                cfg.max_trades_per_bucket,
                cfg.maker_price_min,
                cfg.maker_price_max,
                cfg.maker_max_secs,
            ),
            None,
        );

        let clob_rtt_probe_enabled = cfg.clob_rtt_probe_enabled;
        let runtime_notify = load_runtime_config(&cfg.notifier_config_path(), &cfg);
        let live_executor = crate::live_exec::LiveExecutor::from_config(&cfg);
        let (notify_tx, notify_rx) = mpsc::channel(64);

        Ok((
            Self {
                cfg: Arc::new(cfg),
                live_executor,
                eval_notify: Arc::new(Notify::new()),
                window_notify: Arc::new(Notify::new()),
                extra_window_notify: Arc::new(Notify::new()),
                notify_tx,
                notify_config_notify: Arc::new(Notify::new()),
                inner: Arc::new(Mutex::new(InnerState {
                    binance: None,
                    binance_usdc: None,
                    coinbase: None,
                    active_window: None,
                    vol_tracker,
                    calibration,
                    bandit,
                    watchdog,
                    db: conn,
                    last_feed_healthy: false,
                    last_spot_mid: 0.0,
                    last_spot_spread: 0.0,
                    ema_basis_bn_cb: None,
                    last_inst_basis: None,
                    ema_basis_usdt_usdc: None,
                    last_inst_basis_usdt_usdc: None,
                    last_usdt_usdc_basis_sec: None,
                    ema_basis_cex_chainlink: None,
                    plan_c_bankroll,
                    plan_b_bankroll,
                    maker_bankroll,
                    active_maker_order: None,
                    active_maker_up: None,
                    active_maker_dn: None,
                    maker_window_inv: HashMap::new(),
                    perp_asset_hist: VecDeque::with_capacity(600),
                    perp_btc_hist: VecDeque::with_capacity(600),
                    perp_last_recv_ts: 0.0,
                    filled_window_dir,
                    price_history_1s: VecDeque::with_capacity(1200),
                    candle_twap_fallback: BTreeMap::new(),
                    last_eval: None,
                    last_eval_us: 0,
                    clob_rtt: ClobRttProbeState::new(clob_rtt_probe_enabled),
                    recent_exec_latencies: VecDeque::with_capacity(200),
                    exec_latency_samples: 0,
                    exec_latency_tail_spikes: 0,
                    last_exec_latency: None,
                    notify_sent_count: 0,
                    notify_failed_count: 0,
                    runtime_notify,
                    last_notify_test_ts: 0.0,
                    pending_markouts,
                    metrics_cache: None,
                    started_at_ts: now_ts,
                    extra_assets,
                    bucket_exposure_usd,
                    bucket_trade_count,
                })),
            },
            notify_rx,
        ))
    }

    /// Non-blocking enqueue for Discord / Bark / ntfy.sh notifications (never blocks engine loop).
    pub fn notify(&self, msg: NotifyMessage) {
        let _ = self.notify_tx.try_send(msg);
    }

    pub fn notification_telemetry(&self) -> NotificationTelemetry {
        let (sent_count, failed_count, rc) = {
            let inner = self.inner.lock().unwrap();
            (
                inner.notify_sent_count,
                inner.notify_failed_count,
                inner.runtime_notify.clone(),
            )
        };
        let eff_discord = rc.effective_discord_url(&self.cfg);
        NotificationTelemetry {
            discord_enabled: eff_discord.is_some(),
            discord_webhook_masked: eff_discord.as_deref().map(mask_discord_webhook_url),
            config_source: rc.config_source(&self.cfg).to_string(),
            admin_token_required: self.cfg.admin_token.is_some(),
            bark_enabled: self
                .cfg
                .bark_url
                .as_deref()
                .and_then(normalize_bark_url)
                .is_some(),
            ntfy_enabled: self
                .cfg
                .ntfy_url
                .as_deref()
                .and_then(split_ntfy_url)
                .is_some(),
            notify_on_fill: rc.notify_on_fill,
            notify_on_settle: rc.notify_on_settle,
            notify_on_alert: rc.notify_on_alert,
            summary_interval_mins: rc.summary_interval_mins,
            sent_count,
            failed_count,
        }
    }

    pub fn feed_health(&self) -> FeedHealth {
        let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
        let timeout_ms = self.cfg.feed_heartbeat_timeout_ms as i64;
        let max_lag_ms = self.cfg.feed_max_clock_lag_ms as i64;

        let inner = self.inner.lock().unwrap();
        let (b_ok, b_age) = match &inner.binance {
            Some(q) => {
                let age = ((now_ts - q.recv_ts) * 1000.0) as i64;
                let lag_ok = q
                    .exchange_ts
                    .map(|ex| ((q.recv_ts - ex).abs() * 1000.0) as i64 <= max_lag_ms * 4)
                    .unwrap_or(true);
                (age <= timeout_ms && lag_ok, age)
            }
            None => (false, -1),
        };
        let (c_ok, c_age) = match &inner.coinbase {
            Some(q) => {
                let quote_age = ((now_ts - q.recv_ts) * 1000.0) as i64;
                let alive_age = ((now_ts - q.alive_ts) * 1000.0) as i64;
                let lag_ok = q
                    .exchange_ts
                    .map(|ex| ((q.recv_ts - ex).abs() * 1000.0) as i64 <= max_lag_ms * 4)
                    .unwrap_or(true);
                // Allow quiet-market heartbeat to bridge up to 60s without a ticker print, never forever
                (alive_age <= timeout_ms && quote_age <= 60_000 && lag_ok, quote_age)
            }
            None => (false, -1),
        };
        let (p_ok, p_age) = match &inner.active_window {
            Some(w) if w.last_book_ts > 0.0 => {
                let age = ((now_ts - w.last_book_ts) * 1000.0) as i64;
                (age <= timeout_ms * 2, age)
            }
            _ => (false, -1),
        };

        let all = b_ok && c_ok && p_ok;
        let status = if all {
            "HEALTHY"
        } else if !b_ok && !c_ok && !p_ok {
            "WARMING_UP"
        } else {
            "DEGRADED_FAIL_CLOSED"
        };

        FeedHealth {
            binance_ok: b_ok,
            coinbase_ok: c_ok,
            polymarket_ok: p_ok,
            all_healthy: all,
            status: status.to_string(),
            binance_age_ms: b_age,
            coinbase_age_ms: c_age,
            polymarket_age_ms: p_age,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_window_detects_2s_ask_crash_and_ignores_old_peaks() {
        let mut w = ActiveWindow {
            down_asks: vec![BookLevel { price: 0.90, size: 10.0 }],
            ..Default::default()
        };
        w.record_best_asks(100.0);
        // Peak 0.5 seconds ago ($0.82) -> crashed to $0.75 at t=103.0 -> 7c drop
        w.down_asks = vec![BookLevel { price: 0.82, size: 10.0 }];
        w.record_best_asks(102.5);
        w.down_asks = vec![BookLevel { price: 0.75, size: 10.0 }];
        w.record_best_asks(103.0);

        let drop_2s = w.recent_ask_drop("DOWN", 103.0, 2.0, 0.75);
        assert!((drop_2s - 0.07).abs() < 1e-9, "expected 0.07 drop, got {drop_2s}");

        // Rising ask should report 0.0 drop
        let drop_up = w.recent_ask_drop("DOWN", 103.0, 2.0, 0.85);
        assert!(drop_up.abs() < 1e-9);
    }

    #[test]
    fn twap60_aligns_to_5s_chainlink_lag_and_ema_deadband() {
        let cfg = AppConfig::from_env().unwrap();
        let tmp = format!("/tmp/pm_state_test_{}.db", uuid::Uuid::new_v4());
        let conn = db::init_db(&tmp).unwrap();
        let mut inner = InnerState {
            binance: None,
            binance_usdc: None,
            coinbase: None,
            active_window: None,
            vol_tracker: EwmaVolTracker::new(cfg.ewma_lambda, cfg.sigma_min),
            calibration: CalibrationModel::default(),
            bandit: BanditManager::new(cfg.base_edge),
            watchdog: HardWatchdog::new(
                cfg.initial_bankroll,
                cfg.watchdog_max_daily_drawdown_pct,
                cfg.watchdog_max_consec_losses,
            ),
            db: conn,
            last_feed_healthy: false,
            last_spot_mid: 0.0,
            last_spot_spread: 0.0,
            ema_basis_bn_cb: None,
            last_inst_basis: None,
            ema_basis_usdt_usdc: None,
            last_inst_basis_usdt_usdc: None,
            last_usdt_usdc_basis_sec: None,
            ema_basis_cex_chainlink: Some(1.8),
            plan_c_bankroll: cfg.initial_bankroll,
            plan_b_bankroll: cfg.initial_bankroll,
            maker_bankroll: cfg.initial_bankroll,
            active_maker_order: None,
            active_maker_up: None,
            active_maker_dn: None,
            maker_window_inv: HashMap::new(),
            perp_asset_hist: VecDeque::new(),
            perp_btc_hist: VecDeque::new(),
            perp_last_recv_ts: 0.0,
            filled_window_dir: HashMap::new(),
            price_history_1s: VecDeque::new(),
            candle_twap_fallback: BTreeMap::new(),
            last_eval: None,
            last_eval_us: 0,
            clob_rtt: ClobRttProbeState::new(true),
            recent_exec_latencies: VecDeque::new(),
            exec_latency_samples: 0,
            exec_latency_tail_spikes: 0,
            last_exec_latency: None,
            notify_sent_count: 0,
            notify_failed_count: 0,
            runtime_notify: RuntimeNotifyConfig::from_app_cfg(&cfg),
            last_notify_test_ts: 0.0,
            pending_markouts: false,
            metrics_cache: None,
            started_at_ts: 0.0,
            extra_assets: HashMap::new(),
            bucket_exposure_usd: HashMap::new(),
            bucket_trade_count: HashMap::new(),
        };

        // Populate [1000 - 64 ..= 1000 - 5] with 50000.0 (verified +5s Chainlink lag) and
        // [996 ..= 1000] with 50500.0 to prove the final 5 unlagged seconds are excluded.
        for s in 936..=995 {
            inner.record_price_1s(s, 50000.0);
        }
        for s in 996..=1000 {
            inner.record_price_1s(s, 50500.0);
        }
        let (tw, exact) = inner.twap60_at_with_exactness(1000);
        assert!(exact);
        assert!((tw.unwrap() - 50000.0).abs() < 1e-6);

        // Smooth telemetry EMA clamps extremes cleanly
        assert!((inner.effective_chainlink_offset() - 1.8).abs() < 1e-12);
        inner.ema_basis_cex_chainlink = Some(-4.2);
        assert!((inner.effective_chainlink_offset() - (-4.2)).abs() < 1e-12);
        inner.ema_basis_cex_chainlink = Some(120.0);
        assert!((inner.effective_chainlink_offset() - 50.0).abs() < 1e-12);

        // CLOB RTT probe freshness window (<= 120s) + latency snapshot stats
        assert!(inner.fresh_clob_rtt_ms(1000.0).is_none());
        inner.clob_rtt.ewma_rtt_ms = Some(48.5);
        inner.clob_rtt.last_probe_ts = Some(950.0);
        assert_eq!(inner.fresh_clob_rtt_ms(1000.0), Some(48.5));
        assert!(inner.fresh_clob_rtt_ms(1100.0).is_none());
        let snap_live = inner.execution_latency_snapshot(1000.0);
        assert_eq!(snap_live.probe.status, "LIVE");
        let snap_stale = inner.execution_latency_snapshot(1100.0);
        assert_eq!(snap_stale.probe.status, "FALLBACK");

        // Pre-entry 5s / 15s CEX spot reversal detection
        inner.record_price_1s(1010, 50000.0);
        inner.record_price_1s(1015, 49985.0);
        let adv_up_5s = inner.recent_adverse_spot_move("UP", 1015, 5, 49985.0);
        let adv_dn_5s = inner.recent_adverse_spot_move("DOWN", 1015, 5, 49985.0);
        assert!((adv_up_5s - 15.0).abs() < 1e-6, "expected $15 drop against UP, got {adv_up_5s}");
        assert!(adv_dn_5s.abs() < 1e-6, "drop should be favorable (0 adverse) for DOWN, got {adv_dn_5s}");

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(format!("{tmp}-wal"));
        let _ = std::fs::remove_file(format!("{tmp}-shm"));
    }

    #[test]
    fn coinbase_quiet_heartbeat_bridge_does_not_trip_clock_lag() {
        let mut cfg = AppConfig::from_env().unwrap();
        let dir = format!("/tmp/pm_state_hb_test_{}", uuid::Uuid::new_v4());
        cfg.data_dir = dir.clone();
        cfg.calibration_file = format!("{dir}/calibration.json");
        let (state, _rx) = AppState::new(cfg).unwrap();

        let now = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
        {
            let mut inner = state.inner.lock().unwrap();
            inner.binance = Some(CexQuote {
                bid: 1545.0,
                ask: 1545.1,
                mid: 1545.05,
                spread: 0.1,
                exchange_ts: Some(now - 0.05),
                recv_ts: now - 0.02,
                alive_ts: now - 0.02,
            });
            // Quiet Coinbase ETH-USD: last ticker 12s ago (accurate clock), fresh heartbeat 0.5s ago
            inner.coinbase = Some(CexQuote {
                bid: 1544.0,
                ask: 1544.2,
                mid: 1544.1,
                spread: 0.2,
                exchange_ts: Some(now - 12.1),
                recv_ts: now - 12.0,
                alive_ts: now - 0.5,
            });
            inner.active_window = Some(ActiveWindow {
                window_id: "eth-updown-5m-test".to_string(),
                last_book_ts: now - 0.1,
                ..Default::default()
            });
        }
        let h = state.feed_health();
        assert!(h.coinbase_ok && h.all_healthy, "quiet heartbeat should stay healthy: {h:?}");

        // Stale heartbeat (>5s) must fail closed
        state.inner.lock().unwrap().coinbase.as_mut().unwrap().alive_ts = now - 6.0;
        let h_stale = state.feed_health();
        assert!(!h_stale.coinbase_ok && !h_stale.all_healthy);

        // Fresh heartbeat + genuine 10s transport/clock skew (recv_ts - exchange_ts = 10s) must fail closed
        {
            let mut inner = state.inner.lock().unwrap();
            let cb = inner.coinbase.as_mut().unwrap();
            cb.alive_ts = now - 0.2;
            cb.recv_ts = now - 1.0;
            cb.exchange_ts = Some(now - 11.0);
        }
        let h_skew = state.feed_health();
        assert!(!h_skew.coinbase_ok && !h_skew.all_healthy);

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn boot_clears_persisted_watchdog_lock_when_disabled() {
        let dir = format!("/tmp/pm_state_wd_off_test_{}", uuid::Uuid::new_v4());
        let mut cfg = AppConfig::from_env().unwrap();
        cfg.data_dir = dir.clone();
        cfg.calibration_file = format!("{dir}/calibration.json");
        cfg.watchdog_enabled = true;

        // First boot with watchdog enabled and simulate a persisted daily-drawdown lock
        {
            let (state, _rx) = AppState::new(cfg.clone()).unwrap();
            let mut inner = state.inner.lock().unwrap();
            assert!(inner.watchdog.enabled);
            assert!(inner.watchdog.on_plan_c_settlement(false, 190.0).is_some());
            assert!(inner.watchdog.kill_switch_active);
            let wd_snap = inner.watchdog.clone();
            db::save_watchdog(&inner.db, &wd_snap).unwrap();
        }

        // Reboot with watchdog disabled (not overridden) -> lock must clear in memory & SQLite, telemetry preserved
        cfg.watchdog_enabled = false;
        {
            let (state, _rx) = AppState::new(cfg.clone()).unwrap();
            let mut inner = state.inner.lock().unwrap();
            assert!(!inner.watchdog.enabled);
            assert!(!inner.watchdog.kill_switch_active);
            assert!(inner.watchdog.trigger_reason.is_none());
            assert!((inner.watchdog.daily_drawdown_pct - 0.05).abs() < 1e-9);
            let persisted = db::load_watchdog(&inner.db).expect("persisted watchdog");
            assert!(!persisted.enabled);
            assert!(!persisted.kill_switch_active);

            // Simulate user toggling Watchdog ON from the frontend UI (sets enabled_overridden = true)
            inner.watchdog.set_enabled(true);
            inner.watchdog.enabled_overridden = true;
            let wd_snap = inner.watchdog.clone();
            db::save_watchdog(&inner.db, &wd_snap).unwrap();
        }

        // Reboot again with env WATCHDOG_ENABLED=false -> UI override (enabled=true) must persist
        {
            let (state, _rx) = AppState::new(cfg).unwrap();
            let inner = state.inner.lock().unwrap();
            assert!(inner.watchdog.enabled);
            assert!(inner.watchdog.enabled_overridden);
            assert!(!inner.watchdog.kill_switch_active);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn perp_tick_burst_preserves_history_and_detects_crash() {
        let mut ea = ExtraAssetState::new("btc".to_string(), 0.96, 0.000025);
        // Simulate continuous 100Hz ticks (every 10ms) plunging -5 bps over 0.5s
        for i in 0..=50 {
            let ts = 1000.0 + i as f64 * 0.010;
            let mid = 50000.0 - i as f64 * 0.50; // -$25 (-5 bps)
            ea.record_perp_tick(ts, mid);
        }
        let adv = ea.perp_adverse_move_bps("UP", 1000.51, 0.45);
        assert!(adv > 4.0, "expected >4 bps adverse perp move during 100Hz burst, got {adv}");
        // Out-of-order stale tick must be ignored
        ea.record_perp_tick(1000.40, 50500.0);
        let adv_after = ea.perp_adverse_move_bps("UP", 1000.51, 0.45);
        assert!((adv_after - adv).abs() < 1e-9);
    }
}
