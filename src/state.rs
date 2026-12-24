use crate::config::AppConfig;
use crate::db::{self, init_db};
use crate::defense::{BanditManager, HardWatchdog};
use crate::pricing::{CalibrationModel, EwmaVolTracker};
use crate::simulator::BookLevel;
use anyhow::Result;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct CexQuote {
    pub bid: f64,
    pub ask: f64,
    pub mid: f64,
    pub spread: f64,
    pub exchange_ts: f64,
    pub recv_ts: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ActiveWindow {
    pub window_id: String,
    pub condition_id: String,
    pub up_token_id: String,
    pub down_token_id: String,
    pub open_ts: f64,
    pub close_ts: f64,
    pub strike_k: Option<f64>,
    pub up_asks: Vec<BookLevel>,
    pub up_bids: Vec<BookLevel>,
    pub down_asks: Vec<BookLevel>,
    pub down_bids: Vec<BookLevel>,
    pub last_book_ts: f64,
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

pub struct InnerState {
    pub binance: Option<CexQuote>,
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
    /// 1-second sampled basis-neutral BTC/USD history (unix_sec, price)
    pub price_history_1s: VecDeque<(i64, f64)>,
    /// Seeded 1-minute Coinbase TWAP proxy keyed by minute start unix_sec
    pub candle_twap_fallback: BTreeMap<i64, f64>,
    pub last_eval: Option<EvalTelemetry>,
    pub started_at_ts: f64,
}

impl InnerState {
    pub fn record_price_1s(&mut self, sec: i64, price: f64) {
        if price <= 0.0 {
            return;
        }
        if let Some((last_sec, last_p)) = self.price_history_1s.back_mut() {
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

    /// Trailing 60s TWAP ending at `end_sec`: average of [end_sec - 59, end_sec].
    /// Falls back to seeded Coinbase 1m candle average if engine started mid-window.
    pub fn twap60_at(&self, end_sec: i64) -> Option<f64> {
        let start = end_sec - 59;
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &(ts, p) in self.price_history_1s.iter().rev() {
            if ts < start {
                break;
            }
            if ts <= end_sec {
                sum += p;
                cnt += 1;
            }
        }
        if cnt >= 25 {
            return Some(sum / cnt as f64);
        }
        // Fallback: 1-minute candle covering [end_sec - 60, end_sec)
        let minute_key = ((end_sec - 60) / 60) * 60;
        self.candle_twap_fallback.get(&minute_key).copied()
    }

    /// Average of realized ticks inside the closing 60s TWAP window [close_sec - 60, now_sec].
    pub fn twap_so_far(&self, close_sec: i64, now_sec: i64) -> Option<f64> {
        let start = close_sec - 60;
        if now_sec < start {
            return None;
        }
        let mut sum = 0.0;
        let mut cnt = 0usize;
        for &(ts, p) in self.price_history_1s.iter().rev() {
            if ts < start {
                break;
            }
            if ts <= now_sec {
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
}

#[derive(Clone)]
pub struct AppState {
    pub cfg: Arc<AppConfig>,
    pub inner: Arc<Mutex<InnerState>>,
}

impl AppState {
    pub fn new(cfg: AppConfig) -> Result<Self> {
        let conn = init_db(&cfg.db_path())?;
        let mut bandit = BanditManager::new(cfg.base_edge);

        let saved = db::load_buckets(&conn)?;
        let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
        if saved.is_empty() {
            for b in bandit.snapshot_sorted() {
                db::save_bucket(&conn, &b, now_ts)?;
            }
        } else {
            for b in saved {
                bandit.buckets.insert(b.bucket_id.clone(), b);
            }
        }

        let calibration = CalibrationModel::load_or_default(&cfg.calibration_file);
        let watchdog = HardWatchdog::new(
            cfg.initial_bankroll,
            cfg.watchdog_max_daily_drawdown_pct,
            cfg.watchdog_max_consec_losses,
        );
        let vol_tracker = EwmaVolTracker::new(cfg.ewma_lambda, cfg.sigma_min);

        db::log_event(
            &conn,
            "FEED_RECOVERED",
            "INFO",
            &format!(
                "Shadow engine v2 (TWAP60) started (READ-ONLY). Bankroll=${:.2}, sigma_min={:.6}, base_edge={:.3}, oracle_noise=${:.2}",
                cfg.initial_bankroll, cfg.sigma_min, cfg.base_edge, cfg.oracle_noise_usd
            ),
            None,
        );

        Ok(Self {
            cfg: Arc::new(cfg),
            inner: Arc::new(Mutex::new(InnerState {
                binance: None,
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
                price_history_1s: VecDeque::with_capacity(1200),
                candle_twap_fallback: BTreeMap::new(),
                last_eval: None,
                started_at_ts: now_ts,
            })),
        })
    }

    pub fn feed_health(&self) -> FeedHealth {
        let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
        let timeout_ms = self.cfg.feed_heartbeat_timeout_ms as i64;
        let max_lag_ms = self.cfg.feed_max_clock_lag_ms as i64;

        let inner = self.inner.lock().unwrap();
        let (b_ok, b_age) = match &inner.binance {
            Some(q) => {
                let age = ((now_ts - q.recv_ts) * 1000.0) as i64;
                let lag = ((now_ts - q.exchange_ts).abs() * 1000.0) as i64;
                (age <= timeout_ms && lag <= max_lag_ms * 4, age)
            }
            None => (false, -1),
        };
        let (c_ok, c_age) = match &inner.coinbase {
            Some(q) => {
                let age = ((now_ts - q.recv_ts) * 1000.0) as i64;
                (age <= timeout_ms, age)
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
