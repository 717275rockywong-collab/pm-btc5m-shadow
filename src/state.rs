use crate::config::AppConfig;
use crate::db::{self, init_db};
use crate::defense::{BanditManager, HardWatchdog};
use crate::pricing::{CalibrationModel, EwmaVolTracker};
use crate::simulator::BookLevel;
use anyhow::Result;
use rusqlite::Connection;
use serde::{Deserialize, Serialize};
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
    pub started_at_ts: f64,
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

        // Restore persisted 6-bucket W_k state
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
                "Shadow engine started (READ-ONLY). Bankroll=${:.2}, Calibration={}",
                cfg.initial_bankroll, calibration.version_id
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
