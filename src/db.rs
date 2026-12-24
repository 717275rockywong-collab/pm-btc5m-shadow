use crate::defense::{BucketSnapshot, BucketState};
use anyhow::Result;
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateStatus {
    pub id: String,
    pub label: String,
    pub current_display: String,
    pub target_display: String,
    pub passed: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LedgerMetrics {
    pub ledger_type: String,
    pub bankroll: f64,
    pub net_pnl: f64,
    pub max_drawdown_usd: f64,
    pub total_signals: u64,
    pub filled_trades: u64,
    pub settled_trades: u64,
    pub skipped_trades: u64,
    pub blocked_by_bandit: u64,
    pub skip_rate_pct: f64,
    pub actual_win_rate_pct: f64,
    pub avg_pred_prob_pct: f64,
    pub calibration_error_pct: f64,
    pub adverse_selection_count: u64,
    pub adverse_selection_rate_pct: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RecentTradeRow {
    pub trade_uid: String,
    pub ledger_type: String,
    pub window_id: String,
    pub direction: String,
    pub bucket_id: String,
    pub fill_status: String,
    pub fill_price_vwap: Option<f64>,
    pub p_true: f64,
    pub ev_at_sig: f64,
    pub net_pnl: Option<f64>,
    pub attribution: Option<String>,
    pub signal_ts: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemEventRow {
    pub event_ts: f64,
    pub category: String,
    pub severity: String,
    pub summary: String,
}

pub fn init_db(db_path: &str) -> Result<Connection> {
    if let Some(parent) = Path::new(db_path).parent() {
        fs::create_dir_all(parent)?;
    }
    let conn = Connection::open(db_path)?;
    conn.execute_batch(
        r#"
        PRAGMA journal_mode = WAL;
        PRAGMA synchronous = NORMAL;
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS market_windows (
            window_id       TEXT PRIMARY KEY,
            condition_id    TEXT NOT NULL,
            up_token_id     TEXT NOT NULL,
            down_token_id   TEXT NOT NULL,
            open_ts         REAL NOT NULL,
            close_ts        REAL NOT NULL,
            strike_k        REAL,
            settle_price    REAL,
            outcome         INTEGER,
            status          TEXT NOT NULL DEFAULT 'ACTIVE',
            updated_at      REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS paper_trades (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_uid           TEXT UNIQUE NOT NULL,
            ledger_type         TEXT NOT NULL CHECK (ledger_type IN ('plan_c', 'plan_b', 'probe')),
            window_id           TEXT NOT NULL,
            direction           TEXT NOT NULL CHECK (direction IN ('UP', 'DOWN')),
            bucket_id           TEXT NOT NULL,
            bucket_state_at_sig TEXT NOT NULL,
            signal_ts           REAL NOT NULL,
            time_remaining_s    REAL NOT NULL,
            spot_s_at_sig       REAL NOT NULL,
            cex_spread_at_sig   REAL NOT NULL,
            strike_k            REAL NOT NULL,
            sigma_ewma          REAL NOT NULL,
            vol_quantile        REAL NOT NULL,
            d2                  REAL NOT NULL,
            p_fair              REAL NOT NULL,
            p_true              REAL NOT NULL,
            best_ask_at_sig     REAL NOT NULL,
            est_slippage        REAL NOT NULL,
            min_edge_used       REAL NOT NULL,
            ev_at_sig           REAL NOT NULL,
            kelly_fraction      REAL NOT NULL,
            w_k_at_sig          REAL NOT NULL,
            latency_ms          REAL NOT NULL,
            fill_ts             REAL,
            fill_status         TEXT NOT NULL,
            fill_price_vwap     REAL,
            realized_slippage   REAL,
            taker_fee           REAL,
            shares              REAL,
            notional_usd        REAL,
            ev_after_fill       REAL,
            book_depth_json     TEXT,
            settled_ts          REAL,
            won                 INTEGER,
            gross_pnl           REAL,
            net_pnl             REAL,
            bankroll_after      REAL,
            attribution         TEXT DEFAULT 'PENDING',
            skip_reason         TEXT,
            created_at          REAL NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_trades_ledger_window ON paper_trades(ledger_type, window_id);
        CREATE INDEX IF NOT EXISTS idx_trades_bucket ON paper_trades(bucket_id, fill_status);

        CREATE TABLE IF NOT EXISTS markouts (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            trade_uid           TEXT UNIQUE NOT NULL,
            fill_price          REAL NOT NULL,
            spot_at_fill        REAL NOT NULL,
            spread_at_fill      REAL NOT NULL,
            ts_3s               REAL,
            mid_3s              REAL,
            spot_3s             REAL,
            markout_3s          REAL,
            spot_move_3s        REAL,
            ts_10s              REAL,
            mid_10s             REAL,
            spot_10s            REAL,
            markout_10s         REAL,
            spot_move_10s       REAL,
            adverse_flag        INTEGER NOT NULL DEFAULT 0,
            penalty_applied     REAL NOT NULL DEFAULT 0.0,
            attribution_note    TEXT,
            updated_at          REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS bandit_buckets (
            bucket_id               TEXT PRIMARY KEY,
            vol_regime              TEXT NOT NULL,
            time_regime             TEXT NOT NULL,
            w_k                     REAL NOT NULL DEFAULT 1.0,
            state                   TEXT NOT NULL DEFAULT 'ALLOW',
            min_edge_k              REAL NOT NULL,
            sample_count            INTEGER NOT NULL DEFAULT 0,
            probe_count             INTEGER NOT NULL DEFAULT 0,
            consecutive_pos_probes  INTEGER NOT NULL DEFAULT 0,
            adverse_count           INTEGER NOT NULL DEFAULT 0,
            last_updated_ts         REAL NOT NULL
        );

        CREATE TABLE IF NOT EXISTS system_events (
            id              INTEGER PRIMARY KEY AUTOINCREMENT,
            event_ts        REAL NOT NULL,
            category        TEXT NOT NULL,
            severity        TEXT NOT NULL,
            summary         TEXT NOT NULL,
            payload_json    TEXT
        );

        CREATE TABLE IF NOT EXISTS calibration_models (
            version_id      TEXT PRIMARY KEY,
            method          TEXT NOT NULL,
            params_json     TEXT NOT NULL,
            train_samples   INTEGER NOT NULL,
            brier_before    REAL,
            brier_after     REAL,
            ece_after       REAL,
            is_active       INTEGER NOT NULL DEFAULT 0,
            created_at      REAL NOT NULL
        );
        "#,
    )?;
    Ok(conn)
}

pub fn save_bucket(conn: &Connection, b: &BucketSnapshot, now_ts: f64) -> Result<()> {
    conn.execute(
        r#"
        INSERT INTO bandit_buckets (
            bucket_id, vol_regime, time_regime, w_k, state, min_edge_k,
            sample_count, probe_count, consecutive_pos_probes, adverse_count, last_updated_ts
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11)
        ON CONFLICT(bucket_id) DO UPDATE SET
            w_k = excluded.w_k,
            state = excluded.state,
            min_edge_k = excluded.min_edge_k,
            sample_count = excluded.sample_count,
            probe_count = excluded.probe_count,
            consecutive_pos_probes = excluded.consecutive_pos_probes,
            adverse_count = excluded.adverse_count,
            last_updated_ts = excluded.last_updated_ts
        "#,
        params![
            b.bucket_id,
            b.vol_regime,
            b.time_regime,
            b.w_k,
            b.state.as_str(),
            b.min_edge_k,
            b.sample_count as i64,
            b.probe_count as i64,
            b.consecutive_pos_probes as i64,
            b.adverse_count as i64,
            now_ts
        ],
    )?;
    Ok(())
}

pub fn load_buckets(conn: &Connection) -> Result<Vec<BucketSnapshot>> {
    let mut stmt = conn.prepare(
        "SELECT bucket_id, vol_regime, time_regime, w_k, state, min_edge_k, sample_count, probe_count, consecutive_pos_probes, adverse_count FROM bandit_buckets",
    )?;
    let rows = stmt.query_map([], |r| {
        let state_s: String = r.get(4)?;
        Ok(BucketSnapshot {
            bucket_id: r.get(0)?,
            vol_regime: r.get(1)?,
            time_regime: r.get(2)?,
            w_k: r.get(3)?,
            state: BucketState::from_str_lossy(&state_s),
            min_edge_k: r.get(5)?,
            sample_count: r.get::<_, i64>(6)? as u64,
            probe_count: r.get::<_, i64>(7)? as u64,
            consecutive_pos_probes: r.get::<_, i64>(8)? as u32,
            adverse_count: r.get::<_, i64>(9)? as u64,
        })
    })?;
    let mut out = Vec::new();
    for row in rows {
        out.push(row?);
    }
    Ok(out)
}

pub fn log_event(conn: &Connection, category: &str, severity: &str, summary: &str, payload: Option<&str>) {
    let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
    let _ = conn.execute(
        "INSERT INTO system_events (event_ts, category, severity, summary, payload_json) VALUES (?1, ?2, ?3, ?4, ?5)",
        params![now_ts, category, severity, summary, payload],
    );
}

pub fn compute_ledger_metrics(
    conn: &Connection,
    ledger_type: &str,
    initial_bankroll: f64,
) -> Result<LedgerMetrics> {
    let mut m = LedgerMetrics {
        ledger_type: ledger_type.to_string(),
        bankroll: initial_bankroll,
        ..Default::default()
    };

    let mut stmt = conn.prepare(
        "SELECT fill_status, won, p_true, net_pnl, attribution, skip_reason FROM paper_trades WHERE ledger_type = ?1 ORDER BY id ASC",
    )?;
    let rows = stmt.query_map(params![ledger_type], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<i64>>(1)?,
            r.get::<_, f64>(2)?,
            r.get::<_, Option<f64>>(3)?,
            r.get::<_, Option<String>>(4)?,
            r.get::<_, Option<String>>(5)?,
        ))
    })?;

    let mut peak = initial_bankroll;
    let mut running = initial_bankroll;
    let mut wins = 0u64;
    let mut sum_pred = 0.0;

    for row in rows {
        let (status, won, p_true, net_pnl, attribution, skip_reason) = row?;
        m.total_signals += 1;

        if status == "FILLED" {
            m.filled_trades += 1;
            if let Some(w) = won {
                m.settled_trades += 1;
                if w == 1 {
                    wins += 1;
                }
                sum_pred += p_true;
                let pnl = net_pnl.unwrap_or(0.0);
                running += pnl;
                if running > peak {
                    peak = running;
                }
                let dd = peak - running;
                if dd > m.max_drawdown_usd {
                    m.max_drawdown_usd = dd;
                }
                if attribution.as_deref() == Some("ADVERSE_SELECTION") {
                    m.adverse_selection_count += 1;
                }
            }
        } else {
            m.skipped_trades += 1;
            if skip_reason
                .as_deref()
                .map(|s| s.contains("SOFT_BAN") || s.contains("WATCHDOG"))
                .unwrap_or(false)
            {
                m.blocked_by_bandit += 1;
            }
        }
    }

    m.bankroll = running;
    m.net_pnl = running - initial_bankroll;
    if m.total_signals > 0 {
        m.skip_rate_pct = (m.skipped_trades as f64 / m.total_signals as f64) * 100.0;
    }
    if m.settled_trades > 0 {
        m.actual_win_rate_pct = (wins as f64 / m.settled_trades as f64) * 100.0;
        m.avg_pred_prob_pct = (sum_pred / m.settled_trades as f64) * 100.0;
        m.calibration_error_pct = (m.actual_win_rate_pct - m.avg_pred_prob_pct).abs();
        m.adverse_selection_rate_pct =
            (m.adverse_selection_count as f64 / m.settled_trades as f64) * 100.0;
    }

    Ok(m)
}

pub fn build_launch_gates(plan_c: &LedgerMetrics, initial_bankroll: f64) -> Vec<GateStatus> {
    let max_dd_limit = (8.0 * (initial_bankroll / 200.0)).max(1.0);
    vec![
        GateStatus {
            id: "trades_count".to_string(),
            label: "模擬成交筆數 ≥ 50".to_string(),
            current_display: format!("{} 筆", plan_c.settled_trades),
            target_display: "≥ 50 筆".to_string(),
            passed: plan_c.settled_trades >= 50,
        },
        GateStatus {
            id: "calibration_error".to_string(),
            label: "機率校準誤差 < 2.0%".to_string(),
            current_display: format!("{:.2}%", plan_c.calibration_error_pct),
            target_display: "< 2.00%".to_string(),
            passed: plan_c.settled_trades >= 10 && plan_c.calibration_error_pct < 2.0,
        },
        GateStatus {
            id: "net_pnl".to_string(),
            label: "扣費後累計淨利 > $0".to_string(),
            current_display: format!("${:.2}", plan_c.net_pnl),
            target_display: "> $0.00".to_string(),
            passed: plan_c.net_pnl > 0.0,
        },
        GateStatus {
            id: "max_drawdown".to_string(),
            label: format!("最大回撤 < ${:.2}", max_dd_limit),
            current_display: format!("${:.2}", plan_c.max_drawdown_usd),
            target_display: format!("< ${:.2}", max_dd_limit),
            passed: plan_c.max_drawdown_usd < max_dd_limit,
        },
    ]
}

pub fn recent_trades(conn: &Connection, limit: usize) -> Result<Vec<RecentTradeRow>> {
    let mut stmt = conn.prepare(
        "SELECT trade_uid, ledger_type, window_id, direction, bucket_id, fill_status, fill_price_vwap, p_true, ev_at_sig, net_pnl, attribution, signal_ts FROM paper_trades ORDER BY id DESC LIMIT ?1",
    )?;
    let rows = stmt.query_map(params![limit as i64], |r| {
        Ok(RecentTradeRow {
            trade_uid: r.get(0)?,
            ledger_type: r.get(1)?,
            window_id: r.get(2)?,
            direction: r.get(3)?,
            bucket_id: r.get(4)?,
            fill_status: r.get(5)?,
            fill_price_vwap: r.get(6)?,
            p_true: r.get(7)?,
            ev_at_sig: r.get(8)?,
            net_pnl: r.get(9)?,
            attribution: r.get(10)?,
            signal_ts: r.get(11)?,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn recent_events(conn: &Connection, limit: usize) -> Result<Vec<SystemEventRow>> {
    let mut stmt = conn.prepare(
        "SELECT event_ts, category, severity, summary FROM system_events ORDER BY id DESC LIMIT ?1",
    )?;
    let rows = stmt.query_map(params![limit as i64], |r| {
        Ok(SystemEventRow {
            event_ts: r.get(0)?,
            category: r.get(1)?,
            severity: r.get(2)?,
            summary: r.get(3)?,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}
