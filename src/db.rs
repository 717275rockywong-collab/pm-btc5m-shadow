use crate::defense::{BucketSnapshot, BucketState, HardWatchdog};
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
    pub binned_ece_pct: f64,
    pub brier_model: Option<f64>,
    pub brier_market: Option<f64>,
    pub brier_edge: Option<f64>,
    pub t_stat: Option<f64>,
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
    pub latency_ms: f64,
    pub skip_reason: Option<String>,
    pub best_ask_at_sig: Option<f64>,
    pub p_true_at_fill: Option<f64>,
    pub realized_slippage: Option<f64>,
    pub taker_fee: Option<f64>,
    pub shares: Option<f64>,
    pub notional_usd: Option<f64>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemEventRow {
    pub event_ts: f64,
    pub category: String,
    pub severity: String,
    pub summary: String,
}

fn sanitize_epoch_label(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if cleaned.is_empty() {
        "legacy".to_string()
    } else {
        cleaned
    }
}

fn read_meta_epoch(conn: &Connection) -> Option<String> {
    conn.query_row(
        "SELECT value FROM engine_meta WHERE key = 'ledger_epoch'",
        [],
        |r| r.get::<_, String>(0),
    )
    .ok()
}

fn write_meta(conn: &Connection, key: &str, value: &str) -> Result<()> {
    conn.execute(
        r#"
        INSERT INTO engine_meta (key, value, updated_at)
        VALUES (?1, ?2, ?3)
        ON CONFLICT(key) DO UPDATE SET
            value = excluded.value,
            updated_at = excluded.updated_at
        "#,
        params![key, value, chrono::Utc::now().timestamp_millis() as f64 / 1000.0],
    )?;
    Ok(())
}

/// Initializes SQLite schema and performs a safe, idempotent archive-and-reset when
/// `engine_meta.ledger_epoch` is missing (legacy pre-v5 DB) or differs from `ledger_epoch`.
/// Raw JSONL tick recordings under `raw/` are never touched.
/// Returns `(connection, archived_db_path_if_reset)`.
pub fn init_db_with_epoch(
    db_path: &str,
    ledger_epoch: &str,
    strategy_version: &str,
    initial_bankroll: f64,
) -> Result<(Connection, Option<String>)> {
    let path = Path::new(db_path);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }

    let mut archived_from: Option<String> = None;
    if path.exists() {
        let existing_epoch = {
            let existing_conn = Connection::open(db_path)?;
            let ep = read_meta_epoch(&existing_conn);
            if ep.as_deref() != Some(ledger_epoch) {
                let _ = existing_conn.execute_batch("PRAGMA wal_checkpoint(TRUNCATE);");
            }
            ep
        };

        if existing_epoch.as_deref() != Some(ledger_epoch) {
            let old_label = sanitize_epoch_label(existing_epoch.as_deref().unwrap_or("legacy"));
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("shadow");
            let ts_ms = chrono::Utc::now().timestamp_millis();
            let archive_name = format!("{}_archive_{}_{}.db", stem, old_label, ts_ms);
            let archive_path = match path.parent() {
                Some(p) if !p.as_os_str().is_empty() => p.join(&archive_name),
                _ => Path::new(&archive_name).to_path_buf(),
            };
            fs::rename(path, &archive_path)?;
            let _ = fs::remove_file(format!("{}-wal", db_path));
            let _ = fs::remove_file(format!("{}-shm", db_path));
            archived_from = Some(archive_path.to_string_lossy().to_string());
        }
    }

    let conn = init_db(db_path)?;
    write_meta(&conn, "ledger_epoch", ledger_epoch)?;
    write_meta(&conn, "strategy_version", strategy_version)?;
    write_meta(&conn, "initial_bankroll", &format!("{:.2}", initial_bankroll))?;
    if let Some(ref arch) = archived_from {
        write_meta(&conn, "archived_from", arch)?;
        write_meta(
            &conn,
            "reset_at_ts",
            &format!("{:.3}", chrono::Utc::now().timestamp_millis() as f64 / 1000.0),
        )?;
    }

    Ok((conn, archived_from))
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
        PRAGMA busy_timeout = 5000;
        PRAGMA foreign_keys = ON;

        CREATE TABLE IF NOT EXISTS engine_meta (
            key             TEXT PRIMARY KEY,
            value           TEXT NOT NULL,
            updated_at      REAL NOT NULL
        );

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
            ledger_type         TEXT NOT NULL CHECK (ledger_type IN ('plan_c', 'plan_b', 'probe', 'maker')),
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
            p_true_at_fill      REAL,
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
        CREATE INDEX IF NOT EXISTS idx_trades_ledger_id ON paper_trades(ledger_type, id);
        CREATE INDEX IF NOT EXISTS idx_trades_win_fill_won ON paper_trades(window_id, fill_status, won);
        CREATE INDEX IF NOT EXISTS idx_trades_fill_won_ts ON paper_trades(fill_status, won, fill_ts);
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
    // Safe idempotent migration for existing v5 SQLite databases
    let _ = conn.execute("ALTER TABLE paper_trades ADD COLUMN p_true_at_fill REAL", []);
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

pub fn save_watchdog(conn: &Connection, wd: &HardWatchdog) -> Result<()> {
    let json = serde_json::to_string(wd)?;
    write_meta(conn, "watchdog_state", &json)
}

pub fn load_watchdog(conn: &Connection) -> Option<HardWatchdog> {
    let raw: String = conn
        .query_row(
            "SELECT value FROM engine_meta WHERE key = 'watchdog_state'",
            [],
            |r| r.get(0),
        )
        .ok()?;
    serde_json::from_str::<HardWatchdog>(&raw).ok()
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
        "SELECT fill_status, won, p_true, net_pnl, attribution, skip_reason, fill_price_vwap FROM paper_trades WHERE ledger_type = ?1 ORDER BY id ASC",
    )?;
    let rows = stmt.query_map(params![ledger_type], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, Option<i64>>(1)?,
            r.get::<_, f64>(2)?,
            r.get::<_, Option<f64>>(3)?,
            r.get::<_, Option<String>>(4)?,
            r.get::<_, Option<String>>(5)?,
            r.get::<_, Option<f64>>(6)?,
        ))
    })?;

    let mut peak = initial_bankroll;
    let mut running = initial_bankroll;
    let mut wins = 0u64;
    let mut sum_pred = 0.0;
    let mut brier_model_sum = 0.0;
    let mut brier_market_sum = 0.0;
    let mut brier_market_n = 0u64;
    let mut pnl_vals: Vec<f64> = Vec::new();
    let mut bin_counts = [0u64; 10];
    let mut bin_pred_sum = [0.0f64; 10];
    let mut bin_win_sum = [0.0f64; 10];

    for row in rows {
        let (status, won, p_true, net_pnl, attribution, skip_reason, fill_price_vwap) = row?;
        m.total_signals += 1;

        if status == "FILLED" {
            m.filled_trades += 1;
            if let Some(w) = won {
                m.settled_trades += 1;
                let y = if w == 1 {
                    wins += 1;
                    1.0
                } else {
                    0.0
                };
                sum_pred += p_true;
                brier_model_sum += (p_true - y).powi(2);
                if let Some(px) = fill_price_vwap {
                    if px.is_finite() && px > 0.0 && px < 1.0 {
                        brier_market_sum += (px - y).powi(2);
                        brier_market_n += 1;
                    }
                }
                let idx = ((p_true.clamp(0.0, 0.999999) * 10.0).floor() as usize).min(9);
                bin_counts[idx] += 1;
                bin_pred_sum[idx] += p_true;
                bin_win_sum[idx] += y;
                let pnl = net_pnl.unwrap_or(0.0);
                pnl_vals.push(pnl);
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
        let n = m.settled_trades as f64;
        m.actual_win_rate_pct = (wins as f64 / n) * 100.0;
        m.avg_pred_prob_pct = (sum_pred / n) * 100.0;
        m.calibration_error_pct = (m.actual_win_rate_pct - m.avg_pred_prob_pct).abs();
        let mut ece = 0.0f64;
        for i in 0..10 {
            if bin_counts[i] > 0 {
                let c = bin_counts[i] as f64;
                ece += (c / n) * ((bin_pred_sum[i] / c) - (bin_win_sum[i] / c)).abs();
            }
        }
        m.binned_ece_pct = ece * 100.0;
        let brier_m = brier_model_sum / n;
        m.brier_model = Some(brier_m);
        if brier_market_n > 0 {
            let brier_mk = brier_market_sum / brier_market_n as f64;
            m.brier_market = Some(brier_mk);
            m.brier_edge = Some(brier_m - brier_mk);
        }
        if pnl_vals.len() >= 2 {
            let mean = pnl_vals.iter().sum::<f64>() / pnl_vals.len() as f64;
            let var = pnl_vals
                .iter()
                .map(|x| (x - mean).powi(2))
                .sum::<f64>()
                / (pnl_vals.len() as f64 - 1.0);
            let sd = var.sqrt();
            if sd > 1e-12 {
                m.t_stat = Some(mean / (sd / (pnl_vals.len() as f64).sqrt()));
            }
        }
        m.adverse_selection_rate_pct = (m.adverse_selection_count as f64 / n) * 100.0;
    }

    Ok(m)
}

pub fn build_launch_gates(plan_c: &LedgerMetrics, initial_bankroll: f64) -> Vec<GateStatus> {
    let max_dd_limit = (8.0 * (initial_bankroll / 200.0)).max(1.0);
    vec![
        GateStatus {
            id: "trades_count".to_string(),
            label: "模擬成交筆數 ≥ 100".to_string(),
            current_display: format!("{} 筆", plan_c.settled_trades),
            target_display: "≥ 100 筆".to_string(),
            passed: plan_c.settled_trades >= 100,
        },
        GateStatus {
            id: "calibration_error".to_string(),
            label: "平均校準偏差 < 2.0%".to_string(),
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

fn query_recent_trades_sql(
    conn: &Connection,
    sql: &str,
    limit: usize,
) -> Result<Vec<RecentTradeRow>> {
    let mut stmt = conn.prepare(sql)?;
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
            latency_ms: r.get(12)?,
            skip_reason: r.get(13)?,
            best_ask_at_sig: r.get(14)?,
            p_true_at_fill: r.get(15)?,
            realized_slippage: r.get(16)?,
            taker_fee: r.get(17)?,
            shares: r.get(18)?,
            notional_usd: r.get(19)?,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn recent_trades(conn: &Connection, limit: usize) -> Result<Vec<RecentTradeRow>> {
    query_recent_trades_sql(
        conn,
        "SELECT trade_uid, ledger_type, window_id, direction, bucket_id, fill_status, fill_price_vwap, p_true, ev_at_sig, net_pnl, attribution, signal_ts, latency_ms, skip_reason, best_ask_at_sig, p_true_at_fill, realized_slippage, taker_fee, shares, notional_usd FROM paper_trades WHERE ledger_type IN ('plan_c', 'plan_b', 'probe') ORDER BY id DESC LIMIT ?1",
        limit,
    )
}

pub fn recent_maker_trades(conn: &Connection, limit: usize) -> Result<Vec<RecentTradeRow>> {
    query_recent_trades_sql(
        conn,
        "SELECT trade_uid, ledger_type, window_id, direction, bucket_id, fill_status, fill_price_vwap, p_true, ev_at_sig, net_pnl, attribution, signal_ts, latency_ms, skip_reason, best_ask_at_sig, p_true_at_fill, realized_slippage, taker_fee, shares, notional_usd FROM paper_trades WHERE ledger_type = 'maker' ORDER BY id DESC LIMIT ?1",
        limit,
    )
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn epoch_reset_archives_legacy_db_and_is_idempotent() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("pm_shadow_epoch_test_{uniq}"));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("shadow.db");
        let db_str = db_path.to_string_lossy().to_string();

        // 1. Seed a legacy DB (no engine_meta) with a trade and poisoned SOFT_BAN bucket
        {
            let conn = Connection::open(&db_str).unwrap();
            conn.execute_batch(
                "CREATE TABLE paper_trades (id INTEGER PRIMARY KEY, trade_uid TEXT, ledger_type TEXT, fill_status TEXT, won INTEGER, p_true REAL, net_pnl REAL, attribution TEXT, skip_reason TEXT);",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO paper_trades (trade_uid, ledger_type, fill_status, won, p_true, net_pnl, attribution) VALUES ('old-1', 'plan_c', 'FILLED', 0, 0.7, -4.45, 'ADVERSE_SELECTION')",
                [],
            )
            .unwrap();
        }

        // 2. First boot under v5 epoch archives legacy DB and resets cleanly
        let (conn_v5, archived) =
            init_db_with_epoch(&db_str, "v5-20261225", "plan-c-v5-guard-reset", 200.0).unwrap();
        let arch_path = archived.expect("expected legacy DB to be archived");
        assert!(Path::new(&arch_path).exists());
        let old_count: i64 = conn_v5
            .query_row("SELECT COUNT(*) FROM paper_trades", [], |r| r.get(0))
            .unwrap();
        assert_eq!(old_count, 0);
        let m = compute_ledger_metrics(&conn_v5, "plan_c", 200.0).unwrap();
        assert!((m.bankroll - 200.0).abs() < 1e-9);
        assert_eq!(m.settled_trades, 0);

        // Confirm archived DB still retains old row
        let arch_conn = Connection::open(&arch_path).unwrap();
        let arch_count: i64 = arch_conn
            .query_row("SELECT COUNT(*) FROM paper_trades", [], |r| r.get(0))
            .unwrap();
        assert_eq!(arch_count, 1);
        drop(arch_conn);

        // 3. Insert a v5 trade and re-open with SAME epoch -> must NOT wipe
        conn_v5
            .execute(
                r#"
                INSERT INTO paper_trades (
                    trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
                    signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
                    sigma_ewma, vol_quantile, d2, p_fair, p_true, best_ask_at_sig, est_slippage,
                    min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
                    fill_status, created_at
                ) VALUES (
                    'v5-1', 'plan_c', 'w1', 'DOWN', 'LOW_LATE', 'ALLOW',
                    1.0, 40.0, 49000.0, 0.1, 49010.0,
                    0.0001, 0.4, 1.0, 0.8, 0.78, 0.72, 0.004,
                    0.03, 0.04, 0.01, 1.0, 180.0,
                    'FILLED', 1.0
                )
                "#,
                [],
            )
            .unwrap();
        drop(conn_v5);

        let (conn_again, archived_again) =
            init_db_with_epoch(&db_str, "v5-20261225", "plan-c-v5-guard-reset", 200.0).unwrap();
        assert!(archived_again.is_none());
        let kept_count: i64 = conn_again
            .query_row("SELECT COUNT(*) FROM paper_trades", [], |r| r.get(0))
            .unwrap();
        assert_eq!(kept_count, 1);
        drop(conn_again);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn watchdog_persists_across_reopen_and_binned_ece_works() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("pm_shadow_wd_test_{uniq}"));
        fs::create_dir_all(&dir).unwrap();
        let db_path = dir.join("shadow.db");
        let db_str = db_path.to_string_lossy().to_string();

        let conn = init_db(&db_str).unwrap();
        let mut wd = HardWatchdog::new(200.0, 0.035, 4);
        wd.on_plan_c_settlement(false, 196.0);
        wd.on_plan_c_settlement(false, 192.0);
        save_watchdog(&conn, &wd).unwrap();
        drop(conn);

        let conn2 = init_db(&db_str).unwrap();
        let loaded = load_watchdog(&conn2).expect("expected saved watchdog");
        assert_eq!(loaded.consecutive_losses, 2);
        assert!(loaded.kill_switch_active);
        assert!((loaded.daily_peak_bankroll - 200.0).abs() < 1e-9);

        // Two cancelling biases across bins: 0.60 loses (err 0.60), 0.90 wins (err 0.10)?
        // Better: 0.30 wins (bin 3: pred=0.3, win=1 -> 0.7), 0.70 loses (bin 7: pred=0.7, win=0 -> 0.7)
        // Mean bias = |0.5 - 0.5| = 0%, while binned ECE = 70%!
        conn2
            .execute(
                r#"INSERT INTO paper_trades (
                    trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
                    signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
                    sigma_ewma, vol_quantile, d2, p_fair, p_true, best_ask_at_sig, est_slippage,
                    min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
                    fill_status, won, net_pnl, created_at
                ) VALUES
                ('t1','plan_c','w1','UP','LOW_LATE','ALLOW',1,30,50000,0.1,50000,0.0001,0.5,0,0.3,0.3,0.25,0.004,0.03,0.04,0.01,1,150,'FILLED',1,2.0,1),
                ('t2','plan_c','w2','UP','LOW_LATE','ALLOW',2,30,50000,0.1,50000,0.0001,0.5,0,0.7,0.7,0.65,0.004,0.03,0.04,0.01,1,150,'FILLED',0,-2.0,2)"#,
                [],
            )
            .unwrap();
        let m = compute_ledger_metrics(&conn2, "plan_c", 200.0).unwrap();
        assert!(m.calibration_error_pct < 1e-6);
        assert!((m.binned_ece_pct - 70.0).abs() < 1e-6);
        // Model Brier = (0.7^2 + 0.7^2) / 2 = 0.49; fill_price_vwap NULL -> None
        assert!((m.brier_model.unwrap() - 0.49).abs() < 1e-9);
        assert!(m.brier_market.is_none());
        assert!(m.t_stat.unwrap().abs() < 1e-9);
        drop(conn2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn brier_tstat_and_recent_trade_audit_fields_work() {
        let uniq = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("pm_shadow_obs_test_{uniq}"));
        fs::create_dir_all(&dir).unwrap();
        let db_str = dir.join("shadow.db").to_string_lossy().to_string();
        let conn = init_db(&db_str).unwrap();

        conn.execute(
            r#"INSERT INTO paper_trades (
                trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
                signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
                sigma_ewma, vol_quantile, d2, p_fair, p_true, p_true_at_fill, best_ask_at_sig,
                est_slippage, min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
                fill_status, fill_price_vwap, realized_slippage, taker_fee, shares, notional_usd,
                won, net_pnl, skip_reason, created_at
            ) VALUES
            ('obs-1','plan_c','w1','UP','LOW_LATE','ALLOW',1,30,1500,0.1,1500,0.0001,0.5,0,0.7,0.7,0.68,0.50,0.004,0.04,0.05,0.01,1,180,'FILLED',0.50,0.0,0.01,3.2,1.61,1,1.59,NULL,1),
            ('obs-2','plan_c','w2','UP','LOW_LATE','ALLOW',2,30,1500,0.1,1500,0.0001,0.5,0,0.6,0.6,0.59,0.55,0.004,0.04,0.04,0.01,1,190,'FILLED',0.55,0.0,0.01,2.9,1.60,1,1.30,NULL,2),
            ('obs-3','plan_c','w3','DOWN','LOW_LATE','ALLOW',3,30,1500,0.1,1500,0.0001,0.5,0,0.5,0.5,0.48,0.45,0.004,0.04,0.04,0.01,1,200,'MISSED_SLIPPAGE',0.49,0.04,0.0,0.0,0.0,NULL,NULL,'SLIPPAGE_EXCEEDED',3)"#,
            [],
        )
        .unwrap();

        let m = compute_ledger_metrics(&conn, "plan_c", 200.0).unwrap();
        // Model Brier = ((0.7-1)^2 + (0.6-1)^2)/2 = (0.09+0.16)/2 = 0.125
        // Market Brier = ((0.5-1)^2 + (0.55-1)^2)/2 = (0.25+0.2025)/2 = 0.22625
        assert!((m.brier_model.unwrap() - 0.125).abs() < 1e-9);
        assert!((m.brier_market.unwrap() - 0.22625).abs() < 1e-9);
        assert!((m.brier_edge.unwrap() - (0.125 - 0.22625)).abs() < 1e-9);
        assert!(m.t_stat.unwrap() > 5.0);

        let rows = recent_trades(&conn, 10).unwrap();
        assert_eq!(rows.len(), 3);
        // DESC order: obs-3 first
        assert_eq!(rows[0].skip_reason.as_deref(), Some("SLIPPAGE_EXCEEDED"));
        assert!((rows[0].realized_slippage.unwrap() - 0.04).abs() < 1e-9);
        assert!((rows[1].best_ask_at_sig.unwrap() - 0.55).abs() < 1e-9);
        assert!((rows[1].p_true_at_fill.unwrap() - 0.59).abs() < 1e-9);
        assert!((rows[1].shares.unwrap() - 2.9).abs() < 1e-9);
        assert!((rows[1].notional_usd.unwrap() - 1.60).abs() < 1e-9);

        let _ = fs::remove_dir_all(&dir);
    }
}
