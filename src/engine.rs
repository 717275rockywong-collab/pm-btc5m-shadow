use crate::db;
use crate::defense::{classify_attribution, classify_bucket, BucketState};
use crate::pricing::{dynamic_taker_fee, kelly_stake_usd, net_ev, twap60_fair_prob};
use crate::simulator::{sample_latency_ms, walk_asks_for_fill, BookLevel};
use crate::state::{AppState, EvalTelemetry};
use rusqlite::params;
use std::collections::HashSet;
use std::time::Duration;
use tracing::{info, warn};
use uuid::Uuid;

fn now_sec() -> f64 {
    chrono::Utc::now().timestamp_millis() as f64 / 1000.0
}

#[derive(Debug, Clone)]
struct PendingSignal {
    trade_uid: String,
    ledger_type: &'static str,
    window_id: String,
    direction: &'static str,
    bucket_id: String,
    bucket_state_at_sig: String,
    signal_ts: f64,
    time_remaining_s: f64,
    spot_s_at_sig: f64,
    cex_spread_at_sig: f64,
    strike_k: f64,
    sigma_ewma: f64,
    vol_quantile: f64,
    d2: f64,
    p_fair: f64,
    p_true: f64,
    best_ask_at_sig: f64,
    est_slippage: f64,
    min_edge_used: f64,
    ev_at_sig: f64,
    kelly_fraction: f64,
    w_k_at_sig: f64,
    target_notional_usd: f64,
    latency_ms: u64,
}

fn record_blocked_signal(state: &AppState, sig: &PendingSignal, fill_status: &str, reason: &str) {
    let inner = state.inner.lock().unwrap();
    let _ = inner.db.execute(
        r#"
        INSERT OR IGNORE INTO paper_trades (
            trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
            signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
            sigma_ewma, vol_quantile, d2, p_fair, p_true, best_ask_at_sig, est_slippage,
            min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
            fill_status, skip_reason, created_at
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6,
            ?7, ?8, ?9, ?10, ?11,
            ?12, ?13, ?14, ?15, ?16, ?17, ?18,
            ?19, ?20, ?21, ?22, ?23,
            ?24, ?25, ?26
        )
        "#,
        params![
            sig.trade_uid,
            sig.ledger_type,
            sig.window_id,
            sig.direction,
            sig.bucket_id,
            sig.bucket_state_at_sig,
            sig.signal_ts,
            sig.time_remaining_s,
            sig.spot_s_at_sig,
            sig.cex_spread_at_sig,
            sig.strike_k,
            sig.sigma_ewma,
            sig.vol_quantile,
            sig.d2,
            sig.p_fair,
            sig.p_true,
            sig.best_ask_at_sig,
            sig.est_slippage,
            sig.min_edge_used,
            sig.ev_at_sig,
            sig.kelly_fraction,
            sig.w_k_at_sig,
            sig.latency_ms as f64,
            fill_status,
            reason,
            now_sec(),
        ],
    );
}

fn spawn_delayed_fill(state: AppState, sig: PendingSignal) {
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(sig.latency_ms)).await;
        execute_virtual_fill(&state, &sig);
    });
}

fn execute_virtual_fill(state: &AppState, sig: &PendingSignal) {
    let fill_ts = now_sec();
    let price_max = state.cfg.price_max;

    let inner = state.inner.lock().unwrap();
    let latest_asks: Vec<BookLevel> = inner
        .active_window
        .as_ref()
        .filter(|w| w.window_id == sig.window_id)
        .map(|w| {
            if sig.direction == "UP" {
                w.up_asks.clone()
            } else {
                w.down_asks.clone()
            }
        })
        .unwrap_or_default();

    let spot_at_fill = inner.last_spot_mid;
    let spread_at_fill = inner.last_spot_spread;

    let outcome = walk_asks_for_fill(
        &latest_asks,
        sig.target_notional_usd,
        sig.best_ask_at_sig,
        sig.p_true,
        price_max,
    );

    let depth_json = serde_json::to_string(&latest_asks).unwrap_or_else(|_| "[]".to_string());

    let _ = inner.db.execute(
        r#"
        INSERT OR IGNORE INTO paper_trades (
            trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
            signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
            sigma_ewma, vol_quantile, d2, p_fair, p_true, best_ask_at_sig, est_slippage,
            min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
            fill_ts, fill_status, fill_price_vwap, realized_slippage, taker_fee,
            shares, notional_usd, ev_after_fill, book_depth_json, skip_reason, created_at
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6,
            ?7, ?8, ?9, ?10, ?11,
            ?12, ?13, ?14, ?15, ?16, ?17, ?18,
            ?19, ?20, ?21, ?22, ?23,
            ?24, ?25, ?26, ?27, ?28,
            ?29, ?30, ?31, ?32, ?33, ?34
        )
        "#,
        params![
            sig.trade_uid,
            sig.ledger_type,
            sig.window_id,
            sig.direction,
            sig.bucket_id,
            sig.bucket_state_at_sig,
            sig.signal_ts,
            sig.time_remaining_s,
            sig.spot_s_at_sig,
            sig.cex_spread_at_sig,
            sig.strike_k,
            sig.sigma_ewma,
            sig.vol_quantile,
            sig.d2,
            sig.p_fair,
            sig.p_true,
            sig.best_ask_at_sig,
            sig.est_slippage,
            sig.min_edge_used,
            sig.ev_at_sig,
            sig.kelly_fraction,
            sig.w_k_at_sig,
            sig.latency_ms as f64,
            fill_ts,
            outcome.status,
            outcome.vwap_price,
            outcome.realized_slippage,
            outcome.taker_fee_usd,
            outcome.shares,
            outcome.notional_usd,
            outcome.ev_after_fill,
            depth_json,
            outcome.skip_reason,
            fill_ts,
        ],
    );

    if outcome.status == "FILLED" {
        if let Some(fill_price) = outcome.vwap_price {
            let _ = inner.db.execute(
                r#"
                INSERT OR IGNORE INTO markouts (
                    trade_uid, fill_price, spot_at_fill, spread_at_fill, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5)
                "#,
                params![sig.trade_uid, fill_price, spot_at_fill, spread_at_fill, fill_ts],
            );
            info!(
                "[SHADOW FILL] {} {} {} {} vwap={:.4} shares={:.2} p_true={:.3} ev={:.4} latency={}ms",
                sig.ledger_type,
                sig.window_id,
                sig.direction,
                sig.bucket_id,
                fill_price,
                outcome.shares.unwrap_or(0.0),
                sig.p_true,
                outcome.ev_after_fill.unwrap_or(0.0),
                sig.latency_ms
            );
        }
    } else {
        info!(
            "[SHADOW SKIP] {} {} {} reason={:?}",
            sig.ledger_type, sig.window_id, sig.direction, outcome.skip_reason
        );
    }
}

fn update_markouts(state: &AppState, ts: f64) {
    let inner = state.inner.lock().unwrap();
    let spot_now = inner.last_spot_mid;
    if spot_now <= 0.0 {
        return;
    }

    let pending: Vec<(String, String, String, f64, f64, f64, Option<f64>, Option<f64>)> = {
        let Ok(mut stmt) = inner.db.prepare(
            r#"
            SELECT m.trade_uid, t.window_id, t.direction, t.fill_ts, m.fill_price, m.spot_at_fill, m.ts_3s, m.ts_10s
            FROM markouts m
            JOIN paper_trades t ON t.trade_uid = m.trade_uid
            WHERE t.fill_status = 'FILLED' AND (m.ts_3s IS NULL OR m.ts_10s IS NULL)
            "#,
        ) else {
            return;
        };
        stmt.query_map([], |r| {
            Ok((
                r.get(0)?,
                r.get(1)?,
                r.get(2)?,
                r.get(3)?,
                r.get(4)?,
                r.get(5)?,
                r.get(6)?,
                r.get(7)?,
            ))
        })
        .ok()
        .map(|rows| rows.filter_map(|r| r.ok()).collect())
        .unwrap_or_default()
    };

    for (uid, win_id, dir, fill_ts, fill_price, spot_at_fill, ts_3s, ts_10s) in pending {
        let age = ts - fill_ts;
        if age < 3.0 {
            continue;
        }

        let mid_now = inner
            .active_window
            .as_ref()
            .filter(|w| w.window_id == win_id)
            .and_then(|w| {
                let (bids, asks) = if dir == "UP" {
                    (&w.up_bids, &w.up_asks)
                } else {
                    (&w.down_bids, &w.down_asks)
                };
                match (bids.first(), asks.first()) {
                    (Some(b), Some(a)) => Some((b.price + a.price) * 0.5),
                    (None, Some(a)) => Some(a.price),
                    (Some(b), None) => Some(b.price),
                    _ => None,
                }
            })
            .unwrap_or(fill_price);

        let adverse_spot_move = if dir == "UP" {
            spot_at_fill - spot_now
        } else {
            spot_now - spot_at_fill
        };
        let markout = mid_now - fill_price;

        if ts_3s.is_none() && age >= 3.0 {
            let _ = inner.db.execute(
                "UPDATE markouts SET ts_3s=?1, mid_3s=?2, spot_3s=?3, markout_3s=?4, spot_move_3s=?5, updated_at=?1 WHERE trade_uid=?6",
                params![ts, mid_now, spot_now, markout, adverse_spot_move, uid],
            );
        }
        if ts_10s.is_none() && age >= 10.0 {
            let _ = inner.db.execute(
                "UPDATE markouts SET ts_10s=?1, mid_10s=?2, spot_10s=?3, markout_10s=?4, spot_move_10s=?5, updated_at=?1 WHERE trade_uid=?6",
                params![ts, mid_now, spot_now, markout, adverse_spot_move, uid],
            );
        }
    }
}

/// Settles closed windows using official Polymarket Gamma TWAP60 outcome when available,
/// falling back to local TWAP60(close_ts) >= TWAP60(open_ts) only after 15 minutes.
fn settle_closed_windows(state: &AppState, ts: f64) {
    let initial = state.cfg.initial_bankroll;
    let mut inner = state.inner.lock().unwrap();
    let spot_now = inner.last_spot_mid;

    let closable: Vec<(String, f64, Option<f64>, Option<i64>)> = {
        let Ok(mut stmt) = inner.db.prepare(
            "SELECT window_id, close_ts, strike_k, outcome FROM market_windows WHERE status = 'ACTIVE' AND close_ts <= ?1 AND (outcome IS NOT NULL OR close_ts <= ?2)",
        ) else {
            return;
        };
        stmt.query_map(params![ts, ts - 900.0], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?))
        })
        .ok()
        .map(|rows| rows.filter_map(|r| r.ok()).collect())
        .unwrap_or_default()
    };

    for (win_id, close_ts, maybe_k, maybe_official) in closable {
        let (outcome, settle_source, settle_px) = if let Some(off) = maybe_official {
            (off, "GAMMA_OFFICIAL", spot_now)
        } else {
            let tw_close = inner.twap60_at(close_ts.round() as i64).unwrap_or(spot_now);
            let k = maybe_k.unwrap_or(tw_close);
            (if tw_close >= k { 1i64 } else { 0i64 }, "LOCAL_TWAP60_FALLBACK", tw_close)
        };

        let _ = inner.db.execute(
            "UPDATE market_windows SET settle_price=?1, outcome=?2, status='SETTLED', updated_at=?3 WHERE window_id=?4",
            params![settle_px, outcome, ts, win_id],
        );

        let trades: Vec<(String, String, String, String, f64, f64, f64, f64)> = {
            let Ok(mut stmt) = inner.db.prepare(
                r#"
                SELECT trade_uid, ledger_type, direction, bucket_id, shares, notional_usd, taker_fee, ev_at_sig
                FROM paper_trades
                WHERE window_id = ?1 AND fill_status = 'FILLED' AND won IS NULL
                "#,
            ) else {
                continue;
            };
            stmt.query_map(params![win_id], |r| {
                Ok((
                    r.get(0)?,
                    r.get(1)?,
                    r.get(2)?,
                    r.get(3)?,
                    r.get(4)?,
                    r.get(5)?,
                    r.get(6)?,
                    r.get(7)?,
                ))
            })
            .ok()
            .map(|rows| rows.filter_map(|r| r.ok()).collect())
            .unwrap_or_default()
        };

        for (uid, ledger_type, dir, bucket_id, shares, notional, taker_fee, ev_at_sig) in trades {
            let won = (dir == "UP" && outcome == 1) || (dir == "DOWN" && outcome == 0);
            let payout = if won { shares } else { 0.0 };
            let net_pnl = payout - notional;
            let gross_pnl = payout - (notional - taker_fee);

            let (m3, m10, sm3, sm10, spread_fill): (f64, f64, f64, f64, f64) = inner
                .db
                .query_row(
                    "SELECT COALESCE(markout_3s, 0.0), COALESCE(markout_10s, 0.0), COALESCE(spot_move_3s, 0.0), COALESCE(spot_move_10s, 0.0), COALESCE(spread_at_fill, 0.5) FROM markouts WHERE trade_uid = ?1",
                    params![uid],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)),
                )
                .unwrap_or((0.0, 0.0, 0.0, 0.0, 0.5));

            let (attribution, adverse_flag) =
                classify_attribution(won, ev_at_sig, m3, m10, sm3, sm10, spread_fill);

            let cur_bankroll = db::compute_ledger_metrics(&inner.db, &ledger_type, initial)
                .map(|m| m.bankroll)
                .unwrap_or(initial);
            let bankroll_after = cur_bankroll + net_pnl;

            let _ = inner.db.execute(
                r#"
                UPDATE paper_trades
                SET settled_ts=?1, won=?2, gross_pnl=?3, net_pnl=?4, bankroll_after=?5, attribution=?6
                WHERE trade_uid=?7
                "#,
                params![
                    ts,
                    if won { 1 } else { 0 },
                    gross_pnl,
                    net_pnl,
                    bankroll_after,
                    attribution,
                    uid
                ],
            );

            let mut penalty = 0.0;
            if ledger_type == "plan_c" || ledger_type == "probe" {
                let is_probe = ledger_type == "probe";
                if let Some((prev_state, next_state, delta)) =
                    inner.bandit.apply_attribution(&bucket_id, attribution, is_probe)
                {
                    penalty = delta;
                    if let Some(snap) = inner.bandit.buckets.get(&bucket_id).cloned() {
                        let _ = db::save_bucket(&inner.db, &snap, ts);
                    }
                    if prev_state != next_state {
                        db::log_event(
                            &inner.db,
                            "BUCKET_TRANSITION",
                            if next_state == BucketState::SOFT_BAN { "WARN" } else { "INFO" },
                            &format!(
                                "Bucket {} transitioned {} -> {}",
                                bucket_id,
                                prev_state.as_str(),
                                next_state.as_str()
                            ),
                            None,
                        );
                    }
                }
            }

            let _ = inner.db.execute(
                "UPDATE markouts SET adverse_flag=?1, penalty_applied=?2, attribution_note=?3, updated_at=?4 WHERE trade_uid=?5",
                params![
                    if adverse_flag { 1 } else { 0 },
                    penalty,
                    attribution,
                    ts,
                    uid
                ],
            );

            if ledger_type == "plan_c" {
                if let Some(reason) = inner.watchdog.on_plan_c_settlement(won, bankroll_after) {
                    warn!("[WATCHDOG] Kill-Switch triggered: {}", reason);
                    db::log_event(
                        &inner.db,
                        "WATCHDOG_KILL_SWITCH",
                        "CRITICAL",
                        &format!("Hard Watchdog locked Plan C: {}", reason),
                        None,
                    );
                }
            }

            info!(
                "[SETTLED] ({}) {} {} {} won={} net_pnl=${:.2} attr={}",
                settle_source, ledger_type, win_id, dir, won, net_pnl, attribution
            );
        }
    }
}

/// Evaluates Late-Window TWAP60 structural pricing signals and records live EvalTelemetry.
fn evaluate_once(state: &AppState, evaluated_keys: &mut HashSet<String>) {
    let ts = now_sec();
    let health = state.feed_health();
    if !health.all_healthy {
        let mut inner = state.inner.lock().unwrap();
        if let Some(ev) = inner.last_eval.as_mut() {
            ev.eval_ts = ts;
            ev.status_reason = format!("FEED_{}", health.status);
        }
        return;
    }

    let cfg = &state.cfg;
    let mut signals_to_spawn: Vec<PendingSignal> = Vec::new();
    let mut blocked_to_record: Vec<(PendingSignal, &'static str, String)> = Vec::new();

    {
        let mut inner = state.inner.lock().unwrap();
        let bankroll_c = db::compute_ledger_metrics(&inner.db, "plan_c", cfg.initial_bankroll)
            .map(|m| m.bankroll)
            .unwrap_or(cfg.initial_bankroll);
        let bankroll_b = db::compute_ledger_metrics(&inner.db, "plan_b", cfg.initial_bankroll)
            .map(|m| m.bankroll)
            .unwrap_or(cfg.initial_bankroll);

        if inner.watchdog.maybe_rollover_day(bankroll_c) {
            db::log_event(
                &inner.db,
                "WATCHDOG_RESET",
                "INFO",
                "UTC daily rollover reset Hard Watchdog",
                None,
            );
        }

        if !inner.vol_tracker.is_warmed_up() {
            return;
        }

        let Some(win) = inner.active_window.clone() else {
            return;
        };
        let Some(strike_k) = win.strike_k else {
            return;
        };
        if strike_k <= 0.0 || inner.last_spot_mid <= 0.0 {
            return;
        }

        let time_remaining_s = (win.close_ts - ts).max(0.0);
        let spot_mid = inner.last_spot_mid;
        let spot_spread = inner.last_spot_spread;
        let basis_bn_cb = inner.ema_basis_bn_cb.unwrap_or(0.0);
        let sigma = inner.vol_tracker.current_sigma();
        let vol_q = inner.vol_tracker.current_quantile();
        let tw_so_far = inner.twap_so_far(win.close_ts.round() as i64, ts.floor() as i64);

        // Always compute TWAP60 fair prob for live telemetry even outside [16, 90]s
        let (mu_twap, t_eff_s, d2, p_fair_up) = twap60_fair_prob(
            spot_mid,
            strike_k,
            tw_so_far,
            sigma,
            time_remaining_s,
            cfg.oracle_noise_usd,
            cfg.student_t_df,
        );
        let p_fair_down = 1.0 - p_fair_up;

        let up_best_ask = win.up_asks.first().map(|l| l.price);
        let dn_best_ask = win.down_asks.first().map(|l| l.price);

        let up_ev = up_best_ask.map(|ask| {
            let p_true = inner.calibration.apply(p_fair_up);
            let fee = dynamic_taker_fee(ask);
            net_ev(p_true, ask, fee, cfg.est_slippage_base)
        });
        let dn_ev = dn_best_ask.map(|ask| {
            let p_true = inner.calibration.apply(p_fair_down);
            let fee = dynamic_taker_fee(ask);
            net_ev(p_true, ask, fee, cfg.est_slippage_base)
        });

        let mut status_reason = if time_remaining_s <= 15.0 {
            "NO_ENTRY_FINAL_15S".to_string()
        } else if time_remaining_s > cfg.window_max_secs {
            format!("WAITING_LATE_WINDOW ({:.0}s > {:.0}s)", time_remaining_s, cfg.window_max_secs)
        } else if time_remaining_s < cfg.window_min_secs {
            "NO_ENTRY_BELOW_MIN_SECS".to_string()
        } else {
            "SCANNING_PRICE_BAND".to_string()
        };

        let in_window = time_remaining_s > 15.0
            && time_remaining_s <= cfg.window_max_secs
            && time_remaining_s >= cfg.window_min_secs;

        if in_window {
            let (_, _, bucket_id) = classify_bucket(vol_q, time_remaining_s);
            if let Some(bucket) = inner.bandit.buckets.get(&bucket_id).cloned() {
                let candidates: [(&'static str, f64, Option<f64>); 2] = [
                    ("UP", p_fair_up, up_best_ask),
                    ("DOWN", p_fair_down, dn_best_ask),
                ];

                let mut any_in_band = false;
                let mut any_triggered = false;

                for (dir, p_fair, maybe_ask) in candidates {
                    let Some(best_ask) = maybe_ask else {
                        continue;
                    };
                    if best_ask < cfg.price_min || best_ask > cfg.price_max {
                        continue;
                    }
                    any_in_band = true;

                    let p_true = inner.calibration.apply(p_fair);
                    let fee = dynamic_taker_fee(best_ask);
                    let ev = net_ev(p_true, best_ask, fee, cfg.est_slippage_base);
                    if ev <= cfg.base_edge {
                        status_reason = format!(
                            "{}_ASK_{:.2}_EV_{:+.3}_BELOW_EDGE_{:.3}",
                            dir, best_ask, ev, cfg.base_edge
                        );
                        continue;
                    }
                    any_triggered = true;
                    status_reason = format!("SIGNAL_{}_ASK_{:.2}_EV_{:+.3}", dir, best_ask, ev);

                    // Conservative tiered cap: 2% max on mid/underdog plays (< $0.70), 4% on favorites (>= $0.70)
                    let eff_cap = if best_ask < 0.70 {
                        cfg.max_value_exposure_pct
                    } else {
                        cfg.max_exposure_pct
                    };

                    // 1. Control Ledger: Plan B
                    let key_b = format!("plan_b:{}:{}", win.window_id, dir);
                    if !evaluated_keys.contains(&key_b) {
                        evaluated_keys.insert(key_b);
                        let all_in_cost = best_ask + fee + cfg.est_slippage_base;
                        let (kf, notional) = kelly_stake_usd(
                            bankroll_b,
                            p_true,
                            all_in_cost,
                            cfg.kelly_multiplier,
                            eff_cap,
                            1.0,
                        );
                        if notional >= 0.50 {
                            signals_to_spawn.push(PendingSignal {
                                trade_uid: format!("b-{}", Uuid::new_v4()),
                                ledger_type: "plan_b",
                                window_id: win.window_id.clone(),
                                direction: dir,
                                bucket_id: bucket_id.clone(),
                                bucket_state_at_sig: bucket.state.as_str().to_string(),
                                signal_ts: ts,
                                time_remaining_s,
                                spot_s_at_sig: spot_mid,
                                cex_spread_at_sig: spot_spread,
                                strike_k,
                                sigma_ewma: sigma,
                                vol_quantile: vol_q,
                                d2,
                                p_fair,
                                p_true,
                                best_ask_at_sig: best_ask,
                                est_slippage: cfg.est_slippage_base,
                                min_edge_used: cfg.base_edge,
                                ev_at_sig: ev,
                                kelly_fraction: kf,
                                w_k_at_sig: bucket.w_k,
                                target_notional_usd: notional,
                                latency_ms: sample_latency_ms(
                                    cfg.latency_min_ms,
                                    cfg.latency_max_ms,
                                ),
                            });
                        }
                    }

                    // 2. Main Ledger: Plan C
                    let key_c = format!("plan_c:{}:{}", win.window_id, dir);
                    if !evaluated_keys.contains(&key_c) {
                        evaluated_keys.insert(key_c);
                        let min_edge_k = inner.bandit.effective_min_edge(bucket.w_k, bucket.state);
                        let throttle = inner.bandit.kelly_throttle_factor(&bucket_id);
                        let all_in_cost = best_ask + fee + cfg.est_slippage_base;

                        let base_sig = PendingSignal {
                            trade_uid: format!("c-{}", Uuid::new_v4()),
                            ledger_type: "plan_c",
                            window_id: win.window_id.clone(),
                            direction: dir,
                            bucket_id: bucket_id.clone(),
                            bucket_state_at_sig: bucket.state.as_str().to_string(),
                            signal_ts: ts,
                            time_remaining_s,
                            spot_s_at_sig: spot_mid,
                            cex_spread_at_sig: spot_spread,
                            strike_k,
                            sigma_ewma: sigma,
                            vol_quantile: vol_q,
                            d2,
                            p_fair,
                            p_true,
                            best_ask_at_sig: best_ask,
                            est_slippage: cfg.est_slippage_base,
                            min_edge_used: min_edge_k,
                            ev_at_sig: ev,
                            kelly_fraction: 0.0,
                            w_k_at_sig: bucket.w_k,
                            target_notional_usd: 0.0,
                            latency_ms: sample_latency_ms(cfg.latency_min_ms, cfg.latency_max_ms),
                        };

                        if inner.watchdog.kill_switch_active {
                            let reason = inner
                                .watchdog
                                .trigger_reason
                                .clone()
                                .unwrap_or_else(|| "WATCHDOG_LOCKED".to_string());
                            blocked_to_record.push((base_sig.clone(), "BLOCKED_WATCHDOG", reason));
                            let mut probe_sig = base_sig;
                            probe_sig.trade_uid = format!("p-{}", Uuid::new_v4());
                            probe_sig.ledger_type = "probe";
                            probe_sig.target_notional_usd = (cfg.initial_bankroll * 0.01).max(1.0);
                            signals_to_spawn.push(probe_sig);
                        } else if bucket.state == BucketState::SOFT_BAN {
                            blocked_to_record.push((
                                base_sig.clone(),
                                "MISSED_SLIPPAGE",
                                "SOFT_BAN_BLOCKED".to_string(),
                            ));
                            let mut probe_sig = base_sig;
                            probe_sig.trade_uid = format!("p-{}", Uuid::new_v4());
                            probe_sig.ledger_type = "probe";
                            probe_sig.target_notional_usd = (cfg.initial_bankroll * 0.01).max(1.0);
                            signals_to_spawn.push(probe_sig);
                        } else if ev > min_edge_k {
                            let (kf, notional) = kelly_stake_usd(
                                bankroll_c,
                                p_true,
                                all_in_cost,
                                cfg.kelly_multiplier,
                                eff_cap,
                                throttle,
                            );
                            if notional >= 0.50 {
                                let mut sig = base_sig;
                                sig.kelly_fraction = kf;
                                sig.target_notional_usd = notional;
                                signals_to_spawn.push(sig);
                            }
                        }
                    }
                }

                if !any_in_band && !any_triggered {
                    status_reason = format!(
                        "ASK_OUT_OF_BAND (UP={:?}, DN={:?})",
                        up_best_ask, dn_best_ask
                    );
                }
            }
        }

        inner.last_eval = Some(EvalTelemetry {
            eval_ts: ts,
            window_id: win.window_id,
            time_remaining_s,
            spot_usd: spot_mid,
            basis_bn_cb,
            strike_k,
            mu_twap,
            t_eff_s,
            sigma_eff: sigma,
            vol_quantile: vol_q,
            up_p_fair: p_fair_up,
            up_best_ask,
            up_ev,
            dn_p_fair: p_fair_down,
            dn_best_ask,
            dn_ev,
            status_reason,
        });
    }

    for (sig, status, reason) in blocked_to_record {
        record_blocked_signal(state, &sig, status, &reason);
    }

    for sig in signals_to_spawn {
        spawn_delayed_fill(state.clone(), sig);
    }
}

pub async fn run_shadow_orchestrator(state: AppState) {
    info!("Shadow orchestrator v2 (TWAP60) started (eval=500ms, Late-Window 16–90s)");
    let mut evaluated_keys: HashSet<String> = HashSet::new();
    let mut tick_count: u64 = 0;

    loop {
        let ts = now_sec();
        evaluate_once(&state, &mut evaluated_keys);
        update_markouts(&state, ts);
        settle_closed_windows(&state, ts);

        tick_count += 1;
        if tick_count % 600 == 0 && evaluated_keys.len() > 2000 {
            evaluated_keys.clear();
        }

        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}
