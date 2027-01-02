use crate::config::AppConfig;
use crate::db;
use crate::defense::{classify_attribution_vol, classify_bucket, BucketState};
use crate::notifier::{NotifyMessage, NotifyPriority};
use crate::pricing::{
    apply_market_prior_shrinkage_mode, dynamic_taker_fee_with_rate, kelly_stake_usd,
    maker_rebate_per_share_with_rate, net_ev, twap60_fair_prob_mode,
};
use crate::simulator::{
    sample_execution_latency, walk_asks_for_fill_guarded_with_fee, BookLevel,
    ExecutionLatencyBreakdown, FillOutcome, OrderAction,
};
use crate::state::{
    ActiveWindow, AppState, EvalTelemetry, InnerState, PendingMakerOrder, CHAINLINK_TWAP_LAG_SECS,
};
use rusqlite::params;
use std::collections::HashMap;
use std::time::Duration;
use tracing::{info, warn};
use uuid::Uuid;

fn now_sec() -> f64 {
    chrono::Utc::now().timestamp_millis() as f64 / 1000.0
}

/// Risk-parity exposure cap: protects against 6:1 negative-skew bombs on high-price (>= $0.80)
/// contracts while preserving healthy sizing in the core/value bands.
pub fn risk_parity_cap(price: f64, cfg: &AppConfig) -> f64 {
    if price >= 0.80 {
        cfg.max_high_price_exposure_pct
    } else if price < 0.70 {
        cfg.max_value_exposure_pct
    } else {
        cfg.max_exposure_pct
    }
}

/// Strict fill-through check for realistic Post-Only Maker limit bids:
/// merely touching `best_bid == limit_price` never assumes front-of-queue fill;
/// the market must actually trade through (`best_ask <= limit` or `best_bid < limit`).
pub fn maker_bid_filled_through(
    limit_price: f64,
    best_bid: Option<f64>,
    best_ask: Option<f64>,
) -> bool {
    let ask_crossed = best_ask.map(|a| a <= limit_price + 1e-6).unwrap_or(false);
    let bid_wiped = best_bid.map(|b| b < limit_price - 1e-6).unwrap_or(false);
    ask_crossed || bid_wiped
}

pub const MAX_HEALTHY_BOOK_SPREAD: f64 = 0.12;

/// Returns true iff a two-sided Polymarket book exists with a healthy spread (<= $0.12),
/// matching `apply_market_prior_shrinkage` so wide/pulled books never bypass shrinkage or divergence checks.
pub fn is_healthy_two_sided_book(mid: Option<f64>, spread: Option<f64>) -> bool {
    matches!(
        (mid, spread),
        (Some(m), Some(sp)) if m > 0.01 && m < 0.99 && (0.0..=MAX_HEALTHY_BOOK_SPREAD).contains(&sp)
    )
}

/// Volatility-scaled pre-entry CEX spot reversal guard: blocks catching falling knives when
/// CEX spot just moved sharply against `dir` over the last 5s or 15s right before entry.
pub fn cex_reversal_breach(
    adverse_5s: f64,
    adverse_15s: f64,
    spot: f64,
    sigma: f64,
) -> Option<(&'static str, f64, f64)> {
    let s = spot.max(0.01);
    let sig = sigma.max(1e-7);
    let lim_5s = (1.15 * sig * s * 5.0_f64.sqrt()).max(s * 0.00012);
    if adverse_5s > lim_5s {
        return Some(("5s", adverse_5s, lim_5s));
    }
    let lim_15s = (1.25 * sig * s * 15.0_f64.sqrt()).max(s * 0.00022);
    if adverse_15s > lim_15s {
        return Some(("15s", adverse_15s, lim_15s));
    }
    None
}

/// Time- and price-tiered minimum net EV threshold:
/// - Inside closing TWAP60 lock-in (`T <= 60s`): uses `base_edge`
/// - Before TWAP60 begins (`T > 60s`): uses `pre_twap_min_edge`
pub fn effective_min_edge_for_signal(best_ask: f64, time_remaining_s: f64, cfg: &AppConfig) -> f64 {
    let roi_min_edge = best_ask * cfg.min_roi_pct;
    let time_base = if time_remaining_s > 60.0 {
        cfg.pre_twap_min_edge
    } else {
        cfg.base_edge
    };
    let price_base = if best_ask < 0.65 {
        cfg.value_min_edge
    } else {
        time_base
    };
    price_base.max(time_base).max(roi_min_edge)
}

fn book_mid_and_spread(bids: &[BookLevel], asks: &[BookLevel]) -> (Option<f64>, Option<f64>) {
    match (bids.first(), asks.first()) {
        (Some(b), Some(a)) if a.price >= b.price => {
            (Some((b.price + a.price) * 0.5), Some(a.price - b.price))
        }
        _ => (None, None),
    }
}

/// Top-of-book L2 order-book imbalance `(bid_sz - ask_sz) / (bid_sz + ask_sz)` in `[-1.0, 1.0]`.
/// Returns `None` if either side is missing or combined depth is below `min_depth_shares`
/// so thin dust quotes never falsely block valid signals.
pub fn top_of_book_obi(
    bids: &[BookLevel],
    asks: &[BookLevel],
    min_depth_shares: f64,
) -> Option<f64> {
    let (Some(b), Some(a)) = (bids.first(), asks.first()) else {
        return None;
    };
    if !b.size.is_finite() || !a.size.is_finite() || b.size < 0.0 || a.size < 0.0 {
        return None;
    }
    let total = b.size + a.size;
    if total < min_depth_shares.max(1e-6) {
        return None;
    }
    Some(((b.size - a.size) / total).clamp(-1.0, 1.0))
}

#[derive(Debug, Clone)]
struct PendingSignal {
    trade_uid: String,
    ledger_type: &'static str,
    asset: String,
    window_id: String,
    bucket_open_sec: i64,
    direction: &'static str,
    bucket_id: String,
    bucket_state_at_sig: String,
    signal_ts: f64,
    time_remaining_s: f64,
    spot_s_at_sig: f64,
    cex_spread_at_sig: f64,
    strike_k: f64,
    oracle_noise_usd: f64,
    oracle_noise_bps: f64,
    sigma_ewma: f64,
    vol_quantile: f64,
    d2: f64,
    p_fair: f64,
    p_true: f64,
    best_ask_at_sig: f64,
    taker_fee_rate: f64,
    est_slippage: f64,
    min_edge_used: f64,
    ev_at_sig: f64,
    kelly_fraction: f64,
    w_k_at_sig: f64,
    target_notional_usd: f64,
    reserved_bucket_usd: f64,
    latency_ms: u64,
    latency_breakdown: ExecutionLatencyBreakdown,
}

type PendingMarkoutRow = (String, String, String, f64, f64, f64, Option<f64>, Option<f64>);
type ClosableTradeRow = (
    String,
    String,
    String,
    String,
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
    f64,
);

fn record_blocked_signal(state: &AppState, sig: &PendingSignal, fill_status: &str, reason: &str) {
    let mut inner = state.inner.lock().unwrap();
    let _ = inner.db.execute(
        r#"
        INSERT OR IGNORE INTO paper_trades (
            trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
            signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
            sigma_ewma, vol_quantile, d2, p_fair, p_true, best_ask_at_sig, est_slippage,
            min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
            fill_status, attribution, skip_reason, created_at
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6,
            ?7, ?8, ?9, ?10, ?11,
            ?12, ?13, ?14, ?15, ?16, ?17, ?18,
            ?19, ?20, ?21, ?22, ?23,
            ?24, 'N/A', ?25, ?26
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
    inner.metrics_cache = None;
}

/// Spawns one shared-latency delayed task for all ledgers triggered by the same signal
/// (Common Random Numbers + single mutex snapshot so Plan B vs Plan C A/B comparisons
/// never diverge from independent RNG latency draws or mid-batch book updates).
fn spawn_delayed_fill_batch(state: AppState, latency_ms: u64, batch: Vec<PendingSignal>) {
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(latency_ms)).await;
        execute_virtual_fill_batch(&state, &batch);
    });
}

fn execute_virtual_fill_batch(state: &AppState, batch: &[PendingSignal]) {
    let fill_ts = now_sec();
    let mut alerts: Vec<NotifyMessage> = Vec::new();
    {
        let mut inner = state.inner.lock().unwrap();
        for sig in batch {
            if let Some(msg) = execute_virtual_fill_locked(&mut inner, &state.cfg, sig, fill_ts) {
                alerts.push(msg);
            }
        }
    }
    for msg in alerts {
        state.notify(msg);
    }
}

/// Resolves asset-isolated book, spot, volatility, TWAP60, basis drift, and perp adverse moves
/// for a delayed fill signal so primary and secondary assets never cross-contaminate.
#[allow(clippy::type_complexity)]
fn asset_fill_snapshot_locked(
    inner: &InnerState,
    cfg: &AppConfig,
    sig: &PendingSignal,
    fill_ts: f64,
) -> (
    Vec<BookLevel>,
    Vec<BookLevel>,
    Option<f64>,
    f64,
    f64,
    f64,
    Option<f64>,
    f64,
    (f64, f64),
) {
    let (_, btc_perp_adv) = inner.perp_adverse_move_bps(sig.direction, fill_ts, 0.6);
    if sig.asset == cfg.market_asset {
        let (asks, bids, close_ts_opt) = inner
            .active_window
            .as_ref()
            .filter(|w| w.window_id == sig.window_id)
            .map(|w| {
                if sig.direction == "UP" {
                    (w.up_asks.clone(), w.up_bids.clone(), Some(w.close_ts))
                } else {
                    (w.down_asks.clone(), w.down_bids.clone(), Some(w.close_ts))
                }
            })
            .unwrap_or((Vec::new(), Vec::new(), None));
        let sigma_now = inner
            .vol_tracker
            .pricing_sigma_for_mode(&cfg.vol_model, cfg.har_rv_floor);
        let tw_now = close_ts_opt
            .and_then(|c| inner.twap_so_far(c.round() as i64, fill_ts.floor() as i64));
        let perp_adv = inner.perp_adverse_move_bps(sig.direction, fill_ts, 0.6);
        (
            asks,
            bids,
            close_ts_opt,
            inner.last_spot_mid,
            inner.last_spot_spread,
            sigma_now,
            tw_now,
            inner.basis_drift_usd(),
            perp_adv,
        )
    } else if let Some(ea) = inner.extra_assets.get(&sig.asset) {
        let (asks, bids, close_ts_opt) = ea
            .active_window
            .as_ref()
            .filter(|w| w.window_id == sig.window_id)
            .map(|w| {
                if sig.direction == "UP" {
                    (w.up_asks.clone(), w.up_bids.clone(), Some(w.close_ts))
                } else {
                    (w.down_asks.clone(), w.down_bids.clone(), Some(w.close_ts))
                }
            })
            .unwrap_or((Vec::new(), Vec::new(), None));
        let sigma_now = ea
            .vol_tracker
            .pricing_sigma_for_mode(&cfg.vol_model, cfg.har_rv_floor);
        let tw_now = close_ts_opt
            .and_then(|c| ea.twap_so_far(c.round() as i64, fill_ts.floor() as i64));
        let asset_perp_adv = if sig.asset == "btc" {
            btc_perp_adv
        } else {
            ea.perp_adverse_move_bps(sig.direction, fill_ts, 0.6)
        };
        (
            asks,
            bids,
            close_ts_opt,
            ea.last_spot_mid,
            ea.last_spot_spread,
            sigma_now,
            tw_now,
            ea.basis_drift_usd(),
            (asset_perp_adv, btc_perp_adv),
        )
    } else {
        (
            Vec::new(),
            Vec::new(),
            None,
            0.0,
            0.0,
            sig.sigma_ewma,
            None,
            0.0,
            (0.0, btc_perp_adv),
        )
    }
}

fn format_window_display(window_id: &str) -> String {
    let asset = crate::state::extract_asset_from_window_id(window_id)
        .map(|a| a.to_ascii_uppercase())
        .unwrap_or_else(|| "5M".to_string());
    let short_ts = window_id.rsplit('-').next().unwrap_or(window_id);
    format!("{asset} {short_ts}")
}

fn execute_virtual_fill_locked(
    inner: &mut InnerState,
    cfg: &AppConfig,
    sig: &PendingSignal,
    fill_ts: f64,
) -> Option<NotifyMessage> {
    let price_min = cfg.price_min;
    let price_max = cfg.price_max;

    let (
        latest_asks,
        latest_bids,
        close_ts_opt,
        spot_at_fill,
        spread_at_fill,
        sigma_now,
        tw_now,
        drift,
        (perp_a_adv, perp_b_adv),
    ) = asset_fill_snapshot_locked(inner, cfg, sig, fill_ts);

    let (mid_now, sp_now) = book_mid_and_spread(&latest_bids, &latest_asks);
    let book_healthy = is_healthy_two_sided_book(mid_now, sp_now);
    let entry_spread_too_wide = sp_now
        .map(|sp| sp > cfg.max_entry_spread + 1e-6)
        .unwrap_or(true);

    // Recompute fair probability & market-shrunk p_true post-latency in exact same-coordinate
    // CEX space (no cross-coordinate Chainlink offset subtraction), while capping shrinkage mid
    // at best_ask_at_sig so an upward ask spike cannot inflate p_true to rubber-stamp a chase.
    let (p_cal_at_fill, p_true_at_fill) = if let Some(close_ts) = close_ts_opt.filter(|_| {
        spot_at_fill.is_finite()
            && sig.strike_k.is_finite()
            && spot_at_fill > 0.0
            && sig.strike_k > 0.0
    }) {
        let rem_s = (close_ts - fill_ts).max(0.5);
        let eff_rem_s = (rem_s - CHAINLINK_TWAP_LAG_SECS as f64).max(0.5);
        let (_, _, _, p_up_now) = twap60_fair_prob_mode(
            spot_at_fill,
            sig.strike_k,
            tw_now,
            sigma_now,
            eff_rem_s,
            sig.oracle_noise_usd,
            sig.oracle_noise_bps,
            drift,
            cfg.student_t_df,
            cfg.student_t_scale(),
            &cfg.pricing_dist,
        );
        let p_raw = if sig.direction == "UP" {
            p_up_now
        } else {
            1.0 - p_up_now
        };
        let p_cal = inner.calibration.apply(p_raw);
        let eff_mid_for_shrink = mid_now.map(|m| m.min(sig.best_ask_at_sig));
        let p_shrunk = apply_market_prior_shrinkage_mode(
            p_cal,
            eff_mid_for_shrink,
            sp_now,
            cfg.market_prior_alpha,
            &cfg.market_prior_mode,
        );
        (p_cal, p_shrunk)
    } else {
        (sig.p_fair, sig.p_true)
    };

    // Guard against mid-flight adverse spot spike or extreme model-vs-market divergence
    let adverse_flight_spot = if sig.direction == "UP" {
        sig.spot_s_at_sig - spot_at_fill
    } else {
        spot_at_fill - sig.spot_s_at_sig
    };
    let flight_spot_limit = (sig.sigma_ewma * spot_at_fill.max(0.01) * 1.5)
        .max(spot_at_fill.max(0.01) * 0.00015);
    let divergence_too_wide = if book_healthy {
        mid_now
            .map(|m| (p_cal_at_fill - m).abs() > cfg.max_model_market_divergence)
            .unwrap_or(false)
    } else {
        false
    };

    let flight_perp_bad = if cfg.perp_guard_enabled {
        if perp_a_adv >= cfg.perp_cancel_bps_asset || perp_b_adv >= cfg.perp_cancel_bps_btc {
            Some((perp_a_adv, perp_b_adv))
        } else {
            None
        }
    } else {
        None
    };

    // Require at least half of the target edge (floor 0.5%) to survive latency & slippage
    let min_fill_edge = (sig.min_edge_used * 0.5).max(0.005);
    let outcome = if !book_healthy {
        FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: latest_asks.first().map(|l| l.price),
            realized_slippage: latest_asks.first().map(|l| l.price - sig.best_ask_at_sig),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: None,
            skip_reason: Some(format!("WIDE_OR_ONE_SIDED_BOOK (spread={:?})", sp_now)),
        }
    } else if entry_spread_too_wide {
        FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: latest_asks.first().map(|l| l.price),
            realized_slippage: latest_asks.first().map(|l| l.price - sig.best_ask_at_sig),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: None,
            skip_reason: Some(format!(
                "WIDE_ENTRY_SPREAD ({:.3} > {:.3})",
                sp_now.unwrap_or(0.0),
                cfg.max_entry_spread
            )),
        }
    } else if divergence_too_wide {
        FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: latest_asks.first().map(|l| l.price),
            realized_slippage: latest_asks.first().map(|l| l.price - sig.best_ask_at_sig),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: None,
            skip_reason: Some(format!(
                "MODEL_MARKET_DIVERGENCE (p_cal={:.3} vs mid={:.3})",
                p_cal_at_fill,
                mid_now.unwrap_or(0.0)
            )),
        }
    } else if let Some((a_adv, b_adv)) = flight_perp_bad {
        FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: latest_asks.first().map(|l| l.price),
            realized_slippage: latest_asks.first().map(|l| l.price - sig.best_ask_at_sig),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: None,
            skip_reason: Some(format!(
                "ADVERSE_PERP_FLIGHT (asset={:.2}bps btc={:.2}bps)",
                a_adv, b_adv
            )),
        }
    } else if adverse_flight_spot > flight_spot_limit {
        FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: latest_asks.first().map(|l| l.price),
            realized_slippage: latest_asks.first().map(|l| l.price - sig.best_ask_at_sig),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: None,
            skip_reason: Some(format!(
                "ADVERSE_SPOT_REVERSAL (-${:.2} > ${:.2})",
                adverse_flight_spot, flight_spot_limit
            )),
        }
    } else {
        // Re-clamp notional to post-latency risk_parity_cap if ask slipped up into a stricter tier
        let eff_target_notional = if let Some(top_ask) = latest_asks.first() {
            let cur_bankroll = match sig.ledger_type {
                "plan_c" => inner.plan_c_bankroll,
                "plan_b" => inner.plan_b_bankroll,
                _ => cfg.initial_bankroll,
            };
            let post_cap_usd = cur_bankroll * risk_parity_cap(top_ask.price, cfg);
            if sig.ledger_type == "plan_c" || sig.ledger_type == "plan_b" {
                sig.target_notional_usd.min(post_cap_usd)
            } else {
                sig.target_notional_usd
            }
        } else {
            sig.target_notional_usd
        };
        walk_asks_for_fill_guarded_with_fee(
            &latest_asks,
            eff_target_notional,
            sig.best_ask_at_sig,
            p_true_at_fill,
            price_min,
            price_max,
            min_fill_edge,
            cfg.max_adverse_fill_drop,
            cfg.max_adverse_fill_slippage,
            sig.taker_fee_rate,
        )
    };

    // Reconcile opposing-hedge lock and cross-asset 5m bucket exposure reservation
    if sig.ledger_type == "plan_b" || sig.ledger_type == "plan_c" {
        let bkt_key = format!("{}:{}", sig.ledger_type, sig.bucket_open_sec);
        if outcome.status != "FILLED" {
            let win_key = format!("{}:{}", sig.ledger_type, sig.window_id);
            if inner
                .filled_window_dir
                .get(&win_key)
                .map(|d| d.as_str() == sig.direction)
                .unwrap_or(false)
            {
                inner.filled_window_dir.remove(&win_key);
            }
            if sig.reserved_bucket_usd > 0.0 {
                if let Some(used) = inner.bucket_exposure_usd.get_mut(&bkt_key) {
                    *used = (*used - sig.reserved_bucket_usd).max(0.0);
                    if *used <= 1e-6 {
                        inner.bucket_exposure_usd.remove(&bkt_key);
                    }
                }
            }
            if let Some(cnt) = inner.bucket_trade_count.get_mut(&bkt_key) {
                *cnt = cnt.saturating_sub(1);
                if *cnt == 0 {
                    inner.bucket_trade_count.remove(&bkt_key);
                }
            }
        } else if sig.reserved_bucket_usd > 0.0 {
            let actual_notional = outcome.notional_usd.unwrap_or(sig.reserved_bucket_usd);
            let delta = actual_notional - sig.reserved_bucket_usd;
            if delta.abs() > 1e-6 {
                let entry = inner.bucket_exposure_usd.entry(bkt_key).or_insert(0.0);
                *entry = (*entry + delta).max(0.0);
            }
        }
    }

    let depth_json = serde_json::to_string(&latest_asks).unwrap_or_else(|_| "[]".to_string());
    let initial_attr = if outcome.status == "FILLED" {
        "PENDING"
    } else {
        "N/A"
    };

    let _ = inner.db.execute(
        r#"
        INSERT OR IGNORE INTO paper_trades (
            trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
            signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
            sigma_ewma, vol_quantile, d2, p_fair, p_true, p_true_at_fill, best_ask_at_sig, est_slippage,
            min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
            fill_ts, fill_status, fill_price_vwap, realized_slippage, taker_fee,
            shares, notional_usd, ev_after_fill, book_depth_json, attribution, skip_reason, created_at
        ) VALUES (
            ?1, ?2, ?3, ?4, ?5, ?6,
            ?7, ?8, ?9, ?10, ?11,
            ?12, ?13, ?14, ?15, ?16, ?17, ?18, ?19,
            ?20, ?21, ?22, ?23, ?24,
            ?25, ?26, ?27, ?28, ?29,
            ?30, ?31, ?32, ?33, ?34, ?35, ?36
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
            p_true_at_fill,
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
            initial_attr,
            outcome.skip_reason,
            fill_ts,
        ],
    );

    let mut notify_msg: Option<NotifyMessage> = None;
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
            inner.pending_markouts = true;
            let lb = &sig.latency_breakdown;
            info!(
                "[SHADOW FILL] {} {} {} {} vwap={:.4} shares={:.2} p_true={:.3} (sig={:.3}) ev={:.4} latency={}ms (sign={} submit={} queue={} tail={} src={})",
                sig.ledger_type,
                sig.window_id,
                sig.direction,
                sig.bucket_id,
                fill_price,
                outcome.shares.unwrap_or(0.0),
                p_true_at_fill,
                sig.p_true,
                outcome.ev_after_fill.unwrap_or(0.0),
                sig.latency_ms,
                lb.sign_ms,
                lb.submit_ms,
                lb.queue_ms,
                lb.tail_ms,
                lb.rtt_source
            );
            if sig.ledger_type == "plan_c" && inner.runtime_notify.notify_on_fill {
                let win_lbl = format_window_display(&sig.window_id);
                let asset_lbl = sig.asset.to_ascii_uppercase();
                let notional = outcome.notional_usd.unwrap_or(sig.target_notional_usd);
                let ev_pct = outcome.ev_after_fill.unwrap_or(sig.ev_at_sig) * 100.0;
                notify_msg = Some(NotifyMessage {
                    title: format!("⚡ 方案 C 開倉 {} {} @ ${:.3}", asset_lbl, sig.direction, fill_price),
                    body: format!(
                        "窗口: {} (T={:.0}s) | 桶: {}\n勝率預估: {:.1}% | EV: {:+.2}% | 注碼: ${:.2}\n延遲: {}ms (簽{}/送{}/排{}/尾{})",
                        win_lbl,
                        sig.time_remaining_s,
                        sig.bucket_id,
                        p_true_at_fill * 100.0,
                        ev_pct,
                        notional,
                        sig.latency_ms,
                        lb.sign_ms,
                        lb.submit_ms,
                        lb.queue_ms,
                        lb.tail_ms
                    ),
                    priority: NotifyPriority::Normal,
                    tag: "zap",
                });
            }
        }
    } else {
        let lb = &sig.latency_breakdown;
        info!(
            "[SHADOW SKIP] {} {} {} reason={:?} latency={}ms (sign={} submit={} queue={} tail={} src={})",
            sig.ledger_type,
            sig.window_id,
            sig.direction,
            outcome.skip_reason,
            sig.latency_ms,
            lb.sign_ms,
            lb.submit_ms,
            lb.queue_ms,
            lb.tail_ms,
            lb.rtt_source
        );
    }
    inner.metrics_cache = None;
    notify_msg
}

/// Resolves the active window and live spot price for `win_id` across primary and extra assets.
fn lookup_window_and_spot<'a>(
    inner: &'a InnerState,
    win_id: &str,
) -> Option<(&'a ActiveWindow, f64)> {
    if let Some(w) = inner.active_window.as_ref().filter(|w| w.window_id == win_id) {
        return Some((w, inner.last_spot_mid));
    }
    for ea in inner.extra_assets.values() {
        if let Some(w) = ea.active_window.as_ref().filter(|w| w.window_id == win_id) {
            return Some((w, ea.last_spot_mid));
        }
    }
    None
}

/// Resolves asset-isolated live spot and local TWAP60 fallback for `win_id` so secondary assets
/// (e.g. BTC/SOL) can NEVER be settled using primary ETH spot/TWAP60.
fn resolve_asset_spot_and_twap(
    inner: &InnerState,
    cfg: &AppConfig,
    win_id: &str,
    close_sec: i64,
) -> (f64, Option<f64>) {
    if win_id.starts_with(cfg.slug_prefix()) {
        return (inner.last_spot_mid, inner.twap60_at(close_sec));
    }
    if let Some(asset_code) = crate::state::extract_asset_from_window_id(win_id) {
        if let Some(ea) = inner.extra_assets.get(asset_code) {
            return (ea.last_spot_mid, ea.twap60_at(close_sec));
        }
    }
    (0.0, None)
}

fn update_markouts(state: &AppState, ts: f64) {
    let mut inner = state.inner.lock().unwrap();
    if !inner.pending_markouts {
        return;
    }

    let pending: Vec<PendingMarkoutRow> = {
        let Ok(mut stmt) = inner.db.prepare(
            r#"
            SELECT m.trade_uid, t.window_id, t.direction, t.fill_ts, m.fill_price, m.spot_at_fill, m.ts_3s, m.ts_10s
            FROM markouts m
            JOIN paper_trades t ON t.trade_uid = m.trade_uid
            WHERE t.fill_status = 'FILLED'
              AND t.won IS NULL
              AND ((m.ts_3s IS NULL AND t.fill_ts >= ?1) OR (m.ts_10s IS NULL AND t.fill_ts >= ?2))
            "#,
        ) else {
            return;
        };
        stmt.query_map(params![ts - 10.0, ts - 20.0], |r| {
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

    if pending.is_empty() {
        inner.pending_markouts = false;
        return;
    }

    for (uid, win_id, dir, fill_ts, fill_price, spot_at_fill, ts_3s, ts_10s) in pending {
        let age = ts - fill_ts;
        if age < 3.0 {
            continue;
        }

        // Realizable exit price & matching asset spot (never fabricate or cross-contaminate assets)
        let Some((exit_px, spot_now)) = lookup_window_and_spot(&inner, &win_id).and_then(|(w, s)| {
            if s <= 0.0 || !s.is_finite() {
                return None;
            }
            let (bids, asks) = if dir == "UP" {
                (&w.up_bids, &w.up_asks)
            } else {
                (&w.down_bids, &w.down_asks)
            };
            let px = match (bids.first(), asks.first()) {
                (Some(b), _) => Some(b.price),
                (None, Some(a)) => Some((a.price - 0.01).max(0.0)),
                _ => None,
            }?;
            Some((px, s))
        }) else {
            continue;
        };

        let adverse_spot_move = if dir == "UP" {
            spot_at_fill - spot_now
        } else {
            spot_now - spot_at_fill
        };
        let markout = exit_px - fill_price;

        // Only capture 3s markout inside [3.0s, 9.5s); never copy a late 10s quote into markout_3s
        if ts_3s.is_none() && (3.0..9.5).contains(&age) {
            let _ = inner.db.execute(
                "UPDATE markouts SET ts_3s=?1, mid_3s=?2, spot_3s=?3, markout_3s=?4, spot_move_3s=?5, updated_at=?1 WHERE trade_uid=?6",
                params![ts, exit_px, spot_now, markout, adverse_spot_move, uid],
            );
        }
        // Only capture 10s markout inside [10.0s, 20.0s) so late reconnects never pollute attribution
        if ts_10s.is_none() && (10.0..20.0).contains(&age) {
            let _ = inner.db.execute(
                "UPDATE markouts SET ts_10s=?1, mid_10s=?2, spot_10s=?3, markout_10s=?4, spot_move_10s=?5, updated_at=?1 WHERE trade_uid=?6",
                params![ts, exit_px, spot_now, markout, adverse_spot_move, uid],
            );
        }
    }
}

/// Settles closed windows using official Polymarket Gamma TWAP60 outcome when available,
/// falling back to asset-isolated local TWAP60(close_ts) >= TWAP60(open_ts) only after 15 minutes.
fn settle_closed_windows(state: &AppState, ts: f64) {
    let initial = state.cfg.initial_bankroll;
    let mut pending_alerts: Vec<NotifyMessage> = Vec::new();
    let mut inner = state.inner.lock().unwrap();

    // Expire empty >1h old ACTIVE windows that carry zero filled paper/live orders so they never block pollers
    let _ = inner.db.execute(
        r#"
        UPDATE market_windows
        SET status = 'EXPIRED', updated_at = ?1
        WHERE status = 'ACTIVE'
          AND close_ts <= ?2
          AND outcome IS NULL
          AND NOT EXISTS (
              SELECT 1 FROM paper_trades pt
              WHERE pt.window_id = market_windows.window_id AND pt.fill_status = 'FILLED'
          )
          AND NOT EXISTS (
              SELECT 1 FROM live_orders lo
              WHERE lo.window_id = market_windows.window_id
                AND lo.status IN ('RESERVED', 'SUBMITTING', 'MATCHED', 'LIVE', 'DELAYED', 'FILLED', 'AMBIGUOUS_TIMEOUT')
          )
        "#,
        params![ts, ts - 3600.0],
    );

    type ClosableWindowRow = (String, f64, Option<f64>, Option<i64>, String);
    let closable: Vec<ClosableWindowRow> = {
        let Ok(mut stmt) = inner.db.prepare(
            r#"
            SELECT window_id, close_ts, strike_k, outcome, status
            FROM market_windows
            WHERE (status = 'ACTIVE' AND close_ts <= ?1 AND (outcome IS NOT NULL OR close_ts <= ?2))
               OR (status = 'SETTLED' AND outcome IS NOT NULL AND (
                    EXISTS (
                        SELECT 1 FROM paper_trades pt
                        WHERE pt.window_id = market_windows.window_id AND pt.fill_status = 'FILLED' AND pt.won IS NULL
                    )
                    OR EXISTS (
                        SELECT 1 FROM live_orders lo
                        WHERE lo.window_id = market_windows.window_id AND lo.status IN ('FILLED', 'MATCHED') AND lo.won IS NULL
                    )
               ))
            "#,
        ) else {
            return;
        };
        stmt.query_map(params![ts, ts - 900.0], |r| {
            Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?))
        })
        .ok()
        .map(|rows| rows.filter_map(|r| r.ok()).collect())
        .unwrap_or_default()
    };

    for (win_id, close_ts, maybe_k, maybe_official, prev_status) in closable {
        let (asset_spot, asset_twap) =
            resolve_asset_spot_and_twap(&inner, &state.cfg, &win_id, close_ts.round() as i64);
        let (outcome, settle_source, settle_px) = if let Some(off) = maybe_official {
            let px = asset_twap.unwrap_or(asset_spot);
            (
                off,
                if prev_status == "SETTLED" {
                    "ORPHAN_RECOVERY"
                } else {
                    "GAMMA_OFFICIAL"
                },
                px,
            )
        } else {
            let Some(tw_close) = asset_twap else {
                // Do not corrupt historical settlement using mismatched asset or live spot after a gap
                continue;
            };
            let k = maybe_k.unwrap_or(tw_close);
            (
                if tw_close >= k { 1i64 } else { 0i64 },
                "LOCAL_TWAP60_FALLBACK",
                tw_close,
            )
        };

        let mut staged_c = inner.plan_c_bankroll;
        let mut staged_b = inner.plan_b_bankroll;
        let mut staged_m = inner.maker_bankroll;
        let mut staged_bandit = inner.bandit.clone();
        let mut staged_wd = inner.watchdog.clone();
        let notify_on_alert = inner.runtime_notify.notify_on_alert;
        let notify_on_settle = inner.runtime_notify.notify_on_settle;
        let mut win_alerts: Vec<NotifyMessage> = Vec::new();
        let mut win_logs: Vec<(String, String, bool, f64, String)> = Vec::new();
        let mut live_settled_any = false;
        let mut any_settled_paper = false;

        let commit_res: anyhow::Result<()> = (|| {
            let tx = inner.db.unchecked_transaction()?;

            let settled_live = db::settle_live_orders_for_window(&tx, &win_id, outcome, ts)?;
            if !settled_live.is_empty() {
                live_settled_any = true;
                let utc_day = crate::live_exec::utc_day_string(ts);
                let live_stats = db::compute_live_daily_stats(&tx, &utc_day).unwrap_or_default();
                for (live_uid, dir, won, shares, net_pnl) in settled_live {
                    info!(
                        "[LIVE SETTLED] {} {} {} won={} shares={:.2} est_net_pnl=${:+.3} daily_pnl=${:+.2}",
                        win_id, dir, live_uid, won, shares, net_pnl, live_stats.realized_pnl_usd
                    );
                    db::log_event(
                        &tx,
                        "LIVE_ORDER_SETTLED",
                        if won { "INFO" } else { "WARN" },
                        &format!(
                            "Live order {} {} {} won={} shares={:.2} est_net_pnl=${:+.2} daily_pnl=${:+.2}",
                            win_id, dir, live_uid, won, shares, net_pnl, live_stats.realized_pnl_usd
                        ),
                        None,
                    );
                    win_alerts.push(NotifyMessage {
                        title: format!(
                            "{} Live 結算{} {:+.2} USD",
                            if won { "✅" } else { "❌" },
                            if won { "盈利" } else { "虧損" },
                            net_pnl
                        ),
                        body: format!(
                            "窗口: {win_id} | 方向: {dir} | 份額: {shares:.2}\n今日 Live 已實現 PnL: `${:+.2}` / 上限 `-${:.2}`",
                            live_stats.realized_pnl_usd, state.cfg.live_max_daily_loss_usd
                        ),
                        priority: if live_stats.realized_pnl_usd <= -state.cfg.live_max_daily_loss_usd {
                            NotifyPriority::High
                        } else {
                            NotifyPriority::Normal
                        },
                        tag: if won { "white_check_mark" } else { "x" },
                    });
                }
                if live_stats.realized_pnl_usd <= -state.cfg.live_max_daily_loss_usd {
                    let msg = format!(
                        "Daily live loss cap reached (realized=${:+.2} <= -${:.2}); blocking new live orders until 00:00 UTC",
                        live_stats.realized_pnl_usd, state.cfg.live_max_daily_loss_usd
                    );
                    warn!("[LIVE] {msg}");
                    db::log_event(&tx, "LIVE_DAILY_LOSS_CAP", "CRITICAL", &msg, None);
                }
            }

            let trades: Vec<ClosableTradeRow> = {
                let mut stmt = tx.prepare(
                    r#"
                    SELECT trade_uid, ledger_type, direction, bucket_id, shares, notional_usd, taker_fee, ev_at_sig, spot_s_at_sig, sigma_ewma, best_ask_at_sig
                    FROM paper_trades
                    WHERE window_id = ?1 AND fill_status = 'FILLED' AND won IS NULL
                    "#,
                )?;
                let rows = stmt
                    .query_map(params![win_id], |r| {
                        Ok((
                            r.get(0)?,
                            r.get(1)?,
                            r.get(2)?,
                            r.get(3)?,
                            r.get(4)?,
                            r.get(5)?,
                            r.get(6)?,
                            r.get(7)?,
                            r.get(8)?,
                            r.get(9)?,
                            r.get(10)?,
                        ))
                    })?
                    .collect::<rusqlite::Result<Vec<_>>>()?;
                rows
            };

            for (
                uid,
                ledger_type,
                dir,
                bucket_id,
                shares,
                notional,
                taker_fee,
                ev_at_sig,
                spot_s_at_sig,
                sigma_ewma,
                best_ask_at_sig,
            ) in trades
            {
                any_settled_paper = true;
                let won = (dir == "UP" && outcome == 1) || (dir == "DOWN" && outcome == 0);
                let payout = if won { shares } else { 0.0 };
                let net_pnl = payout - notional;
                let gross_pnl = payout - (notional - taker_fee);

                let (m3, m10, sm3, sm10, spread_fill, spot_at_fill, fill_price): (
                    Option<f64>,
                    Option<f64>,
                    f64,
                    f64,
                    f64,
                    f64,
                    f64,
                ) = tx
                    .query_row(
                        "SELECT markout_3s, markout_10s, COALESCE(spot_move_3s, 0.0), COALESCE(spot_move_10s, 0.0), COALESCE(spread_at_fill, 0.5), COALESCE(spot_at_fill, ?2), COALESCE(fill_price, ?3) FROM markouts WHERE trade_uid = ?1",
                        params![uid, spot_s_at_sig, best_ask_at_sig],
                        |r| {
                            Ok((
                                r.get(0)?,
                                r.get(1)?,
                                r.get(2)?,
                                r.get(3)?,
                                r.get(4)?,
                                r.get(5)?,
                                r.get(6)?,
                            ))
                        },
                    )
                    .unwrap_or((None, None, 0.0, 0.0, 0.5, spot_s_at_sig, best_ask_at_sig));

                // Capture adverse drops that happened during the 150-250ms flight before fill_ts
                let pre_fill_px_delta = fill_price - best_ask_at_sig;
                let eff_m3 = m3.map(|m| m.min(m + pre_fill_px_delta));
                let eff_m10 = m10.map(|m| m.min(m + pre_fill_px_delta));
                let flight_adverse_spot = if dir == "UP" {
                    spot_s_at_sig - spot_at_fill
                } else {
                    spot_at_fill - spot_s_at_sig
                };
                let eff_sm3 = sm3.max(sm3 + flight_adverse_spot);
                let eff_sm10 = sm10.max(sm10 + flight_adverse_spot);

                let (attribution, adverse_flag) = classify_attribution_vol(
                    won,
                    ev_at_sig,
                    eff_m3,
                    eff_m10,
                    eff_sm3,
                    eff_sm10,
                    spread_fill,
                    spot_at_fill,
                    sigma_ewma,
                );

                let cur_bankroll = match ledger_type.as_str() {
                    "plan_c" => staged_c,
                    "plan_b" => staged_b,
                    "maker" => staged_m,
                    _ => initial,
                };
                let bankroll_after = cur_bankroll + net_pnl;
                if ledger_type == "plan_c" {
                    staged_c = bankroll_after;
                } else if ledger_type == "plan_b" {
                    staged_b = bankroll_after;
                } else if ledger_type == "maker" {
                    staged_m = bankroll_after;
                }

                tx.execute(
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
                )?;

                let mut penalty = 0.0;
                if ledger_type == "plan_c" || ledger_type == "probe" {
                    let is_probe = ledger_type == "probe";
                    if let Some((prev_state, next_state, delta)) =
                        staged_bandit.apply_attribution(&bucket_id, attribution, is_probe)
                    {
                        penalty = delta;
                        if let Some(snap) = staged_bandit.buckets.get(&bucket_id).cloned() {
                            db::save_bucket(&tx, &snap, ts)?;
                        }
                        if prev_state != next_state {
                            db::log_event(
                                &tx,
                                "BUCKET_TRANSITION",
                                if next_state == BucketState::SOFT_BAN {
                                    "WARN"
                                } else {
                                    "INFO"
                                },
                                &format!(
                                    "Bucket {} transitioned {} -> {}",
                                    bucket_id,
                                    prev_state.as_str(),
                                    next_state.as_str()
                                ),
                                None,
                            );
                            if next_state == BucketState::SOFT_BAN && notify_on_alert {
                                win_alerts.push(NotifyMessage {
                                    title: format!("⚠️ 狀態桶進入 SOFT_BAN ({bucket_id})"),
                                    body: format!(
                                        "桶 {} 由 {} 切換為 SOFT_BAN\n該波動/時段組合已自動改由純探針監控直至回溫。",
                                        bucket_id,
                                        prev_state.as_str()
                                    ),
                                    priority: NotifyPriority::High,
                                    tag: "warning",
                                });
                            }
                        }
                    }
                }

                tx.execute(
                    "UPDATE markouts SET adverse_flag=?1, penalty_applied=?2, attribution_note=?3, updated_at=?4 WHERE trade_uid=?5",
                    params![
                        if adverse_flag { 1 } else { 0 },
                        penalty,
                        attribution,
                        ts,
                        uid
                    ],
                )?;

                if ledger_type == "plan_c" {
                    let mut wd_tripped_reason: Option<String> = None;
                    if let Some(reason) = staged_wd.on_plan_c_settlement(won, bankroll_after) {
                        warn!("[WATCHDOG] Kill-Switch triggered: {}", reason);
                        db::log_event(
                            &tx,
                            "WATCHDOG_KILL_SWITCH",
                            "CRITICAL",
                            &format!("Hard Watchdog locked Plan C: {}", reason),
                            None,
                        );
                        wd_tripped_reason = Some(reason);
                    }
                    db::save_watchdog(&tx, &staged_wd)?;

                    if notify_on_settle {
                        let m = db::compute_ledger_metrics(&tx, "plan_c", initial)
                            .unwrap_or_default();
                        let win_lbl = format_window_display(&win_id);
                        let pnl_sign = if m.net_pnl >= 0.0 { "+" } else { "" };
                        let (icon, label, tag) = if won {
                            ("✅", "盈利", "white_check_mark")
                        } else {
                            ("❌", "虧損", "x")
                        };
                        win_alerts.push(NotifyMessage {
                            title: format!("{icon} 方案 C 結算{label} {:+.2} USD", net_pnl),
                            body: format!(
                                "窗口: {win_lbl} | 方向: {dir} | 歸因: {attribution}\n本金: ${:.2} (累計 {pnl_sign}${:.2}) | 回撤: ${:.2}\n勝率: {:.1}% (預測 {:.1}%) | 進度: {}/100 筆",
                                m.bankroll,
                                m.net_pnl,
                                m.max_drawdown_usd,
                                m.actual_win_rate_pct,
                                m.avg_pred_prob_pct,
                                m.settled_trades,
                            ),
                            priority: NotifyPriority::Normal,
                            tag,
                        });
                    }

                    if let Some(reason) = wd_tripped_reason {
                        if notify_on_alert {
                            let reset_note = if staged_wd.is_consec_limit_trip()
                                && staged_wd.consec_cooldown_mins > 0
                            {
                                format!(
                                    "方案 C 已暫停新倉，將於 {} 分鐘冷卻後自動重置（保留當日回撤 {:.2}%）。",
                                    staged_wd.consec_cooldown_mins,
                                    staged_wd.daily_drawdown_pct * 100.0
                                )
                            } else {
                                "方案 C 已自動暫停新倉，直至次日 UTC 重置（或手動重置）。"
                                    .to_string()
                            };
                            win_alerts.push(NotifyMessage {
                                title: "🚨 Hard Watchdog 熔斷鎖倉".to_string(),
                                body: format!(
                                    "原因: {reason}\n最新本金: ${:.2} | 連敗: {} 筆\n{reset_note}",
                                    bankroll_after, staged_wd.consecutive_losses
                                ),
                                priority: NotifyPriority::High,
                                tag: "rotating_light",
                            });
                        }
                    }
                }

                win_logs.push((ledger_type, dir, won, net_pnl, attribution.to_string()));
            }

            // Mark market_windows SETTLED LAST inside the same atomic transaction
            tx.execute(
                "UPDATE market_windows SET settle_price=?1, outcome=?2, status='SETTLED', updated_at=?3 WHERE window_id=?4",
                params![settle_px, outcome, ts, win_id],
            )?;

            tx.commit()?;
            Ok(())
        })();

        match commit_res {
            Ok(()) => {
                inner.plan_c_bankroll = staged_c;
                inner.plan_b_bankroll = staged_b;
                inner.maker_bankroll = staged_m;
                inner.bandit = staged_bandit;
                inner.watchdog = staged_wd;
                if live_settled_any || any_settled_paper {
                    inner.metrics_cache = None;
                }
                for (ledger_type, dir, won, net_pnl, attribution) in win_logs {
                    info!(
                        "[SETTLED] ({}) {} {} {} won={} net_pnl=${:.2} attr={}",
                        settle_source, ledger_type, win_id, dir, won, net_pnl, attribution
                    );
                }
                pending_alerts.extend(win_alerts);
            }
            Err(e) => {
                warn!("[SETTLE TX] Atomic settlement failed for {win_id} (rolled back): {e}");
            }
        }
    }
    drop(inner);
    for msg in pending_alerts {
        state.notify(msg);
    }
}

struct MakerSideQuote {
    dir: &'static str,
    p_fair: f64,
    p_true: f64,
    best_bid: Option<f64>,
    best_ask: Option<f64>,
    mid: Option<f64>,
    spread: Option<f64>,
}

struct MakerStepCtx<'a> {
    win: &'a ActiveWindow,
    ts: f64,
    time_remaining_s: f64,
    spot_mid: f64,
    spot_spread: f64,
    strike_k: f64,
    sigma: f64,
    vol_q: f64,
    d2: f64,
    gates_ok: bool,
    up: MakerSideQuote,
    dn: MakerSideQuote,
}

fn record_maker_unfilled(inner: &mut InnerState, ord: &PendingMakerOrder, reason: &str, now_ts: f64) {
    let ev_sig = ord.p_true - ord.limit_price;
    let _ = inner.db.execute(
        r#"
        INSERT OR IGNORE INTO paper_trades (
            trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
            signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
            sigma_ewma, vol_quantile, d2, p_fair, p_true, best_ask_at_sig, est_slippage,
            min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
            fill_ts, fill_status, attribution, skip_reason, created_at
        ) VALUES (
            ?1, 'maker', ?2, ?3, ?4, ?5,
            ?6, ?7, ?8, ?9, ?10,
            ?11, ?12, ?13, ?14, ?15, ?16, 0.0,
            ?17, ?18, ?19, ?20, ?21,
            ?22, 'MISSED_SLIPPAGE', 'N/A', ?23, ?22
        )
        "#,
        params![
            ord.trade_uid,
            ord.window_id,
            ord.direction,
            ord.bucket_id,
            ord.bucket_state_at_sig,
            ord.signal_ts,
            ord.time_remaining_s,
            ord.spot_s_at_sig,
            ord.cex_spread_at_sig,
            ord.strike_k,
            ord.sigma_ewma,
            ord.vol_quantile,
            ord.d2,
            ord.p_fair,
            ord.p_true,
            ord.limit_price,
            ev_sig,
            ev_sig,
            ord.kelly_fraction,
            ord.w_k_at_sig,
            ord.latency_ms as f64,
            now_ts,
            reason,
        ],
    );
    inner.metrics_cache = None;
}

/// Advances a single resting Post-Only Maker slot for two-sided wide-spread MM.
#[allow(clippy::too_many_arguments)]
fn advance_two_sided_maker_slot(
    inner: &mut InnerState,
    cfg: &AppConfig,
    ctx: &MakerStepCtx<'_>,
    side_q: &MakerSideQuote,
    slot_is_up: bool,
    win_fee_rate: f64,
    win_rebate_rate: f64,
    last_attempt_ts: &mut HashMap<String, (f64, f64)>,
) {
    let cur_ord = if slot_is_up {
        inner.active_maker_up.take()
    } else {
        inner.active_maker_dn.take()
    };
    let set_slot = |inner: &mut InnerState, ord: Option<PendingMakerOrder>| {
        if slot_is_up {
            inner.active_maker_up = ord;
        } else {
            inner.active_maker_dn = ord;
        }
    };

    if let Some(mut ord) = cur_ord {
        if ord.window_id != ctx.win.window_id {
            record_maker_unfilled(inner, &ord, "MAKER_EXPIRED_UNFILLED", ctx.ts);
            return;
        }
        if ctx.ts < ord.active_from_ts {
            set_slot(inner, Some(ord));
            return;
        }
        // Strict fill-through queue model (even during in-flight cancel -> realistic cancel-race!)
        if maker_bid_filled_through(ord.limit_price, side_q.best_bid, side_q.best_ask) {
            let shares = if ord.target_shares > 0.0 {
                ord.target_shares
            } else {
                ord.target_notional_usd / ord.limit_price
            };
            let gross_notional = ord.limit_price * shares;
            let rebate_ps =
                maker_rebate_per_share_with_rate(ord.limit_price, win_fee_rate, win_rebate_rate);
            let total_rebate = rebate_ps * shares;
            let net_notional = (gross_notional - total_rebate).max(0.01);
            let spread_est = side_q.spread.unwrap_or(cfg.maker_min_spread);
            let ev_after = spread_est * 0.5 + rebate_ps;
            let depth_json = serde_json::to_string(if slot_is_up {
                &ctx.win.up_bids
            } else {
                &ctx.win.down_bids
            })
            .unwrap_or_else(|_| "[]".to_string());

            let _ = inner.db.execute(
                r#"
                INSERT OR IGNORE INTO paper_trades (
                    trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
                    signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
                    sigma_ewma, vol_quantile, d2, p_fair, p_true, p_true_at_fill, best_ask_at_sig, est_slippage,
                    min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
                    fill_ts, fill_status, fill_price_vwap, realized_slippage, taker_fee,
                    shares, notional_usd, ev_after_fill, book_depth_json, attribution, skip_reason, created_at
                ) VALUES (
                    ?1, 'maker', ?2, ?3, ?4, ?5,
                    ?6, ?7, ?8, ?9, ?10,
                    ?11, ?12, ?13, ?14, ?15, ?16, ?17, 0.0,
                    ?18, ?19, ?20, ?21, ?22,
                    ?23, 'FILLED', ?17, 0.0, ?24,
                    ?25, ?26, ?27, ?28, 'PENDING', NULL, ?23
                )
                "#,
                params![
                    ord.trade_uid,
                    ord.window_id,
                    ord.direction,
                    ord.bucket_id,
                    ord.bucket_state_at_sig,
                    ord.signal_ts,
                    ord.time_remaining_s,
                    ord.spot_s_at_sig,
                    ord.cex_spread_at_sig,
                    ord.strike_k,
                    ord.sigma_ewma,
                    ord.vol_quantile,
                    ord.d2,
                    ord.p_fair,
                    ord.p_true,
                    side_q.p_true,
                    ord.limit_price,
                    cfg.maker_min_spread,
                    ev_after,
                    ord.kelly_fraction,
                    ord.w_k_at_sig,
                    ord.latency_ms as f64,
                    ctx.ts,
                    -total_rebate,
                    shares,
                    net_notional,
                    ev_after,
                    depth_json,
                ],
            );
            let _ = inner.db.execute(
                r#"
                INSERT OR IGNORE INTO markouts (
                    trade_uid, fill_price, spot_at_fill, spread_at_fill, updated_at
                ) VALUES (?1, ?2, ?3, ?4, ?5)
                "#,
                params![
                    ord.trade_uid,
                    ord.limit_price,
                    ctx.spot_mid,
                    ctx.spot_spread,
                    ctx.ts
                ],
            );
            inner.pending_markouts = true;
            let inv_entry = inner
                .maker_window_inv
                .entry(ord.window_id.clone())
                .or_insert(0.0);
            *inv_entry += if slot_is_up { shares } else { -shares };
            let new_inv = *inv_entry;
            last_attempt_ts.insert(
                format!("maker2s:{}:{}", ord.window_id, ord.direction),
                (ctx.ts, ctx.win.close_ts),
            );
            last_attempt_ts.insert(
                format!("maker2s_fill:{}:{}", ord.window_id, ord.direction),
                (ctx.ts, ctx.win.close_ts),
            );
            inner.metrics_cache = None;
            let lb = &ord.latency_breakdown;
            info!(
                "[MAKER 2S FILL] {} {} inv={:+.1}sh limit={:.2} shares={:.2} p_true={:.3} rebate=${:.4} sp={:.2} post={}ms (src={})",
                ord.window_id, ord.direction, new_inv, ord.limit_price, shares, side_q.p_true, total_rebate, spread_est, ord.latency_ms, lb.rtt_source
            );
            return;
        }
        if ord.cancel_effective_ts.map(|ct| ctx.ts >= ct).unwrap_or(false) {
            if ctx.time_remaining_s <= 25.0 || !ctx.gates_ok {
                record_maker_unfilled(inner, &ord, "MAKER_CANCELED_UNFILLED", ctx.ts);
            }
            last_attempt_ts.insert(
                format!("maker2s:{}:{}", ord.window_id, ord.direction),
                (ctx.ts, ctx.win.close_ts),
            );
            return;
        }
        if ord.cancel_effective_ts.is_none() {
            let sp = side_q.spread.unwrap_or(0.0);
            let (a_adv, b_adv) = if cfg.perp_guard_enabled {
                inner.perp_adverse_move_bps(ord.direction, ctx.ts, 0.45)
            } else {
                (0.0, 0.0)
            };
            let perp_bad = a_adv >= cfg.perp_cancel_bps_asset || b_adv >= cfg.perp_cancel_bps_btc;
            let fv_cancel_edge = (cfg.maker_min_fv_edge * 0.50).max(0.005);
            let fv_bad = cfg.maker_min_fv_edge > 0.0 && side_q.p_true < ord.limit_price + fv_cancel_edge;
            let bid_drifted = side_q
                .best_bid
                .map(|b| b > ord.limit_price + 0.025 || b < ord.limit_price - 0.005)
                .unwrap_or(true);
            let must_cancel = ctx.time_remaining_s <= 25.0
                || !ctx.gates_ok
                || perp_bad
                || fv_bad
                || sp < cfg.maker_min_spread - 0.005
                || bid_drifted;
            if must_cancel {
                let cancel_bd = sample_execution_latency(
                    cfg,
                    OrderAction::CancelOrder,
                    inner.fresh_clob_rtt_ms(ctx.ts),
                );
                let cancel_ms = cancel_bd.total_ms;
                inner.record_exec_latency(cancel_bd);
                ord.cancel_effective_ts = Some(ctx.ts + cancel_ms as f64 / 1000.0);
            }
        }
        set_slot(inner, Some(ord));
        return;
    }

    // Place a new resting Post-Only bid when wide spread (>= maker_min_spread), Perp quiet & FV edge >= maker_min_fv_edge
    let in_maker_win = ctx.time_remaining_s > 25.0 && ctx.time_remaining_s <= cfg.maker_max_secs;
    if !in_maker_win || !ctx.gates_ok {
        return;
    }
    // Uniform fixed-share lot across ALL prices [maker_price_min, maker_price_max] so low-price legs
    // never accidentally accumulate 5x more shares than high-price legs (capped evenly by bankroll * 2%).
    let max_shares_by_cap = (inner.maker_bankroll * 0.02) / cfg.maker_price_max.max(0.05);
    let lot_shares = cfg.maker_lot_shares.min(max_shares_by_cap);
    if lot_shares < 0.5 {
        return;
    }
    let max_net_shares = lot_shares * 2.0 - 1e-6;
    let inv = *inner.maker_window_inv.get(&ctx.win.window_id).unwrap_or(&0.0);
    if (slot_is_up && inv >= max_net_shares) || (!slot_is_up && inv <= -max_net_shares) {
        return;
    }
    let (Some(best_bid), Some(best_ask), Some(mid), Some(sp)) =
        (side_q.best_bid, side_q.best_ask, side_q.mid, side_q.spread)
    else {
        return;
    };
    if sp < cfg.maker_min_spread - 0.0005 || !is_healthy_two_sided_book(Some(mid), Some(sp)) {
        return;
    }
    if mid < cfg.maker_price_min || mid > cfg.maker_price_max {
        return;
    }
    let dir_key = format!("maker2s:{}:{}", ctx.win.window_id, side_q.dir);
    let fill_key = format!("maker2s_fill:{}:{}", ctx.win.window_id, side_q.dir);
    let fill_cooled = last_attempt_ts
        .get(&fill_key)
        .map(|&(prev_ts, _)| (ctx.ts - prev_ts) >= cfg.maker_fill_cooldown_secs)
        .unwrap_or(true);
    if !fill_cooled {
        return;
    }
    let cooled = last_attempt_ts
        .get(&dir_key)
        .map(|&(prev_ts, _)| (ctx.ts - prev_ts) >= 0.5)
        .unwrap_or(true);
    if !cooled {
        return;
    }
    if cfg.perp_guard_enabled {
        let (a_adv, b_adv) = inner.perp_adverse_move_bps(side_q.dir, ctx.ts, 0.45);
        if a_adv >= cfg.perp_cancel_bps_asset * 0.7 || b_adv >= cfg.perp_cancel_bps_btc * 0.7 {
            return;
        }
    }
    // Inventory skew in share-normalized lots: lower bid by 1c per same-side lot held so opposite leg locks complete set
    let same_lots = if slot_is_up {
        (inv / lot_shares).max(0.0)
    } else {
        (-inv / lot_shares).max(0.0)
    };
    let raw_px = best_bid - same_lots.round() * 0.01;
    let limit_price = (raw_px * 100.0 + 1e-9).floor() / 100.0;
    if limit_price < cfg.maker_price_min
        || limit_price > cfg.maker_price_max
        || limit_price >= best_ask - 1e-6
    {
        return;
    }
    // Optional fair-value guard (disabled when maker_min_fv_edge == 0.0 to avoid hunting stale model-vs-market divergence)
    if cfg.maker_min_fv_edge > 0.0 && limit_price > side_q.p_true - cfg.maker_min_fv_edge + 1e-9 {
        return;
    }
    let (_, _, bucket_id) = classify_bucket(ctx.vol_q, ctx.time_remaining_s);
    let w_k = inner
        .bandit
        .buckets
        .get(&bucket_id)
        .map(|b| b.w_k)
        .unwrap_or(1.0);
    let b_state = inner
        .bandit
        .buckets
        .get(&bucket_id)
        .map(|b| b.state.as_str().to_string())
        .unwrap_or_else(|| "ALLOW".to_string());

    let notional = lot_shares * limit_price;
    let lat_bd = sample_execution_latency(
        cfg,
        OrderAction::NewOrder,
        inner.fresh_clob_rtt_ms(ctx.ts),
    );
    let lat_ms = lat_bd.total_ms;
    inner.record_exec_latency(lat_bd.clone());
    last_attempt_ts.insert(dir_key, (ctx.ts, ctx.win.close_ts));
    set_slot(
        inner,
        Some(PendingMakerOrder {
            trade_uid: format!("m-{}", Uuid::new_v4()),
            window_id: ctx.win.window_id.clone(),
            direction: side_q.dir,
            bucket_id,
            bucket_state_at_sig: b_state,
            signal_ts: ctx.ts,
            active_from_ts: ctx.ts + lat_ms as f64 / 1000.0,
            cancel_effective_ts: None,
            time_remaining_s: ctx.time_remaining_s,
            spot_s_at_sig: ctx.spot_mid,
            cex_spread_at_sig: ctx.spot_spread,
            strike_k: ctx.strike_k,
            sigma_ewma: ctx.sigma,
            vol_quantile: ctx.vol_q,
            d2: ctx.d2,
            p_fair: side_q.p_fair,
            p_true: side_q.p_true,
            limit_price,
            target_shares: lot_shares,
            target_notional_usd: notional,
            kelly_fraction: notional / inner.maker_bankroll.max(1.0),
            w_k_at_sig: w_k,
            latency_ms: lat_ms,
            latency_breakdown: lat_bd,
        }),
    );
}

/// Manages the parallel read-only Post-Only Maker shadow ledger (`maker`):
/// - v10.1 default (`maker_two_sided=true`): two-sided wide-spread (`>=3c`) fixed-share FV-guarded MM
///   with post-fill cooldown, Binance `ETHUSDT+BTCUSDT` Perp fast-cancel guard, and strict fill-through queue model.
/// - Legacy fallback (`maker_two_sided=false`): one-sided confidence-discounted resting bid.
fn step_maker_shadow_locked(
    inner: &mut InnerState,
    cfg: &AppConfig,
    ctx: &MakerStepCtx<'_>,
    last_attempt_ts: &mut HashMap<String, (f64, f64)>,
) {
    if !cfg.maker_enabled {
        if inner.active_maker_up.is_some()
            || inner.active_maker_dn.is_some()
            || inner.active_maker_order.is_some()
            || !inner.maker_window_inv.is_empty()
        {
            inner.active_maker_up = None;
            inner.active_maker_dn = None;
            inner.active_maker_order = None;
            inner.maker_window_inv.clear();
        }
        return;
    }
    let win_fee_rate = if ctx.win.taker_fee_rate > 0.0 {
        ctx.win.taker_fee_rate
    } else {
        cfg.taker_fee_rate
    };
    let win_rebate_rate = if ctx.win.maker_rebate_rate > 0.0 {
        ctx.win.maker_rebate_rate
    } else {
        cfg.maker_rebate_rate
    };

    if cfg.maker_two_sided {
        inner.maker_window_inv.retain(|k, _| k == &ctx.win.window_id);
        advance_two_sided_maker_slot(
            inner,
            cfg,
            ctx,
            &ctx.up,
            true,
            win_fee_rate,
            win_rebate_rate,
            last_attempt_ts,
        );
        advance_two_sided_maker_slot(
            inner,
            cfg,
            ctx,
            &ctx.dn,
            false,
            win_fee_rate,
            win_rebate_rate,
            last_attempt_ts,
        );
        return;
    }

    // Legacy one-sided path (when MAKER_TWO_SIDED=false)
    if let Some(mut ord) = inner.active_maker_order.take() {
        if ord.window_id != ctx.win.window_id {
            record_maker_unfilled(inner, &ord, "MAKER_EXPIRED_UNFILLED", ctx.ts);
        } else if ctx.ts < ord.active_from_ts {
            inner.active_maker_order = Some(ord);
        } else {
            let side_q = if ord.direction == "UP" { &ctx.up } else { &ctx.dn };
            if maker_bid_filled_through(ord.limit_price, side_q.best_bid, side_q.best_ask) {
                let shares = if ord.target_shares > 0.0 {
                    ord.target_shares
                } else {
                    ord.target_notional_usd / ord.limit_price
                };
                let rebate_ps =
                    maker_rebate_per_share_with_rate(ord.limit_price, win_fee_rate, win_rebate_rate);
                let total_rebate = rebate_ps * shares;
                let net_notional = (ord.limit_price * shares - total_rebate).max(0.01);
                let ev_after = side_q.p_true - ord.limit_price + rebate_ps;
                let depth_json = serde_json::to_string(if ord.direction == "UP" {
                    &ctx.win.up_bids
                } else {
                    &ctx.win.down_bids
                })
                .unwrap_or_else(|_| "[]".to_string());
                let _ = inner.db.execute(
                    r#"
                    INSERT OR IGNORE INTO paper_trades (
                        trade_uid, ledger_type, window_id, direction, bucket_id, bucket_state_at_sig,
                        signal_ts, time_remaining_s, spot_s_at_sig, cex_spread_at_sig, strike_k,
                        sigma_ewma, vol_quantile, d2, p_fair, p_true, p_true_at_fill, best_ask_at_sig, est_slippage,
                        min_edge_used, ev_at_sig, kelly_fraction, w_k_at_sig, latency_ms,
                        fill_ts, fill_status, fill_price_vwap, realized_slippage, taker_fee,
                        shares, notional_usd, ev_after_fill, book_depth_json, attribution, skip_reason, created_at
                    ) VALUES (
                        ?1, 'maker', ?2, ?3, ?4, ?5,
                        ?6, ?7, ?8, ?9, ?10,
                        ?11, ?12, ?13, ?14, ?15, ?16, ?17, 0.0,
                        ?18, ?19, ?20, ?21, ?22,
                        ?23, 'FILLED', ?17, 0.0, ?24,
                        ?25, ?26, ?27, ?28, 'PENDING', NULL, ?23
                    )
                    "#,
                    params![
                        ord.trade_uid, ord.window_id, ord.direction, ord.bucket_id, ord.bucket_state_at_sig,
                        ord.signal_ts, ord.time_remaining_s, ord.spot_s_at_sig, ord.cex_spread_at_sig, ord.strike_k,
                        ord.sigma_ewma, ord.vol_quantile, ord.d2, ord.p_fair, ord.p_true, side_q.p_true, ord.limit_price,
                        cfg.maker_min_margin, ord.p_true - ord.limit_price + rebate_ps, ord.kelly_fraction, ord.w_k_at_sig,
                        ord.latency_ms as f64, ctx.ts, -total_rebate, shares, net_notional, ev_after, depth_json,
                    ],
                );
                let _ = inner.db.execute(
                    "INSERT OR IGNORE INTO markouts (trade_uid, fill_price, spot_at_fill, spread_at_fill, updated_at) VALUES (?1, ?2, ?3, ?4, ?5)",
                    params![ord.trade_uid, ord.limit_price, ctx.spot_mid, ctx.spot_spread, ctx.ts],
                );
                inner.pending_markouts = true;
                inner.filled_window_dir.insert(format!("maker:{}", ord.window_id), ord.direction.to_string());
                inner.metrics_cache = None;
            } else if ord.cancel_effective_ts.map(|ct| ctx.ts >= ct).unwrap_or(false) {
                if ctx.time_remaining_s <= 15.0 || !ctx.gates_ok {
                    record_maker_unfilled(inner, &ord, "MAKER_CANCELED_UNFILLED", ctx.ts);
                }
                last_attempt_ts.insert(format!("maker:{}:{}", ord.window_id, ord.direction), (ctx.ts, ctx.win.close_ts));
            } else {
                if ord.cancel_effective_ts.is_none() {
                    let (a_adv, b_adv) = if cfg.perp_guard_enabled {
                        inner.perp_adverse_move_bps(ord.direction, ctx.ts, 0.45)
                    } else {
                        (0.0, 0.0)
                    };
                    if ctx.time_remaining_s <= 15.0
                        || !ctx.gates_ok
                        || side_q.p_true < ord.limit_price + 0.035
                        || a_adv >= cfg.perp_cancel_bps_asset
                        || b_adv >= cfg.perp_cancel_bps_btc
                    {
                        let cancel_bd = sample_execution_latency(cfg, OrderAction::CancelOrder, inner.fresh_clob_rtt_ms(ctx.ts));
                        let cancel_ms = cancel_bd.total_ms;
                        inner.record_exec_latency(cancel_bd);
                        ord.cancel_effective_ts = Some(ctx.ts + cancel_ms as f64 / 1000.0);
                    }
                }
                inner.active_maker_order = Some(ord);
            }
        }
    }
}

/// Updates the per-`window:dir` edge persistence timer.
/// Resets the timer if the previous qualifying tick is older than `max_gap_secs` (stale feed gap).
/// Returns elapsed consecutive seconds that the edge has remained continuously valid.
pub fn update_edge_confirm_tracker(
    tracker: &mut HashMap<String, (f64, f64, f64)>,
    key: &str,
    ts: f64,
    close_ts: f64,
    max_gap_secs: f64,
) -> f64 {
    match tracker.get_mut(key) {
        Some((first_ts, last_ts, win_close)) if (ts - *last_ts) <= max_gap_secs && ts >= *first_ts => {
            *last_ts = ts;
            *win_close = close_ts;
            (ts - *first_ts).max(0.0)
        }
        _ => {
            tracker.insert(key.to_string(), (ts, ts, close_ts));
            0.0
        }
    }
}

struct AssetEvalSnapshot {
    asset: String,
    is_primary: bool,
    win: ActiveWindow,
    strike_k: f64,
    spot_mid: f64,
    spot_spread: f64,
    basis_bn_cb: f64,
    basis_drift: f64,
    sigma: f64,
    vol_shock: f64,
    vol_q: f64,
    tw_so_far_raw: Option<f64>,
    cl_offset_opt: Option<f64>,
    default_fee_rate: f64,
    oracle_noise_usd: f64,
    oracle_noise_bps: f64,
    adverse_spot_up: (f64, f64),
    adverse_spot_dn: (f64, f64),
    perp_adv_up: (f64, f64),
    perp_adv_dn: (f64, f64),
}

struct EvalBatchOutputs {
    signal_batches: Vec<(u64, Vec<PendingSignal>)>,
    live_orders: Vec<crate::live_exec::LiveOrderRequest>,
    blocked_signals: Vec<(PendingSignal, &'static str, String)>,
}

/// Evaluates Late-Window TWAP60 structural pricing signals for a single asset (primary or extra)
/// using identical math, persistence, reversal, Perp, OBI, Bandit, Watchdog, and cross-asset
/// 5m bucket exposure-cap guards.
#[allow(clippy::too_many_arguments)]
fn evaluate_asset_taker_locked(
    inner: &mut InnerState,
    cfg: &AppConfig,
    live_armed: bool,
    ts: f64,
    snap: AssetEvalSnapshot,
    last_attempt_ts: &mut HashMap<String, (f64, f64)>,
    blocked_window_keys: &mut HashMap<String, f64>,
    edge_confirm_ts: &mut HashMap<String, (f64, f64, f64)>,
    out: &mut EvalBatchOutputs,
) -> EvalTelemetry {
    let bankroll_c = inner.plan_c_bankroll;
    let bankroll_b = inner.plan_b_bankroll;
    let win = snap.win;
    let strike_k = snap.strike_k;
    let spot_mid = snap.spot_mid;
    let spot_spread = snap.spot_spread;
    let sigma = snap.sigma;
    let vol_shock = snap.vol_shock;
    let vol_q = snap.vol_q;
    let time_remaining_s = (win.close_ts - ts).max(0.0);
    let bucket_open_sec = win.open_ts.round() as i64;
    let official_locked = win.official_strike_k.is_some();

    // Exact same-coordinate TWAP60 fair probability aligned to +5s Chainlink lag (Normal or Student-t)
    let eff_time_remaining_s = (time_remaining_s - CHAINLINK_TWAP_LAG_SECS as f64).max(0.5);
    let (mu_twap, t_eff_s, d2, p_fair_up) = twap60_fair_prob_mode(
        spot_mid,
        strike_k,
        snap.tw_so_far_raw,
        sigma,
        eff_time_remaining_s,
        snap.oracle_noise_usd,
        snap.oracle_noise_bps,
        snap.basis_drift,
        cfg.student_t_df,
        cfg.student_t_scale(),
        &cfg.pricing_dist,
    );
    let p_fair_down = 1.0 - p_fair_up;

    let up_best_ask = win.up_asks.first().map(|l| l.price);
    let up_best_bid = win.up_bids.first().map(|l| l.price);
    let dn_best_ask = win.down_asks.first().map(|l| l.price);
    let dn_best_bid = win.down_bids.first().map(|l| l.price);
    let (up_mid, up_sp) = book_mid_and_spread(&win.up_bids, &win.up_asks);
    let (dn_mid, dn_sp) = book_mid_and_spread(&win.down_bids, &win.down_asks);

    let p_cal_up = inner.calibration.apply(p_fair_up);
    let p_cal_dn = inner.calibration.apply(p_fair_down);
    let p_true_up = apply_market_prior_shrinkage_mode(
        p_cal_up,
        up_mid,
        up_sp,
        cfg.market_prior_alpha,
        &cfg.market_prior_mode,
    );
    let p_true_dn = apply_market_prior_shrinkage_mode(
        p_cal_dn,
        dn_mid,
        dn_sp,
        cfg.market_prior_alpha,
        &cfg.market_prior_mode,
    );

    let win_fee_rate = if win.taker_fee_rate.is_finite() && win.taker_fee_rate >= 0.0 {
        win.taker_fee_rate
    } else {
        snap.default_fee_rate
    };
    let up_ev = up_best_ask.map(|ask| {
        let fee = dynamic_taker_fee_with_rate(ask, win_fee_rate);
        net_ev(p_true_up, ask, fee, cfg.est_slippage_base)
    });
    let dn_ev = dn_best_ask.map(|ask| {
        let fee = dynamic_taker_fee_with_rate(ask, win_fee_rate);
        net_ev(p_true_dn, ask, fee, cfg.est_slippage_base)
    });

    let mut status_reason = if time_remaining_s <= 15.0 {
        "NO_ENTRY_FINAL_15S".to_string()
    } else if time_remaining_s > cfg.window_max_secs {
        format!(
            "WAITING_ENTRY_WINDOW ({:.0}s > {:.0}s)",
            time_remaining_s, cfg.window_max_secs
        )
    } else if time_remaining_s < cfg.window_min_secs {
        "NO_ENTRY_BELOW_MIN_SECS".to_string()
    } else if cfg.require_official_strike && !official_locked {
        "WAITING_OFFICIAL_PRICE_TO_BEAT".to_string()
    } else if cfg.require_exact_strike && !win.strike_k_is_exact {
        "STRIKE_K_UNVERIFIED_FALLBACK".to_string()
    } else if vol_shock > cfg.vol_shock_ratio_max {
        format!(
            "VOL_SHOCK_PAUSE ({:.2}x > {:.2}x)",
            vol_shock, cfg.vol_shock_ratio_max
        )
    } else {
        "SCANNING_PRICE_BAND".to_string()
    };

    let in_window = time_remaining_s > 15.0
        && time_remaining_s <= cfg.window_max_secs
        && time_remaining_s >= cfg.window_min_secs;
    let gates_ok = (!cfg.require_official_strike || official_locked)
        && (!cfg.require_exact_strike || win.strike_k_is_exact)
        && vol_shock <= cfg.vol_shock_ratio_max;

    // Parallel Post-Only Maker shadow ledger step runs on primary asset only (paused by default)
    if snap.is_primary {
        let maker_ctx = MakerStepCtx {
            win: &win,
            ts,
            time_remaining_s,
            spot_mid,
            spot_spread,
            strike_k,
            sigma,
            vol_q,
            d2,
            gates_ok,
            up: MakerSideQuote {
                dir: "UP",
                p_fair: p_fair_up,
                p_true: p_true_up,
                best_bid: up_best_bid,
                best_ask: up_best_ask,
                mid: up_mid,
                spread: up_sp,
            },
            dn: MakerSideQuote {
                dir: "DOWN",
                p_fair: p_fair_down,
                p_true: p_true_dn,
                best_bid: dn_best_bid,
                best_ask: dn_best_ask,
                mid: dn_mid,
                spread: dn_sp,
            },
        };
        step_maker_shadow_locked(inner, cfg, &maker_ctx, last_attempt_ts);
    }

    if !in_window || !gates_ok {
        edge_confirm_ts.remove(&format!("{}:UP", win.window_id));
        edge_confirm_ts.remove(&format!("{}:DOWN", win.window_id));
    }

    if in_window && gates_ok {
        let (_, _, bucket_id) = classify_bucket(vol_q, time_remaining_s);
        if let Some(bucket) = inner.bandit.buckets.get(&bucket_id).cloned() {
            let candidates = [
                ("UP", p_fair_up, p_cal_up, p_true_up, up_best_ask, up_mid, up_sp),
                ("DOWN", p_fair_down, p_cal_dn, p_true_dn, dn_best_ask, dn_mid, dn_sp),
            ];

            let mut any_in_band = false;
            let mut any_triggered = false;

            for (dir, p_fair, p_cal, p_true, maybe_ask, maybe_mid, maybe_sp) in candidates {
                let confirm_key = format!("{}:{}", win.window_id, dir);
                let Some(best_ask) = maybe_ask else {
                    edge_confirm_ts.remove(&confirm_key);
                    continue;
                };
                if best_ask < cfg.price_min - 1e-9 || best_ask > cfg.price_max + 1e-9 {
                    edge_confirm_ts.remove(&confirm_key);
                    continue;
                }
                any_in_band = true;

                // Anti-falling-knife #1: do not buy a contract whose best ask just plunged in the last 2s
                let drop_2s = win.recent_ask_drop(dir, ts, 2.0, best_ask);
                if drop_2s > cfg.max_ask_drop_2s {
                    edge_confirm_ts.remove(&confirm_key);
                    status_reason = format!(
                        "{}_ASK_CRASHING_2S (-{:.2} > -{:.2})",
                        dir, drop_2s, cfg.max_ask_drop_2s
                    );
                    continue;
                }

                // Anti-falling-knife #1b: reject entries when CEX spot just reversed sharply against dir (5s / 15s)
                let (adv_5s, adv_15s) = if dir == "UP" {
                    snap.adverse_spot_up
                } else {
                    snap.adverse_spot_dn
                };
                if let Some((win_lbl, mv, lim)) =
                    cex_reversal_breach(adv_5s, adv_15s, spot_mid, sigma)
                {
                    edge_confirm_ts.remove(&confirm_key);
                    status_reason = format!(
                        "{}_CEX_REVERSAL_{}_SKIP (-${:.2} > ${:.2})",
                        dir, win_lbl, mv, lim
                    );
                    continue;
                }

                // Anti-falling-knife #2: fail-closed on wide (>12c) or one-sided pulled books
                if !is_healthy_two_sided_book(maybe_mid, maybe_sp) {
                    edge_confirm_ts.remove(&confirm_key);
                    status_reason = format!(
                        "{}_WIDE_OR_ONE_SIDED_BOOK (sp={:?})",
                        dir, maybe_sp
                    );
                    continue;
                }
                // Entry spread gate: never cross wide spreads (> max_entry_spread)
                if let Some(sp) = maybe_sp {
                    if sp > cfg.max_entry_spread + 1e-6 {
                        edge_confirm_ts.remove(&confirm_key);
                        status_reason = format!(
                            "{}_ENTRY_SPREAD_WIDE ({:.3} > {:.3})",
                            dir, sp, cfg.max_entry_spread
                        );
                        continue;
                    }
                }
                if let Some(mid) = maybe_mid {
                    if (p_cal - mid).abs() > cfg.max_model_market_divergence {
                        edge_confirm_ts.remove(&confirm_key);
                        status_reason = format!(
                            "{}_DIVERGENCE_{:.0}PCT_SKIP",
                            dir,
                            (p_cal - mid).abs() * 100.0
                        );
                        continue;
                    }
                }

                // First-principles negative-skew guard: no >=$0.82 entries before T <= high_price_max_secs
                if best_ask >= 0.82 && time_remaining_s > cfg.high_price_max_secs {
                    edge_confirm_ts.remove(&confirm_key);
                    status_reason = format!(
                        "{}_HIGH_PX_{:.2}_WAIT_T<={:.0}S",
                        dir, best_ask, cfg.high_price_max_secs
                    );
                    continue;
                }

                // Time- and price-tiered honest edge
                let band_base_edge = effective_min_edge_for_signal(best_ask, time_remaining_s, cfg);

                let fee = dynamic_taker_fee_with_rate(best_ask, win_fee_rate);
                let ev = net_ev(p_true, best_ask, fee, cfg.est_slippage_base);
                if ev <= band_base_edge {
                    edge_confirm_ts.remove(&confirm_key);
                    status_reason = format!(
                        "{}_ASK_{:.2}_EV_{:+.3}_BELOW_EDGE_{:.3}",
                        dir, best_ask, ev, band_base_edge
                    );
                    continue;
                }

                // v12.1+ persistence gate BEFORE execution-time microstructure guards (perp/OBI)
                if cfg.entry_confirm_secs > 0.0 {
                    let held_s = update_edge_confirm_tracker(
                        edge_confirm_ts,
                        &confirm_key,
                        ts,
                        win.close_ts,
                        2.5,
                    );
                    if held_s < cfg.entry_confirm_secs {
                        status_reason = format!(
                            "{}_CONFIRMING_EDGE ({:.1}/{:.1}s, ask={:.2}, ev={:+.3})",
                            dir, held_s, cfg.entry_confirm_secs, best_ask, ev
                        );
                        continue;
                    }
                }

                // Execution-time microstructure guard #1: active 1.5s Perp adverse move (non-resetting)
                if cfg.perp_guard_enabled {
                    let (a_adv, b_adv) = if dir == "UP" {
                        snap.perp_adv_up
                    } else {
                        snap.perp_adv_dn
                    };
                    if a_adv >= cfg.perp_cancel_bps_asset || b_adv >= cfg.perp_cancel_bps_btc {
                        status_reason = format!(
                            "{}_PERP_ADVERSE_SKIP (a={:.2}bps b={:.2}bps)",
                            dir, a_adv, b_adv
                        );
                        continue;
                    }
                }

                // Execution-time microstructure guard #2: extreme informed ask wall OBI (non-resetting)
                if cfg.entry_min_obi > -0.999 {
                    let (side_bids, side_asks) = if dir == "UP" {
                        (&win.up_bids, &win.up_asks)
                    } else {
                        (&win.down_bids, &win.down_asks)
                    };
                    if let Some(obi) =
                        top_of_book_obi(side_bids, side_asks, cfg.entry_obi_min_depth)
                    {
                        if obi < cfg.entry_min_obi {
                            status_reason = format!(
                                "{}_ADVERSE_ASK_WALL_OBI ({:+.2} < {:+.2})",
                                dir, obi, cfg.entry_min_obi
                            );
                            continue;
                        }
                    }
                }

                any_triggered = true;
                status_reason = format!("SIGNAL_{}_ASK_{:.2}_EV_{:+.3}", dir, best_ask, ev);

                // Risk-parity tiered cap + Common Random Numbers latency draw
                let eff_cap = risk_parity_cap(best_ask, cfg);
                let shared_latency = sample_execution_latency(
                    cfg,
                    OrderAction::NewOrder,
                    inner.fresh_clob_rtt_ms(ts),
                );
                let shared_latency_ms = shared_latency.total_ms;
                let mut dir_batch: Vec<PendingSignal> = Vec::new();

                // 1. Control Ledger: Plan B (no bandit / watchdog; opposing-hedge lock + 5m cross-asset bucket caps)
                let win_key_b = format!("plan_b:{}", win.window_id);
                let dir_key_b = format!("plan_b:{}:{}", win.window_id, dir);
                let cooled_b = last_attempt_ts
                    .get(&dir_key_b)
                    .map(|&(prev_ts, _)| (ts - prev_ts) >= cfg.retry_cooldown_secs)
                    .unwrap_or(true);
                if !inner.filled_window_dir.contains_key(&win_key_b) && cooled_b {
                    let bkt_key_b = format!("plan_b:{}", bucket_open_sec);
                    let bkt_cnt_b = *inner.bucket_trade_count.get(&bkt_key_b).unwrap_or(&0);
                    if bkt_cnt_b < cfg.max_trades_per_bucket {
                        last_attempt_ts.insert(dir_key_b, (ts, win.close_ts));
                        let all_in_cost = best_ask + fee + cfg.est_slippage_base;
                        let (kf, raw_notional) = kelly_stake_usd(
                            bankroll_b,
                            p_true,
                            all_in_cost,
                            cfg.kelly_multiplier,
                            eff_cap,
                            1.0,
                        );
                        let bkt_used_b = *inner.bucket_exposure_usd.get(&bkt_key_b).unwrap_or(&0.0);
                        let bkt_rem_b =
                            (bankroll_b * cfg.max_bucket_exposure_pct - bkt_used_b).max(0.0);
                        let notional = raw_notional.min(bkt_rem_b);
                        if notional >= 0.50 {
                            inner
                                .filled_window_dir
                                .insert(win_key_b, dir.to_string());
                            *inner.bucket_exposure_usd.entry(bkt_key_b.clone()).or_insert(0.0) +=
                                notional;
                            *inner.bucket_trade_count.entry(bkt_key_b).or_insert(0) += 1;
                            dir_batch.push(PendingSignal {
                                trade_uid: format!("b-{}", Uuid::new_v4()),
                                ledger_type: "plan_b",
                                asset: snap.asset.clone(),
                                window_id: win.window_id.clone(),
                                bucket_open_sec,
                                direction: dir,
                                bucket_id: bucket_id.clone(),
                                bucket_state_at_sig: bucket.state.as_str().to_string(),
                                signal_ts: ts,
                                time_remaining_s,
                                spot_s_at_sig: spot_mid,
                                cex_spread_at_sig: spot_spread,
                                strike_k,
                                oracle_noise_usd: snap.oracle_noise_usd,
                                oracle_noise_bps: snap.oracle_noise_bps,
                                sigma_ewma: sigma,
                                vol_quantile: vol_q,
                                d2,
                                p_fair,
                                p_true,
                                best_ask_at_sig: best_ask,
                                taker_fee_rate: win_fee_rate,
                                est_slippage: cfg.est_slippage_base,
                                min_edge_used: band_base_edge,
                                ev_at_sig: ev,
                                kelly_fraction: kf,
                                w_k_at_sig: bucket.w_k,
                                target_notional_usd: notional,
                                reserved_bucket_usd: notional,
                                latency_ms: shared_latency_ms,
                                latency_breakdown: shared_latency.clone(),
                            });
                        }
                    }
                }

                // 2. Main Ledger: Plan C (full Bandit + Watchdog + opposing-hedge lock + 5m cross-asset bucket caps)
                let win_key_c = format!("plan_c:{}", win.window_id);
                let dir_key_c = format!("plan_c:{}:{}", win.window_id, dir);
                let cooled_c = last_attempt_ts
                    .get(&dir_key_c)
                    .map(|&(prev_ts, _)| (ts - prev_ts) >= cfg.retry_cooldown_secs)
                    .unwrap_or(true);
                if !inner.filled_window_dir.contains_key(&win_key_c) && cooled_c {
                    let min_edge_k = inner
                        .bandit
                        .effective_min_edge(bucket.w_k, bucket.state)
                        .max(band_base_edge);
                    let throttle = inner.bandit.kelly_throttle_factor(&bucket_id);
                    let all_in_cost = best_ask + fee + cfg.est_slippage_base;

                    let base_sig = PendingSignal {
                        trade_uid: format!("c-{}", Uuid::new_v4()),
                        ledger_type: "plan_c",
                        asset: snap.asset.clone(),
                        window_id: win.window_id.clone(),
                        bucket_open_sec,
                        direction: dir,
                        bucket_id: bucket_id.clone(),
                        bucket_state_at_sig: bucket.state.as_str().to_string(),
                        signal_ts: ts,
                        time_remaining_s,
                        spot_s_at_sig: spot_mid,
                        cex_spread_at_sig: spot_spread,
                        strike_k,
                        oracle_noise_usd: snap.oracle_noise_usd,
                        oracle_noise_bps: snap.oracle_noise_bps,
                        sigma_ewma: sigma,
                        vol_quantile: vol_q,
                        d2,
                        p_fair,
                        p_true,
                        best_ask_at_sig: best_ask,
                        taker_fee_rate: win_fee_rate,
                        est_slippage: cfg.est_slippage_base,
                        min_edge_used: min_edge_k,
                        ev_at_sig: ev,
                        kelly_fraction: 0.0,
                        w_k_at_sig: bucket.w_k,
                        target_notional_usd: 0.0,
                        reserved_bucket_usd: 0.0,
                        latency_ms: shared_latency_ms,
                        latency_breakdown: shared_latency.clone(),
                    };

                    if inner.watchdog.enabled && inner.watchdog.kill_switch_active {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            blocked_window_keys.entry(win_key_c)
                        {
                            e.insert(win.close_ts);
                            let reason = inner
                                .watchdog
                                .trigger_reason
                                .clone()
                                .unwrap_or_else(|| "WATCHDOG_LOCKED".to_string());
                            out.blocked_signals.push((
                                base_sig.clone(),
                                "BLOCKED_WATCHDOG",
                                reason,
                            ));
                            let mut probe_sig = base_sig;
                            probe_sig.trade_uid = format!("p-{}", Uuid::new_v4());
                            probe_sig.ledger_type = "probe";
                            probe_sig.min_edge_used = band_base_edge;
                            probe_sig.target_notional_usd =
                                (cfg.initial_bankroll * 0.01).max(1.0);
                            dir_batch.push(probe_sig);
                        }
                    } else if bucket.state == BucketState::SOFT_BAN {
                        if let std::collections::hash_map::Entry::Vacant(e) =
                            blocked_window_keys.entry(win_key_c)
                        {
                            e.insert(win.close_ts);
                            out.blocked_signals.push((
                                base_sig.clone(),
                                "BLOCKED_SOFT_BAN",
                                "SOFT_BAN_BLOCKED".to_string(),
                            ));
                            let mut probe_sig = base_sig;
                            probe_sig.trade_uid = format!("p-{}", Uuid::new_v4());
                            probe_sig.ledger_type = "probe";
                            probe_sig.min_edge_used = band_base_edge;
                            probe_sig.target_notional_usd =
                                (cfg.initial_bankroll * 0.01).max(1.0);
                            dir_batch.push(probe_sig);
                        }
                    } else if ev > min_edge_k {
                        let bkt_key_c = format!("plan_c:{}", bucket_open_sec);
                        let bkt_cnt_c = *inner.bucket_trade_count.get(&bkt_key_c).unwrap_or(&0);
                        if bkt_cnt_c >= cfg.max_trades_per_bucket {
                            status_reason = format!(
                                "{}_5M_BUCKET_MAX_TRADES ({}/{})",
                                dir, bkt_cnt_c, cfg.max_trades_per_bucket
                            );
                        } else {
                            last_attempt_ts.insert(dir_key_c, (ts, win.close_ts));
                            let (kf, raw_notional) = kelly_stake_usd(
                                bankroll_c,
                                p_true,
                                all_in_cost,
                                cfg.kelly_multiplier,
                                eff_cap,
                                throttle,
                            );
                            let bkt_limit_c = bankroll_c * cfg.max_bucket_exposure_pct;
                            let bkt_used_c =
                                *inner.bucket_exposure_usd.get(&bkt_key_c).unwrap_or(&0.0);
                            let bkt_rem_c = (bkt_limit_c - bkt_used_c).max(0.0);
                            let notional = raw_notional.min(bkt_rem_c);
                            if notional >= 0.50 {
                                inner
                                    .filled_window_dir
                                    .insert(win_key_c, dir.to_string());
                                *inner
                                    .bucket_exposure_usd
                                    .entry(bkt_key_c.clone())
                                    .or_insert(0.0) += notional;
                                *inner.bucket_trade_count.entry(bkt_key_c).or_insert(0) += 1;
                                let mut sig = base_sig;
                                sig.kelly_fraction = kf;
                                sig.target_notional_usd = notional;
                                sig.reserved_bucket_usd = notional;
                                if live_armed {
                                    let (asset_id, is_v2_position) = if dir == "UP" {
                                        match win.up_position_id.as_ref() {
                                            Some(pid) => (pid.clone(), true),
                                            None => (win.up_token_id.clone(), false),
                                        }
                                    } else {
                                        match win.down_position_id.as_ref() {
                                            Some(pid) => (pid.clone(), true),
                                            None => (win.down_token_id.clone(), false),
                                        }
                                    };
                                    let all_gates_passed = inner
                                        .metrics_cache
                                        .as_ref()
                                        .map(|c| c.plan_c.clone())
                                        .or_else(|| {
                                            db::compute_ledger_metrics(
                                                &inner.db,
                                                "plan_c",
                                                cfg.initial_bankroll,
                                            )
                                            .ok()
                                        })
                                        .map(|m| {
                                            db::build_launch_gates(&m, cfg.initial_bankroll)
                                                .iter()
                                                .all(|g| g.passed)
                                        })
                                        .unwrap_or(false);
                                    out.live_orders.push(crate::live_exec::LiveOrderRequest {
                                        shadow_trade_uid: sig.trade_uid.clone(),
                                        window_id: win.window_id.clone(),
                                        direction: dir,
                                        asset_id,
                                        is_v2_position,
                                        neg_risk: win.neg_risk,
                                        tick_size: if win.tick_size > 0.0 {
                                            win.tick_size
                                        } else {
                                            0.001
                                        },
                                        market_min_size: if win.order_min_size > 0.0 {
                                            win.order_min_size
                                        } else {
                                            cfg.live_min_order_shares
                                        },
                                        best_ask_at_sig: best_ask,
                                        p_true,
                                        min_edge_used: min_edge_k,
                                        fee_rate: win_fee_rate,
                                        target_notional_usd: notional,
                                        all_gates_passed,
                                        signal_ts: ts,
                                    });
                                }
                                dir_batch.push(sig);
                            } else if raw_notional >= 0.50 {
                                status_reason = format!(
                                    "{}_5M_BUCKET_CAP_REACHED (${:.2}/${:.2})",
                                    dir, bkt_used_c, bkt_limit_c
                                );
                            }
                        }
                    }
                }

                if !dir_batch.is_empty() {
                    inner.record_exec_latency(shared_latency);
                    out.signal_batches.push((shared_latency_ms, dir_batch));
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

    EvalTelemetry {
        eval_ts: ts,
        window_id: win.window_id,
        time_remaining_s,
        spot_usd: spot_mid,
        basis_bn_cb: snap.basis_bn_cb,
        strike_k,
        official_strike_locked: official_locked,
        chainlink_basis_offset: snap.cl_offset_opt,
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
    }
}

/// Evaluates Late-Window TWAP60 structural pricing signals across primary + all configured extra
/// assets with independent per-asset fail-closed health and shared cross-asset 5m risk limits.
fn evaluate_once(
    state: &AppState,
    last_attempt_ts: &mut HashMap<String, (f64, f64)>,
    blocked_window_keys: &mut HashMap<String, f64>,
    edge_confirm_ts: &mut HashMap<String, (f64, f64, f64)>,
) {
    let ts = now_sec();
    let ts_sec = ts.floor() as i64;
    let health = state.feed_health();
    let cfg = &state.cfg;
    let live_armed = state.live_executor.is_armed();
    let timeout_ms = cfg.feed_heartbeat_timeout_ms as i64;
    let max_lag_ms = cfg.feed_max_clock_lag_ms as i64;

    let mut out = EvalBatchOutputs {
        signal_batches: Vec::new(),
        live_orders: Vec::new(),
        blocked_signals: Vec::new(),
    };

    let mut auto_reset_alert: Option<NotifyMessage> = None;
    {
        let mut inner = state.inner.lock().unwrap();
        let initial_bankroll_c = inner.plan_c_bankroll;

        if inner.watchdog.maybe_rollover_day(initial_bankroll_c) {
            let wd_snap = inner.watchdog.clone();
            let _ = db::save_watchdog(&inner.db, &wd_snap);
            inner.metrics_cache = None;
            db::log_event(
                &inner.db,
                "WATCHDOG_RESET",
                "INFO",
                "UTC daily rollover reset Hard Watchdog",
                None,
            );
        } else if inner.watchdog.enabled {
            if let Some(reset_reason) = inner.watchdog.maybe_auto_reset() {
                let wd_snap = inner.watchdog.clone();
                let _ = db::save_watchdog(&inner.db, &wd_snap);
                inner.metrics_cache = None;
                info!("[WATCHDOG] {}", reset_reason);
                db::log_event(&inner.db, "WATCHDOG_AUTO_RESET", "INFO", &reset_reason, None);
                if inner.runtime_notify.notify_on_alert {
                    auto_reset_alert = Some(NotifyMessage {
                        title: "🔓 Hard Watchdog 冷卻自動重置".to_string(),
                        body: format!(
                            "{reset_reason}\n最新本金: ${:.2} | 當日峰值: ${:.2} | 本日自動重置次數: {}\n方案 C 已恢復評估新倉（當日回撤硬上限 {:.2}% 保持生效）。",
                            initial_bankroll_c,
                            wd_snap.daily_peak_bankroll,
                            wd_snap.auto_reset_count,
                            wd_snap.max_daily_drawdown_pct * 100.0
                        ),
                        priority: NotifyPriority::Normal,
                        tag: "unlock",
                    });
                }
            }
        }
        if let Some(msg) = auto_reset_alert {
            drop(inner);
            state.notify(msg);
            inner = state.inner.lock().unwrap();
        }

        // 1. Primary asset evaluation (e.g. ETH)
        if !health.all_healthy {
            if let Some(ref w) = inner.active_window {
                edge_confirm_ts.remove(&format!("{}:UP", w.window_id));
                edge_confirm_ts.remove(&format!("{}:DOWN", w.window_id));
            }
            if let Some(ev) = inner.last_eval.as_mut() {
                ev.eval_ts = ts;
                ev.status_reason = format!("FEED_{}", health.status);
            }
        } else if inner.vol_tracker.is_warmed_up() && inner.last_spot_mid > 0.0 {
            if let Some(win) = inner.active_window.clone() {
                if let Some(strike_k) = win.strike_k.filter(|&k| k > 0.0) {
                    let spot_mid = inner.last_spot_mid;
                    let official_locked = win.official_strike_k.is_some();
                    let cl_offset_opt =
                        if official_locked && inner.ema_basis_cex_chainlink.is_some() {
                            Some(inner.effective_chainlink_offset())
                        } else {
                            None
                        };
                    let snap = AssetEvalSnapshot {
                        asset: cfg.market_asset.clone(),
                        is_primary: true,
                        tw_so_far_raw: inner.twap_so_far(win.close_ts.round() as i64, ts_sec),
                        win,
                        strike_k,
                        spot_mid,
                        spot_spread: inner.last_spot_spread,
                        basis_bn_cb: inner.ema_basis_bn_cb.unwrap_or(0.0),
                        basis_drift: inner.basis_drift_usd(),
                        sigma: inner
                            .vol_tracker
                            .pricing_sigma_for_mode(&cfg.vol_model, cfg.har_rv_floor),
                        vol_shock: inner.vol_tracker.vol_shock_ratio(),
                        vol_q: inner.vol_tracker.current_quantile(),
                        cl_offset_opt,
                        default_fee_rate: cfg.taker_fee_rate,
                        oracle_noise_usd: cfg.oracle_noise_usd,
                        oracle_noise_bps: cfg.oracle_noise_bps,
                        adverse_spot_up: (
                            inner.recent_adverse_spot_move("UP", ts_sec, 5, spot_mid),
                            inner.recent_adverse_spot_move("UP", ts_sec, 15, spot_mid),
                        ),
                        adverse_spot_dn: (
                            inner.recent_adverse_spot_move("DOWN", ts_sec, 5, spot_mid),
                            inner.recent_adverse_spot_move("DOWN", ts_sec, 15, spot_mid),
                        ),
                        perp_adv_up: inner.perp_adverse_move_bps("UP", ts, 1.5),
                        perp_adv_dn: inner.perp_adverse_move_bps("DOWN", ts, 1.5),
                    };
                    let eval_tel = evaluate_asset_taker_locked(
                        &mut inner,
                        cfg,
                        live_armed,
                        ts,
                        snap,
                        last_attempt_ts,
                        blocked_window_keys,
                        edge_confirm_ts,
                        &mut out,
                    );
                    inner.last_eval = Some(eval_tel);
                }
            }
        }

        // 2. Simultaneous secondary assets evaluation (e.g. BTC, SOL) with independent fail-closed health
        let (_, btc_perp_up) = inner.perp_adverse_move_bps("UP", ts, 1.5);
        let (_, btc_perp_dn) = inner.perp_adverse_move_bps("DOWN", ts, 1.5);

        for asset_code in &cfg.extra_market_assets {
            let Some(prof) = crate::config::asset_profile(asset_code) else {
                continue;
            };
            let maybe_snap: Option<AssetEvalSnapshot> = {
                if let Some(ea) = inner.extra_assets.get_mut(asset_code) {
                    if !ea.is_healthy(ts, timeout_ms, max_lag_ms) {
                        if let Some(ref w) = ea.active_window {
                            edge_confirm_ts.remove(&format!("{}:UP", w.window_id));
                            edge_confirm_ts.remove(&format!("{}:DOWN", w.window_id));
                        }
                        if let Some(ev) = ea.last_eval.as_mut() {
                            ev.eval_ts = ts;
                            ev.status_reason = "FEED_WARMING_UP_OR_STALE".to_string();
                        }
                        None
                    } else if !ea.vol_tracker.is_warmed_up() || ea.last_spot_mid <= 0.0 {
                        None
                    } else if let Some(win) = ea.active_window.clone() {
                        if let Some(strike_k) = win.strike_k.filter(|&k| k > 0.0) {
                            let spot_mid = ea.last_spot_mid;
                            let official_locked = win.official_strike_k.is_some();
                            let cl_offset_opt =
                                if official_locked && ea.ema_basis_cex_chainlink.is_some() {
                                    Some(ea.effective_chainlink_offset())
                                } else {
                                    None
                                };
                            let a_perp_up = if asset_code == "btc" {
                                btc_perp_up
                            } else {
                                ea.perp_adverse_move_bps("UP", ts, 1.5)
                            };
                            let a_perp_dn = if asset_code == "btc" {
                                btc_perp_dn
                            } else {
                                ea.perp_adverse_move_bps("DOWN", ts, 1.5)
                            };
                            Some(AssetEvalSnapshot {
                                asset: asset_code.clone(),
                                is_primary: false,
                                tw_so_far_raw: ea.twap_so_far(win.close_ts.round() as i64, ts_sec),
                                win,
                                strike_k,
                                spot_mid,
                                spot_spread: ea.last_spot_spread,
                                basis_bn_cb: 0.0,
                                basis_drift: ea.basis_drift_usd(),
                                sigma: ea
                                    .vol_tracker
                                    .pricing_sigma_for_mode(&cfg.vol_model, cfg.har_rv_floor),
                                vol_shock: ea.vol_tracker.vol_shock_ratio(),
                                vol_q: ea.vol_tracker.current_quantile(),
                                cl_offset_opt,
                                default_fee_rate: prof.default_fee_rate,
                                oracle_noise_usd: prof.default_oracle_usd,
                                oracle_noise_bps: prof.default_oracle_bps,
                                adverse_spot_up: (
                                    ea.recent_adverse_spot_move("UP", ts_sec, 5, spot_mid),
                                    ea.recent_adverse_spot_move("UP", ts_sec, 15, spot_mid),
                                ),
                                adverse_spot_dn: (
                                    ea.recent_adverse_spot_move("DOWN", ts_sec, 5, spot_mid),
                                    ea.recent_adverse_spot_move("DOWN", ts_sec, 15, spot_mid),
                                ),
                                perp_adv_up: (a_perp_up, btc_perp_up),
                                perp_adv_dn: (a_perp_dn, btc_perp_dn),
                            })
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                }
            };

            if let Some(snap) = maybe_snap {
                let eval_tel = evaluate_asset_taker_locked(
                    &mut inner,
                    cfg,
                    live_armed,
                    ts,
                    snap,
                    last_attempt_ts,
                    blocked_window_keys,
                    edge_confirm_ts,
                    &mut out,
                );
                if let Some(ea) = inner.extra_assets.get_mut(asset_code) {
                    ea.last_eval = Some(eval_tel);
                }
            }
        }
    }

    for (sig, status, reason) in out.blocked_signals {
        record_blocked_signal(state, &sig, status, &reason);
    }

    for live_req in out.live_orders {
        tokio::spawn(crate::live_exec::submit_plan_c_order(
            state.clone(),
            live_req,
        ));
    }

    for (latency_ms, batch) in out.signal_batches {
        spawn_delayed_fill_batch(state.clone(), latency_ms, batch);
    }
}

pub async fn run_shadow_orchestrator(state: AppState) {
    let extra_label = if state.cfg.extra_market_assets.is_empty() {
        "none".to_string()
    } else {
        state
            .cfg
            .extra_market_assets
            .iter()
            .map(|a| a.to_ascii_uppercase())
            .collect::<Vec<_>>()
            .join("+")
    };
    info!(
        "Shadow orchestrator {} (asset={} extra={} fee={:.2}% epoch={}, vol={} smin={:.2}bp dist={} prior={}:{:.2} edge={:.3} sp<={:.2} confirm={:.1}s cap={:.1}%/bkt={:.1}%/max_n={} div<={:.2} perp_guard={}, maker_enabled={} Window {:.0}–{:.0}s Price [{:.2},{:.2}]) started",
        crate::state::STRATEGY_VERSION,
        state.cfg.asset_upper(),
        extra_label,
        state.cfg.taker_fee_rate * 100.0,
        state.cfg.ledger_epoch,
        state.cfg.vol_model,
        state.cfg.sigma_min * 10_000.0,
        state.cfg.pricing_dist,
        state.cfg.market_prior_mode,
        state.cfg.market_prior_alpha,
        state.cfg.base_edge,
        state.cfg.max_entry_spread,
        state.cfg.entry_confirm_secs,
        state.cfg.max_exposure_pct * 100.0,
        state.cfg.max_bucket_exposure_pct * 100.0,
        state.cfg.max_trades_per_bucket,
        state.cfg.max_model_market_divergence,
        state.cfg.perp_guard_enabled,
        state.cfg.maker_enabled,
        state.cfg.window_min_secs,
        state.cfg.window_max_secs,
        state.cfg.price_min,
        state.cfg.price_max
    );
    let mut last_attempt_ts: HashMap<String, (f64, f64)> = HashMap::new();
    let mut blocked_window_keys: HashMap<String, f64> = HashMap::new();
    let mut edge_confirm_ts: HashMap<String, (f64, f64, f64)> = HashMap::new();
    let mut last_eval_inst = std::time::Instant::now()
        .checked_sub(Duration::from_secs(1))
        .unwrap_or_else(std::time::Instant::now);
    let mut last_maint_ts = 0.0_f64;
    let mut maint_count: u64 = 0;

    loop {
        // Wake instantly on Binance/Coinbase/Polymarket WS updates; fall back to 150ms timer
        tokio::select! {
            _ = state.eval_notify.notified() => {}
            _ = tokio::time::sleep(Duration::from_millis(150)) => {}
        }

        // Coalesce rapid WS bursts to at most ~40 evaluations/sec (25ms floor)
        let elapsed = last_eval_inst.elapsed();
        if elapsed < Duration::from_millis(25) {
            tokio::time::sleep(Duration::from_millis(25) - elapsed).await;
        }

        let eval_start = std::time::Instant::now();
        evaluate_once(
            &state,
            &mut last_attempt_ts,
            &mut blocked_window_keys,
            &mut edge_confirm_ts,
        );
        let eval_us = eval_start.elapsed().as_micros() as u64;
        last_eval_inst = std::time::Instant::now();
        {
            let mut inner = state.inner.lock().unwrap();
            inner.last_eval_us = eval_us;
        }

        // Run SQLite markout & settlement maintenance every 1000ms (never on every WS wake)
        let ts = now_sec();
        if ts - last_maint_ts >= 1.0 {
            last_maint_ts = ts;
            update_markouts(&state, ts);
            settle_closed_windows(&state, ts);
            maint_count += 1;
            if maint_count.is_multiple_of(60) {
                last_attempt_ts.retain(|_, &mut (_, close_ts)| close_ts + 60.0 >= ts);
                blocked_window_keys.retain(|_, &mut close_ts| close_ts + 60.0 >= ts);
                edge_confirm_ts.retain(|_, &mut (_, _, close_ts)| close_ts + 60.0 >= ts);
                {
                    let mut inner = state.inner.lock().unwrap();
                    let mut active_ids: Vec<String> = Vec::new();
                    if let Some(ref w) = inner.active_window {
                        active_ids.push(w.window_id.clone());
                    }
                    for ea in inner.extra_assets.values() {
                        if let Some(ref w) = ea.active_window {
                            active_ids.push(w.window_id.clone());
                        }
                    }
                    inner.filled_window_dir.retain(|k, _| {
                        let win_part = k.split_once(':').map(|(_, w)| w).unwrap_or(k);
                        if active_ids.iter().any(|id| id == win_part) {
                            return true;
                        }
                        win_part
                            .rsplit('-')
                            .next()
                            .and_then(|s| s.parse::<f64>().ok())
                            .map(|open_ts| open_ts + 3600.0 >= ts)
                            .unwrap_or(false)
                    });
                    inner.bucket_exposure_usd.retain(|k, _| {
                        k.split_once(':')
                            .and_then(|(_, sec)| sec.parse::<f64>().ok())
                            .map(|open_ts| open_ts + 3600.0 >= ts)
                            .unwrap_or(false)
                    });
                    inner.bucket_trade_count.retain(|k, _| {
                        k.split_once(':')
                            .and_then(|(_, sec)| sec.parse::<f64>().ok())
                            .map(|open_ts| open_ts + 3600.0 >= ts)
                            .unwrap_or(false)
                    });
                    if maint_count.is_multiple_of(600) {
                        let _ = db::prune_old_system_events(&inner.db, 5000);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::defense::{BanditManager, HardWatchdog};
    use crate::pricing::{CalibrationModel, EwmaVolTracker};
    use std::collections::{BTreeMap, VecDeque};

    #[test]
    fn risk_parity_cap_tightens_high_price_skew() {
        let mut cfg = AppConfig::from_env().unwrap();
        // v12.5 defaults enforce a uniform 1.5% ($3 max on $200) per-trade & 5m bucket cap + max 1 trade per bucket
        assert!((risk_parity_cap(0.60, &cfg) - 0.015).abs() < 1e-12);
        assert!((risk_parity_cap(0.75, &cfg) - 0.015).abs() < 1e-12);
        assert!((risk_parity_cap(0.93, &cfg) - 0.015).abs() < 1e-12);

        // When configured with tiered caps, >= $0.80 enforces the tighter high-price cap
        cfg.max_high_price_exposure_pct = 0.006;
        let cap_val = risk_parity_cap(0.60, &cfg);
        let cap_core = risk_parity_cap(0.75, &cfg);
        let cap_hi = risk_parity_cap(0.85, &cfg);
        assert!(cap_hi < cap_core, "high-price cap ({cap_hi}) must sit strictly below core ({cap_core})");
        assert!(cap_hi <= cap_val, "high-price cap ({cap_hi}) must not exceed value cap ({cap_val})");
    }

    #[test]
    fn maker_fill_through_requires_strict_break_not_touch() {
        // Resting bid at $0.70 when book is 0.70 / 0.71 -> NOT filled (no optimistic queue jump)
        assert!(!maker_bid_filled_through(0.70, Some(0.70), Some(0.71)));
        // Market ask drops to $0.70 -> filled!
        assert!(maker_bid_filled_through(0.70, Some(0.69), Some(0.70)));
        // Market bid wipes out below $0.70 (0.69 / 0.71) -> filled!
        assert!(maker_bid_filled_through(0.70, Some(0.69), Some(0.71)));
        // Market rallies away (0.72 / 0.73) -> NOT filled
        assert!(!maker_bid_filled_through(0.70, Some(0.72), Some(0.73)));
    }

    #[test]
    fn wide_or_one_sided_book_fails_closed() {
        // Normal tight 1c spread -> healthy
        assert!(is_healthy_two_sided_book(Some(0.655), Some(0.01)));
        // Boundary 12c spread -> healthy
        assert!(is_healthy_two_sided_book(Some(0.66), Some(0.12)));
        // Pulled wide spread (e.g., 1798346700 liquidity vacuum) -> fail-closed
        assert!(!is_healthy_two_sided_book(Some(0.45), Some(0.18)));
        // One-sided book (missing bid) -> fail-closed
        assert!(!is_healthy_two_sided_book(None, None));
    }

    #[test]
    fn paired_batch_fill_evaluates_plan_b_and_plan_c_against_identical_snapshot() {
        let cfg = AppConfig::from_env().unwrap();
        let tmp = format!("/tmp/pm_engine_batch_test_{}.db", Uuid::new_v4());
        let conn = db::init_db(&tmp).unwrap();
        let mut inner = InnerState {
            binance: None,
            binance_usdc: None,
            coinbase: None,
            active_window: Some(ActiveWindow {
                window_id: "eth-updown-5m-1000".to_string(),
                open_ts: 1000.0,
                close_ts: 1300.0,
                taker_fee_rate: 0.01,
                maker_rebate_rate: 0.20,
                strike_k: Some(50000.0),
                strike_k_is_exact: true,
                official_strike_k: Some(50000.0),
                chainlink_basis_offset: Some(0.0),
                up_bids: vec![BookLevel { price: 0.92, size: 100.0 }],
                up_asks: vec![BookLevel { price: 0.93, size: 100.0 }],
                ..Default::default()
            }),
            vol_tracker: EwmaVolTracker::new(cfg.ewma_lambda, cfg.sigma_min),
            calibration: CalibrationModel::default(),
            bandit: BanditManager::new(cfg.base_edge),
            watchdog: HardWatchdog::new(
                cfg.initial_bankroll,
                cfg.watchdog_max_daily_drawdown_pct,
                cfg.watchdog_max_consec_losses,
            ),
            db: conn,
            last_feed_healthy: true,
            last_spot_mid: 50030.0,
            last_spot_spread: 0.1,
            ema_basis_bn_cb: Some(40.0),
            last_inst_basis: Some(40.0),
            ema_basis_usdt_usdc: Some(35.0),
            last_inst_basis_usdt_usdc: Some(35.0),
            last_usdt_usdc_basis_sec: Some(1240),
            ema_basis_cex_chainlink: Some(0.0),
            plan_c_bankroll: 200.0,
            plan_b_bankroll: 200.0,
            maker_bankroll: 200.0,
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
            clob_rtt: crate::state::ClobRttProbeState::new(true),
            recent_exec_latencies: VecDeque::new(),
            exec_latency_samples: 0,
            exec_latency_tail_spikes: 0,
            last_exec_latency: None,
            notify_sent_count: 0,
            notify_failed_count: 0,
            runtime_notify: crate::notifier::RuntimeNotifyConfig::from_app_cfg(&cfg),
            last_notify_test_ts: 0.0,
            pending_markouts: false,
            metrics_cache: None,
            started_at_ts: 0.0,
            extra_assets: HashMap::new(),
            bucket_exposure_usd: HashMap::new(),
            bucket_trade_count: HashMap::new(),
        };

        let make_sig = |uid: &str, ledger: &'static str| PendingSignal {
            trade_uid: uid.to_string(),
            ledger_type: ledger,
            asset: "eth".to_string(),
            window_id: "eth-updown-5m-1000".to_string(),
            bucket_open_sec: 1000,
            direction: "UP",
            bucket_id: "MID_LATE".to_string(),
            bucket_state_at_sig: "ALLOW".to_string(),
            signal_ts: 1240.0,
            time_remaining_s: 60.0,
            spot_s_at_sig: 50030.0,
            cex_spread_at_sig: 0.1,
            strike_k: 50000.0,
            oracle_noise_usd: 0.04,
            oracle_noise_bps: 0.35,
            sigma_ewma: 0.00006,
            vol_quantile: 0.5,
            d2: 2.5,
            p_fair: 0.994,
            p_true: 0.994,
            best_ask_at_sig: 0.93,
            taker_fee_rate: 0.01,
            est_slippage: 0.004,
            min_edge_used: 0.010,
            ev_at_sig: 0.059,
            kelly_fraction: 0.02,
            w_k_at_sig: 1.0,
            target_notional_usd: 5.0,
            reserved_bucket_usd: 3.0,
            latency_ms: 190,
            latency_breakdown: ExecutionLatencyBreakdown {
                action: OrderAction::NewOrder,
                sign_ms: 6,
                submit_ms: 134,
                queue_ms: 50,
                tail_ms: 0,
                total_ms: 190,
                live_rtt_ms: Some(45),
                rtt_source: "LIVE_CLOB_GET_TIME".to_string(),
            },
        };

        let fill_ts = 1240.19;
        let sig_b = make_sig("b-same", "plan_b");
        let sig_c = make_sig("c-same", "plan_c");
        execute_virtual_fill_locked(&mut inner, &cfg, &sig_b, fill_ts);
        execute_virtual_fill_locked(&mut inner, &cfg, &sig_c, fill_ts);

        type BatchRow = (String, String, Option<f64>, Option<f64>, Option<f64>);
        let rows: Vec<BatchRow> = inner
            .db
            .prepare("SELECT ledger_type, fill_status, fill_price_vwap, fill_ts, notional_usd FROM paper_trades ORDER BY ledger_type")
            .unwrap()
            .query_map([], |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?, r.get(3)?, r.get(4)?)))
            .unwrap()
            .filter_map(|r| r.ok())
            .collect();
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0].1, "FILLED");
        assert_eq!(rows[1].1, "FILLED");
        assert_eq!(rows[0].2, rows[1].2);
        assert_eq!(rows[0].3, rows[1].3);
        // Post-latency risk_parity_cap re-clamps target $5.00 down to bankroll * max_exposure_pct ($3.00 + tiny fee)
        assert!(rows[0].4.unwrap() <= 3.05);
        assert!(rows[1].4.unwrap() <= 3.05);

        // Moderately wide spread (8c > max_entry_spread=6c, <= 12c healthy book) rejects fill as WIDE_ENTRY_SPREAD
        inner.active_window.as_mut().unwrap().up_bids = vec![BookLevel { price: 0.85, size: 100.0 }];
        inner.bucket_exposure_usd.insert("plan_c:1000".to_string(), 3.0);
        inner.bucket_trade_count.insert("plan_c:1000".to_string(), 1);
        let sig_entry_wide = make_sig("c-entry-wide", "plan_c");
        execute_virtual_fill_locked(&mut inner, &cfg, &sig_entry_wide, fill_ts + 2.0);
        let (status_ew, reason_ew): (String, Option<String>) = inner
            .db
            .query_row(
                "SELECT fill_status, skip_reason FROM paper_trades WHERE trade_uid = 'c-entry-wide'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(status_ew, "MISSED_SLIPPAGE");
        assert!(reason_ew.unwrap().contains("WIDE_ENTRY_SPREAD"));
        // Missed fill must refund both its reserved 5m bucket exposure and trade count cleanly
        assert!(!inner.bucket_exposure_usd.contains_key("plan_c:1000"));
        assert!(!inner.bucket_trade_count.contains_key("plan_c:1000"));

        // Wide book (>12c spread) rejects fill cleanly as WIDE_OR_ONE_SIDED_BOOK
        inner.active_window.as_mut().unwrap().up_bids = vec![BookLevel { price: 0.45, size: 100.0 }];
        let sig_wide = make_sig("c-wide", "plan_c");
        execute_virtual_fill_locked(&mut inner, &cfg, &sig_wide, fill_ts + 5.0);
        let (status, reason): (String, Option<String>) = inner
            .db
            .query_row(
                "SELECT fill_status, skip_reason FROM paper_trades WHERE trade_uid = 'c-wide'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(status, "MISSED_SLIPPAGE");
        assert!(reason.unwrap().contains("WIDE_OR_ONE_SIDED_BOOK"));

        let _ = std::fs::remove_file(&tmp);
        let _ = std::fs::remove_file(format!("{tmp}-wal"));
        let _ = std::fs::remove_file(format!("{tmp}-shm"));
    }

    #[test]
    fn multi_asset_fill_markout_and_settlement_isolation() {
        let cfg = AppConfig::from_env().unwrap();
        let dir = format!("/tmp/pm_multi_iso_test_{}", Uuid::new_v4());
        let mut tcfg = cfg.clone();
        tcfg.data_dir = dir.clone();
        tcfg.calibration_file = format!("{dir}/calibration.json");
        let (state, _rx) = AppState::new(tcfg).unwrap();
        let mut inner = state.inner.lock().unwrap();

        // Primary ETH sits at $1,620; extra BTC sits at $49,540 (completely different scale)
        inner.last_spot_mid = 1620.0;
        inner.last_spot_spread = 0.05;
        for s in 1236..=1295 {
            inner.record_price_1s(s, 1620.0);
        }
        {
            let btc = inner.extra_assets.get_mut("btc").expect("btc extra asset initialized");
            btc.last_spot_mid = 49540.0;
            btc.last_spot_spread = 0.05;
            for s in 1236..=1295 {
                btc.record_price_1s(s, 49540.0);
            }
            btc.active_window = Some(ActiveWindow {
                window_id: "btc-updown-5m-1000".to_string(),
                open_ts: 1000.0,
                close_ts: 1300.0,
                taker_fee_rate: 0.05,
                maker_rebate_rate: 0.20,
                strike_k: Some(49500.0),
                strike_k_is_exact: true,
                up_bids: vec![BookLevel { price: 0.93, size: 80.0 }],
                up_asks: vec![BookLevel { price: 0.94, size: 80.0 }],
                last_book_ts: 1240.0,
                ..Default::default()
            });
        }

        // 1. Markout lookup finds BTC book + BTC spot ($49,540), never ETH ($1,620)
        let (w_ref, spot_ref) =
            lookup_window_and_spot(&inner, "btc-updown-5m-1000").expect("btc window found");
        assert_eq!(w_ref.window_id, "btc-updown-5m-1000");
        assert!((spot_ref - 49540.0).abs() < 1e-6);

        // 2. Settlement fallback strictly routes to BTC TWAP60, never leaks ETH into BTC or unknown asset
        let (btc_spot, btc_tw) =
            resolve_asset_spot_and_twap(&inner, &state.cfg, "btc-updown-5m-1000", 1300);
        assert!((btc_spot - 49540.0).abs() < 1e-6);
        assert!((btc_tw.unwrap() - 49540.0).abs() < 1e-6);

        let (eth_spot, eth_tw) =
            resolve_asset_spot_and_twap(&inner, &state.cfg, "eth-updown-5m-1000", 1300);
        assert!((eth_spot - 1620.0).abs() < 1e-6);
        assert!((eth_tw.unwrap() - 1620.0).abs() < 1e-6);

        let (unk_spot, unk_tw) =
            resolve_asset_spot_and_twap(&inner, &state.cfg, "xrp-updown-5m-1000", 1300);
        assert_eq!(unk_spot, 0.0);
        assert!(unk_tw.is_none());

        // 3. Delayed fill on BTC evaluates against BTC book/spot/oracle and records BTC spot in markouts
        let btc_sig = PendingSignal {
            trade_uid: "c-btc-iso".to_string(),
            ledger_type: "plan_c",
            asset: "btc".to_string(),
            window_id: "btc-updown-5m-1000".to_string(),
            bucket_open_sec: 1000,
            direction: "UP",
            bucket_id: "MID_LATE".to_string(),
            bucket_state_at_sig: "ALLOW".to_string(),
            signal_ts: 1240.0,
            time_remaining_s: 60.0,
            spot_s_at_sig: 49540.0,
            cex_spread_at_sig: 0.05,
            strike_k: 49500.0,
            oracle_noise_usd: 2.20,
            oracle_noise_bps: 0.50,
            sigma_ewma: 0.00004,
            vol_quantile: 0.4,
            d2: 3.1,
            p_fair: 0.998,
            p_true: 0.998,
            best_ask_at_sig: 0.94,
            taker_fee_rate: 0.05,
            est_slippage: 0.004,
            min_edge_used: 0.010,
            ev_at_sig: 0.051,
            kelly_fraction: 0.02,
            w_k_at_sig: 1.0,
            target_notional_usd: 3.0,
            reserved_bucket_usd: 3.0,
            latency_ms: 180,
            latency_breakdown: ExecutionLatencyBreakdown {
                action: OrderAction::NewOrder,
                sign_ms: 5,
                submit_ms: 125,
                queue_ms: 50,
                tail_ms: 0,
                total_ms: 180,
                live_rtt_ms: Some(40),
                rtt_source: "LIVE_CLOB_GET_TIME".to_string(),
            },
        };
        execute_virtual_fill_locked(&mut inner, &state.cfg, &btc_sig, 1240.18);
        let (st, m_spot): (String, f64) = inner
            .db
            .query_row(
                "SELECT t.fill_status, m.spot_at_fill FROM paper_trades t JOIN markouts m ON m.trade_uid = t.trade_uid WHERE t.trade_uid = 'c-btc-iso'",
                [],
                |r| Ok((r.get(0)?, r.get(1)?)),
            )
            .unwrap();
        assert_eq!(st, "FILLED");
        assert!((m_spot - 49540.0).abs() < 1e-6, "BTC markout must store BTC spot, got {m_spot}");

        drop(inner);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn multi_asset_5m_bucket_exposure_cap_protects_launch_gate() {
        let dir = format!("/tmp/pm_bkt_cap_test_{}", Uuid::new_v4());
        let mut cfg = AppConfig::from_env().unwrap();
        cfg.data_dir = dir.clone();
        cfg.calibration_file = format!("{dir}/calibration.json");
        cfg.entry_confirm_secs = 0.0; // instant trigger for deterministic unit test
        cfg.perp_guard_enabled = false;
        let (state, _rx) = AppState::new(cfg.clone()).unwrap();
        let mut inner = state.inner.lock().unwrap();

        let mk_snap = |asset: &str, win_id: &str, spot: f64, strike: f64, fee: f64, on_usd: f64, on_bps: f64| {
            AssetEvalSnapshot {
                asset: asset.to_string(),
                is_primary: asset == "eth",
                win: ActiveWindow {
                    window_id: win_id.to_string(),
                    open_ts: 1000.0,
                    close_ts: 1300.0,
                    taker_fee_rate: fee,
                    maker_rebate_rate: 0.20,
                    strike_k: Some(strike),
                    strike_k_is_exact: true,
                    up_bids: vec![BookLevel { price: 0.93, size: 100.0 }],
                    up_asks: vec![BookLevel { price: 0.94, size: 100.0 }],
                    down_bids: vec![BookLevel { price: 0.05, size: 100.0 }],
                    down_asks: vec![BookLevel { price: 0.06, size: 100.0 }],
                    last_book_ts: 1245.0,
                    ..Default::default()
                },
                strike_k: strike,
                spot_mid: spot,
                spot_spread: 0.02,
                basis_bn_cb: 0.0,
                basis_drift: 0.0,
                sigma: 0.000030,
                vol_shock: 1.0,
                vol_q: 0.4,
                tw_so_far_raw: Some(spot),
                cl_offset_opt: None,
                default_fee_rate: fee,
                oracle_noise_usd: on_usd,
                oracle_noise_bps: on_bps,
                adverse_spot_up: (0.0, 0.0),
                adverse_spot_dn: (0.0, 0.0),
                perp_adv_up: (0.0, 0.0),
                perp_adv_dn: (0.0, 0.0),
            }
        };

        let mut last_attempt = HashMap::new();
        let mut blocked = HashMap::new();
        let mut confirm = HashMap::new();
        let mut out = EvalBatchOutputs {
            signal_batches: Vec::new(),
            live_orders: Vec::new(),
            blocked_signals: Vec::new(),
        };

        // 1. Default v12.5 max_trades_per_bucket=1: 1st coin (ETH) takes 1.5% = $3.00; 2nd coin (BTC) is strictly blocked
        let _ = evaluate_asset_taker_locked(
            &mut inner, &cfg, false, 1245.0,
            mk_snap("eth", "eth-updown-5m-1000", 1622.5, 1620.0, 0.01, 0.04, 0.35),
            &mut last_attempt, &mut blocked, &mut confirm, &mut out,
        );
        let btc_blocked = evaluate_asset_taker_locked(
            &mut inner, &cfg, false, 1245.0,
            mk_snap("btc", "btc-updown-5m-1000", 49580.0, 49500.0, 0.05, 2.20, 0.50),
            &mut last_attempt, &mut blocked, &mut confirm, &mut out,
        );
        assert!(btc_blocked.status_reason.contains("5M_BUCKET_MAX_TRADES"));
        assert_eq!(*inner.bucket_trade_count.get("plan_c:1000").unwrap_or(&0), 1);

        // 2. When explicitly relaxed to max_trades_per_bucket=2 and max_bucket_exposure_pct=0.025 ($5), exposure cap limits BTC to $2 and blocks SOL
        cfg.max_trades_per_bucket = 2;
        cfg.max_bucket_exposure_pct = 0.025;
        let _ = evaluate_asset_taker_locked(
            &mut inner, &cfg, false, 1245.0,
            mk_snap("btc", "btc-updown-5m-1000", 49580.0, 49500.0, 0.05, 2.20, 0.50),
            &mut last_attempt, &mut blocked, &mut confirm, &mut out,
        );
        let sol_ev = evaluate_asset_taker_locked(
            &mut inner, &cfg, false, 1245.0,
            mk_snap("sol", "sol-updown-5m-1000", 61.15, 61.00, 0.01, 0.002, 0.35),
            &mut last_attempt, &mut blocked, &mut confirm, &mut out,
        );

        let plan_c_sigs: Vec<&PendingSignal> = out
            .signal_batches
            .iter()
            .flat_map(|(_, b)| b.iter())
            .filter(|s| s.ledger_type == "plan_c")
            .collect();
        assert_eq!(plan_c_sigs.len(), 2, "only 2 coins fit inside bucket limit");
        assert!((plan_c_sigs[0].target_notional_usd - 3.0).abs() < 1e-6);
        assert!((plan_c_sigs[1].target_notional_usd - 2.0).abs() < 1e-6);
        let total_bkt = *inner.bucket_exposure_usd.get("plan_c:1000").unwrap_or(&0.0);
        assert!((total_bkt - 5.0).abs() < 1e-6);
        assert!(sol_ev.status_reason.contains("5M_BUCKET_MAX_TRADES"));

        drop(inner);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cex_reversal_guard_blocks_5s_and_15s_falling_knives_but_passes_steady_moves() {
        let spot = 48900.0;
        let sigma = 0.00006; // realistic 60s sigma on BTC
        // Normal tiny pullback (-$3 over 5s, -$5 over 15s) -> passes cleanly
        assert!(cex_reversal_breach(3.0, 5.0, spot, sigma).is_none());
        // Sharp 5s crash like window 537200 (-$15.8) or 516500 (-$8.2) -> blocked on 5s guard
        let b5 = cex_reversal_breach(8.2, 11.8, spot, sigma).expect("expected 5s breach");
        assert_eq!(b5.0, "5s");
        // Sustained 15s reversal (-$4 over 5s, -$16 over 15s) -> blocked on 15s guard
        let b15 = cex_reversal_breach(4.0, 16.0, spot, sigma).expect("expected 15s breach");
        assert_eq!(b15.0, "15s");
        // Sub-dollar asset (XRP ~$0.72) scales proportionally without inflating threshold to $1.00
        let xrp_spot = 0.72;
        let xrp_5s_lim = (1.15 * sigma * xrp_spot * 5.0_f64.sqrt()).max(xrp_spot * 0.00012);
        assert!(cex_reversal_breach(xrp_5s_lim * 1.10, 0.0, xrp_spot, sigma).is_some());
    }

    #[test]
    fn v12_twap_lock_defaults_and_tiered_edge_behavior() {
        let mut cfg = AppConfig::from_env().unwrap();
        assert_eq!(cfg.ledger_epoch, "v12-5-20270102");
        assert_eq!(cfg.market_asset, "eth");
        assert_eq!(
            cfg.extra_market_assets,
            vec!["btc".to_string(), "sol".to_string(), "xrp".to_string()]
        );
        assert!((cfg.taker_fee_rate - 0.01).abs() < 1e-12);
        assert_eq!(cfg.slug_prefix(), "eth-updown-5m");
        assert_eq!(cfg.coinbase_product(), "ETH-USD");
        assert_eq!(cfg.student_t_scale_mode, "iqr");
        assert_eq!(cfg.pricing_dist, "normal");
        assert_eq!(cfg.vol_model, "short_term");
        assert!((cfg.sigma_min - 0.000025).abs() < 1e-12);
        assert_eq!(cfg.market_prior_mode, "logit");
        assert!((cfg.window_min_secs - 20.0).abs() < 1e-9);
        assert!((cfg.window_max_secs - 60.0).abs() < 1e-9);
        assert!((cfg.price_min - 0.90).abs() < 1e-9);
        assert!((cfg.price_max - 0.96).abs() < 1e-9);
        assert!((cfg.high_price_max_secs - 60.0).abs() < 1e-9);
        assert!((cfg.market_prior_alpha - 1.0).abs() < 1e-9);
        assert!((cfg.base_edge - 0.010).abs() < 1e-9);
        assert!((cfg.pre_twap_min_edge - 0.010).abs() < 1e-9);
        assert!((cfg.value_min_edge - 0.010).abs() < 1e-9);
        assert!((cfg.max_entry_spread - 0.06).abs() < 1e-9);
        assert!((cfg.entry_confirm_secs - 1.0).abs() < 1e-9);
        assert!((cfg.entry_min_obi - (-0.75)).abs() < 1e-9);
        assert!((cfg.entry_obi_min_depth - 10.0).abs() < 1e-9);
        assert!((cfg.max_ask_drop_2s - 0.20).abs() < 1e-9);
        assert!((cfg.max_exposure_pct - 0.015).abs() < 1e-9);
        assert!((cfg.max_high_price_exposure_pct - 0.015).abs() < 1e-9);
        assert!((cfg.max_bucket_exposure_pct - 0.015).abs() < 1e-9);
        assert_eq!(cfg.max_trades_per_bucket, 1);
        assert!(!cfg.watchdog_enabled, "WATCHDOG_ENABLED must default to false");
        assert_eq!(cfg.watchdog_max_consec_losses, 6);

        // Verify tiered edge function still enforces pre_twap_min_edge when configured > base_edge
        cfg.base_edge = 0.025;
        cfg.pre_twap_min_edge = 0.050;
        let e_twap = effective_min_edge_for_signal(0.70, 45.0, &cfg);
        let e_pre = effective_min_edge_for_signal(0.70, 70.0, &cfg);
        assert!((e_twap - 0.025).abs() < 1e-12);
        assert!((e_pre - 0.050).abs() < 1e-12);
    }

    #[test]
    fn edge_confirm_tracker_enforces_persistence_and_gap_reset() {
        let mut tracker = HashMap::new();
        let k = "win-1:UP";
        assert!((update_edge_confirm_tracker(&mut tracker, k, 100.0, 200.0, 2.5) - 0.0).abs() < 1e-9);
        assert!((update_edge_confirm_tracker(&mut tracker, k, 101.2, 200.0, 2.5) - 1.2).abs() < 1e-9);
        assert!((update_edge_confirm_tracker(&mut tracker, k, 102.1, 200.0, 2.5) - 2.1).abs() < 1e-9);
        // Feed gap > 2.5s resets timer
        assert!((update_edge_confirm_tracker(&mut tracker, k, 105.0, 200.0, 2.5) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn obi_guard_computes_imbalance_and_ignores_thin_dust_quotes() {
        // Heavy ask wall: 20 bid vs 80 ask -> OBI = -0.60 (< -0.40)
        let bids = vec![BookLevel { price: 0.44, size: 20.0 }];
        let asks = vec![BookLevel { price: 0.45, size: 80.0 }];
        let obi = top_of_book_obi(&bids, &asks, 10.0).expect("deep book");
        assert!((obi - (-0.60)).abs() < 1e-9);
        assert!(obi < -0.40);

        // Balanced / bid-supported book: 60 bid vs 40 ask -> OBI = +0.20
        let bids_ok = vec![BookLevel { price: 0.44, size: 60.0 }];
        let asks_ok = vec![BookLevel { price: 0.45, size: 40.0 }];
        let obi_ok = top_of_book_obi(&bids_ok, &asks_ok, 10.0).expect("balanced book");
        assert!((obi_ok - 0.20).abs() < 1e-9);
        assert!(obi_ok >= -0.40);

        // Dust quote: 1 bid vs 5 ask (total 6 < 10 shares) -> None (fail open)
        let bids_dust = vec![BookLevel { price: 0.44, size: 1.0 }];
        let asks_dust = vec![BookLevel { price: 0.45, size: 5.0 }];
        assert!(top_of_book_obi(&bids_dust, &asks_dust, 10.0).is_none());

        // One-sided book -> None
        assert!(top_of_book_obi(&[], &asks, 10.0).is_none());
    }

    #[test]
    fn v10_perp_guard_and_two_sided_maker_spread_gate() {
        let mut cfg = AppConfig::from_env().unwrap();
        assert!(!cfg.maker_enabled, "MAKER_ENABLED must default to false");
        assert!(cfg.perp_guard_enabled);
        assert!(cfg.maker_two_sided);
        assert!((cfg.maker_min_spread - 0.04).abs() < 1e-12);
        assert!((cfg.maker_min_fv_edge - 0.0).abs() < 1e-12);
        assert!((cfg.max_model_market_divergence - 0.20).abs() < 1e-12);
        assert!((cfg.maker_max_secs - 260.0).abs() < 1e-9);
        assert!((cfg.maker_price_min - 0.15).abs() < 1e-9);
        assert!((cfg.maker_price_max - 0.85).abs() < 1e-9);

        let dir = format!("/tmp/pm_v10_perp_test_{}", Uuid::new_v4());
        let mut tcfg = cfg.clone();
        tcfg.data_dir = dir.clone();
        tcfg.calibration_file = format!("{dir}/calibration.json");
        let (state, _rx) = AppState::new(tcfg).unwrap();
        let mut inner = state.inner.lock().unwrap();

        // Simulate ETHUSDT Perp jumping +$0.23 (+1.49 bps) against DOWN while Spot sits frozen
        inner.record_perp_tick(false, 1000.0, 1541.50);
        inner.record_perp_tick(false, 1000.4, 1541.73);
        let (dn_eth, dn_btc) = inner.perp_adverse_move_bps("DOWN", 1000.45, 0.45);
        let (up_eth, _) = inner.perp_adverse_move_bps("UP", 1000.45, 0.45);
        assert!(dn_eth > 1.4 && dn_btc == 0.0);
        assert_eq!(up_eth, 0.0);

        let win = ActiveWindow {
            window_id: "eth-updown-5m-mm".to_string(),
            open_ts: 900.0,
            close_ts: 1200.0,
            taker_fee_rate: 0.01,
            maker_rebate_rate: 0.20,
            strike_k: Some(1541.5),
            strike_k_is_exact: true,
            ..Default::default()
        };
        let mut attempts = HashMap::new();
        let mk_ctx = |sp: f64, ts: f64| MakerStepCtx {
            win: &win,
            ts,
            time_remaining_s: 180.0,
            spot_mid: 1541.5,
            spot_spread: 0.05,
            strike_k: 1541.5,
            sigma: 0.00005,
            vol_q: 0.5,
            d2: 0.0,
            gates_ok: true,
            up: MakerSideQuote {
                dir: "UP",
                p_fair: 0.50,
                p_true: 0.50,
                best_bid: Some(0.49),
                best_ask: Some(0.49 + sp),
                mid: Some(0.49 + sp * 0.5),
                spread: Some(sp),
            },
            dn: MakerSideQuote {
                dir: "DOWN",
                p_fair: 0.50,
                p_true: 0.50,
                best_bid: Some(0.49),
                best_ask: Some(0.49 + sp),
                mid: Some(0.49 + sp * 0.5),
                spread: Some(sp),
            },
        };
        // Reset perp quiet
        inner.perp_asset_hist.clear();

        // With default maker_enabled=false, even a 4c wide book produces zero quotes and zero latency samples
        let ctx_4c_off = mk_ctx(0.04, 1020.0);
        step_maker_shadow_locked(&mut inner, &cfg, &ctx_4c_off, &mut attempts);
        assert!(inner.active_maker_up.is_none() && inner.active_maker_dn.is_none());
        assert_eq!(inner.exec_latency_samples, 0);

        // Opt-in maker_enabled=true: skips 3c spread cleanly, then quotes BOTH sides on 4c spread
        cfg.maker_enabled = true;
        let ctx_3c = mk_ctx(0.03, 1020.0);
        step_maker_shadow_locked(&mut inner, &cfg, &ctx_3c, &mut attempts);
        assert!(inner.active_maker_up.is_none() && inner.active_maker_dn.is_none());

        let ctx_4c = mk_ctx(0.04, 1021.0);
        step_maker_shadow_locked(&mut inner, &cfg, &ctx_4c, &mut attempts);
        assert!(inner.active_maker_up.is_some() && inner.active_maker_dn.is_some());

        // Perp jump DOWN triggers instant cancel on UP slot (leaving DN slot alive)
        let af_up = inner.active_maker_up.as_ref().unwrap().active_from_ts;
        inner.record_perp_tick(false, af_up, 1541.50);
        inner.record_perp_tick(false, af_up + 0.3, 1541.20); // -1.95 bps
        let ctx_cx = mk_ctx(0.04, af_up + 0.35);
        step_maker_shadow_locked(&mut inner, &cfg, &ctx_cx, &mut attempts);
        assert!(inner.active_maker_up.as_ref().unwrap().cancel_effective_ts.is_some());
        assert!(inner.active_maker_dn.as_ref().unwrap().cancel_effective_ts.is_none());

        // Toggling maker_enabled=false clears lingering in-memory resting orders immediately
        let mut off_cfg = cfg.clone();
        off_cfg.maker_enabled = false;
        inner.maker_window_inv.insert("eth-updown-5m-mm".to_string(), 3.0);
        step_maker_shadow_locked(&mut inner, &off_cfg, &ctx_cx, &mut attempts);
        assert!(inner.active_maker_up.is_none() && inner.active_maker_dn.is_none());
        assert!(inner.maker_window_inv.is_empty());

        drop(inner);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn v10_1_maker_equal_shares_cooldown_and_fv_guard() {
        let mut cfg = AppConfig::from_env().unwrap();
        assert!(!cfg.maker_enabled);
        cfg.maker_enabled = true;
        assert!((cfg.maker_lot_shares - 3.0).abs() < 1e-12);
        assert!((cfg.maker_min_fv_edge - 0.0).abs() < 1e-12);
        assert!((cfg.maker_fill_cooldown_secs - 3.0).abs() < 1e-12);

        let dir = format!("/tmp/pm_v10_1_eqsh_test_{}", Uuid::new_v4());
        let mut tcfg = cfg.clone();
        tcfg.data_dir = dir.clone();
        tcfg.calibration_file = format!("{dir}/calibration.json");
        let (state, _rx) = AppState::new(tcfg).unwrap();
        let mut inner = state.inner.lock().unwrap();

        let win = ActiveWindow {
            window_id: "eth-updown-5m-eqsh".to_string(),
            open_ts: 900.0,
            close_ts: 1200.0,
            taker_fee_rate: 0.01,
            maker_rebate_rate: 0.20,
            strike_k: Some(1541.5),
            strike_k_is_exact: true,
            ..Default::default()
        };
        let mut attempts = HashMap::new();
        let mk = |ts: f64, up_b: f64, up_pt: f64, dn_b: f64, dn_pt: f64| MakerStepCtx {
            win: &win,
            ts,
            time_remaining_s: 180.0,
            spot_mid: 1541.5,
            spot_spread: 0.05,
            strike_k: 1541.5,
            sigma: 0.00005,
            vol_q: 0.5,
            d2: 0.0,
            gates_ok: true,
            up: MakerSideQuote {
                dir: "UP",
                p_fair: up_pt,
                p_true: up_pt,
                best_bid: Some(up_b),
                best_ask: Some(up_b + 0.04),
                mid: Some(up_b + 0.02),
                spread: Some(0.04),
            },
            dn: MakerSideQuote {
                dir: "DOWN",
                p_fair: dn_pt,
                p_true: dn_pt,
                best_bid: Some(dn_b),
                best_ask: Some(dn_b + 0.04),
                mid: Some(dn_b + 0.02),
                spread: Some(0.04),
            },
        };

        // 1. Equal-share sizing: UP @ 0.82 and DN @ 0.16 both quote identical 3.0 shares even when fv==0
        step_maker_shadow_locked(&mut inner, &cfg, &mk(1020.0, 0.82, 0.80, 0.16, 0.14), &mut attempts);
        let up_ord = inner.active_maker_up.as_ref().unwrap();
        let dn_ord = inner.active_maker_dn.as_ref().unwrap();
        assert!((up_ord.target_shares - 3.0).abs() < 1e-9);
        assert!((dn_ord.target_shares - 3.0).abs() < 1e-9);
        assert!((up_ord.target_notional_usd - 2.46).abs() < 1e-9);
        assert!((dn_ord.target_notional_usd - 0.48).abs() < 1e-9);

        // Fill both sides via strict fill-through -> net share inventory cancels back to 0.0!
        let af = up_ord.active_from_ts.max(dn_ord.active_from_ts) + 0.05;
        step_maker_shadow_locked(&mut inner, &cfg, &mk(af, 0.81, 0.80, 0.15, 0.14), &mut attempts);
        assert!(inner.active_maker_up.is_none() && inner.active_maker_dn.is_none());
        let inv_after = *inner.maker_window_inv.get("eth-updown-5m-eqsh").unwrap();
        assert!(inv_after.abs() < 1e-9, "expected net 0.0 shares, got {inv_after}");

        // 2. Post-fill cooldown blocks rapid re-quote at +1.5s, allows at +3.1s
        step_maker_shadow_locked(&mut inner, &cfg, &mk(af + 1.5, 0.50, 0.50, 0.46, 0.46), &mut attempts);
        assert!(inner.active_maker_up.is_none() && inner.active_maker_dn.is_none());

        // 3. Optional FV guard (when explicitly enabled at 0.04) refuses 3c, accepts 4.5c, cancels < 2c
        let mut fv_cfg = cfg.clone();
        fv_cfg.maker_min_fv_edge = 0.04;
        step_maker_shadow_locked(&mut inner, &fv_cfg, &mk(af + 3.1, 0.50, 0.53, 0.46, 0.505), &mut attempts);
        assert!(inner.active_maker_up.is_none(), "expected UP refused with only 3c FV edge");
        assert!(inner.active_maker_dn.is_some(), "expected DN quoted with 4.5c FV edge");

        let af_dn = inner.active_maker_dn.as_ref().unwrap().active_from_ts + 0.05;
        step_maker_shadow_locked(&mut inner, &fv_cfg, &mk(af_dn, 0.50, 0.53, 0.46, 0.478), &mut attempts);
        assert!(
            inner.active_maker_dn.as_ref().unwrap().cancel_effective_ts.is_some(),
            "expected DN resting bid canceled when p_true fell below limit + 0.02"
        );

        drop(inner);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
