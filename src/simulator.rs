use crate::config::AppConfig;
use crate::pricing::{dynamic_taker_fee_with_rate, net_ev};
use rand::Rng;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BookLevel {
    pub price: f64,
    pub size: f64, // shares available at this level
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FillOutcome {
    pub status: String, // FILLED or MISSED_SLIPPAGE
    pub vwap_price: Option<f64>,
    pub realized_slippage: Option<f64>,
    pub taker_fee_usd: Option<f64>,
    pub shares: Option<f64>,
    pub notional_usd: Option<f64>,
    pub ev_after_fill: Option<f64>,
    pub skip_reason: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum OrderAction {
    NewOrder,
    CancelOrder,
}

impl OrderAction {
    #[allow(dead_code)]
    pub fn as_str(&self) -> &'static str {
        match self {
            OrderAction::NewOrder => "NEW_ORDER",
            OrderAction::CancelOrder => "CANCEL_ORDER",
        }
    }
}

/// Multi-stage simulated execution latency breakdown (strictly SHADOW_READ_ONLY;
/// zero real wallet keys or real order signing/submission):
/// 1. `sign_ms`: local EIP-712 secp256k1 + HMAC + JSON serialize (or HMAC-only for cancels)
/// 2. `submit_ms`: HTTPS network RTT (live read-only CLOB `GET /time` probe or fallback) + POST WAF/verify overhead
/// 3. `queue_ms`: CLOB matching engine queue & jitter
/// 4. `tail_ms`: right-skewed congestion / volatility-burst tail spike
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExecutionLatencyBreakdown {
    pub action: OrderAction,
    pub sign_ms: u64,
    pub submit_ms: u64,
    pub queue_ms: u64,
    pub tail_ms: u64,
    pub total_ms: u64,
    pub live_rtt_ms: Option<u64>,
    pub rtt_source: String,
}

fn sample_range_inclusive(rng: &mut impl Rng, min_v: u64, max_v: u64) -> u64 {
    if min_v >= max_v {
        min_v
    } else {
        rng.gen_range(min_v..=max_v)
    }
}

/// Samples a realistic right-skewed 3-stage Polymarket CLOB execution latency.
/// Guarantees `sign_ms + submit_ms + queue_ms + tail_ms == total_ms` and enforces
/// safety floor/ceiling invariants (`>= 100ms`, `<= latency_max_ms`).
pub fn sample_execution_latency(
    cfg: &AppConfig,
    action: OrderAction,
    live_rtt_ms: Option<f64>,
) -> ExecutionLatencyBreakdown {
    let mut rng = rand::thread_rng();
    let usable_live_rtt = live_rtt_ms.filter(|v| v.is_finite() && *v > 0.0);

    let (mut sign_ms, mut submit_ms, mut queue_ms, mut tail_ms, min_floor, rtt_source) = match action {
        OrderAction::NewOrder => {
            let sign = sample_range_inclusive(&mut rng, cfg.sign_latency_min_ms, cfg.sign_latency_max_ms);
            let (submit, source) = if let Some(rtt) = usable_live_rtt {
                let jitter = rng.gen_range(0.90..=1.15);
                let net_ms = (rtt.clamp(5.0, 500.0) * jitter).round() as u64;
                let post_overhead = sample_range_inclusive(
                    &mut rng,
                    cfg.post_verify_overhead_min_ms,
                    cfg.post_verify_overhead_max_ms,
                );
                (net_ms + post_overhead, "LIVE_CLOB_GET_TIME")
            } else {
                (
                    sample_range_inclusive(&mut rng, cfg.submit_latency_min_ms, cfg.submit_latency_max_ms),
                    "FALLBACK_MODEL",
                )
            };
            let queue = sample_range_inclusive(&mut rng, cfg.queue_latency_min_ms, cfg.queue_latency_max_ms);
            let tail = if cfg.tail_spike_prob > 0.0 && rng.gen_bool(cfg.tail_spike_prob.clamp(0.0, 1.0)) {
                sample_range_inclusive(&mut rng, cfg.tail_spike_min_ms, cfg.tail_spike_max_ms)
            } else {
                0
            };
            (sign, submit, queue, tail, cfg.latency_min_ms, source)
        }
        OrderAction::CancelOrder => {
            // DELETE /order uses L2 HMAC auth without full EIP-712 signing/verification
            let sign = sample_range_inclusive(
                &mut rng,
                cfg.cancel_sign_latency_min_ms,
                cfg.cancel_sign_latency_max_ms,
            );
            let (submit, source) = if let Some(rtt) = usable_live_rtt {
                let jitter = rng.gen_range(0.90..=1.15);
                let net_ms = (rtt.clamp(5.0, 500.0) * jitter).round() as u64;
                let del_min = cfg.post_verify_overhead_min_ms * 6 / 10;
                let del_max = cfg.post_verify_overhead_max_ms * 6 / 10;
                let del_overhead = sample_range_inclusive(&mut rng, del_min, del_max);
                (net_ms + del_overhead, "LIVE_CLOB_GET_TIME")
            } else {
                let sub_min = cfg.submit_latency_min_ms * 8 / 10;
                let sub_max = cfg.submit_latency_max_ms * 8 / 10;
                (sample_range_inclusive(&mut rng, sub_min, sub_max), "FALLBACK_MODEL")
            };
            let q_min = cfg.queue_latency_min_ms * 7 / 10;
            let q_max = cfg.queue_latency_max_ms * 7 / 10;
            let queue = sample_range_inclusive(&mut rng, q_min, q_max);
            let tail = if cfg.tail_spike_prob > 0.0 && rng.gen_bool(cfg.tail_spike_prob.clamp(0.0, 1.0)) {
                let t_min = cfg.tail_spike_min_ms * 8 / 10;
                let t_max = cfg.tail_spike_max_ms * 8 / 10;
                sample_range_inclusive(&mut rng, t_min, t_max)
            } else {
                0
            };
            let cancel_floor = (cfg.latency_min_ms * 8 / 10).max(100);
            (sign, submit, queue, tail, cancel_floor, source)
        }
    };

    let raw_total = sign_ms + submit_ms + queue_ms + tail_ms;
    let total_ms = if raw_total < min_floor {
        let pad = min_floor - raw_total;
        submit_ms += pad;
        min_floor
    } else if raw_total > cfg.latency_max_ms {
        let mut excess = raw_total - cfg.latency_max_ms;
        let cut_tail = excess.min(tail_ms);
        tail_ms -= cut_tail;
        excess -= cut_tail;
        let cut_queue = excess.min(queue_ms);
        queue_ms -= cut_queue;
        excess -= cut_queue;
        let cut_submit = excess.min(submit_ms);
        submit_ms -= cut_submit;
        excess -= cut_submit;
        let cut_sign = excess.min(sign_ms);
        sign_ms -= cut_sign;
        cfg.latency_max_ms
    } else {
        raw_total
    };

    ExecutionLatencyBreakdown {
        action,
        sign_ms,
        submit_ms,
        queue_ms,
        tail_ms,
        total_ms,
        live_rtt_ms: usable_live_rtt.map(|v| v.round() as u64),
        rtt_source: rtt_source.to_string(),
    }
}

#[allow(dead_code)]
pub fn sample_latency_ms(min_ms: u64, max_ms: u64) -> u64 {
    let mut rng = rand::thread_rng();
    rng.gen_range(min_ms..=max_ms)
}

/// Walks the latest Polymarket L2 ask book to fill target USD notional (legacy BTC 5m 0.05 fee wrapper).
#[allow(clippy::too_many_arguments)]
#[allow(dead_code)]
pub fn walk_asks_for_fill_guarded(
    asks: &[BookLevel],
    target_notional_usd: f64,
    best_ask_at_sig: f64,
    p_true: f64,
    price_min: f64,
    price_max: f64,
    min_fill_edge: f64,
    max_adverse_drop: f64,
    max_adverse_slippage: f64,
) -> FillOutcome {
    walk_asks_for_fill_guarded_with_fee(
        asks,
        target_notional_usd,
        best_ask_at_sig,
        p_true,
        price_min,
        price_max,
        min_fill_edge,
        max_adverse_drop,
        max_adverse_slippage,
        0.05,
    )
}

/// Walks the latest Polymarket L2 ask book to fill target USD notional with explicit market fee_rate
/// (ETH/SOL/XRP 5m = 0.01; BTC 5m/15m = 0.05).
/// Enforces:
/// - Must have sufficient ask liquidity
/// - VWAP must remain within [price_min, price_max]
/// - Anti-falling-knife: rejects fills where ask crashed > max_adverse_drop below best_ask_at_sig
/// - Anti-chase: rejects fills where ask jumped > max_adverse_slippage above best_ask_at_sig
/// - Post-fill EV must remain > 0 and >= min_fill_edge
#[allow(clippy::too_many_arguments)]
pub fn walk_asks_for_fill_guarded_with_fee(
    asks: &[BookLevel],
    target_notional_usd: f64,
    best_ask_at_sig: f64,
    p_true: f64,
    price_min: f64,
    price_max: f64,
    min_fill_edge: f64,
    max_adverse_drop: f64,
    max_adverse_slippage: f64,
    fee_rate: f64,
) -> FillOutcome {
    if asks.is_empty() || target_notional_usd <= 0.0 {
        return FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: None,
            realized_slippage: None,
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: None,
            skip_reason: Some("EMPTY_ASK_BOOK".to_string()),
        };
    }

    let mut sorted = asks.to_vec();
    sorted.sort_by(|a, b| a.price.partial_cmp(&b.price).unwrap_or(std::cmp::Ordering::Equal));

    let mut remaining_usd = target_notional_usd;
    let mut filled_shares = 0.0;
    let mut filled_cost_ex_fee = 0.0;

    for lvl in &sorted {
        if remaining_usd <= 1e-6 {
            break;
        }
        if lvl.price <= 0.0 || lvl.price >= 1.0 || lvl.size <= 0.0 {
            continue;
        }
        let max_cost_at_lvl = lvl.price * lvl.size;
        let take_cost = remaining_usd.min(max_cost_at_lvl);
        let take_shares = take_cost / lvl.price;

        filled_shares += take_shares;
        filled_cost_ex_fee += take_cost;
        remaining_usd -= take_cost;
    }

    if filled_shares <= 1e-6 || remaining_usd > target_notional_usd * 0.25 {
        return FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: None,
            realized_slippage: None,
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: None,
            skip_reason: Some("INSUFFICIENT_DEPTH".to_string()),
        };
    }

    let vwap = filled_cost_ex_fee / filled_shares;
    let realized_slippage = vwap - best_ask_at_sig;
    let fee_per_share = dynamic_taker_fee_with_rate(vwap, fee_rate);
    let ev_after = net_ev(p_true, vwap, fee_per_share, 0.0);

    // Anti-falling-knife guard #1: never fill below configured price_min band (1e-9 float tolerance
    // prevents exact boundary orders like $2.00 / ($2.00 / 0.90) = 0.8999999999999999 false skips)
    if vwap < price_min - 1e-9 {
        return FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: Some(vwap),
            realized_slippage: Some(realized_slippage),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: Some(ev_after),
            skip_reason: Some(format!("VWAP_BELOW_MIN ({vwap:.4} < {price_min:.2})")),
        };
    }

    // Anti-falling-knife guard #2: a sudden drop below best_ask_at_sig during 150-250ms flight
    // is toxic-flow repricing, NOT a bargain — reject instead of catching the knife.
    let drop_from_sig = best_ask_at_sig - vwap;
    if max_adverse_drop > 0.0 && drop_from_sig > max_adverse_drop + 1e-9 {
        return FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: Some(vwap),
            realized_slippage: Some(realized_slippage),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: Some(ev_after),
            skip_reason: Some(format!(
                "ADVERSE_PRICE_CRASH ({best_ask_at_sig:.3} -> {vwap:.3}, -{drop_from_sig:.3})"
            )),
        };
    }

    // Anti-chase guard #3: reject fills where market repriced sharply UP during 150-250ms flight
    // (fixes v7 1798320900 bug where ask spiked $0.67 -> $0.74 and still filled via mid shrinkage).
    if max_adverse_slippage > 0.0 && realized_slippage > max_adverse_slippage + 1e-9 {
        return FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: Some(vwap),
            realized_slippage: Some(realized_slippage),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: Some(ev_after),
            skip_reason: Some(format!(
                "ADVERSE_UPWARD_SLIPPAGE ({best_ask_at_sig:.3} -> {vwap:.3}, +{realized_slippage:.3})"
            )),
        };
    }

    if vwap > price_max + 1e-9 {
        return FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: Some(vwap),
            realized_slippage: Some(realized_slippage),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: Some(ev_after),
            skip_reason: Some(format!("VWAP_ABOVE_CAP ({vwap:.4} > {price_max:.2})")),
        };
    }

    if ev_after <= 0.0 {
        return FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: Some(vwap),
            realized_slippage: Some(realized_slippage),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: Some(ev_after),
            skip_reason: Some(format!("EV_TURNED_NEGATIVE ({ev_after:.4})")),
        };
    }

    if ev_after < min_fill_edge {
        return FillOutcome {
            status: "MISSED_SLIPPAGE".to_string(),
            vwap_price: Some(vwap),
            realized_slippage: Some(realized_slippage),
            taker_fee_usd: None,
            shares: None,
            notional_usd: None,
            ev_after_fill: Some(ev_after),
            skip_reason: Some(format!(
                "EV_BELOW_MIN_FILL_EDGE ({ev_after:.4} < {min_fill_edge:.4})"
            )),
        };
    }

    let total_fee = fee_per_share * filled_shares;
    let total_notional = filled_cost_ex_fee + total_fee;

    FillOutcome {
        status: "FILLED".to_string(),
        vwap_price: Some(vwap),
        realized_slippage: Some(realized_slippage),
        taker_fee_usd: Some(total_fee),
        shares: Some(filled_shares),
        notional_usd: Some(total_notional),
        ev_after_fill: Some(ev_after),
        skip_reason: None,
    }
}

#[allow(dead_code)]
pub fn walk_asks_for_fill_with_min_edge(
    asks: &[BookLevel],
    target_notional_usd: f64,
    best_ask_at_sig: f64,
    p_true: f64,
    price_max: f64,
    min_fill_edge: f64,
) -> FillOutcome {
    walk_asks_for_fill_guarded(
        asks,
        target_notional_usd,
        best_ask_at_sig,
        p_true,
        0.0,
        price_max,
        min_fill_edge,
        0.0,
        0.0,
    )
}

#[allow(dead_code)]
pub fn walk_asks_for_fill(
    asks: &[BookLevel],
    target_notional_usd: f64,
    best_ask_at_sig: f64,
    p_true: f64,
    price_max: f64,
) -> FillOutcome {
    walk_asks_for_fill_with_min_edge(
        asks,
        target_notional_usd,
        best_ask_at_sig,
        p_true,
        price_max,
        0.0,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn book_walking_computes_exact_vwap() {
        let asks = vec![
            BookLevel { price: 0.84, size: 5.0 },
            BookLevel { price: 0.86, size: 10.0 },
        ];
        let out = walk_asks_for_fill(&asks, 8.5, 0.84, 0.91, 0.94);
        assert_eq!(out.status, "FILLED");
        let vwap = out.vwap_price.unwrap();
        assert!(vwap > 0.84 && vwap < 0.86);
        assert!(out.realized_slippage.unwrap() > 0.0);
    }

    #[test]
    fn misses_when_vwap_exceeds_cap() {
        let asks = vec![BookLevel { price: 0.95, size: 20.0 }];
        let out = walk_asks_for_fill(&asks, 5.0, 0.90, 0.96, 0.94);
        assert_eq!(out.status, "MISSED_SLIPPAGE");
        assert!(out.skip_reason.unwrap().contains("VWAP_ABOVE_CAP"));
    }

    #[test]
    fn misses_when_ev_turns_negative() {
        let asks = vec![BookLevel { price: 0.92, size: 20.0 }];
        let out = walk_asks_for_fill(&asks, 5.0, 0.86, 0.91, 0.94);
        assert_eq!(out.status, "MISSED_SLIPPAGE");
        assert!(out.skip_reason.unwrap().contains("EV_TURNED_NEGATIVE"));
    }

    #[test]
    fn misses_when_ev_below_min_fill_edge() {
        let asks = vec![BookLevel { price: 0.56, size: 20.0 }];
        // p_true = 0.582 -> fee = 0.05*0.56*0.44 = 0.01232 -> ev_after = 0.00968 (< 0.015)
        let out = walk_asks_for_fill_with_min_edge(&asks, 4.0, 0.54, 0.582, 0.94, 0.015);
        assert_eq!(out.status, "MISSED_SLIPPAGE");
        assert!(out.skip_reason.unwrap().contains("EV_BELOW_MIN_FILL_EDGE"));
    }

    #[test]
    fn rejects_falling_knife_below_price_min_or_adverse_crash() {
        // Reproduces 10:34:22 bug: signal at $0.77, crashed to $0.18 during 200ms flight
        let crashed_asks = vec![BookLevel { price: 0.18, size: 100.0 }];
        let out_min = walk_asks_for_fill_guarded(
            &crashed_asks,
            4.0,
            0.77,
            0.60,
            0.55,
            0.94,
            0.015,
            0.03,
            0.02,
        );
        assert_eq!(out_min.status, "MISSED_SLIPPAGE");
        assert!(out_min.skip_reason.unwrap().contains("VWAP_BELOW_MIN"));

        // Still inside [0.55, 0.94], but crashed 6 cents from $0.77 -> $0.71 during 200ms flight
        let drop_asks = vec![BookLevel { price: 0.71, size: 100.0 }];
        let out_crash = walk_asks_for_fill_guarded(
            &drop_asks,
            4.0,
            0.77,
            0.82,
            0.55,
            0.94,
            0.015,
            0.03,
            0.02,
        );
        assert_eq!(out_crash.status, "MISSED_SLIPPAGE");
        assert!(out_crash.skip_reason.unwrap().contains("ADVERSE_PRICE_CRASH"));

        // Normal 1-cent favorable dip ($0.77 -> $0.76) still fills cleanly
        let ok_asks = vec![BookLevel { price: 0.76, size: 100.0 }];
        let out_ok = walk_asks_for_fill_guarded(
            &ok_asks,
            4.0,
            0.77,
            0.82,
            0.55,
            0.94,
            0.015,
            0.03,
            0.02,
        );
        assert_eq!(out_ok.status, "FILLED");
    }

    #[test]
    fn rejects_adverse_upward_slippage_chase() {
        // Reproduces v7 1798320900 bug: signal at $0.67, jumped +7c to $0.74 during 200ms flight
        let chased_asks = vec![BookLevel { price: 0.74, size: 100.0 }];
        let out_chase = walk_asks_for_fill_guarded(
            &chased_asks,
            3.0,
            0.67,
            0.78,
            0.55,
            0.94,
            0.015,
            0.03,
            0.02,
        );
        assert_eq!(out_chase.status, "MISSED_SLIPPAGE");
        assert!(out_chase
            .skip_reason
            .unwrap()
            .contains("ADVERSE_UPWARD_SLIPPAGE"));

        // Acceptable +1c slippage ($0.67 -> $0.68) still fills cleanly
        let ok_asks = vec![BookLevel { price: 0.68, size: 100.0 }];
        let out_ok = walk_asks_for_fill_guarded(
            &ok_asks,
            3.0,
            0.67,
            0.75,
            0.55,
            0.94,
            0.015,
            0.03,
            0.02,
        );
        assert_eq!(out_ok.status, "FILLED");
    }

    #[test]
    fn exact_price_band_boundaries_tolerate_float_rounding() {
        // Reproduces live v12.2 false skips:
        // $2.00 / ($2.00 / 0.90) = 0.8999999999999999 -> previously rejected as VWAP_BELOW_MIN
        let asks_min = vec![BookLevel { price: 0.90, size: 100.0 }];
        let out_min = walk_asks_for_fill_guarded_with_fee(
            &asks_min, 2.0, 0.90, 0.95, 0.90, 0.96, 0.005, 0.03, 0.04, 0.01,
        );
        assert_eq!(out_min.status, "FILLED", "exact $0.90 boundary must fill");

        // $2.00 / ($2.00 / 0.98) = 0.9800000000000001 -> previously rejected as VWAP_ABOVE_CAP
        let asks_max98 = vec![BookLevel { price: 0.98, size: 100.0 }];
        let out_max98 = walk_asks_for_fill_guarded_with_fee(
            &asks_max98, 2.0, 0.98, 0.995, 0.90, 0.98, 0.005, 0.03, 0.04, 0.01,
        );
        assert_eq!(out_max98.status, "FILLED", "exact $0.98 boundary must fill");

        // Exact $0.96 v12.4 cap must fill, while $0.97 must still be rejected
        let asks_max96 = vec![BookLevel { price: 0.96, size: 100.0 }];
        let out_max96 = walk_asks_for_fill_guarded_with_fee(
            &asks_max96, 4.0, 0.96, 0.985, 0.90, 0.96, 0.005, 0.03, 0.04, 0.01,
        );
        assert_eq!(out_max96.status, "FILLED", "exact $0.96 boundary must fill");

        let asks_above = vec![BookLevel { price: 0.97, size: 100.0 }];
        let out_above = walk_asks_for_fill_guarded_with_fee(
            &asks_above, 4.0, 0.96, 0.995, 0.90, 0.96, 0.005, 0.03, 0.04, 0.01,
        );
        assert_eq!(out_above.status, "MISSED_SLIPPAGE");
        assert!(out_above.skip_reason.unwrap().contains("VWAP_ABOVE_CAP"));
    }

    #[test]
    fn execution_latency_3stage_sums_and_respects_bounds_and_tails() {
        let cfg = AppConfig::from_env().unwrap();

        let mut totals_live = Vec::with_capacity(1000);
        let mut tails_live = 0usize;
        for _ in 0..1000 {
            let bd = sample_execution_latency(&cfg, OrderAction::NewOrder, Some(50.0));
            assert_eq!(bd.sign_ms + bd.submit_ms + bd.queue_ms + bd.tail_ms, bd.total_ms);
            assert!(bd.sign_ms >= cfg.sign_latency_min_ms && bd.sign_ms <= cfg.sign_latency_max_ms);
            assert!(bd.total_ms >= cfg.latency_min_ms && bd.total_ms <= cfg.latency_max_ms);
            assert_eq!(bd.rtt_source, "LIVE_CLOB_GET_TIME");
            assert_eq!(bd.live_rtt_ms, Some(50));
            if bd.tail_ms > 0 {
                tails_live += 1;
            }
            totals_live.push(bd.total_ms);
        }
        totals_live.sort_unstable();
        let p50 = totals_live[500];
        let p95 = totals_live[950];
        assert!(
            (190..=270).contains(&p50),
            "expected realistic p50 in [190, 270]ms for 50ms RTT, got {p50}"
        );
        assert!(
            p95 >= 320,
            "expected right-skewed tail spike pushing p95 >= 320ms, got {p95}"
        );
        assert!(
            (50..=170).contains(&tails_live),
            "expected ~10% tail spikes out of 1000 samples, got {tails_live}"
        );

        // Fallback mode when probe unavailable
        let mut fallback_sum = 0u64;
        for _ in 0..300 {
            let bd = sample_execution_latency(&cfg, OrderAction::NewOrder, None);
            assert_eq!(bd.sign_ms + bd.submit_ms + bd.queue_ms + bd.tail_ms, bd.total_ms);
            assert_eq!(bd.rtt_source, "FALLBACK_MODEL");
            assert!(bd.live_rtt_ms.is_none());
            assert!(bd.total_ms >= cfg.latency_min_ms && bd.total_ms <= cfg.latency_max_ms);
            fallback_sum += bd.total_ms;
        }
        let fallback_avg = fallback_sum as f64 / 300.0;
        assert!(
            (215.0..=290.0).contains(&fallback_avg),
            "expected realistic fallback mean latency, got {fallback_avg}"
        );

        // Higher live RTT (180ms vs 50ms) shifts average submit/total latency upward
        let mut high_rtt_sum = 0u64;
        for _ in 0..300 {
            let bd = sample_execution_latency(&cfg, OrderAction::NewOrder, Some(180.0));
            assert_eq!(bd.sign_ms + bd.submit_ms + bd.queue_ms + bd.tail_ms, bd.total_ms);
            high_rtt_sum += bd.total_ms;
        }
        let high_avg = high_rtt_sum as f64 / 300.0;
        let low_avg = totals_live.iter().sum::<u64>() as f64 / totals_live.len() as f64;
        assert!(
            high_avg > low_avg + 90.0,
            "expected 180ms live RTT ({high_avg:.1}ms) >> 50ms RTT ({low_avg:.1}ms)"
        );

        // CancelOrder uses lighter HMAC-only signing (1-3ms) and never falls below 100ms
        for _ in 0..200 {
            let bd = sample_execution_latency(&cfg, OrderAction::CancelOrder, Some(50.0));
            assert_eq!(bd.sign_ms + bd.submit_ms + bd.queue_ms + bd.tail_ms, bd.total_ms);
            assert!(
                bd.sign_ms >= cfg.cancel_sign_latency_min_ms
                    && bd.sign_ms <= cfg.cancel_sign_latency_max_ms
            );
            assert!(bd.total_ms >= 100 && bd.total_ms <= cfg.latency_max_ms);
        }
    }
}
