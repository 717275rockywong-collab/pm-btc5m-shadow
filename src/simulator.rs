use crate::pricing::{dynamic_taker_fee, net_ev};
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

pub fn sample_latency_ms(min_ms: u64, max_ms: u64) -> u64 {
    let mut rng = rand::thread_rng();
    rng.gen_range(min_ms..=max_ms)
}

/// Walks the latest Polymarket L2 ask book to fill target USD notional.
/// Enforces:
/// - Must have sufficient ask liquidity
/// - VWAP must remain within [price_min, price_max]
/// - Anti-falling-knife: rejects fills where ask crashed > max_adverse_drop below best_ask_at_sig
/// - Anti-chase: rejects fills where ask jumped > max_adverse_slippage above best_ask_at_sig
/// - Post-fill EV must remain > 0 and >= min_fill_edge
#[allow(clippy::too_many_arguments)]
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
    let fee_per_share = dynamic_taker_fee(vwap);
    let ev_after = net_ev(p_true, vwap, fee_per_share, 0.0);

    // Anti-falling-knife guard #1: never fill below configured price_min band
    if vwap < price_min {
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
    if max_adverse_drop > 0.0 && drop_from_sig > max_adverse_drop {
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

    if vwap > price_max {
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
}
