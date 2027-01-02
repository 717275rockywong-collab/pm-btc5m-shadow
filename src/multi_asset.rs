use crate::config::asset_profile;
use crate::feeds::{
    extract_official_price_to_beat, parse_f64_field, parse_levels, parse_string_list_field,
    process_clob_event_sides, resolve_up_down_indices, TickBookSide,
};
use crate::state::{ActiveWindow, AppState, CexQuote, ExtraAssetState};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use std::collections::HashMap;
use std::time::Duration;
use tokio_tungstenite::{connect_async_with_config, tungstenite::Message};
use tracing::{info, warn};

fn now_sec() -> f64 {
    chrono::Utc::now().timestamp_millis() as f64 / 1000.0
}

/// Seeds volatility regimes & recent 1m TWAP60 fallback from Coinbase public 1m candles
/// for each configured simultaneous secondary asset (e.g. `BTC-USD`, `SOL-USD`).
pub async fn seed_extra_candles_from_coinbase(state: AppState) {
    if state.cfg.extra_market_assets.is_empty() {
        return;
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .tcp_nodelay(true)
        .user_agent("pm-btc5m-shadow/0.12")
        .build()
        .expect("reqwest client");

    for asset_code in &state.cfg.extra_market_assets {
        let Some(prof) = asset_profile(asset_code) else {
            continue;
        };
        let url = format!(
            "https://api.exchange.coinbase.com/products/{}/candles?granularity=60",
            prof.coinbase_product
        );
        match client.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                if let Ok(rows) = resp.json::<Vec<Vec<f64>>>().await {
                    let mut parsed: Vec<(i64, f64, f64)> = rows
                        .into_iter()
                        .filter(|r| r.len() >= 5 && r[1] > 0.0 && r[4] > 0.0)
                        .map(|r| {
                            let t = r[0] as i64;
                            let avg = (r[1] + r[2] + r[3] + r[4]) * 0.25;
                            let close = r[4];
                            (t, avg, close)
                        })
                        .collect();
                    parsed.sort_by_key(|x| x.0);
                    let closes: Vec<f64> = parsed.iter().map(|x| x.2).collect();

                    let mut inner = state.inner.lock().unwrap();
                    if let Some(ea) = inner.extra_assets.get_mut(asset_code) {
                        ea.vol_tracker.seed_from_1m_closes(&closes);
                        for (t, avg, _) in parsed {
                            ea.candle_twap_fallback.insert(t, avg);
                        }
                        while ea.candle_twap_fallback.len() > 240 {
                            if let Some(&k) = ea.candle_twap_fallback.keys().next() {
                                ea.candle_twap_fallback.remove(&k);
                            }
                        }
                        info!(
                            "[MULTI] Seeded {} Coinbase 1m {} candles | sigma={:.6} ({}) | vol_q={:.2}",
                            closes.len(),
                            prof.coinbase_product,
                            ea.vol_tracker.pricing_sigma_for_mode(
                                &state.cfg.vol_model,
                                state.cfg.har_rv_floor
                            ),
                            state.cfg.vol_model,
                            ea.vol_tracker.current_quantile()
                        );
                    }
                }
            }
            Ok(resp) => {
                warn!(
                    "[MULTI] Coinbase {} candle seed HTTP {}",
                    prof.coinbase_product,
                    resp.status()
                );
            }
            Err(e) => {
                warn!(
                    "[MULTI] Coinbase {} candle seed failed: {}",
                    prof.coinbase_product, e
                );
            }
        }
    }
}

/// Parses a Binance combined-stream bookTicker frame for multi-asset scanning.
/// Returns `(asset_code, is_usdc, bid, ask, exchange_ts_sec)`.
pub fn parse_multi_binance_book_ticker(
    txt: &str,
) -> Option<(&'static str, bool, f64, f64, Option<f64>)> {
    let v = serde_json::from_str::<Value>(txt).ok()?;
    let (stream_lower, payload) = if let Some(stream) = v["stream"].as_str() {
        (stream.to_ascii_lowercase(), &v["data"])
    } else {
        (
            v["s"].as_str().unwrap_or("").to_ascii_lowercase(),
            &v,
        )
    };
    let asset_code = if stream_lower.starts_with("btc") {
        "btc"
    } else if stream_lower.starts_with("eth") {
        "eth"
    } else if stream_lower.starts_with("sol") {
        "sol"
    } else if stream_lower.starts_with("xrp") {
        "xrp"
    } else {
        return None;
    };
    let is_usdc = stream_lower.contains("usdc@") || stream_lower.ends_with("usdc");
    let bid = payload["b"].as_str().and_then(|s| s.parse::<f64>().ok())?;
    let ask = payload["a"].as_str().and_then(|s| s.parse::<f64>().ok())?;
    if !bid.is_finite() || !ask.is_finite() || bid <= 0.0 || ask < bid {
        return None;
    }
    let exchange_ts = payload["E"]
        .as_f64()
        .filter(|&e| e.is_finite() && e > 0.0)
        .map(|e| e / 1000.0);
    Some((asset_code, is_usdc, bid, ask, exchange_ts))
}

/// Single combined read-only Binance USDT+USDC bookTicker WS feeding all `extra_market_assets`.
pub async fn run_extra_binance_feed(state: AppState) {
    if state.cfg.extra_market_assets.is_empty() {
        return;
    }
    let mut streams: Vec<&'static str> = Vec::new();
    for asset_code in &state.cfg.extra_market_assets {
        if let Some(prof) = asset_profile(asset_code) {
            streams.push(prof.usdt_stream);
            streams.push(prof.usdc_stream);
        }
    }
    if streams.is_empty() {
        return;
    }
    let stream_arg = streams.join("/");
    let url = format!(
        "wss://data-stream.binance.vision/stream?streams={}",
        stream_arg
    );

    loop {
        info!(
            "[MULTI] Connecting read-only Binance combined spot WS (TCP_NODELAY): {}",
            stream_arg
        );
        let conn_res = tokio::time::timeout(
            Duration::from_secs(10),
            connect_async_with_config(&url, None, true),
        )
        .await;
        match conn_res {
            Ok(Ok((mut ws, _))) => {
                info!("[MULTI] Binance combined spot WS connected ({})", stream_arg);
                loop {
                    let next_msg = tokio::time::timeout(Duration::from_secs(15), ws.next()).await;
                    let msg = match next_msg {
                        Ok(Some(m)) => m,
                        Ok(None) => break,
                        Err(_) => {
                            warn!("[MULTI] Binance spot WS read timeout (15s); reconnecting");
                            break;
                        }
                    };
                    match msg {
                        Ok(Message::Text(txt)) => {
                            if let Some((asset_code, is_usdc, b, a, exchange_ts)) =
                                parse_multi_binance_book_ticker(&txt)
                            {
                                let recv = now_sec();
                                let mid = (b + a) * 0.5;
                                let quote = CexQuote {
                                    bid: b,
                                    ask: a,
                                    mid,
                                    spread: (a - b).max(0.0),
                                    exchange_ts,
                                    recv_ts: recv,
                                    alive_ts: recv,
                                };
                                {
                                    let mut inner = state.inner.lock().unwrap();
                                    if let Some(ea) = inner.extra_assets.get_mut(asset_code) {
                                        if is_usdc {
                                            ea.binance_usdc = Some(quote);
                                        } else {
                                            ea.binance = Some(quote);
                                        }
                                        ea.update_spot_composite(recv);
                                    }
                                }
                                state.eval_notify.notify_one();
                            }
                        }
                        Ok(Message::Ping(p)) => {
                            if !matches!(
                                tokio::time::timeout(
                                    Duration::from_secs(5),
                                    ws.send(Message::Pong(p)),
                                )
                                .await,
                                Ok(Ok(()))
                            ) {
                                warn!("[MULTI] Binance spot WS Pong send failed; reconnecting");
                                break;
                            }
                        }
                        Ok(Message::Close(_)) => {
                            warn!("[MULTI] Binance spot WS closed by server; reconnecting");
                            break;
                        }
                        Err(e) => {
                            warn!("[MULTI] Binance spot WS read error: {}", e);
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Ok(Err(e)) => {
                warn!("[MULTI] Binance spot WS connect failed: {}", e);
            }
            Err(_) => {
                warn!("[MULTI] Binance spot WS connect timed out (10s)");
            }
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

fn lock_extra_official_strike(
    ea: &mut ExtraAssetState,
    slug: &str,
    bucket_start: i64,
    ptb: f64,
) -> (Option<f64>, Option<f64>) {
    let (local_tw, local_exact) = ea.twap60_at_with_exactness(bucket_start);
    let raw_off_opt = if local_exact {
        local_tw.map(|tw| {
            let raw_off = (tw - ptb).clamp(-250.0, 250.0);
            let ema = match ea.ema_basis_cex_chainlink {
                Some(prev) => 0.85 * prev + 0.15 * raw_off,
                None => raw_off * 0.50,
            };
            ea.ema_basis_cex_chainlink = Some(ema);
            raw_off
        })
    } else {
        None
    };

    let eff_offset = ea.effective_chainlink_offset();
    let stored_offset = ea.ema_basis_cex_chainlink.map(|_| eff_offset);
    if let Some(w) = ea.active_window.as_mut() {
        if w.window_id == slug {
            w.official_strike_k = Some(ptb);
            w.chainlink_basis_offset = stored_offset;
        }
    }
    (raw_off_opt, stored_offset)
}

#[derive(Default)]
struct ExtraPollCache {
    cached_slug: String,
    cached_cond: String,
    cached_up: String,
    cached_dn: String,
    cached_up_pos: Option<String>,
    cached_dn_pos: Option<String>,
    cached_min_size: f64,
    cached_tick_size: f64,
    cached_neg_risk: bool,
    cached_fee_rate: f64,
    cached_rebate_rate: f64,
    cached_official_ptb: Option<f64>,
    ptb_ema_recorded_for_slug: String,
    last_ptb_poll_ts: f64,
}

/// Discovers active Polymarket 5m windows via Gamma `/events` and polls CLOB `/book`
/// as seamless fallback for every simultaneous secondary asset (`extra_market_assets`).
/// Persists every discovered window into `market_windows` so `run_settlement_poller`
/// automatically fetches official Chainlink resolutions for all assets.
pub async fn run_extra_polymarket_poller(state: AppState) {
    if state.cfg.extra_market_assets.is_empty() {
        return;
    }
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .tcp_nodelay(true)
        .pool_idle_timeout(Duration::from_secs(90))
        .user_agent("pm-btc5m-shadow/0.12")
        .build()
        .expect("reqwest client");

    let mut caches: HashMap<String, ExtraPollCache> = HashMap::new();
    for a in &state.cfg.extra_market_assets {
        caches.insert(a.clone(), ExtraPollCache::default());
    }

    loop {
        let now = now_sec();
        let bucket_start = (now as i64 / 300) * 300;
        let mut any_new_window = false;

        for asset_code in &state.cfg.extra_market_assets {
            let Some(prof) = asset_profile(asset_code) else {
                continue;
            };
            let cache = caches.entry(asset_code.clone()).or_default();
            let slug = format!("{}-{}", prof.slug_prefix, bucket_start);

            if cache.cached_slug != slug || cache.cached_up.is_empty() || cache.cached_dn.is_empty()
            {
                cache.cached_official_ptb = None;
                cache.last_ptb_poll_ts = now;
                cache.cached_up_pos = None;
                cache.cached_dn_pos = None;
                cache.cached_min_size = state.cfg.live_min_order_shares;
                cache.cached_tick_size = 0.001;
                cache.cached_neg_risk = false;
                cache.cached_fee_rate = prof.default_fee_rate;
                cache.cached_rebate_rate = state.cfg.maker_rebate_rate;

                let gamma_url = format!("https://gamma-api.polymarket.com/events?slug={}", slug);
                if let Ok(resp) = client.get(&gamma_url).send().await {
                    if let Ok(events) = resp.json::<Vec<Value>>().await {
                        if let Some(ev) = events.first() {
                            if let Some(ptb) = extract_official_price_to_beat(ev) {
                                cache.cached_official_ptb = Some(ptb);
                            }
                            if let Some(mkt) = ev["markets"].as_array().and_then(|ms| ms.first()) {
                                let cond_id =
                                    mkt["conditionId"].as_str().unwrap_or(&slug).to_string();
                                let token_ids = parse_string_list_field(&mkt["clobTokenIds"]);
                                let pos_ids = parse_string_list_field(&mkt["positionIds"]);
                                let (up_i, dn_i) = resolve_up_down_indices(mkt);
                                if let Some(ms) = parse_f64_field(&mkt["orderMinSize"])
                                    .filter(|v| v.is_finite() && *v > 0.0)
                                {
                                    cache.cached_min_size = ms;
                                }
                                if let Some(ts) = parse_f64_field(&mkt["orderPriceMinTickSize"])
                                    .filter(|v| v.is_finite() && *v > 0.0 && *v < 0.5)
                                {
                                    cache.cached_tick_size = ts;
                                }
                                cache.cached_neg_risk =
                                    mkt["negRisk"].as_bool().unwrap_or(false);
                                if let Some(r) = mkt["feeSchedule"]["rate"]
                                    .as_f64()
                                    .filter(|v| v.is_finite() && (0.0..=0.20).contains(v))
                                {
                                    cache.cached_fee_rate = r;
                                }
                                if let Some(rr) = mkt["feeSchedule"]["rebateRate"]
                                    .as_f64()
                                    .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                                {
                                    cache.cached_rebate_rate = rr;
                                }
                                if let (Some(up_tok), Some(dn_tok)) =
                                    (token_ids.get(up_i), token_ids.get(dn_i))
                                {
                                    cache.cached_slug = slug.clone();
                                    cache.cached_cond = cond_id;
                                    cache.cached_up = up_tok.clone();
                                    cache.cached_dn = dn_tok.clone();
                                    if let (Some(up_p), Some(dn_p)) =
                                        (pos_ids.get(up_i), pos_ids.get(dn_i))
                                    {
                                        cache.cached_up_pos = Some(up_p.clone());
                                        cache.cached_dn_pos = Some(dn_p.clone());
                                    }
                                    info!(
                                        "[MULTI] Discovered active window: {} (up_i={}, dn_i={}, fee_rate={:.3}, rebate={:.2}, min_size={:.1}, tick={:.4}, official_ptb={:?})",
                                        cache.cached_slug,
                                        up_i,
                                        dn_i,
                                        cache.cached_fee_rate,
                                        cache.cached_rebate_rate,
                                        cache.cached_min_size,
                                        cache.cached_tick_size,
                                        cache.cached_official_ptb
                                    );
                                }
                            }
                        }
                    }
                }
            }

            if cache.cached_slug != slug || cache.cached_up.is_empty() || cache.cached_dn.is_empty()
            {
                continue;
            }

            if cache.cached_official_ptb.is_none() && (now - cache.last_ptb_poll_ts) >= 5.0 {
                cache.last_ptb_poll_ts = now;
                let gamma_url = format!("https://gamma-api.polymarket.com/events?slug={}", slug);
                if let Ok(resp) = client.get(&gamma_url).send().await {
                    if let Ok(events) = resp.json::<Vec<Value>>().await {
                        if let Some(ptb) = events.first().and_then(extract_official_price_to_beat) {
                            cache.cached_official_ptb = Some(ptb);
                            let mut inner = state.inner.lock().unwrap();
                            if let Some(ea) = inner.extra_assets.get_mut(asset_code) {
                                let (raw_off, eff_off) =
                                    lock_extra_official_strike(ea, &slug, bucket_start, ptb);
                                if raw_off.is_some() {
                                    cache.ptb_ema_recorded_for_slug = slug.clone();
                                }
                                info!(
                                    "[MULTI OFFICIAL STRIKE] {} locked priceToBeat=${:.4} (raw_off={:?}, eff_off={:?})",
                                    slug, ptb, raw_off, eff_off
                                );
                            }
                            drop(inner);
                            state.eval_notify.notify_one();
                        }
                    }
                }
            } else if let Some(ptb) = cache.cached_official_ptb {
                let needs_sync = {
                    let inner = state.inner.lock().unwrap();
                    inner
                        .extra_assets
                        .get(asset_code)
                        .and_then(|ea| ea.active_window.as_ref())
                        .map(|w| w.window_id == slug && w.official_strike_k.is_none())
                        .unwrap_or(false)
                };
                if needs_sync {
                    let mut inner = state.inner.lock().unwrap();
                    if let Some(ea) = inner.extra_assets.get_mut(asset_code) {
                        if cache.ptb_ema_recorded_for_slug == slug {
                            let eff = ea.ema_basis_cex_chainlink.map(|_| ea.effective_chainlink_offset());
                            if let Some(w) = ea.active_window.as_mut().filter(|w| w.window_id == slug) {
                                w.official_strike_k = Some(ptb);
                                w.chainlink_basis_offset = eff;
                            }
                        } else {
                            let (raw_off, _) =
                                lock_extra_official_strike(ea, &slug, bucket_start, ptb);
                            if raw_off.is_some() {
                                cache.ptb_ema_recorded_for_slug = slug.clone();
                            }
                        }
                    }
                }
            }

            let ws_is_fresh = {
                let inner = state.inner.lock().unwrap();
                inner
                    .extra_assets
                    .get(asset_code)
                    .and_then(|ea| ea.active_window.as_ref())
                    .map(|w| {
                        w.window_id == slug && w.ws_last_ts > 0.0 && (now_sec() - w.ws_last_ts) < 2.5
                    })
                    .unwrap_or(false)
            };

            if !ws_is_fresh {
                let up_url = format!(
                    "https://clob.polymarket.com/book?token_id={}",
                    cache.cached_up
                );
                let dn_url = format!(
                    "https://clob.polymarket.com/book?token_id={}",
                    cache.cached_dn
                );
                let (up_res, dn_res) =
                    tokio::join!(client.get(&up_url).send(), client.get(&dn_url).send());

                let mut up_asks_opt = None;
                let mut up_bids_opt = None;
                let mut dn_asks_opt = None;
                let mut dn_bids_opt = None;

                if let Ok(r) = up_res {
                    if r.status().is_success() {
                        if let Ok(b) = r.json::<Value>().await {
                            up_asks_opt = Some(parse_levels(b["asks"].as_array(), true));
                            up_bids_opt = Some(parse_levels(b["bids"].as_array(), false));
                        }
                    }
                }
                if let Ok(r) = dn_res {
                    if r.status().is_success() {
                        if let Ok(b) = r.json::<Value>().await {
                            dn_asks_opt = Some(parse_levels(b["asks"].as_array(), true));
                            dn_bids_opt = Some(parse_levels(b["bids"].as_array(), false));
                        }
                    }
                }

                let got_up = up_asks_opt.is_some();
                let got_dn = dn_asks_opt.is_some();
                if got_up || got_dn {
                    let is_new_incomplete = {
                        let inner = state.inner.lock().unwrap();
                        let is_new = inner
                            .extra_assets
                            .get(asset_code)
                            .and_then(|ea| ea.active_window.as_ref())
                            .map(|w| w.window_id != slug)
                            .unwrap_or(true);
                        is_new && !(got_up && got_dn)
                    };
                    if is_new_incomplete {
                        continue;
                    }

                    let book_ts = now_sec();
                    let mut inner = state.inner.lock().unwrap();
                    let Some(ea) = inner.extra_assets.get_mut(asset_code) else {
                        continue;
                    };
                    let same_win_prev = ea
                        .active_window
                        .as_ref()
                        .filter(|w| w.window_id == slug)
                        .cloned();
                    let is_new = same_win_prev.is_none();
                    if let Some(ref prev) = same_win_prev {
                        if prev.ws_last_ts > 0.0 && (book_ts - prev.ws_last_ts) < 2.5 {
                            continue;
                        }
                    }

                    let prev_official = same_win_prev.as_ref().and_then(|w| w.official_strike_k);
                    let official_strike_k = prev_official.or(cache.cached_official_ptb);
                    let mut chainlink_basis_offset = same_win_prev
                        .as_ref()
                        .and_then(|w| w.chainlink_basis_offset);

                    if let Some(ptb) = official_strike_k {
                        if chainlink_basis_offset.is_none() {
                            if cache.ptb_ema_recorded_for_slug != slug {
                                let (local_tw, local_exact) =
                                    ea.twap60_at_with_exactness(bucket_start);
                                if local_exact {
                                    if let Some(tw) = local_tw {
                                        let raw_off = (tw - ptb).clamp(-250.0, 250.0);
                                        let ema = match ea.ema_basis_cex_chainlink {
                                            Some(prev) => 0.85 * prev + 0.15 * raw_off,
                                            None => raw_off * 0.50,
                                        };
                                        ea.ema_basis_cex_chainlink = Some(ema);
                                        cache.ptb_ema_recorded_for_slug = slug.clone();
                                    }
                                }
                            }
                            let eff_off = ea.effective_chainlink_offset();
                            chainlink_basis_offset = ea.ema_basis_cex_chainlink.map(|_| eff_off);
                        }
                    }

                    let (strike_k, strike_k_is_exact) = if let Some(prev) = &same_win_prev {
                        if prev.strike_k.is_some() {
                            (prev.strike_k, prev.strike_k_is_exact)
                        } else {
                            let (tw, exact) = ea.twap60_at_with_exactness(bucket_start);
                            if tw.is_some() {
                                (tw, exact)
                            } else if ea.last_spot_mid > 0.0 {
                                (Some(ea.last_spot_mid), false)
                            } else {
                                (None, false)
                            }
                        }
                    } else {
                        let (tw, exact) = ea.twap60_at_with_exactness(bucket_start);
                        if tw.is_some() {
                            (tw, exact)
                        } else if ea.last_spot_mid > 0.0 {
                            (Some(ea.last_spot_mid), false)
                        } else {
                            (None, false)
                        }
                    };

                    let prev_ref = same_win_prev.as_ref();
                    let last_book_ts = if got_up && got_dn {
                        book_ts
                    } else {
                        prev_ref.map(|w| w.last_book_ts).unwrap_or(0.0)
                    };
                    let existing_ws_ts = prev_ref.map(|w| w.ws_last_ts).unwrap_or(0.0);

                    let mut win = ActiveWindow {
                        window_id: slug.clone(),
                        condition_id: cache.cached_cond.clone(),
                        up_token_id: cache.cached_up.clone(),
                        down_token_id: cache.cached_dn.clone(),
                        up_position_id: cache.cached_up_pos.clone(),
                        down_position_id: cache.cached_dn_pos.clone(),
                        order_min_size: cache.cached_min_size,
                        tick_size: cache.cached_tick_size,
                        neg_risk: cache.cached_neg_risk,
                        open_ts: bucket_start as f64,
                        close_ts: (bucket_start + 300) as f64,
                        taker_fee_rate: cache.cached_fee_rate,
                        maker_rebate_rate: cache.cached_rebate_rate,
                        strike_k,
                        strike_k_is_exact,
                        official_strike_k,
                        chainlink_basis_offset,
                        up_asks: up_asks_opt.unwrap_or_else(|| {
                            prev_ref.map(|w| w.up_asks.clone()).unwrap_or_default()
                        }),
                        up_bids: up_bids_opt.unwrap_or_else(|| {
                            prev_ref.map(|w| w.up_bids.clone()).unwrap_or_default()
                        }),
                        down_asks: dn_asks_opt.unwrap_or_else(|| {
                            prev_ref.map(|w| w.down_asks.clone()).unwrap_or_default()
                        }),
                        down_bids: dn_bids_opt.unwrap_or_else(|| {
                            prev_ref.map(|w| w.down_bids.clone()).unwrap_or_default()
                        }),
                        up_ask_hist: prev_ref
                            .map(|w| w.up_ask_hist.clone())
                            .unwrap_or_default(),
                        down_ask_hist: prev_ref
                            .map(|w| w.down_ask_hist.clone())
                            .unwrap_or_default(),
                        last_book_ts,
                        ws_last_ts: existing_ws_ts,
                        book_source: "REST".to_string(),
                    };
                    if got_up && got_dn {
                        win.record_best_asks(book_ts);
                    }
                    let db_row = (
                        win.window_id.clone(),
                        win.condition_id.clone(),
                        win.up_token_id.clone(),
                        win.down_token_id.clone(),
                        win.open_ts,
                        win.close_ts,
                        win.strike_k,
                        if win.strike_k_is_exact { 1i64 } else { 0i64 },
                    );
                    ea.active_window = Some(win);
                    let _ = inner.db.execute(
                        r#"
                        INSERT INTO market_windows (
                            window_id, condition_id, up_token_id, down_token_id,
                            open_ts, close_ts, strike_k, status, updated_at
                        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'ACTIVE', ?8)
                        ON CONFLICT(window_id) DO UPDATE SET
                            strike_k = CASE
                                WHEN market_windows.strike_k IS NULL OR ?9 = 1
                                THEN COALESCE(excluded.strike_k, market_windows.strike_k)
                                ELSE market_windows.strike_k
                            END,
                            updated_at = excluded.updated_at
                        "#,
                        rusqlite::params![
                            db_row.0,
                            db_row.1,
                            db_row.2,
                            db_row.3,
                            db_row.4,
                            db_row.5,
                            db_row.6,
                            book_ts,
                            db_row.7
                        ],
                    );
                    drop(inner);
                    if is_new {
                        any_new_window = true;
                    }
                    state.eval_notify.notify_one();
                }
            }
        }

        if any_new_window {
            state.extra_window_notify.notify_waiters();
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

struct ExtraWsSlot {
    asset_code: String,
    win_id: String,
    up_id: String,
    dn_id: String,
    up_book: TickBookSide,
    dn_book: TickBookSide,
    up_seen: bool,
    dn_seen: bool,
}

/// Single combined read-only Polymarket CLOB market WebSocket consumer for all `extra_market_assets`.
/// Follows 5m window rollovers immediately via `extra_window_notify` and falls back to REST if stalled.
pub async fn run_extra_polymarket_ws(state: AppState) {
    if state.cfg.extra_market_assets.is_empty() {
        return;
    }
    let url = "wss://ws-subscriptions-clob.polymarket.com/ws/market";

    loop {
        let targets: Vec<(String, String, String, String)> = {
            let inner = state.inner.lock().unwrap();
            state
                .cfg
                .extra_market_assets
                .iter()
                .filter_map(|a| {
                    let w = inner.extra_assets.get(a)?.active_window.as_ref()?;
                    if w.up_token_id.is_empty() || w.down_token_id.is_empty() {
                        return None;
                    }
                    Some((
                        a.clone(),
                        w.window_id.clone(),
                        w.up_token_id.clone(),
                        w.down_token_id.clone(),
                    ))
                })
                .collect()
        };

        if targets.is_empty() {
            tokio::time::sleep(Duration::from_millis(500)).await;
            continue;
        }

        let mut asset_ids: Vec<String> = Vec::with_capacity(targets.len() * 2);
        let mut labels: Vec<String> = Vec::with_capacity(targets.len());
        for (_, win_id, up_id, dn_id) in &targets {
            asset_ids.push(up_id.clone());
            asset_ids.push(dn_id.clone());
            labels.push(win_id.clone());
        }
        let label_str = labels.join(", ");

        info!(
            "[MULTI] Connecting read-only Polymarket CLOB WS (TCP_NODELAY) for [{}]",
            label_str
        );
        let conn_res = tokio::time::timeout(
            Duration::from_secs(10),
            connect_async_with_config(url, None, true),
        )
        .await;
        match conn_res {
            Ok(Ok((mut ws, _))) => {
                let sub = serde_json::json!({
                    "assets_ids": asset_ids,
                    "type": "market"
                });
                let sub_res = tokio::time::timeout(
                    Duration::from_secs(5),
                    ws.send(Message::Text(sub.to_string())),
                )
                .await;
                if !matches!(sub_res, Ok(Ok(()))) {
                    warn!("[MULTI] Polymarket WS subscribe error/timeout: {:?}", sub_res);
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    continue;
                }

                let mut slots: Vec<ExtraWsSlot> = targets
                    .into_iter()
                    .map(|(asset_code, win_id, up_id, dn_id)| ExtraWsSlot {
                        asset_code,
                        win_id,
                        up_id,
                        dn_id,
                        up_book: TickBookSide::default(),
                        dn_book: TickBookSide::default(),
                        up_seen: false,
                        dn_seen: false,
                    })
                    .collect();

                // Register rollover waiter BEFORE checking active windows so no notification is lost
                let notified = state.extra_window_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();

                let check_needs_resub = |state: &AppState, slots: &[ExtraWsSlot]| -> bool {
                    let inner = state.inner.lock().unwrap();
                    let active_ready = state
                        .cfg
                        .extra_market_assets
                        .iter()
                        .filter(|a| {
                            inner
                                .extra_assets
                                .get(*a)
                                .and_then(|ea| ea.active_window.as_ref())
                                .map(|w| !w.up_token_id.is_empty() && !w.down_token_id.is_empty())
                                .unwrap_or(false)
                        })
                        .count();
                    active_ready != slots.len()
                        || slots.iter().any(|s| {
                            inner
                                .extra_assets
                                .get(&s.asset_code)
                                .and_then(|ea| ea.active_window.as_ref())
                                .map(|w| w.window_id != s.win_id)
                                .unwrap_or(true)
                        })
                };

                if check_needs_resub(&state, &slots) {
                    info!("[MULTI] Extra asset set changed during WS handshake; reconnecting with full list");
                    continue;
                }

                let mut ping_iv = tokio::time::interval(Duration::from_secs(10));
                ping_iv.tick().await;
                let mut last_frame_inst = std::time::Instant::now();
                let mut last_data_inst = std::time::Instant::now();

                loop {
                    tokio::select! {
                        _ = ping_iv.tick() => {
                            if check_needs_resub(&state, &slots) {
                                info!("[MULTI] Polymarket WS rotating subscriptions on ping check");
                                break;
                            }
                            if last_frame_inst.elapsed() >= Duration::from_secs(25) {
                                warn!("[MULTI] Polymarket WS silent >=25s on [{}]; reconnecting", label_str);
                                break;
                            }
                            if last_data_inst.elapsed() >= Duration::from_secs(45) {
                                warn!("[MULTI] Polymarket WS no market data >=45s on [{}] (PONG-only); reconnecting", label_str);
                                break;
                            }
                            let ping_res = tokio::time::timeout(
                                Duration::from_secs(5),
                                ws.send(Message::Text("PING".to_string())),
                            ).await;
                            if !matches!(ping_res, Ok(Ok(()))) {
                                warn!("[MULTI] Polymarket WS PING failed/timeout: {:?}", ping_res);
                                break;
                            }
                        }
                        _ = notified.as_mut() => {
                            notified.set(state.extra_window_notify.notified());
                            notified.as_mut().enable();
                            if check_needs_resub(&state, &slots) {
                                info!("[MULTI] Polymarket WS rotating subscriptions on rollover");
                                break;
                            }
                        }
                        maybe_msg = ws.next() => {
                            let Some(msg) = maybe_msg else { break };
                            last_frame_inst = std::time::Instant::now();
                            match msg {
                                Ok(Message::Text(txt)) => {
                                    if txt == "PONG" || txt.is_empty() {
                                        continue;
                                    }
                                    last_data_inst = std::time::Instant::now();
                                    let Ok(val) = serde_json::from_str::<Value>(&txt) else {
                                        continue;
                                    };
                                    let events: Vec<&Value> = if let Some(arr) = val.as_array() {
                                        arr.iter().collect()
                                    } else {
                                        vec![&val]
                                    };

                                    let mut any_gap = false;
                                    let mut any_upd = false;
                                    let mut slot_updates: Vec<(usize, bool, bool)> = Vec::new();
                                    for (idx, slot) in slots.iter_mut().enumerate() {
                                        let mut uu = false;
                                        let mut du = false;
                                        for ev in &events {
                                            let (u, d, g) = process_clob_event_sides(
                                                ev,
                                                &slot.up_id,
                                                &slot.dn_id,
                                                &mut slot.up_book,
                                                &mut slot.dn_book,
                                            );
                                            uu |= u;
                                            du |= d;
                                            any_gap |= g;
                                        }
                                        slot.up_seen |= uu;
                                        slot.dn_seen |= du;
                                        if uu || du {
                                            any_upd = true;
                                            slot_updates.push((idx, uu, du));
                                        }
                                    }

                                    if any_gap {
                                        warn!("[MULTI] Polymarket WS seq gap detected; reconnecting for snapshot");
                                        let mut inner = state.inner.lock().unwrap();
                                        for slot in &slots {
                                            if let Some(ea) = inner.extra_assets.get_mut(&slot.asset_code) {
                                                if let Some(w) = ea.active_window.as_mut() {
                                                    if w.window_id == slot.win_id {
                                                        w.ws_last_ts = 0.0;
                                                    }
                                                }
                                            }
                                        }
                                        break;
                                    }

                                    if any_upd {
                                        let recv = now_sec();
                                        let mut window_changed = false;
                                        {
                                            let mut inner = state.inner.lock().unwrap();
                                            for (idx, uu, du) in slot_updates {
                                                let slot = &slots[idx];
                                                if let Some(ea) = inner.extra_assets.get_mut(&slot.asset_code) {
                                                    if let Some(w) = ea.active_window.as_mut() {
                                                        if w.window_id == slot.win_id {
                                                            if uu {
                                                                w.up_asks = slot.up_book.top_asks(25);
                                                                w.up_bids = slot.up_book.top_bids(25);
                                                            }
                                                            if du {
                                                                w.down_asks = slot.dn_book.top_asks(25);
                                                                w.down_bids = slot.dn_book.top_bids(25);
                                                            }
                                                            if slot.up_seen && slot.dn_seen {
                                                                w.last_book_ts = recv;
                                                                w.ws_last_ts = recv;
                                                                w.book_source = "WS".to_string();
                                                            }
                                                            w.record_best_asks(recv);
                                                        } else {
                                                            window_changed = true;
                                                        }
                                                    } else {
                                                        window_changed = true;
                                                    }
                                                }
                                            }
                                        }
                                        if window_changed {
                                            info!("[MULTI] Polymarket WS detected window rollover; reconnecting");
                                            break;
                                        }
                                        state.eval_notify.notify_one();
                                    }
                                }
                                Ok(Message::Ping(p)) => {
                                    if !matches!(
                                        tokio::time::timeout(
                                            Duration::from_secs(5),
                                            ws.send(Message::Pong(p)),
                                        )
                                        .await,
                                        Ok(Ok(()))
                                    ) {
                                        warn!("[MULTI] Polymarket WS Pong send failed; reconnecting");
                                        break;
                                    }
                                }
                                Ok(Message::Close(_)) => {
                                    warn!("[MULTI] Polymarket WS closed by server; reconnecting");
                                    break;
                                }
                                Err(e) => {
                                    warn!("[MULTI] Polymarket WS read error: {}", e);
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            Ok(Err(e)) => {
                warn!("[MULTI] Polymarket WS connect failed: {}", e);
            }
            Err(_) => {
                warn!("[MULTI] Polymarket WS connect timed out (10s)");
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_binance_book_ticker_routes_assets_and_quotes_cleanly() {
        let btc_usdt = r#"{"stream":"btcusdt@bookTicker","data":{"s":"BTCUSDT","b":"49500.00","a":"49500.10","E":1798809000123}}"#;
        let (a, is_usdc, bid, ask, ts) =
            parse_multi_binance_book_ticker(btc_usdt).expect("valid btcusdt");
        assert_eq!(a, "btc");
        assert!(!is_usdc);
        assert!((bid - 49500.0).abs() < 1e-9);
        assert!((ask - 49500.1).abs() < 1e-9);
        assert!((ts.unwrap() - 1798809000.123).abs() < 1e-6);

        let sol_usdc = r#"{"stream":"solusdc@bookTicker","data":{"s":"SOLUSDC","b":"60.85","a":"60.86"}}"#;
        let (a2, is_usdc2, bid2, ask2, ts2) =
            parse_multi_binance_book_ticker(sol_usdc).expect("valid solusdc");
        assert_eq!(a2, "sol");
        assert!(is_usdc2);
        assert!((bid2 - 60.85).abs() < 1e-9);
        assert!((ask2 - 60.86).abs() < 1e-9);
        assert!(ts2.is_none());

        let xrp_usdt = r#"{"stream":"xrpusdt@bookTicker","data":{"s":"XRPUSDT","b":"0.7178","a":"0.7179"}}"#;
        let (a3, is_usdc3, bid3, ask3, ts3) =
            parse_multi_binance_book_ticker(xrp_usdt).expect("valid xrpusdt");
        assert_eq!(a3, "xrp");
        assert!(!is_usdc3);
        assert!((bid3 - 0.7178).abs() < 1e-9);
        assert!((ask3 - 0.7179).abs() < 1e-9);
        assert!(ts3.is_none());

        // Unsupported asset or inverted book fails closed
        assert!(parse_multi_binance_book_ticker(
            r#"{"stream":"dogeusdt@bookTicker","data":{"b":"0.10","a":"0.11"}}"#
        )
        .is_none());
        assert!(parse_multi_binance_book_ticker(
            r#"{"stream":"btcusdt@bookTicker","data":{"b":"50000.00","a":"49999.00"}}"#
        )
        .is_none());
    }
}
