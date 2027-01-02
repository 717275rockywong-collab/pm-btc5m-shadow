use crate::db;
use crate::simulator::BookLevel;
use crate::state::{ActiveWindow, AppState, CexQuote, InnerState};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::io::{BufWriter, Write};
use std::time::Duration;
use tokio_tungstenite::{connect_async_with_config, tungstenite::Message};
use tracing::{info, warn};

fn now_sec() -> f64 {
    chrono::Utc::now().timestamp_millis() as f64 / 1000.0
}

/// Basis-neutral BTC/USD composite spot update while caller holds `InnerState` lock.
/// Uses a 50/50 Binance BTCUSDT + BTCUSDC index with a slow 1Hz USDT-USDC basis EMA
/// (tau ~33 min) so neither single-pair stablecoin peg shifts nor Coinbase BTC-USD
/// premium swings ($8-$9 in 5m on 541400/577700) contaminate `spot - strike_k`.
/// Verified over 93 real Polymarket Chainlink TWAP60 settlements: RMSE=$1.22, max=$3.55.
fn update_spot_composite_locked(inner: &mut InnerState, ts: f64) {
    let sec = ts.floor() as i64;

    // Keep BN-CB basis EMA updated for telemetry / Coinbase fallback when both fresh
    if let (Some(b), Some(c)) = (&inner.binance, &inner.coinbase) {
        if (ts - b.recv_ts) < 0.8
            && (ts - c.recv_ts) < 0.8
            && b.mid.is_finite()
            && c.mid.is_finite()
            && b.mid > 0.0
            && c.mid > 0.0
        {
            let inst_basis = b.mid - c.mid;
            inner.last_inst_basis = Some(inst_basis);
            let next = match inner.ema_basis_bn_cb {
                Some(prev) => 0.98 * prev + 0.02 * inst_basis,
                None => inst_basis,
            };
            inner.ema_basis_bn_cb = Some(next);
        }
    }

    // Update slow 1Hz USDT-USDC basis EMA (alpha=0.0005/s -> ~23m half-life) so static
    // level offset cancels cleanly while 5m delta equals exact 0.5*dUSDT + 0.5*dUSDC.
    if let (Some(bt), Some(bc)) = (&inner.binance, &inner.binance_usdc) {
        if (ts - bt.recv_ts) < 1.5
            && (ts - bc.recv_ts) < 1.5
            && bt.mid.is_finite()
            && bc.mid.is_finite()
            && bt.mid > 0.0
            && bc.mid > 0.0
        {
            let inst = bt.mid - bc.mid;
            inner.last_inst_basis_usdt_usdc = Some(inst);
            if inner.last_usdt_usdc_basis_sec.map(|s| sec > s).unwrap_or(true) {
                let next = match inner.ema_basis_usdt_usdc {
                    Some(prev) => 0.9995 * prev + 0.0005 * inst,
                    None => inst,
                };
                inner.ema_basis_usdt_usdc = Some(next);
                inner.last_usdt_usdc_basis_sec = Some(sec);
            }
        }
    }

    let bt_fresh = inner
        .binance
        .as_ref()
        .filter(|q| (ts - q.recv_ts) < 2.5 && q.mid.is_finite() && q.mid > 0.0);
    let bc_fresh = inner
        .binance_usdc
        .as_ref()
        .filter(|q| (ts - q.recv_ts) < 2.5 && q.mid.is_finite() && q.mid > 0.0);
    let cb_fresh = inner
        .coinbase
        .as_ref()
        .filter(|q| (ts - q.recv_ts) < 2.5 && q.mid.is_finite() && q.mid > 0.0);

    let (mid, spread) = match (bt_fresh, bc_fresh) {
        (Some(bt), Some(bc)) => {
            let slow_b = inner.ema_basis_usdt_usdc.unwrap_or(bt.mid - bc.mid);
            let bt_norm = bt.mid - slow_b;
            (0.50 * bt_norm + 0.50 * bc.mid, 0.50 * bt.spread + 0.50 * bc.spread)
        }
        (Some(bt), None) => {
            let basis = inner.ema_basis_usdt_usdc.unwrap_or(0.0);
            (bt.mid - basis, bt.spread)
        }
        (None, Some(bc)) => (bc.mid, bc.spread),
        (None, None) => match cb_fresh {
            Some(c) => (c.mid, c.spread),
            None => return,
        },
    };

    if !mid.is_finite() || mid <= 0.0 || !spread.is_finite() {
        return;
    }

    inner.last_spot_mid = mid;
    inner.last_spot_spread = spread.max(0.0);
    inner.record_price_1s(sec, mid);
    inner.vol_tracker.update_1s(mid, sec);
}

/// Seeds volatility regimes & recent 1m TWAP60 fallback from Coinbase BTC-USD public candles.
pub async fn seed_candles_from_coinbase(state: AppState) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .tcp_nodelay(true)
        .user_agent("pm-btc5m-shadow/0.5")
        .build()
        .expect("reqwest client");

    let product = state.cfg.coinbase_product();
    let url = format!(
        "https://api.exchange.coinbase.com/products/{}/candles?granularity=60",
        product
    );
    match client.get(&url).send().await {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(rows) = resp.json::<Vec<Vec<f64>>>().await {
                // Coinbase returns [time, low, high, open, close, volume] newest first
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
                inner.vol_tracker.seed_from_1m_closes(&closes);
                for (t, avg, _) in parsed {
                    inner.candle_twap_fallback.insert(t, avg);
                }
                while inner.candle_twap_fallback.len() > 240 {
                    if let Some(&k) = inner.candle_twap_fallback.keys().next() {
                        inner.candle_twap_fallback.remove(&k);
                    }
                }
                info!(
                    "Seeded {} Coinbase 1m {} candles | sigma={:.6} ({}) | vol_q={:.2}",
                    closes.len(),
                    product,
                    inner
                        .vol_tracker
                        .pricing_sigma_for_mode(&state.cfg.vol_model, state.cfg.har_rv_floor),
                    state.cfg.vol_model,
                    inner.vol_tracker.current_quantile()
                );
            }
        }
        Ok(resp) => {
            warn!("Coinbase candle seed HTTP {}", resp.status());
        }
        Err(e) => {
            warn!("Coinbase candle seed failed: {}", e);
        }
    }
}

/// Parses either a Binance combined-stream bookTicker frame (`{"stream":"ethusdc@bookTicker","data":{...}}`)
/// or a single-stream bookTicker frame (`{"b":...,"a":...}`).
/// Returns `(is_usdc, bid, ask, exchange_ts_sec)`.
fn parse_binance_book_ticker(txt: &str) -> Option<(bool, f64, f64, Option<f64>)> {
    let v = serde_json::from_str::<Value>(txt).ok()?;
    let (is_usdc, payload) = if let Some(stream) = v["stream"].as_str() {
        (stream.to_ascii_lowercase().contains("usdc@"), &v["data"])
    } else {
        let sym = v["s"].as_str().unwrap_or("");
        (sym.to_ascii_uppercase().ends_with("USDC"), &v)
    };
    let bid = payload["b"].as_str().and_then(|s| s.parse::<f64>().ok())?;
    let ask = payload["a"].as_str().and_then(|s| s.parse::<f64>().ok())?;
    if !bid.is_finite() || !ask.is_finite() || bid <= 0.0 || ask < bid {
        return None;
    }
    let exchange_ts = payload["E"]
        .as_f64()
        .filter(|&e| e.is_finite() && e > 0.0)
        .map(|e| e / 1000.0);
    Some((is_usdc, bid, ask, exchange_ts))
}

/// Read-only Binance combined USDT + USDC bookTicker WebSocket feed for configured `MARKET_ASSET`
/// (TCP_NODELAY + read timeout + single-lock update).
pub async fn run_binance_feed(state: AppState) {
    let streams = state.cfg.binance_streams();
    let asset = state.cfg.asset_upper();
    let url = format!("wss://data-stream.binance.vision/stream?streams={}", streams);
    loop {
        info!(
            "Connecting read-only Binance combined WS ({}USDT+{}USDC, TCP_NODELAY): {}",
            asset, asset, url
        );
        let conn_res = tokio::time::timeout(
            Duration::from_secs(10),
            connect_async_with_config(&url, None, true),
        )
        .await;
        match conn_res {
            Ok(Ok((mut ws, _))) => {
                info!("Binance combined WS ({}USDT+{}USDC) connected", asset, asset);
                loop {
                    let next_msg = tokio::time::timeout(Duration::from_secs(15), ws.next()).await;
                    let msg = match next_msg {
                        Ok(Some(m)) => m,
                        Ok(None) => break,
                        Err(_) => {
                            warn!("Binance WS read timeout (15s); reconnecting");
                            break;
                        }
                    };
                    match msg {
                        Ok(Message::Text(txt)) => {
                            if let Some((is_usdc, b, a, exchange_ts)) = parse_binance_book_ticker(&txt) {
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
                                    if is_usdc {
                                        inner.binance_usdc = Some(quote);
                                    } else {
                                        inner.binance = Some(quote);
                                    }
                                    update_spot_composite_locked(&mut inner, recv);
                                }
                                state.eval_notify.notify_one();
                            }
                        }
                        Ok(Message::Ping(p)) => {
                            if !matches!(
                                tokio::time::timeout(Duration::from_secs(5), ws.send(Message::Pong(p))).await,
                                Ok(Ok(()))
                            ) {
                                warn!("Binance WS Pong send failed; reconnecting");
                                break;
                            }
                        }
                        Ok(Message::Close(_)) => {
                            warn!("Binance WS closed by server; reconnecting");
                            break;
                        }
                        Err(e) => {
                            warn!("Binance WS read error: {}", e);
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Ok(Err(e)) => {
                warn!("Binance WS connect failed: {}", e);
            }
            Err(_) => {
                warn!("Binance WS connect timed out (10s)");
            }
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

/// Read-only Binance Futures Perp combined bookTicker WS feed (`ETHUSDT` + `BTCUSDT` + any extra assets).
/// Empirically leads Spot & Polymarket CLOB by 1-3s (5-6x tick frequency). Used strictly as a
/// leading adverse-selection entry block and fast Maker cancel trigger — never alters feed_health.
pub async fn run_binance_perp_feed(state: AppState) {
    let primary_asset = state.cfg.market_asset.clone();
    let mut stream_list: Vec<&'static str> = Vec::new();
    stream_list.push(state.cfg.asset_profile().perp_stream);
    if !stream_list.contains(&"btcusdt@bookTicker") {
        stream_list.push("btcusdt@bookTicker");
    }
    for ea in &state.cfg.extra_market_assets {
        if let Some(prof) = crate::config::asset_profile(ea) {
            if !stream_list.contains(&prof.perp_stream) {
                stream_list.push(prof.perp_stream);
            }
        }
    }
    let streams = stream_list.join("/");
    let url = format!("wss://fstream.binance.com/stream?streams={}", streams);
    loop {
        info!("Connecting read-only Binance Futures Perp WS (TCP_NODELAY): {}", url);
        let conn_res = tokio::time::timeout(
            Duration::from_secs(10),
            connect_async_with_config(&url, None, true),
        )
        .await;
        match conn_res {
            Ok(Ok((mut ws, _))) => {
                info!("Binance Futures Perp WS connected ({})", streams);
                loop {
                    let next_msg = tokio::time::timeout(Duration::from_secs(15), ws.next()).await;
                    let msg = match next_msg {
                        Ok(Some(m)) => m,
                        Ok(None) => break,
                        Err(_) => {
                            warn!("Binance Futures Perp WS read timeout (15s); reconnecting");
                            break;
                        }
                    };
                    match msg {
                        Ok(Message::Text(txt)) => {
                            if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                                let (stream_s, data) = if let Some(st) = v["stream"].as_str() {
                                    (st, &v["data"])
                                } else {
                                    (v["s"].as_str().unwrap_or(""), &v)
                                };
                                let s_low = stream_s.to_ascii_lowercase();
                                let tick_asset = if s_low.starts_with("btc") {
                                    "btc"
                                } else if s_low.starts_with("eth") {
                                    "eth"
                                } else if s_low.starts_with("sol") {
                                    "sol"
                                } else if s_low.starts_with("xrp") {
                                    "xrp"
                                } else {
                                    ""
                                };
                                let bid = data["b"].as_str().and_then(|s| s.parse::<f64>().ok());
                                let ask = data["a"].as_str().and_then(|s| s.parse::<f64>().ok());
                                if !tick_asset.is_empty() {
                                    if let (Some(b), Some(a)) = (bid, ask) {
                                        if b.is_finite() && a.is_finite() && b > 0.0 && a >= b {
                                            let recv = now_sec();
                                            let mid = (b + a) * 0.5;
                                            let wake = {
                                                let mut inner = state.inner.lock().unwrap();
                                                if tick_asset == primary_asset {
                                                    inner.record_perp_tick(false, recv, mid);
                                                }
                                                if tick_asset == "btc" {
                                                    inner.record_perp_tick(true, recv, mid);
                                                }
                                                if let Some(ea) = inner.extra_assets.get_mut(tick_asset) {
                                                    ea.record_perp_tick(recv, mid);
                                                }
                                                if state.cfg.maker_enabled {
                                                    let ea_wake = inner
                                                        .extra_assets
                                                        .get(tick_asset)
                                                        .map(|ea| {
                                                            ea.perp_adverse_move_bps("UP", recv, 0.45) >= 0.25
                                                                || ea.perp_adverse_move_bps("DOWN", recv, 0.45) >= 0.25
                                                        })
                                                        .unwrap_or(false);
                                                    let (u_a, u_b) = inner.perp_adverse_move_bps("UP", recv, 0.45);
                                                    let (d_a, d_b) = inner.perp_adverse_move_bps("DOWN", recv, 0.45);
                                                    ea_wake || u_a >= 0.25 || d_a >= 0.25 || u_b >= 0.22 || d_b >= 0.22
                                                } else {
                                                    false
                                                }
                                            };
                                            if wake {
                                                state.eval_notify.notify_one();
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        Ok(Message::Ping(p)) => {
                            if !matches!(
                                tokio::time::timeout(Duration::from_secs(5), ws.send(Message::Pong(p))).await,
                                Ok(Ok(()))
                            ) {
                                warn!("Binance Futures Perp WS Pong send failed; reconnecting");
                                break;
                            }
                        }
                        Ok(Message::Close(_)) => {
                            warn!("Binance Futures Perp WS closed by server; reconnecting");
                            break;
                        }
                        Err(e) => {
                            warn!("Binance Futures Perp WS read error: {}", e);
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Ok(Err(e)) => {
                warn!("Binance Futures Perp WS connect failed: {}", e);
            }
            Err(_) => {
                warn!("Binance Futures Perp WS connect timed out (10s)");
            }
        }
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}

/// Read-only Coinbase ticker + heartbeat WebSocket feed (TCP_NODELAY + read timeout + bounded heartbeat).
pub async fn run_coinbase_feed(state: AppState) {
    let product = state.cfg.coinbase_product();
    let url = "wss://ws-feed.exchange.coinbase.com";
    loop {
        info!("Connecting read-only Coinbase WS (TCP_NODELAY): {}", url);
        let conn_res = tokio::time::timeout(
            Duration::from_secs(10),
            connect_async_with_config(url, None, true),
        )
        .await;
        match conn_res {
            Ok(Ok((mut ws, _))) => {
                let sub = serde_json::json!({
                    "type": "subscribe",
                    "product_ids": [product],
                    "channels": ["ticker", "heartbeat"]
                });
                let sub_res = tokio::time::timeout(
                    Duration::from_secs(5),
                    ws.send(Message::Text(sub.to_string())),
                )
                .await;
                if !matches!(sub_res, Ok(Ok(()))) {
                    warn!("Coinbase subscribe error/timeout: {:?}", sub_res);
                } else {
                    info!("Coinbase WS connected & subscribed {} (ticker+heartbeat)", product);
                    loop {
                        let next_msg = tokio::time::timeout(Duration::from_secs(15), ws.next()).await;
                        let msg = match next_msg {
                            Ok(Some(m)) => m,
                            Ok(None) => break,
                            Err(_) => {
                                warn!("Coinbase WS read timeout (15s); reconnecting");
                                break;
                            }
                        };
                        match msg {
                            Ok(Message::Text(txt)) => {
                                if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                                    match v["type"].as_str() {
                                        Some("ticker") => {
                                            let bid = v["best_bid"]
                                                .as_str()
                                                .and_then(|s| s.parse::<f64>().ok());
                                            let ask = v["best_ask"]
                                                .as_str()
                                                .and_then(|s| s.parse::<f64>().ok());
                                            if let (Some(b), Some(a)) = (bid, ask) {
                                                if b.is_finite() && a.is_finite() && b > 0.0 && a >= b {
                                                    let recv = now_sec();
                                                    let exchange_ts = v["time"]
                                                        .as_str()
                                                        .and_then(|t| chrono::DateTime::parse_from_rfc3339(t).ok())
                                                        .map(|dt| dt.timestamp_millis() as f64 / 1000.0);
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
                                                        inner.coinbase = Some(quote);
                                                        update_spot_composite_locked(&mut inner, recv);
                                                    }
                                                    state.eval_notify.notify_one();
                                                }
                                            }
                                        }
                                        Some("heartbeat") => {
                                            // Refresh alive_ts (not recv_ts) so heartbeats bridge brief calm
                                            // intervals (capped at 60s in feed_health) without masking frozen tickers
                                            let recv = now_sec();
                                            let mut inner = state.inner.lock().unwrap();
                                            if let Some(q) = inner.coinbase.as_mut() {
                                                q.alive_ts = recv;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            Ok(Message::Ping(p)) => {
                                if !matches!(
                                    tokio::time::timeout(Duration::from_secs(5), ws.send(Message::Pong(p))).await,
                                    Ok(Ok(()))
                                ) {
                                    warn!("Coinbase WS Pong send failed; reconnecting");
                                    break;
                                }
                            }
                            Ok(Message::Close(_)) => {
                                warn!("Coinbase WS closed by server; reconnecting");
                                break;
                            }
                            Err(e) => {
                                warn!("Coinbase WS read error: {}", e);
                                break;
                            }
                            _ => {}
                        }
                    }
                }
            }
            Ok(Err(e)) => {
                warn!("Coinbase WS connect failed: {}", e);
            }
            Err(_) => {
                warn!("Coinbase WS connect timed out (10s)");
            }
        }
        tokio::time::sleep(Duration::from_secs(2)).await;
    }
}

pub(crate) fn parse_levels(arr: Option<&Vec<Value>>, sort_asc: bool) -> Vec<BookLevel> {
    let mut out = Vec::new();
    if let Some(items) = arr {
        for item in items {
            let p = item["price"].as_str().and_then(|s| s.parse::<f64>().ok());
            let s = item["size"].as_str().and_then(|s| s.parse::<f64>().ok());
            if let (Some(price), Some(size)) = (p, s) {
                if price.is_finite() && size.is_finite() && price > 0.0 && price < 1.0 && size > 0.0 {
                    out.push(BookLevel { price, size });
                }
            }
        }
    }
    if sort_asc {
        out.sort_by(|a, b| a.price.partial_cmp(&b.price).unwrap_or(std::cmp::Ordering::Equal));
    } else {
        out.sort_by(|a, b| b.price.partial_cmp(&a.price).unwrap_or(std::cmp::Ordering::Equal));
    }
    out.truncate(25);
    out
}

pub(crate) fn extract_official_price_to_beat(ev: &Value) -> Option<f64> {
    let v = &ev["eventMetadata"]["priceToBeat"];
    let parsed = v
        .as_f64()
        .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()));
    parsed.filter(|&p| p.is_finite() && p > 0.0)
}

fn lock_official_strike_locked(
    inner: &mut InnerState,
    slug: &str,
    bucket_start: i64,
    ptb: f64,
    now_ts: f64,
) -> (Option<f64>, Option<f64>) {
    let (local_tw, local_exact) = inner.twap60_at_with_exactness(bucket_start);
    let raw_off_opt = if local_exact {
        local_tw.map(|tw| {
            let raw_off = (tw - ptb).clamp(-250.0, 250.0);
            let ema = match inner.ema_basis_cex_chainlink {
                Some(prev) => 0.85 * prev + 0.15 * raw_off,
                None => raw_off * 0.50,
            };
            inner.ema_basis_cex_chainlink = Some(ema);
            raw_off
        })
    } else {
        None
    };

    // Never subtract noisy single-window raw_off (lag-5m corr=0.38 < 0.5); apply deadbanded slow EMA only
    let eff_offset = inner.effective_chainlink_offset();
    let stored_offset = inner.ema_basis_cex_chainlink.map(|_| eff_offset);

    if let Some(w) = inner.active_window.as_mut() {
        if w.window_id == slug {
            // Keep w.strike_k strictly in local CEX coordinate space (same as spot) to prevent
            // cross-coordinate CB-vs-Chainlink directional bias; record official PTB as telemetry only.
            w.official_strike_k = Some(ptb);
            w.chainlink_basis_offset = stored_offset;
        }
    }
    let _ = now_ts;
    (raw_off_opt, stored_offset)
}

pub(crate) fn parse_string_list_field(v: &Value) -> Vec<String> {
    if let Some(arr) = v.as_array() {
        return arr
            .iter()
            .filter_map(|x| {
                x.as_str()
                    .map(|s| s.to_string())
                    .or_else(|| x.as_u64().map(|n| n.to_string()))
            })
            .collect();
    }
    if let Some(s) = v.as_str() {
        return serde_json::from_str::<Vec<String>>(s).unwrap_or_default();
    }
    Vec::new()
}

pub(crate) fn parse_f64_field(v: &Value) -> Option<f64> {
    v.as_f64()
        .or_else(|| v.as_str().and_then(|s| s.trim().parse::<f64>().ok()))
}

/// Resolves `(up_idx, down_idx)` from Gamma `outcomes` so reversed outcome orderings never swap UP/DOWN tokens.
pub(crate) fn resolve_up_down_indices(mkt: &Value) -> (usize, usize) {
    let outcomes = parse_string_list_field(&mkt["outcomes"]);
    let mut up_idx: Option<usize> = None;
    let mut dn_idx: Option<usize> = None;
    for (i, lbl) in outcomes.iter().enumerate() {
        let u = lbl.trim().to_ascii_uppercase();
        if u == "UP" {
            up_idx = Some(i);
        } else if u == "DOWN" {
            dn_idx = Some(i);
        }
    }
    match (up_idx, dn_idx) {
        (Some(u), Some(d)) if u != d => (u, d),
        _ => (0, 1),
    }
}

/// Discovers active Polymarket 5m crypto market via Gamma /events API (capturing official Chainlink
/// `eventMetadata.priceToBeat` and live `feeSchedule`) and polls UP/DOWN CLOB L2
/// books as fallback when the real-time CLOB WebSocket is not fresh.
pub async fn run_polymarket_poller(state: AppState) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .tcp_nodelay(true)
        .pool_idle_timeout(Duration::from_secs(90))
        .user_agent("pm-btc5m-shadow/0.9")
        .build()
        .expect("reqwest client");

    let slug_prefix = state.cfg.slug_prefix();
    let mut cached_slug = String::new();
    let mut cached_cond = String::new();
    let mut cached_up = String::new();
    let mut cached_dn = String::new();
    let mut cached_up_pos: Option<String> = None;
    let mut cached_dn_pos: Option<String> = None;
    let mut cached_min_size: f64 = state.cfg.live_min_order_shares;
    let mut cached_tick_size: f64 = 0.001;
    let mut cached_neg_risk: bool = false;
    let mut cached_fee_rate = state.cfg.taker_fee_rate;
    let mut cached_rebate_rate = state.cfg.maker_rebate_rate;
    let mut cached_official_ptb: Option<f64> = None;
    let mut ptb_ema_recorded_for_slug = String::new();
    let mut last_ptb_poll_ts = 0.0_f64;

    loop {
        let now = now_sec();
        let bucket_start = (now as i64 / 300) * 300;
        let slug = format!("{}-{}", slug_prefix, bucket_start);

        if cached_slug != slug || cached_up.is_empty() || cached_dn.is_empty() {
            cached_official_ptb = None;
            last_ptb_poll_ts = now;
            cached_up_pos = None;
            cached_dn_pos = None;
            cached_min_size = state.cfg.live_min_order_shares;
            cached_tick_size = 0.001;
            cached_neg_risk = false;
            cached_fee_rate = state.cfg.taker_fee_rate;
            cached_rebate_rate = state.cfg.maker_rebate_rate;
            let gamma_url = format!("https://gamma-api.polymarket.com/events?slug={}", slug);
            if let Ok(resp) = client.get(&gamma_url).send().await {
                if let Ok(events) = resp.json::<Vec<Value>>().await {
                    if let Some(ev) = events.first() {
                        if let Some(ptb) = extract_official_price_to_beat(ev) {
                            cached_official_ptb = Some(ptb);
                        }
                        if let Some(mkt) = ev["markets"].as_array().and_then(|ms| ms.first()) {
                            let cond_id = mkt["conditionId"].as_str().unwrap_or(&slug).to_string();
                            let token_ids = parse_string_list_field(&mkt["clobTokenIds"]);
                            let pos_ids = parse_string_list_field(&mkt["positionIds"]);
                            let (up_i, dn_i) = resolve_up_down_indices(mkt);
                            if let Some(ms) = parse_f64_field(&mkt["orderMinSize"])
                                .filter(|v| v.is_finite() && *v > 0.0)
                            {
                                cached_min_size = ms;
                            }
                            if let Some(ts) = parse_f64_field(&mkt["orderPriceMinTickSize"])
                                .filter(|v| v.is_finite() && *v > 0.0 && *v < 0.5)
                            {
                                cached_tick_size = ts;
                            }
                            cached_neg_risk = mkt["negRisk"].as_bool().unwrap_or(false);
                            if let Some(r) = mkt["feeSchedule"]["rate"]
                                .as_f64()
                                .filter(|v| v.is_finite() && (0.0..=0.20).contains(v))
                            {
                                cached_fee_rate = r;
                            }
                            if let Some(rr) = mkt["feeSchedule"]["rebateRate"]
                                .as_f64()
                                .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
                            {
                                cached_rebate_rate = rr;
                            }
                            if let (Some(up_tok), Some(dn_tok)) =
                                (token_ids.get(up_i), token_ids.get(dn_i))
                            {
                                cached_slug = slug.clone();
                                cached_cond = cond_id;
                                cached_up = up_tok.clone();
                                cached_dn = dn_tok.clone();
                                if let (Some(up_p), Some(dn_p)) =
                                    (pos_ids.get(up_i), pos_ids.get(dn_i))
                                {
                                    cached_up_pos = Some(up_p.clone());
                                    cached_dn_pos = Some(dn_p.clone());
                                }
                                info!(
                                    "Discovered active window: {} (up_i={}, dn_i={}, fee_rate={:.3}, rebate={:.2}, min_size={:.1}, tick={:.4}, v2_pos={}, neg_risk={}, official_ptb={:?})",
                                    cached_slug,
                                    up_i,
                                    dn_i,
                                    cached_fee_rate,
                                    cached_rebate_rate,
                                    cached_min_size,
                                    cached_tick_size,
                                    cached_up_pos.is_some(),
                                    cached_neg_risk,
                                    cached_official_ptb
                                );
                            }
                        }
                    }
                }
            }
        }

        if cached_slug == slug && !cached_up.is_empty() && !cached_dn.is_empty() {
            // Poll Gamma /events every 5s until official Chainlink priceToBeat is published
            let need_ptb = cached_official_ptb.is_none();
            if need_ptb && (now - last_ptb_poll_ts) >= 5.0 {
                last_ptb_poll_ts = now;
                let gamma_url = format!("https://gamma-api.polymarket.com/events?slug={}", slug);
                if let Ok(resp) = client.get(&gamma_url).send().await {
                    if let Ok(events) = resp.json::<Vec<Value>>().await {
                        if let Some(ptb) = events.first().and_then(extract_official_price_to_beat) {
                            cached_official_ptb = Some(ptb);
                            let (raw_off, eff_off) = {
                                let mut inner = state.inner.lock().unwrap();
                                let res = lock_official_strike_locked(&mut inner, &slug, bucket_start, ptb, now_sec());
                                if res.0.is_some() {
                                    ptb_ema_recorded_for_slug = slug.clone();
                                }
                                res
                            };
                            info!(
                                "[OFFICIAL STRIKE] {} locked Chainlink priceToBeat=${:.2} (raw_off={:?}, eff_ema_off={:?})",
                                slug, ptb, raw_off, eff_off
                            );
                            state.eval_notify.notify_one();
                        }
                    }
                }
            } else if let Some(ptb) = cached_official_ptb {
                // Ensure active_window reflects official priceToBeat if book arrived after discovery
                let needs_sync = {
                    let inner = state.inner.lock().unwrap();
                    inner
                        .active_window
                        .as_ref()
                        .map(|w| w.window_id == slug && w.official_strike_k.is_none())
                        .unwrap_or(false)
                };
                if needs_sync {
                    let (raw_off, eff_off) = {
                        let mut inner = state.inner.lock().unwrap();
                        if ptb_ema_recorded_for_slug == slug {
                            let eff = inner.ema_basis_cex_chainlink.map(|_| inner.effective_chainlink_offset());
                            if let Some(w) = inner.active_window.as_mut().filter(|w| w.window_id == slug) {
                                w.official_strike_k = Some(ptb);
                                w.chainlink_basis_offset = eff;
                            }
                            (None, eff)
                        } else {
                            let res = lock_official_strike_locked(&mut inner, &slug, bucket_start, ptb, now_sec());
                            if res.0.is_some() {
                                ptb_ema_recorded_for_slug = slug.clone();
                            }
                            res
                        }
                    };
                    info!(
                        "[OFFICIAL STRIKE] {} synced Chainlink priceToBeat=${:.2} (raw_off={:?}, eff_ema_off={:?})",
                        slug, ptb, raw_off, eff_off
                    );
                    state.eval_notify.notify_one();
                }
            }

            // Skip REST /book polling when the real-time CLOB WebSocket is actively updating this window
            let ws_is_fresh = {
                let inner = state.inner.lock().unwrap();
                inner
                    .active_window
                    .as_ref()
                    .map(|w| w.window_id == slug && w.ws_last_ts > 0.0 && (now_sec() - w.ws_last_ts) < 2.5)
                    .unwrap_or(false)
            };

            if !ws_is_fresh {
                let up_url = format!("https://clob.polymarket.com/book?token_id={}", cached_up);
                let dn_url = format!("https://clob.polymarket.com/book?token_id={}", cached_dn);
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
                            .active_window
                            .as_ref()
                            .map(|w| w.window_id != slug)
                            .unwrap_or(true);
                        is_new && !(got_up && got_dn)
                    };
                    if is_new_incomplete {
                        tokio::time::sleep(Duration::from_millis(400)).await;
                        continue;
                    }

                    let mut inner = state.inner.lock().unwrap();
                    let same_win_prev = inner
                        .active_window
                        .as_ref()
                        .filter(|w| w.window_id == slug)
                        .cloned();
                    let is_new = same_win_prev.is_none();
                    if let Some(ref prev) = same_win_prev {
                        let now_after = now_sec();
                        if prev.ws_last_ts > 0.0 && (now_after - prev.ws_last_ts) < 2.5 {
                            continue;
                        }
                    }

                    let prev_official = same_win_prev.as_ref().and_then(|w| w.official_strike_k);
                    let official_strike_k = prev_official.or(cached_official_ptb);
                    let mut chainlink_basis_offset = same_win_prev
                        .as_ref()
                        .and_then(|w| w.chainlink_basis_offset);

                    // Record diagnostic Chainlink PTB offset as telemetry only (never mixed into CEX pricing)
                    if let Some(ptb) = official_strike_k {
                        if chainlink_basis_offset.is_none() {
                            if ptb_ema_recorded_for_slug != slug {
                                let (local_tw, local_exact) = inner.twap60_at_with_exactness(bucket_start);
                                if local_exact {
                                    if let Some(tw) = local_tw {
                                        let raw_off = (tw - ptb).clamp(-250.0, 250.0);
                                        let ema = match inner.ema_basis_cex_chainlink {
                                            Some(prev) => 0.85 * prev + 0.15 * raw_off,
                                            None => raw_off * 0.50,
                                        };
                                        inner.ema_basis_cex_chainlink = Some(ema);
                                        ptb_ema_recorded_for_slug = slug.clone();
                                    }
                                }
                            }
                            let eff_off = inner.effective_chainlink_offset();
                            chainlink_basis_offset = inner.ema_basis_cex_chainlink.map(|_| eff_off);
                        }
                    }

                    // Strike K: ALWAYS same-coordinate local CEX TWAP60 (exact v6 formula — any CB/Chainlink
                    // basis cancels identically in spot - strike_k without lagging EMA bias).
                    let (strike_k, strike_k_is_exact) = if let Some(prev) = &same_win_prev {
                        if prev.strike_k.is_some() {
                            (prev.strike_k, prev.strike_k_is_exact)
                        } else {
                            let (tw, exact) = inner.twap60_at_with_exactness(bucket_start);
                            if tw.is_some() {
                                (tw, exact)
                            } else if inner.last_spot_mid > 0.0 {
                                (Some(inner.last_spot_mid), false)
                            } else {
                                (None, false)
                            }
                        }
                    } else {
                        let (tw, exact) = inner.twap60_at_with_exactness(bucket_start);
                        if tw.is_some() {
                            (tw, exact)
                        } else if inner.last_spot_mid > 0.0 {
                            (Some(inner.last_spot_mid), false)
                        } else {
                            (None, false)
                        }
                    };

                    let book_ts = now_sec();
                    let prev_ref = same_win_prev.as_ref();
                    let last_book_ts = if got_up && got_dn {
                        book_ts
                    } else {
                        prev_ref.map(|w| w.last_book_ts).unwrap_or(0.0)
                    };
                    let existing_ws_ts = prev_ref.map(|w| w.ws_last_ts).unwrap_or(0.0);

                    let mut win = ActiveWindow {
                        window_id: slug.clone(),
                        condition_id: cached_cond.clone(),
                        up_token_id: cached_up.clone(),
                        down_token_id: cached_dn.clone(),
                        up_position_id: cached_up_pos.clone(),
                        down_position_id: cached_dn_pos.clone(),
                        order_min_size: cached_min_size,
                        tick_size: cached_tick_size,
                        neg_risk: cached_neg_risk,
                        open_ts: bucket_start as f64,
                        close_ts: (bucket_start + 300) as f64,
                        taker_fee_rate: cached_fee_rate,
                        maker_rebate_rate: cached_rebate_rate,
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
                    let notify_new_window = is_new;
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
                            win.window_id,
                            win.condition_id,
                            win.up_token_id,
                            win.down_token_id,
                            win.open_ts,
                            win.close_ts,
                            win.strike_k,
                            book_ts,
                            if win.strike_k_is_exact { 1i64 } else { 0i64 }
                        ],
                    );
                    inner.active_window = Some(win);
                    drop(inner);
                    if notify_new_window {
                        state.window_notify.notify_waiters();
                    }
                    state.eval_notify.notify_one();
                }
            }
        }

        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

fn price_to_tick(price: f64) -> i64 {
    (price * 1_000_000.0).round() as i64
}

fn tick_to_price(tick: i64) -> f64 {
    tick as f64 / 1_000_000.0
}

#[derive(Default)]
pub(crate) struct TickBookSide {
    bids: std::collections::BTreeMap<i64, f64>,
    asks: std::collections::BTreeMap<i64, f64>,
    last_seq: Option<i64>,
    has_snapshot: bool,
}

impl TickBookSide {
    fn replace_snapshot(&mut self, bids_arr: Option<&Vec<Value>>, asks_arr: Option<&Vec<Value>>) {
        self.bids.clear();
        self.asks.clear();
        self.has_snapshot = true;
        if let Some(items) = bids_arr {
            for item in items {
                if let (Some(p), Some(s)) = (
                    item["price"].as_str().and_then(|x| x.parse::<f64>().ok()),
                    item["size"].as_str().and_then(|x| x.parse::<f64>().ok()),
                ) {
                    if p.is_finite() && s.is_finite() && p > 0.0 && p < 1.0 && s > 0.0 {
                        self.bids.insert(price_to_tick(p), s);
                    }
                }
            }
        }
        if let Some(items) = asks_arr {
            for item in items {
                if let (Some(p), Some(s)) = (
                    item["price"].as_str().and_then(|x| x.parse::<f64>().ok()),
                    item["size"].as_str().and_then(|x| x.parse::<f64>().ok()),
                ) {
                    if p.is_finite() && s.is_finite() && p > 0.0 && p < 1.0 && s > 0.0 {
                        self.asks.insert(price_to_tick(p), s);
                    }
                }
            }
        }
    }

    fn apply_delta(&mut self, side: &str, price: f64, size: f64) {
        if !price.is_finite() || !size.is_finite() || price <= 0.0 || price >= 1.0 {
            return;
        }
        let tick = price_to_tick(price);
        let map = match side {
            "BUY" | "buy" => &mut self.bids,
            "SELL" | "sell" => &mut self.asks,
            _ => return,
        };
        if size <= 0.0 {
            map.remove(&tick);
        } else {
            map.insert(tick, size);
        }
    }

    pub(crate) fn top_bids(&self, limit: usize) -> Vec<BookLevel> {
        self.bids
            .iter()
            .rev()
            .take(limit)
            .map(|(&t, &size)| BookLevel {
                price: tick_to_price(t),
                size,
            })
            .collect()
    }

    pub(crate) fn top_asks(&self, limit: usize) -> Vec<BookLevel> {
        self.asks
            .iter()
            .take(limit)
            .map(|(&t, &size)| BookLevel {
                price: tick_to_price(t),
                size,
            })
            .collect()
    }
}

pub(crate) fn process_clob_event_sides(
    event: &Value,
    up_id: &str,
    dn_id: &str,
    up_book: &mut TickBookSide,
    dn_book: &mut TickBookSide,
) -> (bool, bool, bool) {
    let mut up_upd = false;
    let mut dn_upd = false;
    let mut seq_gap = false;

    match event["event_type"].as_str() {
        Some("book") => {
            let asset = event["asset_id"].as_str().unwrap_or("");
            if asset == up_id {
                up_book.replace_snapshot(event["bids"].as_array(), event["asks"].as_array());
                up_book.last_seq = event["seq"].as_i64();
                up_upd = true;
            } else if asset == dn_id {
                dn_book.replace_snapshot(event["bids"].as_array(), event["asks"].as_array());
                dn_book.last_seq = event["seq"].as_i64();
                dn_upd = true;
            }
        }
        Some("price_change") => {
            if let Some(changes) = event["price_changes"].as_array() {
                for ch in changes {
                    let asset = ch["asset_id"].as_str().unwrap_or("");
                    let (is_up, book) = if asset == up_id {
                        (true, up_book as &mut TickBookSide)
                    } else if asset == dn_id {
                        (false, dn_book as &mut TickBookSide)
                    } else {
                        continue;
                    };

                    // Never apply incremental deltas onto an uninitialized empty side before its initial book snapshot
                    if !book.has_snapshot {
                        continue;
                    }

                    if let Some(seq) = ch["seq"].as_i64() {
                        if let Some(prev) = book.last_seq {
                            if seq <= prev {
                                continue;
                            }
                            if seq > prev + 1 {
                                seq_gap = true;
                            }
                        }
                        book.last_seq = Some(seq);
                    }

                    let side = ch["side"].as_str().unwrap_or("");
                    let price = ch["price"].as_str().and_then(|s| s.parse::<f64>().ok());
                    let size = ch["size"].as_str().and_then(|s| s.parse::<f64>().ok());
                    if let (Some(p), Some(s)) = (price, size) {
                        book.apply_delta(side, p, s);
                        if is_up {
                            up_upd = true;
                        } else {
                            dn_upd = true;
                        }
                    }
                }
            }
        }
        _ => {}
    }

    (up_upd, dn_upd, seq_gap)
}

#[cfg(test)]
fn process_clob_event(
    event: &Value,
    up_id: &str,
    dn_id: &str,
    up_book: &mut TickBookSide,
    dn_book: &mut TickBookSide,
) -> (bool, bool) {
    let (up_upd, dn_upd, seq_gap) =
        process_clob_event_sides(event, up_id, dn_id, up_book, dn_book);
    (up_upd || dn_upd, seq_gap)
}

/// Real-time read-only Polymarket CLOB market WebSocket consumer.
/// Automatically follows window rollovers and falls back seamlessly to REST polling if stalled.
pub async fn run_polymarket_ws(state: AppState) {
    let url = "wss://ws-subscriptions-clob.polymarket.com/ws/market";

    loop {
        let target = {
            let inner = state.inner.lock().unwrap();
            inner.active_window.as_ref().map(|w| {
                (
                    w.window_id.clone(),
                    w.up_token_id.clone(),
                    w.down_token_id.clone(),
                )
            })
        };
        let Some((win_id, up_id, dn_id)) = target else {
            tokio::time::sleep(Duration::from_millis(500)).await;
            continue;
        };
        if up_id.is_empty() || dn_id.is_empty() {
            tokio::time::sleep(Duration::from_millis(500)).await;
            continue;
        }

        info!("Connecting read-only Polymarket CLOB WS (TCP_NODELAY) for {}", win_id);
        let conn_res = tokio::time::timeout(
            Duration::from_secs(10),
            connect_async_with_config(url, None, true),
        )
        .await;
        match conn_res {
            Ok(Ok((mut ws, _))) => {
                let sub = serde_json::json!({
                    "assets_ids": [up_id, dn_id],
                    "type": "market"
                });
                let sub_res = tokio::time::timeout(
                    Duration::from_secs(5),
                    ws.send(Message::Text(sub.to_string())),
                )
                .await;
                if !matches!(sub_res, Ok(Ok(()))) {
                    warn!("Polymarket WS subscribe error/timeout: {:?}", sub_res);
                    tokio::time::sleep(Duration::from_secs(2)).await;
                    continue;
                }

                // Register rollover waiter BEFORE checking active window so no rollover can slip through
                let notified = state.window_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();

                let still_active = {
                    let inner = state.inner.lock().unwrap();
                    inner
                        .active_window
                        .as_ref()
                        .map(|w| w.window_id == win_id)
                        .unwrap_or(false)
                };
                if !still_active {
                    info!("Window rolled over during Polymarket WS handshake ({}); reconnecting", win_id);
                    continue;
                }

                let mut up_book = TickBookSide::default();
                let mut dn_book = TickBookSide::default();
                let mut up_seen = false;
                let mut dn_seen = false;
                let mut ping_iv = tokio::time::interval(Duration::from_secs(10));
                ping_iv.tick().await;
                let mut last_frame_inst = std::time::Instant::now();
                let mut last_data_inst = std::time::Instant::now();

                loop {
                    tokio::select! {
                        _ = ping_iv.tick() => {
                            let cur_win = {
                                let inner = state.inner.lock().unwrap();
                                inner.active_window.as_ref().map(|w| w.window_id.clone())
                            };
                            if cur_win.as_deref() != Some(win_id.as_str()) {
                                info!("Polymarket WS switching window on ping check {} -> {:?}", win_id, cur_win);
                                break;
                            }
                            if last_frame_inst.elapsed() >= Duration::from_secs(25) {
                                warn!("Polymarket WS silent for >=25s on {}; reconnecting", win_id);
                                break;
                            }
                            if last_data_inst.elapsed() >= Duration::from_secs(45) {
                                warn!("Polymarket WS no market data for >=45s on {} (PONG-only); reconnecting", win_id);
                                break;
                            }
                            let ping_res = tokio::time::timeout(
                                Duration::from_secs(5),
                                ws.send(Message::Text("PING".to_string())),
                            ).await;
                            if !matches!(ping_res, Ok(Ok(()))) {
                                warn!("Polymarket WS PING failed/timeout: {:?}", ping_res);
                                break;
                            }
                        }
                        _ = notified.as_mut() => {
                            notified.set(state.window_notify.notified());
                            notified.as_mut().enable();
                            let cur_win = {
                                let inner = state.inner.lock().unwrap();
                                inner.active_window.as_ref().map(|w| w.window_id.clone())
                            };
                            if cur_win.as_deref() != Some(win_id.as_str()) {
                                info!("Polymarket WS switching window immediately {} -> {:?}", win_id, cur_win);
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
                                    let mut up_upd = false;
                                    let mut dn_upd = false;
                                    let mut any_gap = false;
                                    if let Some(arr) = val.as_array() {
                                        for ev in arr {
                                            let (uu, du, g) = process_clob_event_sides(ev, &up_id, &dn_id, &mut up_book, &mut dn_book);
                                            up_upd |= uu;
                                            dn_upd |= du;
                                            any_gap |= g;
                                        }
                                    } else {
                                        let (uu, du, g) = process_clob_event_sides(&val, &up_id, &dn_id, &mut up_book, &mut dn_book);
                                        up_upd = uu;
                                        dn_upd = du;
                                        any_gap = g;
                                    }
                                    up_seen |= up_upd;
                                    dn_seen |= dn_upd;

                                    if any_gap {
                                        warn!("Polymarket WS seq gap detected on {}; reconnecting for snapshot", win_id);
                                        // Force REST fallback until fresh snapshot lands
                                        let mut inner = state.inner.lock().unwrap();
                                        if let Some(w) = inner.active_window.as_mut() {
                                            if w.window_id == win_id {
                                                w.ws_last_ts = 0.0;
                                            }
                                        }
                                        break;
                                    }

                                    if up_upd || dn_upd {
                                        let recv = now_sec();
                                        let up_lvls = up_upd.then(|| (up_book.top_asks(25), up_book.top_bids(25)));
                                        let dn_lvls = dn_upd.then(|| (dn_book.top_asks(25), dn_book.top_bids(25)));
                                        let mut window_changed = false;
                                        {
                                            let mut inner = state.inner.lock().unwrap();
                                            if let Some(w) = inner.active_window.as_mut() {
                                                if w.window_id == win_id {
                                                    if let Some((asks, bids)) = up_lvls {
                                                        w.up_asks = asks;
                                                        w.up_bids = bids;
                                                    }
                                                    if let Some((asks, bids)) = dn_lvls {
                                                        w.down_asks = asks;
                                                        w.down_bids = bids;
                                                    }
                                                    if up_seen && dn_seen {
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
                                        if window_changed {
                                            info!("Polymarket WS detected window rollover on {}; reconnecting", win_id);
                                            break;
                                        }
                                        state.eval_notify.notify_one();
                                    }
                                }
                                Ok(Message::Ping(p)) => {
                                    if !matches!(
                                        tokio::time::timeout(Duration::from_secs(5), ws.send(Message::Pong(p))).await,
                                        Ok(Ok(()))
                                    ) {
                                        warn!("Polymarket WS Pong send failed; reconnecting");
                                        break;
                                    }
                                }
                                Ok(Message::Close(_)) => {
                                    warn!("Polymarket WS closed by server on {}; reconnecting", win_id);
                                    break;
                                }
                                Err(e) => {
                                    warn!("Polymarket WS read error: {}", e);
                                    break;
                                }
                                _ => {}
                            }
                        }
                    }
                }
            }
            Ok(Err(e)) => {
                warn!("Polymarket WS connect failed: {}", e);
            }
            Err(_) => {
                warn!("Polymarket WS connect timed out (10s) for {}", win_id);
            }
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
    }
}

/// Polls Polymarket Gamma /events API for closed windows to fetch official Chainlink TWAP60 resolution.
pub async fn run_settlement_poller(state: AppState) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(6))
        .tcp_nodelay(true)
        .pool_idle_timeout(Duration::from_secs(90))
        .user_agent("pm-btc5m-shadow/0.5")
        .build()
        .expect("reqwest client");

    loop {
        let now = now_sec();
        let pending: Vec<String> = {
            let inner = state.inner.lock().unwrap();
            let res = match inner.db.prepare(
                r#"
                SELECT mw.window_id
                FROM market_windows mw
                WHERE mw.status = 'ACTIVE' AND mw.close_ts <= ?1 AND mw.outcome IS NULL
                ORDER BY
                    CASE WHEN EXISTS (
                        SELECT 1 FROM paper_trades pt
                        WHERE pt.window_id = mw.window_id AND pt.fill_status = 'FILLED' AND pt.won IS NULL
                    ) OR EXISTS (
                        SELECT 1 FROM live_orders lo
                        WHERE lo.window_id = mw.window_id AND lo.status IN ('FILLED', 'MATCHED') AND lo.won IS NULL
                    ) THEN 0 ELSE 1 END ASC,
                    mw.close_ts ASC
                LIMIT 30
                "#,
            ) {
                Ok(mut stmt) => stmt
                    .query_map(rusqlite::params![now], |r| r.get(0))
                    .ok()
                    .map(|rows| rows.filter_map(|r| r.ok()).collect())
                    .unwrap_or_default(),
                Err(_) => Vec::new(),
            };
            res
        };

        for win_id in pending {
            let url = format!("https://gamma-api.polymarket.com/events?slug={}", win_id);
            if let Ok(resp) = client.get(&url).send().await {
                if let Ok(events) = resp.json::<Vec<Value>>().await {
                    if let Some(mkt) = events
                        .first()
                        .and_then(|e| e["markets"].as_array())
                        .and_then(|ms| ms.first())
                    {
                        let closed = mkt["closed"].as_bool().unwrap_or(false);
                        let prices: Vec<f64> = if let Some(arr) = mkt["outcomePrices"].as_array() {
                            arr.iter()
                                .filter_map(|v| {
                                    v.as_f64()
                                        .or_else(|| v.as_str().and_then(|s| s.parse::<f64>().ok()))
                                })
                                .collect()
                        } else if let Some(s) = mkt["outcomePrices"].as_str() {
                            serde_json::from_str::<Vec<Value>>(s)
                                .unwrap_or_default()
                                .into_iter()
                                .filter_map(|v| {
                                    v.as_f64()
                                        .or_else(|| v.as_str().and_then(|ss| ss.parse::<f64>().ok()))
                                })
                                .collect()
                        } else {
                            Vec::new()
                        };
                        let outcomes: Vec<String> = if let Some(arr) = mkt["outcomes"].as_array() {
                            arr.iter()
                                .filter_map(|v| v.as_str().map(|s| s.to_ascii_uppercase()))
                                .collect()
                        } else if let Some(s) = mkt["outcomes"].as_str() {
                            serde_json::from_str::<Vec<String>>(s)
                                .unwrap_or_default()
                                .into_iter()
                                .map(|x| x.to_ascii_uppercase())
                                .collect()
                        } else {
                            Vec::new()
                        };
                        if closed && prices.len() >= 2 {
                            let official = if outcomes.len() == prices.len() {
                                outcomes
                                    .iter()
                                    .zip(prices.iter())
                                    .find(|(_, p)| p.is_finite() && **p >= 0.99)
                                    .and_then(|(lbl, _)| match lbl.as_str() {
                                        "UP" => Some(1i64),
                                        "DOWN" => Some(0i64),
                                        _ => None,
                                    })
                            } else if prices[0].is_finite() && prices[0] >= 0.99 {
                                Some(1i64)
                            } else if prices[1].is_finite() && prices[1] >= 0.99 {
                                Some(0i64)
                            } else {
                                None
                            };
                            if let Some(out) = official {
                                let inner = state.inner.lock().unwrap();
                                let _ = inner.db.execute(
                                    "UPDATE market_windows SET outcome=?1, updated_at=?2 WHERE window_id=?3",
                                    rusqlite::params![out, now_sec(), win_id],
                                );
                                info!(
                                    "[OFFICIAL OUTCOME] {} resolved {}",
                                    win_id,
                                    if out == 1 { "UP (1)" } else { "DOWN (0)" }
                                );
                            }
                        }
                    }
                }
            }
        }

        tokio::time::sleep(Duration::from_secs(10)).await;
    }
}

/// Removes oldest `ticks_YYYYMMDD.jsonl` files beyond `keep_days` so the 1GB volume never fills up.
/// Never touches SQLite ledger files (`shadow.db` / archives) or non-matching filenames.
fn prune_old_raw_ticks(raw_dir: &str, keep_days: usize) -> usize {
    let Ok(entries) = fs::read_dir(raw_dir) else {
        return 0;
    };
    let mut tick_files: Vec<(String, std::path::PathBuf)> = entries
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            let name = e.file_name().to_str()?.to_string();
            if name.starts_with("ticks_") && name.ends_with(".jsonl") && name.len() == 20 {
                Some((name, e.path()))
            } else {
                None
            }
        })
        .collect();
    if tick_files.len() <= keep_days {
        return 0;
    }
    tick_files.sort_by(|a, b| a.0.cmp(&b.0));
    let to_remove = tick_files.len().saturating_sub(keep_days);
    let mut removed = 0usize;
    for (name, path) in tick_files.into_iter().take(to_remove) {
        if fs::remove_file(&path).is_ok() {
            info!("[RAW RETENTION] Pruned old raw tick log: {}", name);
            removed += 1;
        }
    }
    removed
}

/// Asynchronous raw JSONL recorder + Fail-Closed health state transition logger.
/// Builds the JSON line under lock, releases the mutex immediately, then sends it to a
/// dedicated `spawn_blocking` writer thread so disk I/O never stalls async WS feeds or HTTP.
pub async fn run_raw_recorder(state: AppState) {
    const RAW_KEEP_DAYS: usize = 3;
    let raw_dir = state.cfg.raw_dir();
    let (tx, mut rx) = tokio::sync::mpsc::channel::<(String, String)>(128);
    let writer_dir = raw_dir.clone();
    tokio::task::spawn_blocking(move || {
        let _ = fs::create_dir_all(&writer_dir);
        prune_old_raw_ticks(&writer_dir, RAW_KEEP_DAYS);
        let mut current_date = String::new();
        let mut writer: Option<BufWriter<std::fs::File>> = None;
        while let Some((date, line)) = rx.blocking_recv() {
            if date != current_date || writer.is_none() {
                let path = format!("{}/ticks_{}.jsonl", writer_dir, date);
                if let Ok(f) = OpenOptions::new().create(true).append(true).open(&path) {
                    current_date = date;
                    writer = Some(BufWriter::new(f));
                    prune_old_raw_ticks(&writer_dir, RAW_KEEP_DAYS);
                }
            }
            if let Some(w) = writer.as_mut() {
                if let Err(e) = writeln!(w, "{}", line).and_then(|()| w.flush()) {
                    warn!("Raw tick recorder write/flush failed: {}", e);
                    writer = None;
                }
            }
        }
    });

    let mut ever_healthy = false;
    let mut stale_since_ts: Option<f64> = None;
    let mut stale_alert_sent = false;

    loop {
        let health = state.feed_health();
        let now = now_sec();
        if health.all_healthy {
            ever_healthy = true;
            if stale_alert_sent {
                let alert_on = state.inner.lock().unwrap().runtime_notify.notify_on_alert;
                if alert_on {
                    state.notify(crate::notifier::NotifyMessage {
                        title: "🟢 行情源已恢復正常".to_string(),
                        body: format!(
                            "紀元: {}\nBinance + Coinbase + Polymarket L2 已重新連線，恢復影子監控。",
                            state.cfg.ledger_epoch
                        ),
                        priority: crate::notifier::NotifyPriority::Normal,
                        tag: "green_circle",
                    });
                }
            }
            stale_since_ts = None;
            stale_alert_sent = false;
        } else if ever_healthy {
            let started = *stale_since_ts.get_or_insert(now);
            if !stale_alert_sent && (now - started) >= 30.0 {
                let alert_on = state.inner.lock().unwrap().runtime_notify.notify_on_alert;
                stale_alert_sent = true;
                if alert_on {
                    state.notify(crate::notifier::NotifyMessage {
                        title: "🚨 行情源斷線超過 30 秒".to_string(),
                        body: format!(
                            "狀態: {}\nBinance={} | Coinbase={} | PM={}\nFail-Closed 已啟動保護，暫停新模擬單。",
                            health.status, health.binance_ok, health.coinbase_ok, health.polymarket_ok
                        ),
                        priority: crate::notifier::NotifyPriority::High,
                        tag: "rotating_light",
                    });
                }
            }
        }

        let line = {
            let mut inner = state.inner.lock().unwrap();
            if inner.last_feed_healthy != health.all_healthy {
                if health.all_healthy {
                    db::log_event(
                        &inner.db,
                        "FEED_RECOVERED",
                        "INFO",
                        "All read-only feeds healthy (Binance + Coinbase + Polymarket L2)",
                        None,
                    );
                } else {
                    db::log_event(
                        &inner.db,
                        "FEED_STALE",
                        "WARN",
                        &format!(
                            "Fail-Closed engaged: status={} (binance={}, coinbase={}, pm={})",
                            health.status, health.binance_ok, health.coinbase_ok, health.polymarket_ok
                        ),
                        None,
                    );
                }
                inner.last_feed_healthy = health.all_healthy;
                inner.metrics_cache = None;
            }

            let twap_so_far = inner
                .active_window
                .as_ref()
                .and_then(|w| inner.twap_so_far(w.close_ts.round() as i64, now.floor() as i64));
            let time_remaining_s = inner
                .active_window
                .as_ref()
                .map(|w| (w.close_ts - now).max(0.0));
            let top5 = |lvls: &[BookLevel]| -> Vec<[f64; 2]> {
                lvls.iter().take(5).map(|l| [l.price, l.size]).collect()
            };

            serde_json::json!({
                "ts": now,
                "spot_mid": inner.last_spot_mid,
                "spot_spread": inner.last_spot_spread,
                "binance_mid": inner.binance.as_ref().map(|q| q.mid),
                "binance_usdc_mid": inner.binance_usdc.as_ref().map(|q| q.mid),
                "coinbase_mid": inner.coinbase.as_ref().map(|q| q.mid),
                "basis_bn_cb": inner.ema_basis_bn_cb,
                "basis_usdt_usdc": inner.ema_basis_usdt_usdc,
                "inst_basis": inner.last_inst_basis,
                "sigma_ewma": inner
                    .vol_tracker
                    .pricing_sigma_for_mode(&state.cfg.vol_model, state.cfg.har_rv_floor),
                "sigma_fast": inner.vol_tracker.fast_sigma(),
                "sigma_10m": inner.vol_tracker.baseline_10m_sigma(),
                "vol_shock_ratio": inner.vol_tracker.vol_shock_ratio(),
                "vol_quantile": inner.vol_tracker.current_quantile(),
                "feed_health": health,
                "window_id": inner.active_window.as_ref().map(|w| &w.window_id),
                "time_remaining_s": time_remaining_s,
                "strike_k": inner.active_window.as_ref().and_then(|w| w.strike_k),
                "strike_k_is_exact": inner.active_window.as_ref().map(|w| w.strike_k_is_exact),
                "official_strike_k": inner.active_window.as_ref().and_then(|w| w.official_strike_k),
                "chainlink_basis_offset": inner.active_window.as_ref().and_then(|w| w.chainlink_basis_offset),
                "twap_so_far": twap_so_far,
                "book_source": inner.active_window.as_ref().map(|w| &w.book_source),
                "up_best_ask": inner.active_window.as_ref().and_then(|w| w.up_asks.first()).map(|l| l.price),
                "up_best_bid": inner.active_window.as_ref().and_then(|w| w.up_bids.first()).map(|l| l.price),
                "down_best_ask": inner.active_window.as_ref().and_then(|w| w.down_asks.first()).map(|l| l.price),
                "down_best_bid": inner.active_window.as_ref().and_then(|w| w.down_bids.first()).map(|l| l.price),
                "up_bids_top5": inner.active_window.as_ref().map(|w| top5(&w.up_bids)),
                "up_asks_top5": inner.active_window.as_ref().map(|w| top5(&w.up_asks)),
                "down_bids_top5": inner.active_window.as_ref().map(|w| top5(&w.down_bids)),
                "down_asks_top5": inner.active_window.as_ref().map(|w| top5(&w.down_asks)),
            })
            .to_string()
        };

        let date = chrono::Utc::now().format("%Y%m%d").to_string();
        let _ = tx.try_send((date, line));
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

/// Strictly READ-ONLY background Keep-Alive RTT probe against Polymarket CLOB `GET /time`.
/// Zero private keys, zero signing, zero POST /order — solely measures warm HTTPS network
/// latency from this host to `clob.polymarket.com` every 25s to calibrate simulated submit RTT.
pub async fn run_clob_rtt_probe(state: AppState) {
    if !state.cfg.clob_rtt_probe_enabled {
        info!("CLOB RTT probe disabled by CLOB_RTT_PROBE_ENABLED=false; using static submit fallback");
        return;
    }

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .pool_idle_timeout(Duration::from_secs(90))
        .pool_max_idle_per_host(2)
        .tcp_nodelay(true)
        .user_agent("pm-btc5m-shadow/0.5")
        .build()
        .expect("clob rtt reqwest client");

    const CLOB_TIME_URL: &str = "https://clob.polymarket.com/time";

    // Discard initial cold TCP/TLS handshake so EWMA reflects warm Keep-Alive order path
    if let Ok(resp) = client.get(CLOB_TIME_URL).send().await {
        let _ = resp.bytes().await;
    }
    tokio::time::sleep(Duration::from_millis(300)).await;

    loop {
        let t0 = std::time::Instant::now();
        let probe_res = match client.get(CLOB_TIME_URL).send().await {
            Ok(resp) if resp.status().is_success() => {
                if resp.bytes().await.is_ok() {
                    let rtt_ms = t0.elapsed().as_secs_f64() * 1000.0;
                    if rtt_ms.is_finite() && (1.0..=5000.0).contains(&rtt_ms) {
                        Ok(rtt_ms)
                    } else {
                        Err("out_of_range_rtt".to_string())
                    }
                } else {
                    Err("body_read_err".to_string())
                }
            }
            Ok(resp) => Err(format!("http_{}", resp.status().as_u16())),
            Err(e) => Err(e.to_string()),
        };

        let ts = now_sec();
        match probe_res {
            Ok(rtt_ms) => {
                let (samples, ewma) = {
                    let mut inner = state.inner.lock().unwrap();
                    let p = &mut inner.clob_rtt;
                    let next_ewma = match p.ewma_rtt_ms {
                        Some(prev) => 0.70 * prev + 0.30 * rtt_ms,
                        None => rtt_ms,
                    };
                    p.last_rtt_ms = Some(rtt_ms);
                    p.ewma_rtt_ms = Some(next_ewma);
                    p.min_rtt_ms = Some(p.min_rtt_ms.map(|m| m.min(rtt_ms)).unwrap_or(rtt_ms));
                    p.max_rtt_ms = Some(p.max_rtt_ms.map(|m| m.max(rtt_ms)).unwrap_or(rtt_ms));
                    p.samples += 1;
                    p.last_probe_ts = Some(ts);
                    p.status = "LIVE".to_string();
                    (p.samples, next_ewma)
                };
                if samples == 1 || samples % 20 == 0 {
                    info!(
                        "[CLOB RTT PROBE] GET /time warm RTT={:.1}ms ewma={:.1}ms (samples={})",
                        rtt_ms, ewma, samples
                    );
                }
            }
            Err(err) => {
                let fails = {
                    let mut inner = state.inner.lock().unwrap();
                    let stale = inner.fresh_clob_rtt_ms(ts).is_none();
                    inner.clob_rtt.failures += 1;
                    if stale {
                        inner.clob_rtt.status = "FALLBACK".to_string();
                    }
                    inner.clob_rtt.failures
                };
                if fails == 1 || fails % 10 == 0 {
                    warn!(
                        "[CLOB RTT PROBE] GET /time probe failed ({}) — using fallback when stale (failures={})",
                        err, fails
                    );
                }
            }
        }

        tokio::time::sleep(Duration::from_secs(25)).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_official_price_to_beat_from_gamma_event_metadata() {
        let ev_num = serde_json::json!({
            "eventMetadata": { "priceToBeat": 49214.929458556595 }
        });
        assert!((extract_official_price_to_beat(&ev_num).unwrap() - 49214.929458556595).abs() < 1e-9);

        let ev_str = serde_json::json!({
            "eventMetadata": { "priceToBeat": "50123.45" }
        });
        assert!((extract_official_price_to_beat(&ev_str).unwrap() - 50123.45).abs() < 1e-9);

        let ev_none = serde_json::json!({ "eventMetadata": null });
        assert!(extract_official_price_to_beat(&ev_none).is_none());
    }

    #[test]
    fn clob_ws_book_and_price_change_filter_by_asset_id() {
        let mut up = TickBookSide::default();
        let mut dn = TickBookSide::default();

        let snap = serde_json::json!({
            "event_type": "book",
            "asset_id": "UP_TOK",
            "bids": [{"price": "0.55", "size": "10"}],
            "asks": [{"price": "0.57", "size": "20"}]
        });
        let (u, gap) = process_clob_event(&snap, "UP_TOK", "DN_TOK", &mut up, &mut dn);
        assert!(u && !gap);
        assert_eq!(up.top_bids(1)[0].price, 0.55);
        assert_eq!(up.top_asks(1)[0].price, 0.57);
        assert!(dn.top_bids(1).is_empty());

        // Pre-snapshot price_change for uninitialized DN_TOK must be ignored
        let pre_dn = serde_json::json!({
            "event_type": "price_change",
            "price_changes": [
                {"asset_id": "DN_TOK", "side": "BUY", "price": "0.49", "size": "50", "seq": 1}
            ]
        });
        let (u_pre, gap_pre) = process_clob_event(&pre_dn, "UP_TOK", "DN_TOK", &mut up, &mut dn);
        assert!(!u_pre && !gap_pre);
        assert!(dn.top_bids(1).is_empty());

        let snap_dn = serde_json::json!({
            "event_type": "book",
            "asset_id": "DN_TOK",
            "bids": [{"price": "0.41", "size": "10"}],
            "asks": [{"price": "0.43", "size": "20"}]
        });
        let (u_dn, gap_dn) = process_clob_event(&snap_dn, "UP_TOK", "DN_TOK", &mut up, &mut dn);
        assert!(u_dn && !gap_dn);

        // Mirrored price_change carrying both UP and DN entries + removal (size "0")
        let delta = serde_json::json!({
            "event_type": "price_change",
            "price_changes": [
                {"asset_id": "UP_TOK", "side": "SELL", "price": "0.57", "size": "0", "seq": 1},
                {"asset_id": "UP_TOK", "side": "SELL", "price": "0.58", "size": "15", "seq": 2},
                {"asset_id": "DN_TOK", "side": "BUY", "price": "0.42", "size": "30", "seq": 1}
            ]
        });
        let (u2, gap2) = process_clob_event(&delta, "UP_TOK", "DN_TOK", &mut up, &mut dn);
        assert!(u2 && !gap2);
        assert_eq!(up.top_asks(1)[0].price, 0.58);
        assert_eq!(up.top_asks(1)[0].size, 15.0);
        assert_eq!(dn.top_bids(1)[0].price, 0.42);
        assert_eq!(dn.top_asks(1)[0].price, 0.43);

        // Out-of-order stale seq (seq=1 <= last_seq=2) must be ignored
        let stale = serde_json::json!({
            "event_type": "price_change",
            "price_changes": [
                {"asset_id": "UP_TOK", "side": "SELL", "price": "0.58", "size": "999", "seq": 1}
            ]
        });
        let (u3, gap3) = process_clob_event(&stale, "UP_TOK", "DN_TOK", &mut up, &mut dn);
        assert!(!u3 && !gap3);
        assert_eq!(up.top_asks(1)[0].size, 15.0);
    }

    #[test]
    fn resolve_up_down_indices_handles_normal_and_reversed_outcomes() {
        let normal = serde_json::json!({ "outcomes": ["Up", "Down"] });
        assert_eq!(resolve_up_down_indices(&normal), (0, 1));

        let reversed = serde_json::json!({ "outcomes": "[\"Down\", \"Up\"]" });
        assert_eq!(resolve_up_down_indices(&reversed), (1, 0));

        let missing = serde_json::json!({});
        assert_eq!(resolve_up_down_indices(&missing), (0, 1));
    }

    #[test]
    fn prunes_oldest_raw_tick_files_keeping_latest_n_days() {
        let dir = format!("/tmp/pm_raw_prune_test_{}", uuid::Uuid::new_v4());
        fs::create_dir_all(&dir).unwrap();
        for name in [
            "ticks_20261224.jsonl",
            "ticks_20261225.jsonl",
            "ticks_20261226.jsonl",
            "ticks_20261227.jsonl",
            "ticks_20261228.jsonl",
            "shadow.db",
        ] {
            fs::write(format!("{}/{}", dir, name), "x").unwrap();
        }
        let removed = prune_old_raw_ticks(&dir, 3);
        assert_eq!(removed, 2);
        assert!(!std::path::Path::new(&format!("{}/ticks_20261224.jsonl", dir)).exists());
        assert!(!std::path::Path::new(&format!("{}/ticks_20261225.jsonl", dir)).exists());
        assert!(std::path::Path::new(&format!("{}/ticks_20261226.jsonl", dir)).exists());
        assert!(std::path::Path::new(&format!("{}/ticks_20261227.jsonl", dir)).exists());
        assert!(std::path::Path::new(&format!("{}/ticks_20261228.jsonl", dir)).exists());
        assert!(std::path::Path::new(&format!("{}/shadow.db", dir)).exists());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parses_binance_combined_usdt_and_usdc_book_ticker_frames() {
        let usdt_msg = r#"{"stream":"btcusdt@bookTicker","data":{"s":"BTCUSDT","b":"48100.00","a":"48100.10","E":1798584000123}}"#;
        let (is_usdc, b, a, ex) = parse_binance_book_ticker(usdt_msg).unwrap();
        assert!(!is_usdc);
        assert!((b - 48100.0).abs() < 1e-9);
        assert!((a - 48100.1).abs() < 1e-9);
        assert!((ex.unwrap() - 1798584000.123).abs() < 1e-6);

        let usdc_msg = r#"{"stream":"btcusdc@bookTicker","data":{"s":"BTCUSDC","b":"48060.00","a":"48060.20"}}"#;
        let (is_usdc2, b2, a2, ex2) = parse_binance_book_ticker(usdc_msg).unwrap();
        assert!(is_usdc2);
        assert!((b2 - 48060.0).abs() < 1e-9);
        assert!((a2 - 48060.2).abs() < 1e-9);
        assert!(ex2.is_none());

        let eth_usdt = r#"{"stream":"ethusdt@bookTicker","data":{"s":"ETHUSDT","b":"1538.10","a":"1538.15"}}"#;
        let (is_usdc3, b3, a3, _) = parse_binance_book_ticker(eth_usdt).unwrap();
        assert!(!is_usdc3);
        assert!((b3 - 1538.10).abs() < 1e-9);
        assert!((a3 - 1538.15).abs() < 1e-9);

        let eth_usdc = r#"{"stream":"ethusdc@bookTicker","data":{"s":"ETHUSDC","b":"1537.50","a":"1537.55"}}"#;
        let (is_usdc4, b4, a4, _) = parse_binance_book_ticker(eth_usdc).unwrap();
        assert!(is_usdc4);
        assert!((b4 - 1537.50).abs() < 1e-9);
        assert!((a4 - 1537.55).abs() < 1e-9);
    }

    #[test]
    fn composite_50_50_usdt_usdc_is_immune_to_coinbase_basis_drift() {
        let cfg = crate::config::AppConfig::from_env().unwrap();
        let tmp = format!("/tmp/pm_feeds_comp_test_{}.db", uuid::Uuid::new_v4());
        let conn = db::init_db(&tmp).unwrap();
        let mut inner = InnerState {
            binance: Some(CexQuote {
                bid: 47954.0,
                ask: 47954.0,
                mid: 47954.0,
                spread: 0.0,
                exchange_ts: None,
                recv_ts: 1000.0,
                alive_ts: 1000.0,
            }),
            binance_usdc: Some(CexQuote {
                bid: 47906.0,
                ask: 47906.0,
                mid: 47906.0,
                spread: 0.0,
                exchange_ts: None,
                recv_ts: 1000.0,
                alive_ts: 1000.0,
            }),
            coinbase: Some(CexQuote {
                bid: 47892.0,
                ask: 47892.0,
                mid: 47892.0,
                spread: 0.0,
                exchange_ts: None,
                recv_ts: 1000.0,
                alive_ts: 1000.0,
            }),
            active_window: None,
            vol_tracker: crate::pricing::EwmaVolTracker::new(cfg.ewma_lambda, cfg.sigma_min),
            calibration: crate::pricing::CalibrationModel::default(),
            bandit: crate::defense::BanditManager::new(cfg.base_edge),
            watchdog: crate::defense::HardWatchdog::new(
                cfg.initial_bankroll,
                cfg.watchdog_max_daily_drawdown_pct,
                cfg.watchdog_max_consec_losses,
            ),
            db: conn,
            last_feed_healthy: true,
            last_spot_mid: 0.0,
            last_spot_spread: 0.0,
            ema_basis_bn_cb: None,
            last_inst_basis: None,
            ema_basis_usdt_usdc: None,
            last_inst_basis_usdt_usdc: None,
            last_usdt_usdc_basis_sec: None,
            ema_basis_cex_chainlink: None,
            plan_c_bankroll: 200.0,
            plan_b_bankroll: 200.0,
            maker_bankroll: 200.0,
            active_maker_order: None,
            active_maker_up: None,
            active_maker_dn: None,
            maker_window_inv: std::collections::HashMap::new(),
            perp_asset_hist: std::collections::VecDeque::new(),
            perp_btc_hist: std::collections::VecDeque::new(),
            perp_last_recv_ts: 0.0,
            filled_window_dir: std::collections::HashMap::new(),
            price_history_1s: std::collections::VecDeque::new(),
            candle_twap_fallback: std::collections::BTreeMap::new(),
            last_eval: None,
            last_eval_us: 0,
            clob_rtt: crate::state::ClobRttProbeState::new(true),
            recent_exec_latencies: std::collections::VecDeque::new(),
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
            extra_assets: std::collections::HashMap::new(),
            bucket_exposure_usd: std::collections::HashMap::new(),
            bucket_trade_count: std::collections::HashMap::new(),
        };

        update_spot_composite_locked(&mut inner, 1000.0);
        let mid_open = inner.last_spot_mid;
        assert!((mid_open - 47906.0).abs() < 1e-6);

        // Simulate window 577700: Coinbase jumps +$9.00 on local premium while Binance USDT/USDC are flat
        inner.coinbase.as_mut().unwrap().mid = 47901.0;
        inner.coinbase.as_mut().unwrap().recv_ts = 1001.0;
        inner.binance.as_mut().unwrap().recv_ts = 1001.0;
        inner.binance_usdc.as_mut().unwrap().recv_ts = 1001.0;
        update_spot_composite_locked(&mut inner, 1001.0);
        assert!(
            (inner.last_spot_mid - mid_open).abs() < 1e-9,
            "Coinbase basis swing must not move 50/50 USDT+USDC composite (got delta={})",
            inner.last_spot_mid - mid_open
        );

        let _ = fs::remove_file(&tmp);
        let _ = fs::remove_file(format!("{tmp}-wal"));
        let _ = fs::remove_file(format!("{tmp}-shm"));
    }
}
