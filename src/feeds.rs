use crate::db;
use crate::simulator::BookLevel;
use crate::state::{ActiveWindow, AppState, CexQuote};
use futures_util::{SinkExt, StreamExt};
use serde_json::Value;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::time::Duration;
use tokio_tungstenite::{connect_async, tungstenite::Message};
use tracing::{info, warn};

fn now_sec() -> f64 {
    chrono::Utc::now().timestamp_millis() as f64 / 1000.0
}

/// Basis-neutral BTC/USD composite spot:
/// Anchors to Coinbase BTC-USD (matches Chainlink BTC/USD without USDT basis distortion),
/// and blends 35% basis-adjusted Binance BTC/USDT for lower-latency lead-lag reaction.
fn update_spot_composite(state: &AppState) {
    let ts = now_sec();
    let sec = ts.floor() as i64;
    let mut inner = state.inner.lock().unwrap();

    // Update rolling basis EMA only when both venues have fresh quotes (< 3s)
    if let (Some(b), Some(c)) = (&inner.binance, &inner.coinbase) {
        if (ts - b.recv_ts) < 3.0 && (ts - c.recv_ts) < 3.0 {
            let inst_basis = b.mid - c.mid;
            let next = match inner.ema_basis_bn_cb {
                Some(prev) => 0.98 * prev + 0.02 * inst_basis,
                None => inst_basis,
            };
            inner.ema_basis_bn_cb = Some(next);
        }
    }

    let (mid, spread) = match (&inner.binance, &inner.coinbase) {
        (Some(b), Some(c)) => {
            let basis = inner.ema_basis_bn_cb.unwrap_or(b.mid - c.mid);
            let bn_usd = b.mid - basis;
            let comp_mid = 0.65 * c.mid + 0.35 * bn_usd;
            let comp_spread = 0.65 * c.spread + 0.35 * b.spread;
            (comp_mid, comp_spread)
        }
        (None, Some(c)) => (c.mid, c.spread),
        (Some(b), None) => {
            let basis = inner.ema_basis_bn_cb.unwrap_or(0.0);
            (b.mid - basis, b.spread)
        }
        (None, None) => return,
    };

    inner.last_spot_mid = mid;
    inner.last_spot_spread = spread;
    inner.record_price_1s(sec, mid);
    inner.vol_tracker.update_1s(mid, sec);
}

/// Seeds volatility regimes & recent 1m TWAP60 fallback from Coinbase BTC-USD public candles.
pub async fn seed_candles_from_coinbase(state: AppState) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(8))
        .user_agent("pm-btc5m-shadow/0.2")
        .build()
        .expect("reqwest client");

    let url = "https://api.exchange.coinbase.com/products/BTC-USD/candles?granularity=60";
    match client.get(url).send().await {
        Ok(resp) if resp.status().is_success() => {
            if let Ok(rows) = resp.json::<Vec<Vec<f64>>>().await {
                // Coinbase returns [time, low, high, open, close, volume] newest first
                let mut parsed: Vec<(i64, f64, f64)> = rows
                    .into_iter()
                    .filter(|r| r.len() >= 5)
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
                    "Seeded {} Coinbase 1m BTC-USD candles | sigma={:.6} | vol_q={:.2}",
                    closes.len(),
                    inner.vol_tracker.current_sigma(),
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

/// Read-only Binance BTC/USDT bookTicker WebSocket feed.
pub async fn run_binance_feed(state: AppState) {
    let url = "wss://stream.binance.com:9443/ws/btcusdt@bookTicker";
    loop {
        info!("Connecting read-only Binance WS: {}", url);
        match connect_async(url).await {
            Ok((mut ws, _)) => {
                info!("Binance WS connected");
                while let Some(msg) = ws.next().await {
                    match msg {
                        Ok(Message::Text(txt)) => {
                            if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                                let bid = v["b"].as_str().and_then(|s| s.parse::<f64>().ok());
                                let ask = v["a"].as_str().and_then(|s| s.parse::<f64>().ok());
                                if let (Some(b), Some(a)) = (bid, ask) {
                                    let recv = now_sec();
                                    let mid = (b + a) * 0.5;
                                    let quote = CexQuote {
                                        bid: b,
                                        ask: a,
                                        mid,
                                        spread: (a - b).max(0.0),
                                        exchange_ts: recv,
                                        recv_ts: recv,
                                    };
                                    {
                                        let mut inner = state.inner.lock().unwrap();
                                        inner.binance = Some(quote);
                                    }
                                    update_spot_composite(&state);
                                }
                            }
                        }
                        Ok(Message::Ping(p)) => {
                            let _ = ws.send(Message::Pong(p)).await;
                        }
                        Err(e) => {
                            warn!("Binance WS read error: {}", e);
                            break;
                        }
                        _ => {}
                    }
                }
            }
            Err(e) => {
                warn!("Binance WS connect failed: {}", e);
            }
        }
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}

/// Read-only Coinbase BTC-USD ticker + heartbeat WebSocket feed.
pub async fn run_coinbase_feed(state: AppState) {
    let url = "wss://ws-feed.exchange.coinbase.com";
    loop {
        info!("Connecting read-only Coinbase WS: {}", url);
        match connect_async(url).await {
            Ok((mut ws, _)) => {
                let sub = serde_json::json!({
                    "type": "subscribe",
                    "product_ids": ["BTC-USD"],
                    "channels": ["ticker", "heartbeat"]
                });
                if let Err(e) = ws.send(Message::Text(sub.to_string())).await {
                    warn!("Coinbase subscribe error: {}", e);
                } else {
                    info!("Coinbase WS connected & subscribed BTC-USD (ticker+heartbeat)");
                    while let Some(msg) = ws.next().await {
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
                                                let recv = now_sec();
                                                let mid = (b + a) * 0.5;
                                                let quote = CexQuote {
                                                    bid: b,
                                                    ask: a,
                                                    mid,
                                                    spread: (a - b).max(0.0),
                                                    exchange_ts: recv,
                                                    recv_ts: recv,
                                                };
                                                {
                                                    let mut inner = state.inner.lock().unwrap();
                                                    inner.coinbase = Some(quote);
                                                }
                                                update_spot_composite(&state);
                                            }
                                        }
                                        Some("heartbeat") => {
                                            // Keep recv_ts alive during calm markets so Fail-Closed doesn't flicker
                                            let recv = now_sec();
                                            let mut inner = state.inner.lock().unwrap();
                                            if let Some(q) = inner.coinbase.as_mut() {
                                                q.recv_ts = recv;
                                            }
                                        }
                                        _ => {}
                                    }
                                }
                            }
                            Ok(Message::Ping(p)) => {
                                let _ = ws.send(Message::Pong(p)).await;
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
            Err(e) => {
                warn!("Coinbase WS connect failed: {}", e);
            }
        }
        tokio::time::sleep(Duration::from_secs(3)).await;
    }
}

fn parse_levels(arr: Option<&Vec<Value>>, sort_asc: bool) -> Vec<BookLevel> {
    let mut out = Vec::new();
    if let Some(items) = arr {
        for item in items {
            let p = item["price"].as_str().and_then(|s| s.parse::<f64>().ok());
            let s = item["size"].as_str().and_then(|s| s.parse::<f64>().ok());
            if let (Some(price), Some(size)) = (p, s) {
                if price > 0.0 && price < 1.0 && size > 0.0 {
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

/// Discovers active Polymarket BTC 5m market via Gamma REST API and polls UP/DOWN CLOB L2 books every 1s concurrently.
pub async fn run_polymarket_poller(state: AppState) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(4))
        .user_agent("pm-btc5m-shadow/0.2")
        .build()
        .expect("reqwest client");

    let mut cached_slug = String::new();
    let mut cached_cond = String::new();
    let mut cached_up = String::new();
    let mut cached_dn = String::new();

    loop {
        let now = now_sec();
        let bucket_start = (now as i64 / 300) * 300;
        let slug = format!("btc-updown-5m-{}", bucket_start);

        if cached_slug != slug || cached_up.is_empty() || cached_dn.is_empty() {
            let gamma_url = format!("https://gamma-api.polymarket.com/markets?slug={}", slug);
            if let Ok(resp) = client.get(&gamma_url).send().await {
                if let Ok(markets) = resp.json::<Vec<Value>>().await {
                    if let Some(mkt) = markets.first() {
                        let cond_id = mkt["conditionId"].as_str().unwrap_or(&slug).to_string();
                        let tokens_raw = mkt["clobTokenIds"].as_str().unwrap_or("[]");
                        let token_ids: Vec<String> =
                            serde_json::from_str(tokens_raw).unwrap_or_default();
                        if token_ids.len() >= 2 {
                            cached_slug = slug.clone();
                            cached_cond = cond_id;
                            cached_up = token_ids[0].clone();
                            cached_dn = token_ids[1].clone();
                            info!("Discovered active window: {}", cached_slug);
                        }
                    }
                }
            }
        }

        if cached_slug == slug && !cached_up.is_empty() && !cached_dn.is_empty() {
            let up_url = format!("https://clob.polymarket.com/book?token_id={}", cached_up);
            let dn_url = format!("https://clob.polymarket.com/book?token_id={}", cached_dn);
            let (up_res, dn_res) = tokio::join!(client.get(&up_url).send(), client.get(&dn_url).send());

            let mut up_asks = Vec::new();
            let mut up_bids = Vec::new();
            let mut down_asks = Vec::new();
            let mut down_bids = Vec::new();
            let mut got_book = false;

            if let Ok(r) = up_res {
                if let Ok(b) = r.json::<Value>().await {
                    up_asks = parse_levels(b["asks"].as_array(), true);
                    up_bids = parse_levels(b["bids"].as_array(), false);
                    got_book = true;
                }
            }
            if let Ok(r) = dn_res {
                if let Ok(b) = r.json::<Value>().await {
                    down_asks = parse_levels(b["asks"].as_array(), true);
                    down_bids = parse_levels(b["bids"].as_array(), false);
                    got_book = true;
                }
            }

            if got_book {
                let mut inner = state.inner.lock().unwrap();
                let is_new = inner
                    .active_window
                    .as_ref()
                    .map(|w| w.window_id != slug)
                    .unwrap_or(true);

                // Strike K = trailing TWAP60 at open_ts (from 1s buffer or Coinbase 1m candle seed)
                let strike_k = if is_new {
                    inner.twap60_at(bucket_start).or_else(|| {
                        if inner.coinbase.is_some() && inner.last_spot_mid > 0.0 {
                            Some(inner.last_spot_mid)
                        } else {
                            None
                        }
                    })
                } else {
                    inner
                        .active_window
                        .as_ref()
                        .and_then(|w| w.strike_k)
                        .or_else(|| inner.twap60_at(bucket_start))
                        .or_else(|| {
                            if inner.coinbase.is_some() && inner.last_spot_mid > 0.0 {
                                Some(inner.last_spot_mid)
                            } else {
                                None
                            }
                        })
                };

                let book_ts = now_sec();
                let win = ActiveWindow {
                    window_id: slug.clone(),
                    condition_id: cached_cond.clone(),
                    up_token_id: cached_up.clone(),
                    down_token_id: cached_dn.clone(),
                    open_ts: bucket_start as f64,
                    close_ts: (bucket_start + 300) as f64,
                    strike_k,
                    up_asks,
                    up_bids,
                    down_asks,
                    down_bids,
                    last_book_ts: book_ts,
                };
                let _ = inner.db.execute(
                    r#"
                    INSERT INTO market_windows (
                        window_id, condition_id, up_token_id, down_token_id,
                        open_ts, close_ts, strike_k, status, updated_at
                    ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'ACTIVE', ?8)
                    ON CONFLICT(window_id) DO UPDATE SET
                        strike_k = COALESCE(market_windows.strike_k, excluded.strike_k),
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
                        book_ts
                    ],
                );
                inner.active_window = Some(win);
            }
        }

        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}

/// Polls Polymarket Gamma /events API for closed windows to fetch official Chainlink TWAP60 resolution.
pub async fn run_settlement_poller(state: AppState) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(6))
        .user_agent("pm-btc5m-shadow/0.2")
        .build()
        .expect("reqwest client");

    loop {
        let now = now_sec();
        let pending: Vec<String> = {
            let inner = state.inner.lock().unwrap();
            let res = match inner.db.prepare(
                "SELECT window_id FROM market_windows WHERE status = 'ACTIVE' AND close_ts <= ?1 AND outcome IS NULL LIMIT 10",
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
                        let prices_str = mkt["outcomePrices"].as_str().unwrap_or("[]");
                        let prices: Vec<String> =
                            serde_json::from_str(prices_str).unwrap_or_default();
                        if closed && prices.len() >= 2 {
                            let official = if prices[0] == "1" {
                                Some(1i64)
                            } else if prices[1] == "1" {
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

/// Asynchronous raw JSONL recorder + Fail-Closed health state transition logger.
pub async fn run_raw_recorder(state: AppState) {
    let raw_dir = state.cfg.raw_dir();
    let _ = fs::create_dir_all(&raw_dir);

    loop {
        let health = state.feed_health();
        {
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
            }

            let date = chrono::Utc::now().format("%Y%m%d").to_string();
            let path = format!("{}/ticks_{}.jsonl", raw_dir, date);
            let record = serde_json::json!({
                "ts": now_sec(),
                "spot_mid": inner.last_spot_mid,
                "spot_spread": inner.last_spot_spread,
                "basis_bn_cb": inner.ema_basis_bn_cb,
                "sigma_ewma": inner.vol_tracker.current_sigma(),
                "vol_quantile": inner.vol_tracker.current_quantile(),
                "feed_health": health,
                "window_id": inner.active_window.as_ref().map(|w| &w.window_id),
                "strike_k": inner.active_window.as_ref().and_then(|w| w.strike_k),
                "up_best_ask": inner.active_window.as_ref().and_then(|w| w.up_asks.first()).map(|l| l.price),
                "down_best_ask": inner.active_window.as_ref().and_then(|w| w.down_asks.first()).map(|l| l.price),
            });
            if let Ok(mut f) = OpenOptions::new().create(true).append(true).open(&path) {
                let _ = writeln!(f, "{}", record);
            }
        }
        tokio::time::sleep(Duration::from_secs(1)).await;
    }
}
