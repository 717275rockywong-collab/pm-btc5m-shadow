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

fn update_spot_composite(state: &AppState) {
    let mut inner = state.inner.lock().unwrap();
    let (mid, spread) = match (&inner.binance, &inner.coinbase) {
        (Some(b), Some(c)) => ((b.mid + c.mid) * 0.5, (b.spread + c.spread) * 0.5),
        (Some(b), None) => (b.mid, b.spread),
        (None, Some(c)) => (c.mid, c.spread),
        (None, None) => return,
    };
    let ts = now_sec();
    inner.last_spot_mid = mid;
    inner.last_spot_spread = spread;
    inner.vol_tracker.update(mid, ts);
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

/// Read-only Coinbase BTC-USD ticker WebSocket feed.
pub async fn run_coinbase_feed(state: AppState) {
    let url = "wss://ws-feed.exchange.coinbase.com";
    loop {
        info!("Connecting read-only Coinbase WS: {}", url);
        match connect_async(url).await {
            Ok((mut ws, _)) => {
                let sub = serde_json::json!({
                    "type": "subscribe",
                    "product_ids": ["BTC-USD"],
                    "channels": ["ticker"]
                });
                if let Err(e) = ws.send(Message::Text(sub.to_string())).await {
                    warn!("Coinbase subscribe error: {}", e);
                } else {
                    info!("Coinbase WS connected & subscribed BTC-USD");
                    while let Some(msg) = ws.next().await {
                        match msg {
                            Ok(Message::Text(txt)) => {
                                if let Ok(v) = serde_json::from_str::<Value>(&txt) {
                                    if v["type"].as_str() == Some("ticker") {
                                        let bid = v["best_bid"].as_str().and_then(|s| s.parse::<f64>().ok());
                                        let ask = v["best_ask"].as_str().and_then(|s| s.parse::<f64>().ok());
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

/// Discovers active Polymarket BTC 5m market via public Gamma REST API and polls CLOB L2 books (read-only).
pub async fn run_polymarket_poller(state: AppState) {
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(5))
        .build()
        .expect("reqwest client");

    loop {
        let now = now_sec();
        // Current 5-minute epoch bucket (300s)
        let bucket_start = (now as i64 / 300) * 300;
        let slug = format!("btc-updown-5m-{}", bucket_start);
        let gamma_url = format!("https://gamma-api.polymarket.com/markets?slug={}", slug);

        if let Ok(resp) = client.get(&gamma_url).send().await {
            if let Ok(markets) = resp.json::<Vec<Value>>().await {
                if let Some(mkt) = markets.first() {
                    let cond_id = mkt["conditionId"].as_str().unwrap_or(&slug).to_string();
                    let tokens_raw = mkt["clobTokenIds"].as_str().unwrap_or("[]");
                    let token_ids: Vec<String> = serde_json::from_str(tokens_raw).unwrap_or_default();
                    if token_ids.len() >= 2 {
                        let up_id = token_ids[0].clone();
                        let down_id = token_ids[1].clone();

                        let mut up_asks = Vec::new();
                        let mut up_bids = Vec::new();
                        let mut down_asks = Vec::new();
                        let mut down_bids = Vec::new();

                        if let Ok(r) = client
                            .get(format!("https://clob.polymarket.com/book?token_id={}", up_id))
                            .send()
                            .await
                        {
                            if let Ok(b) = r.json::<Value>().await {
                                up_asks = parse_levels(b["asks"].as_array(), true);
                                up_bids = parse_levels(b["bids"].as_array(), false);
                            }
                        }

                        if let Ok(r) = client
                            .get(format!("https://clob.polymarket.com/book?token_id={}", down_id))
                            .send()
                            .await
                        {
                            if let Ok(b) = r.json::<Value>().await {
                                down_asks = parse_levels(b["asks"].as_array(), true);
                                down_bids = parse_levels(b["bids"].as_array(), false);
                            }
                        }

                        let mut inner = state.inner.lock().unwrap();
                        let is_new = inner
                            .active_window
                            .as_ref()
                            .map(|w| w.window_id != slug)
                            .unwrap_or(true);
                        let both_ready = inner.binance.is_some() && inner.coinbase.is_some();
                        let strike_k = if is_new {
                            if both_ready && inner.last_spot_mid > 0.0 {
                                Some(inner.last_spot_mid)
                            } else {
                                None
                            }
                        } else {
                            inner.active_window.as_ref().and_then(|w| w.strike_k).or_else(|| {
                                if both_ready && inner.last_spot_mid > 0.0 {
                                    Some(inner.last_spot_mid)
                                } else {
                                    None
                                }
                            })
                        };

                        let book_ts = now_sec();
                        let win = ActiveWindow {
                            window_id: slug.clone(),
                            condition_id: cond_id.clone(),
                            up_token_id: up_id.clone(),
                            down_token_id: down_id.clone(),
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
            }
        }

        tokio::time::sleep(Duration::from_secs(2)).await;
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
