use crate::db::{build_launch_gates, compute_ledger_metrics};
use crate::state::AppState;
use chrono::{FixedOffset, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use std::time::Duration;
use tokio::sync::mpsc;
use tracing::{info, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NotifyPriority {
    Normal, // Discord regular embed / Bark active / ntfy priority=3
    High,   // Discord alert content + red/amber embed / Bark timeSensitive / ntfy priority=4
}

#[derive(Debug, Clone)]
pub struct NotifyMessage {
    pub title: String,
    pub body: String,
    pub priority: NotifyPriority,
    pub tag: &'static str,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NotificationTelemetry {
    pub discord_enabled: bool,
    pub bark_enabled: bool,
    pub ntfy_enabled: bool,
    pub notify_on_fill: bool,
    pub notify_on_settle: bool,
    pub notify_on_alert: bool,
    pub summary_interval_mins: u64,
    pub sent_count: u64,
    pub failed_count: u64,
}

fn is_safe_webhook_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    (lower.starts_with("https://") || lower.starts_with("http://"))
        && !lower.contains("polymarket.com")
}

/// Validates and normalizes a Discord Webhook URL
/// (e.g. `https://discord.com/api/webhooks/<id>/<token>` or with `?thread_id=...`).
/// Rejects empty, non-HTTP(S), missing `/api/webhooks/` path, or any Polymarket host URL.
pub fn normalize_discord_webhook_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if !is_safe_webhook_url(trimmed) {
        return None;
    }
    let path_only = trimmed.split('?').next().unwrap_or(trimmed).trim_end_matches('/');
    let lower = path_only.to_ascii_lowercase();
    let (_, after) = lower.split_once("/api/webhooks/")?;
    let mut segs = after.split('/').filter(|s| !s.is_empty());
    let _id = segs.next()?;
    let _token = segs.next()?;
    Some(trimmed.to_string())
}

/// Normalizes a user-provided Bark URL (e.g. `https://api.day.app/<KEY>` or a copied
/// Bark sample URL `https://api.day.app/<KEY>/測試內容`) into the clean push base URL.
/// Rejects empty, non-HTTP(S), or any Polymarket host URLs (strict read-only guard).
pub fn normalize_bark_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_end_matches('/');
    if !is_safe_webhook_url(trimmed) {
        return None;
    }
    let (scheme, rest) = trimmed.split_once("://")?;
    let mut parts = rest.split('/').filter(|s| !s.is_empty());
    let host = parts.next()?;
    let key = parts.next()?;
    if host.eq_ignore_ascii_case("api.day.app") {
        Some(format!("{scheme}://{host}/{key}"))
    } else {
        Some(trimmed.to_string())
    }
}

/// Splits a user-provided ntfy topic URL (e.g. `https://ntfy.sh/my-secret-topic`) into
/// `(base_url, topic)` for ntfy's native UTF-8 JSON publish endpoint (`POST <base_url>`).
pub fn split_ntfy_url(raw: &str) -> Option<(String, String)> {
    let trimmed = raw.trim().trim_end_matches('/');
    if !is_safe_webhook_url(trimmed) {
        return None;
    }
    let (scheme, rest) = trimmed.split_once("://")?;
    let (host, path) = rest.split_once('/')?;
    let topic = path.trim_matches('/');
    if host.is_empty() || topic.is_empty() || topic.contains('/') {
        return None;
    }
    Some((format!("{scheme}://{host}"), topic.to_string()))
}

fn discord_embed_color(msg: &NotifyMessage) -> u32 {
    match msg.tag {
        "white_check_mark" | "green_circle" => 0x10B981, // Emerald green (win / recovery)
        "x" | "rotating_light" => 0xEF4444,              // Red (loss / critical alert)
        "warning" => 0xF59E0B,                           // Amber (SOFT_BAN warning)
        "zap" => 0x0EA5E9,                               // Sky blue (order fill)
        _ => 0x6366F1,                                   // Indigo (summary / startup)
    }
}

pub fn build_discord_payload(msg: &NotifyMessage) -> serde_json::Value {
    let ts_iso = Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true);
    let embed = serde_json::json!({
        "title": msg.title,
        "description": msg.body,
        "color": discord_embed_color(msg),
        "footer": {
            "text": "pm-btc5m-shadow | SHADOW_READ_ONLY"
        },
        "timestamp": ts_iso,
    });
    if msg.priority == NotifyPriority::High {
        serde_json::json!({
            "username": "BTC 5m Shadow Engine",
            "content": "🚨 **高優先級警報**",
            "embeds": [embed],
        })
    } else {
        serde_json::json!({
            "username": "BTC 5m Shadow Engine",
            "embeds": [embed],
        })
    }
}

pub fn build_bark_payload(msg: &NotifyMessage) -> serde_json::Value {
    let level = match msg.priority {
        NotifyPriority::Normal => "active",
        NotifyPriority::High => "timeSensitive",
    };
    serde_json::json!({
        "title": msg.title,
        "body": msg.body,
        "group": "pm-btc5m-shadow",
        "level": level,
    })
}

pub fn build_ntfy_payload(topic: &str, msg: &NotifyMessage) -> serde_json::Value {
    let priority = match msg.priority {
        NotifyPriority::Normal => 3,
        NotifyPriority::High => 4,
    };
    serde_json::json!({
        "topic": topic,
        "title": msg.title,
        "message": msg.body,
        "priority": priority,
        "tags": [msg.tag],
    })
}

fn format_hkt_now() -> String {
    let hkt = FixedOffset::east_opt(8 * 3600).unwrap();
    Utc::now()
        .with_timezone(&hkt)
        .format("%m/%d %H:%M")
        .to_string()
}

fn build_periodic_summary(state: &AppState) -> NotifyMessage {
    let now_ts = Utc::now().timestamp_millis() as f64 / 1000.0;
    let initial = state.cfg.initial_bankroll;
    let epoch = state.cfg.ledger_epoch.clone();
    let health = state.feed_health();

    let (plan_c, maker, wd_locked, rtt_str, sim_p50, gates_passed, gates_total) = {
        let inner = state.inner.lock().unwrap();
        let pc = compute_ledger_metrics(&inner.db, "plan_c", initial).unwrap_or_default();
        let mk = compute_ledger_metrics(&inner.db, "maker", initial).unwrap_or_default();
        let gates = build_launch_gates(&pc, initial);
        let passed = gates.iter().filter(|g| g.passed).count();
        let el = inner.execution_latency_snapshot(now_ts);
        let rtt = el
            .probe
            .ewma_rtt_ms
            .map(|v| format!("{v:.0}ms"))
            .unwrap_or_else(|| el.probe.status.clone());
        (
            pc,
            mk,
            inner.watchdog.kill_switch_active,
            rtt,
            el.p50_ms,
            passed,
            gates.len(),
        )
    };

    let pnl_sign = if plan_c.net_pnl >= 0.0 { "+" } else { "" };
    let mk_sign = if maker.net_pnl >= 0.0 { "+" } else { "" };
    let hkt_now = format_hkt_now();
    let wd_txt = if wd_locked { "LOCKED" } else { "OK" };
    let lat_txt = if sim_p50 > 0 {
        format!("p50={sim_p50}ms")
    } else {
        "--".to_string()
    };

    NotifyMessage {
        title: format!("📊 BTC 5m 戰報 ({hkt_now} HKT)"),
        body: format!(
            "紀元: `{epoch}`\n方案 C: **{pnl_sign}${:.2}** | 本金 `${:.2}`\n進度: **{}/100 筆** | 勝率 `{:.1}%` (預測 `{:.1}%`)\n回撤: `${:.2}` / `$8.00` | 閘門: **{gates_passed}/{gates_total} PASS**\nMaker 對照: `{mk_sign}${:.2}` ({} 筆)\nCLOB RTT: `{rtt_str}` | 模擬延遲: `{lat_txt}` | `{}` | WD `{wd_txt}`",
            plan_c.net_pnl,
            plan_c.bankroll,
            plan_c.settled_trades,
            plan_c.actual_win_rate_pct,
            plan_c.avg_pred_prob_pct,
            plan_c.max_drawdown_usd,
            maker.net_pnl,
            maker.settled_trades,
            health.status,
        ),
        priority: NotifyPriority::Normal,
        tag: "bar_chart",
    }
}

async fn send_to_channels(
    client: &reqwest::Client,
    discord_url: Option<&str>,
    bark_url: Option<&str>,
    ntfy_target: Option<&(String, String)>,
    ntfy_token: Option<&str>,
    msg: &NotifyMessage,
) -> (u64, u64) {
    let mut ok_cnt = 0u64;
    let mut fail_cnt = 0u64;

    if let Some(url) = discord_url {
        let payload = build_discord_payload(msg);
        match client.post(url).json(&payload).send().await {
            Ok(resp) if resp.status().is_success() => {
                ok_cnt += 1;
            }
            Ok(resp) => {
                fail_cnt += 1;
                warn!(
                    "[NOTIFIER] Discord webhook failed with HTTP {}",
                    resp.status().as_u16()
                );
            }
            Err(e) => {
                fail_cnt += 1;
                warn!("[NOTIFIER] Discord webhook request error: {}", e);
            }
        }
    }

    if let Some(url) = bark_url {
        let payload = build_bark_payload(msg);
        match client.post(url).json(&payload).send().await {
            Ok(resp) if resp.status().is_success() => {
                ok_cnt += 1;
            }
            Ok(resp) => {
                fail_cnt += 1;
                warn!(
                    "[NOTIFIER] Bark push failed with HTTP {}",
                    resp.status().as_u16()
                );
            }
            Err(e) => {
                fail_cnt += 1;
                warn!("[NOTIFIER] Bark push request error: {}", e);
            }
        }
    }

    if let Some((base_url, topic)) = ntfy_target {
        let payload = build_ntfy_payload(topic, msg);
        let mut req = client.post(base_url).json(&payload);
        if let Some(tok) = ntfy_token {
            req = req.bearer_auth(tok);
        }
        match req.send().await {
            Ok(resp) if resp.status().is_success() => {
                ok_cnt += 1;
            }
            Ok(resp) => {
                fail_cnt += 1;
                warn!(
                    "[NOTIFIER] ntfy push failed with HTTP {}",
                    resp.status().as_u16()
                );
            }
            Err(e) => {
                fail_cnt += 1;
                warn!("[NOTIFIER] ntfy push request error: {}", e);
            }
        }
    }

    (ok_cnt, fail_cnt)
}

/// Async background notification worker for Discord Webhook (and optional Bark / ntfy.sh).
/// Never blocks the trading engine; secrets are never logged or exposed via API.
pub async fn run_notifier(state: AppState, mut rx: mpsc::Receiver<NotifyMessage>) {
    let discord_url = state
        .cfg
        .discord_webhook_url
        .as_deref()
        .and_then(normalize_discord_webhook_url);
    let bark_url = state
        .cfg
        .bark_url
        .as_deref()
        .and_then(normalize_bark_url);
    let ntfy_target = state
        .cfg
        .ntfy_url
        .as_deref()
        .and_then(split_ntfy_url);
    let ntfy_token = state.cfg.ntfy_token.clone();

    if discord_url.is_none() && bark_url.is_none() && ntfy_target.is_none() {
        info!(
            "Push notifier inactive (set DISCORD_WEBHOOK_URL, BARK_URL, or NTFY_URL via `fly secrets set` to enable alerts)"
        );
        while rx.recv().await.is_some() {}
        return;
    }

    info!(
        "Push notifier active | discord={} | bark={} | ntfy={} | fill={} | settle={} | alert={} | summary={}m",
        discord_url.is_some(),
        bark_url.is_some(),
        ntfy_target.is_some(),
        state.cfg.notify_on_fill,
        state.cfg.notify_on_settle,
        state.cfg.notify_on_alert,
        state.cfg.notify_summary_interval_mins
    );

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(6))
        .user_agent("pm-btc5m-shadow-notifier/0.1")
        .build()
        .expect("notifier reqwest client");

    // Send one clean startup confirmation push after brief warmup
    tokio::time::sleep(Duration::from_secs(3)).await;
    let startup_msg = {
        let initial = state.cfg.initial_bankroll;
        let inner = state.inner.lock().unwrap();
        let pc = compute_ledger_metrics(&inner.db, "plan_c", initial).unwrap_or_default();
        let pnl_sign = if pc.net_pnl >= 0.0 { "+" } else { "" };
        NotifyMessage {
            title: format!("🚀 BTC 5m 影子引擎已啟動 ({})", state.cfg.ledger_epoch),
            body: format!(
                "本金: `${:.2}` (累計 `{pnl_sign}${:.2}`) | 進度: **{}/100 筆**\n價位帶: `${:.2}-${:.2}` | 定時戰報: 每 `{}` 分鐘\n通知通道連線正常。",
                pc.bankroll,
                pc.net_pnl,
                pc.settled_trades,
                state.cfg.price_min,
                state.cfg.price_max,
                state.cfg.notify_summary_interval_mins,
            ),
            priority: NotifyPriority::Normal,
            tag: "rocket",
        }
    };
    let (ok, fail) = send_to_channels(
        &client,
        discord_url.as_deref(),
        bark_url.as_deref(),
        ntfy_target.as_ref(),
        ntfy_token.as_deref(),
        &startup_msg,
    )
    .await;
    {
        let mut inner = state.inner.lock().unwrap();
        inner.notify_sent_count += ok;
        inner.notify_failed_count += fail;
    }

    let summary_mins = state.cfg.notify_summary_interval_mins;
    let mut summary_tick = if summary_mins > 0 {
        let dur = Duration::from_secs(summary_mins * 60);
        let mut iv = tokio::time::interval_at(tokio::time::Instant::now() + dur, dur);
        iv.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        Some(iv)
    } else {
        None
    };

    loop {
        let next_msg = if let Some(iv) = summary_tick.as_mut() {
            tokio::select! {
                maybe_msg = rx.recv() => {
                    match maybe_msg {
                        Some(m) => m,
                        None => break,
                    }
                }
                _ = iv.tick() => {
                    build_periodic_summary(&state)
                }
            }
        } else {
            match rx.recv().await {
                Some(m) => m,
                None => break,
            }
        };

        let (ok, fail) = send_to_channels(
            &client,
            discord_url.as_deref(),
            bark_url.as_deref(),
            ntfy_target.as_ref(),
            ntfy_token.as_deref(),
            &next_msg,
        )
        .await;
        if ok > 0 || fail > 0 {
            let mut inner = state.inner.lock().unwrap();
            inner.notify_sent_count += ok;
            inner.notify_failed_count += fail;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_discord_webhook_urls_and_builds_rich_embeds() {
        assert_eq!(
            normalize_discord_webhook_url(
                "https://discord.com/api/webhooks/123456789/abcDEF_token-123"
            )
            .as_deref(),
            Some("https://discord.com/api/webhooks/123456789/abcDEF_token-123")
        );
        assert_eq!(
            normalize_discord_webhook_url(
                "https://canary.discord.com/api/webhooks/123456789/tok?thread_id=999"
            )
            .as_deref(),
            Some("https://canary.discord.com/api/webhooks/123456789/tok?thread_id=999")
        );
        assert!(normalize_discord_webhook_url("https://discord.com/api/webhooks/onlyid").is_none());
        assert!(normalize_discord_webhook_url("https://clob.polymarket.com/api/webhooks/1/2").is_none());

        let win_msg = NotifyMessage {
            title: "✅ 方案 C 結算盈利 +1.45 USD".to_string(),
            body: "進度: 12/100 筆".to_string(),
            priority: NotifyPriority::Normal,
            tag: "white_check_mark",
        };
        let win_payload = build_discord_payload(&win_msg);
        assert_eq!(win_payload["embeds"][0]["color"], 0x10B981);
        assert_eq!(win_payload["embeds"][0]["title"], "✅ 方案 C 結算盈利 +1.45 USD");
        assert!(win_payload.get("content").is_none());

        let alert_msg = NotifyMessage {
            title: "🚨 Hard Watchdog 熔斷鎖倉".to_string(),
            body: "原因: DAILY_DRAWDOWN_LIMIT".to_string(),
            priority: NotifyPriority::High,
            tag: "rotating_light",
        };
        let alert_payload = build_discord_payload(&alert_msg);
        assert_eq!(alert_payload["embeds"][0]["color"], 0xEF4444);
        assert!(alert_payload["content"].as_str().unwrap().contains("警報"));
    }

    #[test]
    fn normalizes_bark_urls_and_rejects_polymarket_or_invalid() {
        assert_eq!(
            normalize_bark_url("https://api.day.app/AbCd1234/").as_deref(),
            Some("https://api.day.app/AbCd1234")
        );
        assert_eq!(
            normalize_bark_url("https://api.day.app/AbCd1234/這裡改成你自己的推送內容").as_deref(),
            Some("https://api.day.app/AbCd1234")
        );
        assert_eq!(
            normalize_bark_url("https://bark.myhost.io/deviceKey99/").as_deref(),
            Some("https://bark.myhost.io/deviceKey99")
        );
        assert!(normalize_bark_url("https://clob.polymarket.com/order").is_none());
        assert!(normalize_bark_url("ftp://api.day.app/key").is_none());
        assert!(normalize_bark_url("https://api.day.app/").is_none());
    }

    #[test]
    fn splits_ntfy_urls_and_builds_utf8_json_payloads() {
        assert_eq!(
            split_ntfy_url("https://ntfy.sh/rocky-btc5m-alerts/"),
            Some(("https://ntfy.sh".to_string(), "rocky-btc5m-alerts".to_string()))
        );
        assert_eq!(
            split_ntfy_url("https://ntfy.example.com:8443/shadow_topic"),
            Some((
                "https://ntfy.example.com:8443".to_string(),
                "shadow_topic".to_string()
            ))
        );
        assert!(split_ntfy_url("https://ntfy.sh/").is_none());
        assert!(split_ntfy_url("https://clob.polymarket.com/order").is_none());

        let msg = NotifyMessage {
            title: "✅ 方案 C 盈利 +$1.45".to_string(),
            body: "進度: 12/100 筆".to_string(),
            priority: NotifyPriority::High,
            tag: "white_check_mark",
        };
        let bark = build_bark_payload(&msg);
        assert_eq!(bark["level"], "timeSensitive");
        assert_eq!(bark["group"], "pm-btc5m-shadow");
        assert_eq!(bark["title"], "✅ 方案 C 盈利 +$1.45");

        let ntfy = build_ntfy_payload("rocky-btc5m-alerts", &msg);
        assert_eq!(ntfy["topic"], "rocky-btc5m-alerts");
        assert_eq!(ntfy["priority"], 4);
        assert_eq!(ntfy["title"], "✅ 方案 C 盈利 +$1.45");
        assert_eq!(ntfy["message"], "進度: 12/100 筆");
    }
}
