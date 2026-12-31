use crate::config::AppConfig;
use crate::db::{build_launch_gates, compute_ledger_metrics};
use crate::state::AppState;
use chrono::{FixedOffset, SecondsFormat, Utc};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::Path;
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

/// Persisted runtime notification settings stored at `<data_dir>/notifier_config.json`
/// (kept outside `shadow.db` so ledger epoch resets preserve Discord connection settings).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeNotifyConfig {
    pub discord_webhook_url: Option<String>,
    /// True once explicitly saved from UI/API (so clearing URL overrides env secret cleanly)
    pub discord_url_overridden: bool,
    pub notify_on_fill: bool,
    pub notify_on_settle: bool,
    pub notify_on_alert: bool,
    pub summary_interval_mins: u64,
    pub updated_at: Option<f64>,
}

impl RuntimeNotifyConfig {
    pub fn from_app_cfg(cfg: &AppConfig) -> Self {
        Self {
            discord_webhook_url: cfg
                .discord_webhook_url
                .as_deref()
                .and_then(normalize_discord_webhook_url),
            discord_url_overridden: false,
            notify_on_fill: cfg.notify_on_fill,
            notify_on_settle: cfg.notify_on_settle,
            notify_on_alert: cfg.notify_on_alert,
            summary_interval_mins: cfg.notify_summary_interval_mins,
            updated_at: None,
        }
    }

    /// Resolves effective Discord webhook URL (persisted UI config wins once overridden;
    /// otherwise falls back to `DISCORD_WEBHOOK_URL` env/secret).
    pub fn effective_discord_url(&self, cfg: &AppConfig) -> Option<String> {
        if self.discord_url_overridden {
            self.discord_webhook_url
                .as_deref()
                .and_then(normalize_discord_webhook_url)
        } else {
            self.discord_webhook_url
                .as_deref()
                .and_then(normalize_discord_webhook_url)
                .or_else(|| {
                    cfg.discord_webhook_url
                        .as_deref()
                        .and_then(normalize_discord_webhook_url)
                })
        }
    }

    pub fn config_source(&self, cfg: &AppConfig) -> &'static str {
        if self.discord_url_overridden && self.discord_webhook_url.is_some() {
            "UI_PERSISTED"
        } else if !self.discord_url_overridden
            && cfg
                .discord_webhook_url
                .as_deref()
                .and_then(normalize_discord_webhook_url)
                .is_some()
        {
            "ENV_SECRET"
        } else {
            "NONE"
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NotificationTelemetry {
    pub discord_enabled: bool,
    pub discord_webhook_masked: Option<String>,
    pub config_source: String,
    pub admin_token_required: bool,
    pub bark_enabled: bool,
    pub ntfy_enabled: bool,
    pub notify_on_fill: bool,
    pub notify_on_settle: bool,
    pub notify_on_alert: bool,
    pub summary_interval_mins: u64,
    pub sent_count: u64,
    pub failed_count: u64,
}

pub fn load_runtime_config(path: &str, cfg: &AppConfig) -> RuntimeNotifyConfig {
    let base = RuntimeNotifyConfig::from_app_cfg(cfg);
    let Ok(content) = fs::read_to_string(path) else {
        return base;
    };
    let Ok(mut parsed) = serde_json::from_str::<RuntimeNotifyConfig>(&content) else {
        warn!("[NOTIFIER] Failed to parse {}; using env defaults", path);
        return base;
    };
    parsed.discord_webhook_url = parsed
        .discord_webhook_url
        .as_deref()
        .and_then(normalize_discord_webhook_url);
    parsed.summary_interval_mins = parsed.summary_interval_mins.min(1440);
    parsed
}

pub fn save_runtime_config(path: &str, rc: &RuntimeNotifyConfig) -> anyhow::Result<()> {
    let p = Path::new(path);
    if let Some(parent) = p.parent() {
        fs::create_dir_all(parent)?;
    }
    let tmp = format!("{}.tmp", path);
    let body = serde_json::to_string_pretty(rc)?;
    fs::write(&tmp, body)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp, p)?;
    Ok(())
}

fn is_safe_webhook_url(url: &str) -> bool {
    let lower = url.to_ascii_lowercase();
    (lower.starts_with("https://") || lower.starts_with("http://"))
        && !lower.contains("polymarket.com")
}

/// Validates and normalizes a Discord Webhook URL (used for env secrets & local tests).
pub fn normalize_discord_webhook_url(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if !is_safe_webhook_url(trimmed) {
        return None;
    }
    let path_only = trimmed.split('?').next().unwrap_or(trimmed).trim_end_matches('/');
    let lower = path_only.to_ascii_lowercase();
    let (_, after) = lower
        .split_once("/api/webhooks/")
        .or_else(|| lower.split_once("/api/v10/webhooks/"))?;
    let mut segs = after.split('/').filter(|s| !s.is_empty());
    let _id = segs.next()?;
    let _token = segs.next()?;
    Some(trimmed.to_string())
}

/// Strict SSRF-safe validator for Discord Webhook URLs submitted via HTTP API from frontend:
/// requires `https://`, an official Discord domain (`discord.com`, `discordapp.com`,
/// `canary.discord.com`, `ptb.discord.com`), a numeric webhook ID, and a non-empty ASCII token.
pub fn validate_discord_webhook_url_strict(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if !trimmed.to_ascii_lowercase().starts_with("https://") {
        return None;
    }
    let without_scheme = &trimmed["https://".len()..];
    let (host_and_path, _query) = without_scheme
        .split_once('?')
        .unwrap_or((without_scheme, ""));
    let (host, path) = host_and_path.split_once('/')?;
    let host_l = host.to_ascii_lowercase();
    let allowed_host = matches!(
        host_l.as_str(),
        "discord.com" | "discordapp.com" | "canary.discord.com" | "ptb.discord.com"
    );
    if !allowed_host {
        return None;
    }
    let path_clean = path.trim_matches('/');
    let after = path_clean
        .strip_prefix("api/webhooks/")
        .or_else(|| path_clean.strip_prefix("api/v10/webhooks/"))?;
    let mut segs = after.split('/').filter(|s| !s.is_empty());
    let id = segs.next()?;
    let token = segs.next()?;
    if id.len() < 10
        || !id.chars().all(|c| c.is_ascii_digit())
        || token.len() < 20
        || !token.is_ascii()
        || token.chars().any(|c| c.is_ascii_whitespace())
    {
        return None;
    }
    Some(trimmed.to_string())
}

/// Returns a safe masked preview of a Discord webhook URL (never reveals the secret token).
pub fn mask_discord_webhook_url(url: &str) -> String {
    let trimmed = url.trim();
    let path_only = trimmed.split('?').next().unwrap_or(trimmed).trim_end_matches('/');
    let split = path_only
        .split_once("/api/webhooks/")
        .map(|(p, a)| (p, "/api/webhooks/", a))
        .or_else(|| {
            path_only
                .split_once("/api/v10/webhooks/")
                .map(|(p, a)| (p, "/api/v10/webhooks/", a))
        });
    if let Some((prefix, marker, after)) = split {
        let mut segs = after.split('/').filter(|s| !s.is_empty());
        if let (Some(id), Some(tok)) = (segs.next(), segs.next()) {
            let id_chars: Vec<char> = id.chars().collect();
            let id_masked = if id_chars.len() > 8 {
                let head: String = id_chars[..4].iter().collect();
                let tail: String = id_chars[id_chars.len() - 4..].iter().collect();
                format!("{head}…{tail}")
            } else {
                id.to_string()
            };
            let tok_chars: Vec<char> = tok.chars().collect();
            let tok_tail = if tok_chars.len() >= 4 {
                tok_chars[tok_chars.len() - 4..].iter().collect::<String>()
            } else {
                "****".to_string()
            };
            return format!("{prefix}{marker}{id_masked}/••••{tok_tail}");
        }
    }
    "https://discord.com/api/webhooks/••••".to_string()
}

/// Normalizes a user-provided Bark URL (e.g. `https://api.day.app/<KEY>`).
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

/// Splits a user-provided ntfy topic URL (e.g. `https://ntfy.sh/my-secret-topic`) into `(base_url, topic)`.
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
        _ => 0x6366F1,                                   // Indigo (summary / startup / test)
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
            "username": "PM 5m Shadow Engine",
            "content": "🚨 **高優先級警報**",
            "embeds": [embed],
        })
    } else {
        serde_json::json!({
            "username": "PM 5m Shadow Engine",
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

pub fn build_test_message(state: &AppState) -> NotifyMessage {
    let initial = state.cfg.initial_bankroll;
    let hkt_now = format_hkt_now();
    let status = state.feed_health().status;
    let pc = {
        let inner = state.inner.lock().unwrap();
        compute_ledger_metrics(&inner.db, "plan_c", initial).unwrap_or_default()
    };
    let pnl_sign = if pc.net_pnl >= 0.0 { "+" } else { "" };
    NotifyMessage {
        title: format!("🧪 Discord 通知測試成功 ({hkt_now} HKT)"),
        body: format!(
            "紀元: `{}` | 行情狀態: `{status}`\n方案 C 本金: `${:.2}` (累計 `{pnl_sign}${:.2}`) | 進度: **{}/100 筆**\n後端已成功連接此 Discord 頻道，之後將自動推送交易與警報。",
            state.cfg.ledger_epoch,
            pc.bankroll,
            pc.net_pnl,
            pc.settled_trades,
        ),
        priority: NotifyPriority::Normal,
        tag: "white_check_mark",
    }
}

pub async fn send_discord_test_now(url: &str, state: &AppState) -> Result<(), String> {
    static TEST_CLIENT: std::sync::OnceLock<Result<reqwest::Client, String>> =
        std::sync::OnceLock::new();
    let client = TEST_CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .timeout(Duration::from_secs(6))
                .user_agent("pm-btc5m-shadow-notifier/0.1")
                .build()
                .map_err(|e| format!("建立 HTTP 客戶端失敗: {e}"))
        })
        .as_ref()
        .map_err(Clone::clone)?;
    let msg = build_test_message(state);
    let payload = build_discord_payload(&msg);
    match client.post(url).json(&payload).send().await {
        Ok(resp) if resp.status().is_success() => {
            let mut inner = state.inner.lock().unwrap();
            inner.notify_sent_count += 1;
            Ok(())
        }
        Ok(resp) => {
            let code = resp.status().as_u16();
            let mut inner = state.inner.lock().unwrap();
            inner.notify_failed_count += 1;
            Err(format!("Discord 回應錯誤 HTTP {code}（請檢查 Webhook URL 是否仍有效）"))
        }
        Err(e) => {
            let mut inner = state.inner.lock().unwrap();
            inner.notify_failed_count += 1;
            Err(format!("連線 Discord 失敗: {e}"))
        }
    }
}

fn build_periodic_summary(state: &AppState) -> NotifyMessage {
    let now_ts = Utc::now().timestamp_millis() as f64 / 1000.0;
    let initial = state.cfg.initial_bankroll;
    let epoch = state.cfg.ledger_epoch.clone();
    let health = state.feed_health();

    let (plan_c, maker, wd_enabled, wd_locked, rtt_str, sim_p50, gates_passed, gates_total) = {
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
            inner.watchdog.enabled,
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
    let wd_txt = if !wd_enabled {
        "OFF"
    } else if wd_locked {
        "LOCKED"
    } else {
        "OK"
    };
    let lat_txt = if sim_p50 > 0 {
        format!("p50={sim_p50}ms")
    } else {
        "--".to_string()
    };

    NotifyMessage {
        title: format!("📊 {} 5m 戰報 ({hkt_now} HKT)", state.cfg.asset_upper()),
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

fn build_summary_interval(mins: u64) -> Option<tokio::time::Interval> {
    if mins == 0 {
        return None;
    }
    let dur = Duration::from_secs(mins * 60);
    let mut iv = tokio::time::interval_at(tokio::time::Instant::now() + dur, dur);
    iv.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    Some(iv)
}

/// Async background notification worker with live hot-reload for Discord Webhook
/// (configurable from frontend UI or `fly secrets set`) plus optional Bark / ntfy.sh.
/// Never blocks the trading engine; secrets are never logged or exposed via API.
pub async fn run_notifier(state: AppState, mut rx: mpsc::Receiver<NotifyMessage>) {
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

    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(6))
        .user_agent("pm-btc5m-shadow-notifier/0.1")
        .build()
        .expect("notifier reqwest client");

    let (init_discord, init_summary_mins, init_fill, init_settle, init_alert) = {
        let inner = state.inner.lock().unwrap();
        (
            inner.runtime_notify.effective_discord_url(&state.cfg),
            inner.runtime_notify.summary_interval_mins,
            inner.runtime_notify.notify_on_fill,
            inner.runtime_notify.notify_on_settle,
            inner.runtime_notify.notify_on_alert,
        )
    };

    if init_discord.is_some() || bark_url.is_some() || ntfy_target.is_some() {
        info!(
            "Push notifier active | discord={} | bark={} | ntfy={} | fill={} | settle={} | alert={} | summary={}m",
            init_discord.is_some(),
            bark_url.is_some(),
            ntfy_target.is_some(),
            init_fill,
            init_settle,
            init_alert,
            init_summary_mins
        );

        tokio::time::sleep(Duration::from_secs(3)).await;
        let startup_msg = {
            let initial = state.cfg.initial_bankroll;
            let inner = state.inner.lock().unwrap();
            let pc = compute_ledger_metrics(&inner.db, "plan_c", initial).unwrap_or_default();
            let pnl_sign = if pc.net_pnl >= 0.0 { "+" } else { "" };
            NotifyMessage {
                title: format!(
                    "🚀 {} 5m 影子引擎已啟動 ({})",
                    state.cfg.asset_upper(),
                    state.cfg.ledger_epoch
                ),
                body: format!(
                    "本金: `${:.2}` (累計 `{pnl_sign}${:.2}`) | 進度: **{}/100 筆**\n價位帶: `${:.2}-${:.2}` | 定時戰報: 每 `{}` 分鐘\n通知通道連線正常。",
                    pc.bankroll,
                    pc.net_pnl,
                    pc.settled_trades,
                    state.cfg.price_min,
                    state.cfg.price_max,
                    inner.runtime_notify.summary_interval_mins,
                ),
                priority: NotifyPriority::Normal,
                tag: "rocket",
            }
        };
        let (ok, fail) = send_to_channels(
            &client,
            init_discord.as_deref(),
            bark_url.as_deref(),
            ntfy_target.as_ref(),
            ntfy_token.as_deref(),
            &startup_msg,
        )
        .await;
        if ok > 0 || fail > 0 {
            let mut inner = state.inner.lock().unwrap();
            inner.notify_sent_count += ok;
            inner.notify_failed_count += fail;
        }
    } else {
        info!(
            "Push notifier standing by (configure Discord Webhook in dashboard or set DISCORD_WEBHOOK_URL via `fly secrets set`)"
        );
    }

    let mut summary_mins = init_summary_mins;
    let mut summary_tick = build_summary_interval(summary_mins);

    loop {
        let maybe_msg: Option<NotifyMessage> = if let Some(iv) = summary_tick.as_mut() {
            tokio::select! {
                incoming = rx.recv() => {
                    match incoming {
                        Some(m) => Some(m),
                        None => break,
                    }
                }
                _ = iv.tick() => {
                    Some(build_periodic_summary(&state))
                }
                _ = state.notify_config_notify.notified() => {
                    let new_mins = state.inner.lock().unwrap().runtime_notify.summary_interval_mins;
                    if new_mins != summary_mins {
                        summary_mins = new_mins;
                        summary_tick = build_summary_interval(summary_mins);
                    }
                    None
                }
            }
        } else {
            tokio::select! {
                incoming = rx.recv() => {
                    match incoming {
                        Some(m) => Some(m),
                        None => break,
                    }
                }
                _ = state.notify_config_notify.notified() => {
                    let new_mins = state.inner.lock().unwrap().runtime_notify.summary_interval_mins;
                    if new_mins != summary_mins {
                        summary_mins = new_mins;
                        summary_tick = build_summary_interval(summary_mins);
                    }
                    None
                }
            }
        };

        let Some(next_msg) = maybe_msg else {
            continue;
        };

        let live_discord_url = {
            let inner = state.inner.lock().unwrap();
            inner.runtime_notify.effective_discord_url(&state.cfg)
        };
        if live_discord_url.is_none() && bark_url.is_none() && ntfy_target.is_none() {
            continue;
        }

        let (ok, fail) = send_to_channels(
            &client,
            live_discord_url.as_deref(),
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
    fn validates_discord_webhook_urls_masks_tokens_and_builds_rich_embeds() {
        let valid = "https://discord.com/api/webhooks/123456789012345678/abcDEF_token-12345678901234567890";
        assert_eq!(validate_discord_webhook_url_strict(valid).as_deref(), Some(valid));
        assert_eq!(
            validate_discord_webhook_url_strict(
                "https://canary.discord.com/api/webhooks/123456789012345678/abcDEF_token-12345678901234567890?thread_id=999"
            )
            .as_deref(),
            Some("https://canary.discord.com/api/webhooks/123456789012345678/abcDEF_token-12345678901234567890?thread_id=999")
        );
        // Reject SSRF / non-Discord / HTTP / Polymarket
        assert!(validate_discord_webhook_url_strict("http://discord.com/api/webhooks/123456789012345678/abcDEF_token-12345678901234567890").is_none());
        assert!(validate_discord_webhook_url_strict("https://evil.example.com/api/webhooks/123456789012345678/abcDEF_token-12345678901234567890").is_none());
        assert!(validate_discord_webhook_url_strict("https://clob.polymarket.com/api/webhooks/123456789012345678/abcDEF_token-12345678901234567890").is_none());
        assert!(validate_discord_webhook_url_strict("https://discord.com/api/webhooks/notnumeric/abcDEF_token-12345678901234567890").is_none());

        let masked = mask_discord_webhook_url(valid);
        assert!(masked.contains("1234…5678"));
        assert!(masked.ends_with("••••7890"));
        assert!(!masked.contains("abcDEF_token"));

        let win_msg = NotifyMessage {
            title: "✅ 方案 C 結算盈利 +1.45 USD".to_string(),
            body: "進度: 12/100 筆".to_string(),
            priority: NotifyPriority::Normal,
            tag: "white_check_mark",
        };
        let win_payload = build_discord_payload(&win_msg);
        assert_eq!(win_payload["embeds"][0]["color"], 0x10B981);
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
    fn persists_and_reloads_runtime_notify_config() {
        let cfg = AppConfig::from_env().unwrap();
        let path = format!("/tmp/pm_notify_cfg_test_{}.json", uuid::Uuid::new_v4());
        let rc = RuntimeNotifyConfig {
            discord_webhook_url: Some(
                "https://discord.com/api/webhooks/123456789012345678/abcDEF_token-12345678901234567890"
                    .to_string(),
            ),
            discord_url_overridden: true,
            notify_on_fill: false,
            notify_on_settle: true,
            notify_on_alert: true,
            summary_interval_mins: 120,
            updated_at: Some(1798500000.0),
        };
        save_runtime_config(&path, &rc).unwrap();
        let loaded = load_runtime_config(&path, &cfg);
        assert!(loaded.discord_url_overridden);
        assert!(!loaded.notify_on_fill);
        assert_eq!(loaded.summary_interval_mins, 120);
        assert_eq!(loaded.effective_discord_url(&cfg), rc.discord_webhook_url);
        let _ = fs::remove_file(&path);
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
        assert!(normalize_bark_url("https://clob.polymarket.com/order").is_none());
    }

    #[test]
    fn splits_ntfy_urls_and_builds_utf8_json_payloads() {
        assert_eq!(
            split_ntfy_url("https://ntfy.sh/rocky-btc5m-alerts/"),
            Some(("https://ntfy.sh".to_string(), "rocky-btc5m-alerts".to_string()))
        );
        assert!(split_ntfy_url("https://clob.polymarket.com/order").is_none());
    }

    #[test]
    fn build_test_and_summary_messages_never_deadlock() {
        let mut cfg = AppConfig::from_env().unwrap();
        let dir = format!("/tmp/pm_notifier_deadlock_test_{}", uuid::Uuid::new_v4());
        cfg.data_dir = dir.clone();
        cfg.calibration_file = format!("{dir}/calibration.json");
        let (state, _rx) = AppState::new(cfg).unwrap();

        let test_msg = build_test_message(&state);
        assert!(test_msg.title.contains("Discord 通知測試成功"));
        assert!(test_msg.body.contains("進度"));

        let summary_msg = build_periodic_summary(&state);
        assert!(summary_msg
            .title
            .contains(&format!("{} 5m 戰報", state.cfg.asset_upper())));
        assert!(summary_msg.body.contains("方案 C"));

        // Confirm state.inner lock is completely released afterward
        assert!(state.feed_health().status == "WARMING_UP");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn webhook_validation_rejects_non_ascii_and_supports_v10_safely() {
        let v10 = "https://discord.com/api/v10/webhooks/123456789012345678/abcdefghijklmnopqrstuvwxyz1234";
        assert!(validate_discord_webhook_url_strict(v10).is_some());
        assert!(normalize_discord_webhook_url(v10).is_some());
        let masked = mask_discord_webhook_url(v10);
        assert!(masked.contains("/api/v10/webhooks/"));
        assert!(masked.ends_with("1234"));

        // Must reject non-ASCII tokens strictly and never panic when masking multibyte UTF-8
        let non_ascii = "https://discord.com/api/webhooks/123456789012345678/abc測試測試測試測試測試測試測試測試";
        assert!(validate_discord_webhook_url_strict(non_ascii).is_none());
        let safe_mask = mask_discord_webhook_url(non_ascii);
        assert!(safe_mask.contains("••••"));
    }
}
