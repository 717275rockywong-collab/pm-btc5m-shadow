use crate::db::{
    self, build_launch_gates, compute_ledger_metrics, recent_events, recent_maker_trades,
    recent_trades,
};
use crate::state::{AppState, CachedApiMetrics, EvalTelemetry, STRATEGY_VERSION};
use axum::{
    extract::State,
    response::{Html, IntoResponse, Json},
    routing::get,
    Router,
};
use serde::Serialize;
use tower_http::cors::{Any, CorsLayer};

#[derive(Serialize)]
struct PaperSnapshotResponse {
    mode: &'static str,
    strategy_version: &'static str,
    ledger_epoch: String,
    uptime_secs: u64,
    eval_latency_us: u64,
    execution_latency: crate::state::ExecutionLatencyTelemetry,
    notifications: crate::notifier::NotificationTelemetry,
    initial_bankroll: f64,
    calibration_version: String,
    feed_health: crate::state::FeedHealth,
    spot_mid: f64,
    spot_spread: f64,
    basis_bn_cb: Option<f64>,
    sigma_ewma: f64,
    vol_quantile: f64,
    active_window: Option<WindowSummary>,
    last_eval: Option<EvalTelemetry>,
    watchdog: crate::defense::HardWatchdog,
    gates: Vec<db::GateStatus>,
    all_gates_passed: bool,
    plan_c: db::LedgerMetrics,
    plan_b: db::LedgerMetrics,
    probe: db::LedgerMetrics,
    maker: db::LedgerMetrics,
    buckets: Vec<crate::defense::BucketSnapshot>,
    recent_trades: Vec<db::RecentTradeRow>,
    recent_maker_trades: Vec<db::RecentTradeRow>,
    recent_events: Vec<db::SystemEventRow>,
}

#[derive(Serialize)]
struct WindowSummary {
    window_id: String,
    strike_k: Option<f64>,
    official_strike_locked: bool,
    time_remaining_s: f64,
    up_best_ask: Option<f64>,
    down_best_ask: Option<f64>,
}

async fn health_handler(State(state): State<AppState>) -> impl IntoResponse {
    let fh = state.feed_health();
    let eval_latency_us = state.inner.lock().unwrap().last_eval_us;
    Json(serde_json::json!({
        "ok": true,
        "mode": "SHADOW_READ_ONLY",
        "strategy_version": STRATEGY_VERSION,
        "ledger_epoch": state.cfg.ledger_epoch,
        "eval_latency_us": eval_latency_us,
        "feed_status": fh.status,
    }))
}

async fn paper_json_handler(State(state): State<AppState>) -> impl IntoResponse {
    let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
    let feed_health = state.feed_health();
    let notifications = state.notification_telemetry();
    let initial = state.cfg.initial_bankroll;

    let payload = {
        let mut inner = state.inner.lock().unwrap();
        let cached = match &inner.metrics_cache {
            Some(c) if (now_ts - c.cached_at_ts) < 1.0 => c.clone(),
            _ => {
                let fresh = CachedApiMetrics {
                    cached_at_ts: now_ts,
                    plan_c: compute_ledger_metrics(&inner.db, "plan_c", initial).unwrap_or_default(),
                    plan_b: compute_ledger_metrics(&inner.db, "plan_b", initial).unwrap_or_default(),
                    probe: compute_ledger_metrics(&inner.db, "probe", initial).unwrap_or_default(),
                    maker: compute_ledger_metrics(&inner.db, "maker", initial).unwrap_or_default(),
                    trades: recent_trades(&inner.db, 500).unwrap_or_default(),
                    maker_trades: recent_maker_trades(&inner.db, 200).unwrap_or_default(),
                    events: recent_events(&inner.db, 60).unwrap_or_default(),
                };
                inner.metrics_cache = Some(fresh.clone());
                fresh
            }
        };

        let gates = build_launch_gates(&cached.plan_c, initial);
        let all_gates_passed = gates.iter().all(|g| g.passed);
        let buckets = inner.bandit.snapshot_sorted();
        let execution_latency = inner.execution_latency_snapshot(now_ts);
        let active_window = inner.active_window.as_ref().map(|w| WindowSummary {
            window_id: w.window_id.clone(),
            strike_k: w.strike_k,
            official_strike_locked: w.official_strike_k.is_some(),
            time_remaining_s: (w.close_ts - now_ts).max(0.0),
            up_best_ask: w.up_asks.first().map(|l| l.price),
            down_best_ask: w.down_asks.first().map(|l| l.price),
        });

        PaperSnapshotResponse {
            mode: "SHADOW_READ_ONLY",
            strategy_version: STRATEGY_VERSION,
            ledger_epoch: state.cfg.ledger_epoch.clone(),
            uptime_secs: (now_ts - inner.started_at_ts).max(0.0) as u64,
            eval_latency_us: inner.last_eval_us,
            execution_latency,
            notifications,
            initial_bankroll: initial,
            calibration_version: inner.calibration.version_id.clone(),
            feed_health,
            spot_mid: inner.last_spot_mid,
            spot_spread: inner.last_spot_spread,
            basis_bn_cb: inner.ema_basis_bn_cb,
            sigma_ewma: inner.vol_tracker.pricing_sigma(state.cfg.har_rv_floor),
            vol_quantile: inner.vol_tracker.current_quantile(),
            active_window,
            last_eval: inner.last_eval.clone(),
            watchdog: inner.watchdog.clone(),
            gates,
            all_gates_passed,
            plan_c: cached.plan_c,
            plan_b: cached.plan_b,
            probe: cached.probe,
            maker: cached.maker,
            buckets,
            recent_trades: cached.trades,
            recent_maker_trades: cached.maker_trades,
            recent_events: cached.events,
        }
    };

    Json(payload)
}

async fn paper_html_handler() -> Html<&'static str> {
    Html(
        r#"<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>BTC 5m Shadow Paper Trading (/paper)</title>
<style>
  body { margin:0; padding:24px; background:#0B0D13; color:#fff; font-family:-apple-system,BlinkMacSystemFont,"Inter","Noto Sans TC",sans-serif; }
  .wrap { max-width:1160px; margin:0 auto; display:grid; gap:16px; }
  .card { background:#151822; border:1px solid rgba(255,255,255,.07); border-radius:16px; padding:18px; }
  .grid4 { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:12px; }
  .badge { display:inline-block; padding:3px 10px; border-radius:999px; font-size:12px; font-weight:600; }
  .pass { background:rgba(16,185,129,.16); color:#34D399; }
  .fail { background:rgba(244,63,94,.16); color:#FB7185; }
  .warn { background:rgba(245,158,11,.16); color:#FBBF24; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:10px 8px; border-bottom:1px solid rgba(255,255,255,.06); font-variant-numeric:tabular-nums; }
  th { color:#8B92A5; font-weight:500; }
  h1, h2 { margin:0 0 12px 0; }
  .muted { color:#8B92A5; font-size:13px; }
</style>
</head>
<body>
<div class="wrap">
  <div style="display:flex;justify-content:space-between;align-items:center;">
    <div>
      <h1 style="font-size:22px;">Polymarket BTC 5m 純影子紙上交易（方案 C v8 — 驗證優勢修復版）</h1>
      <div class="muted" id="sub">載入中...</div>
    </div>
    <span id="mode" class="badge pass">SHADOW_READ_ONLY</span>
  </div>
  <div class="card" id="evalbox" style="font-size:13px;"></div>
  <div class="grid4" id="gates"></div>
  <div class="card">
    <h2 style="font-size:15px;">方案 B（純公式對照）vs 方案 C（主帳本）vs Maker（Post-Only 掛單對照）</h2>
    <table>
      <thead><tr><th>指標</th><th>方案 B (Taker 對照)</th><th>方案 C (Taker 主帳本)</th><th>Maker (Post-Only)</th></tr></thead>
      <tbody id="compare"></tbody>
    </table>
  </div>
  <div class="card">
    <h2 style="font-size:15px;">6 狀態桶 Contextual Bandit 快照</h2>
    <table>
      <thead><tr><th>桶 ID</th><th>波動區間</th><th>時間段</th><th>W_k</th><th>燈號</th><th>Min_Edge_k</th><th>樣本 / 探針</th></tr></thead>
      <tbody id="buckets"></tbody>
    </table>
  </div>
</div>
<script>
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function refresh(){
  const r = await fetch('/paper.json');
  const d = await r.json();
  const el = d.execution_latency;
  const rttTxt = el && el.probe && el.probe.ewma_rtt_ms != null ? `${el.probe.ewma_rtt_ms.toFixed(0)}ms (${el.probe.status})` : (el && el.probe ? el.probe.status : '--');
  const simLatTxt = el && el.sample_count > 0 ? `p50=${el.p50_ms}ms p95=${el.p95_ms}ms` : '--';
  document.getElementById('sub').textContent =
    `BTC USD $${d.spot_mid.toFixed(2)} | BN-CB Basis ${d.basis_bn_cb!=null?d.basis_bn_cb.toFixed(2):'--'} | HAR-σ ${(d.sigma_ewma*100).toFixed(4)}% (q=${(d.vol_quantile*100).toFixed(0)}%) | CLOB RTT ${rttTxt} | 模擬延遲 ${simLatTxt} | ${d.feed_health.status} | Watchdog ${d.watchdog.kill_switch_active ? 'LOCKED' : 'OK'}`;
  if(d.last_eval){
    const e = d.last_eval;
    const kTag = e.official_strike_locked ? '✓官方Chainlink' : '本地代理';
    document.getElementById('evalbox').textContent =
      `[${e.window_id}] T=${e.time_remaining_s.toFixed(1)}s | K=$${e.strike_k.toFixed(2)} (${kTag}) | E[TWAP60]=$${e.mu_twap.toFixed(2)} | T_eff=${e.t_eff_s.toFixed(1)}s | UP p=${(e.up_p_fair*100).toFixed(1)}% ask=${e.up_best_ask??'--'} ev=${e.up_ev!=null?(e.up_ev*100).toFixed(2)+'%':'--'} | DN p=${(e.dn_p_fair*100).toFixed(1)}% ask=${e.dn_best_ask??'--'} ev=${e.dn_ev!=null?(e.dn_ev*100).toFixed(2)+'%':'--'} | 狀態: ${e.status_reason}`;
  }
  document.getElementById('gates').innerHTML = d.gates.map(g =>
    `<div class="card"><div class="muted">${esc(g.label)}</div><div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;"><strong style="font-size:20px;">${esc(g.current_display)}</strong><span class="badge ${g.passed?'pass':'fail'}">${g.passed?'PASS':'FAIL'}</span></div></div>`
  ).join('');
  const m = d.maker || {filled_trades:0,skip_rate_pct:0,actual_win_rate_pct:0,avg_pred_prob_pct:0,calibration_error_pct:0,binned_ece_pct:0,adverse_selection_rate_pct:0,blocked_by_bandit:0,net_pnl:0,max_drawdown_usd:0};
  const rows = [
    ['總成交筆數', d.plan_b.filled_trades, d.plan_c.filled_trades, m.filled_trades],
    ['跳過/未成交率', d.plan_b.skip_rate_pct.toFixed(1)+'%', d.plan_c.skip_rate_pct.toFixed(1)+'%', m.skip_rate_pct.toFixed(1)+'%'],
    ['實際勝率 / 預測勝率', `${d.plan_b.actual_win_rate_pct.toFixed(1)}% / ${d.plan_b.avg_pred_prob_pct.toFixed(1)}%`, `${d.plan_c.actual_win_rate_pct.toFixed(1)}% / ${d.plan_c.avg_pred_prob_pct.toFixed(1)}%`, `${m.actual_win_rate_pct.toFixed(1)}% / ${m.avg_pred_prob_pct.toFixed(1)}%`],
    ['平均校準偏差', d.plan_b.calibration_error_pct.toFixed(2)+'%', d.plan_c.calibration_error_pct.toFixed(2)+'%', m.calibration_error_pct.toFixed(2)+'%'],
    ['分箱 ECE (10-bin)', (d.plan_b.binned_ece_pct??0).toFixed(2)+'%', (d.plan_c.binned_ece_pct??0).toFixed(2)+'%', (m.binned_ece_pct??0).toFixed(2)+'%'],
    ['逆向選擇中招率', d.plan_b.adverse_selection_rate_pct.toFixed(1)+'%', d.plan_c.adverse_selection_rate_pct.toFixed(1)+'%', m.adverse_selection_rate_pct.toFixed(1)+'%'],
    ['攔截劣勢訊號', d.plan_b.blocked_by_bandit, d.plan_c.blocked_by_bandit, m.blocked_by_bandit],
    ['累計淨利 (USD)', '$'+d.plan_b.net_pnl.toFixed(2), '$'+d.plan_c.net_pnl.toFixed(2), '$'+m.net_pnl.toFixed(2)],
    ['最大回撤 (USD)', '$'+d.plan_b.max_drawdown_usd.toFixed(2), '$'+d.plan_c.max_drawdown_usd.toFixed(2), '$'+m.max_drawdown_usd.toFixed(2)],
  ];
  document.getElementById('compare').innerHTML = rows.map(x => `<tr><td>${esc(x[0])}</td><td>${esc(x[1])}</td><td>${esc(x[2])}</td><td>${esc(x[3])}</td></tr>`).join('');
  document.getElementById('buckets').innerHTML = d.buckets.map(b =>
    `<tr><td>${esc(b.bucket_id)}</td><td>${esc(b.vol_regime)}</td><td>${esc(b.time_regime)}</td><td>${Number(b.w_k).toFixed(2)}</td><td><span class="badge ${b.state==='ALLOW'?'pass':b.state==='THROTTLE'?'warn':'fail'}">${esc(b.state)}</span></td><td>${(Number(b.min_edge_k)*100).toFixed(2)}%</td><td>${esc(b.sample_count)} / ${esc(b.probe_count)}</td></tr>`
  ).join('');
}
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>"#,
    )
}

pub fn build_router(state: AppState) -> Router {
    let raw_origins = state.cfg.cors_allowed_origins.trim();
    let cors = if raw_origins.is_empty() || raw_origins == "*" {
        CorsLayer::new()
            .allow_origin(Any)
            .allow_methods(Any)
            .allow_headers(Any)
    } else {
        let parsed: Vec<axum::http::HeaderValue> = raw_origins
            .split(',')
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .filter_map(|s| s.parse().ok())
            .collect();
        if parsed.is_empty() {
            CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any)
        } else {
            CorsLayer::new()
                .allow_origin(parsed)
                .allow_methods(Any)
                .allow_headers(Any)
        }
    };

    Router::new()
        .route("/health", get(health_handler))
        .route("/paper", get(paper_html_handler))
        .route("/paper.json", get(paper_json_handler))
        .layer(cors)
        .with_state(state)
}
