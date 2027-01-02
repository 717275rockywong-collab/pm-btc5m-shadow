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
struct ActiveConfigSummary {
    market_asset: String,
    extra_market_assets: Vec<String>,
    taker_fee_rate: f64,
    window_min_secs: f64,
    window_max_secs: f64,
    price_min: f64,
    price_max: f64,
    high_price_max_secs: f64,
    student_t_df: f64,
    student_t_scale_mode: String,
    pricing_dist: String,
    sigma_min: f64,
    vol_model: String,
    har_rv_floor: bool,
    oracle_noise_usd: f64,
    oracle_noise_bps: f64,
    base_edge: f64,
    pre_twap_min_edge: f64,
    value_min_edge: f64,
    min_roi_pct: f64,
    market_prior_alpha: f64,
    market_prior_mode: String,
    max_model_market_divergence: f64,
    max_entry_spread: f64,
    entry_confirm_secs: f64,
    entry_min_obi: f64,
    entry_obi_min_depth: f64,
    max_ask_drop_2s: f64,
    max_adverse_fill_drop: f64,
    max_adverse_fill_slippage: f64,
    vol_shock_ratio_max: f64,
    kelly_multiplier: f64,
    max_exposure_pct: f64,
    max_value_exposure_pct: f64,
    max_high_price_exposure_pct: f64,
    max_bucket_exposure_pct: f64,
    max_trades_per_bucket: usize,
    maker_enabled: bool,
    maker_min_margin: f64,
    maker_max_secs: f64,
    maker_min_p_true: f64,
    maker_price_min: f64,
    maker_price_max: f64,
    maker_rebate_rate: f64,
    maker_min_spread: f64,
    maker_two_sided: bool,
    maker_lot_shares: f64,
    maker_min_fv_edge: f64,
    maker_fill_cooldown_secs: f64,
    perp_guard_enabled: bool,
    latency_min_ms: u64,
    latency_max_ms: u64,
    sign_latency_min_ms: u64,
    sign_latency_max_ms: u64,
    submit_latency_min_ms: u64,
    submit_latency_max_ms: u64,
    queue_latency_min_ms: u64,
    queue_latency_max_ms: u64,
    tail_spike_prob: f64,
    tail_spike_min_ms: u64,
    tail_spike_max_ms: u64,
    clob_rtt_probe_enabled: bool,
    watchdog_enabled: bool,
    watchdog_max_daily_drawdown_pct: f64,
    watchdog_max_consec_losses: u32,
    watchdog_consec_cooldown_mins: u64,
    live_trading_enabled: bool,
    live_require_gates: bool,
    live_allow_minsize_bump: bool,
    live_max_order_usd: f64,
    live_max_daily_loss_usd: f64,
    live_min_order_shares: f64,
    live_order_type: String,
    live_signature_type: u8,
}

impl ActiveConfigSummary {
    fn from_cfg(cfg: &crate::config::AppConfig) -> Self {
        Self {
            market_asset: cfg.market_asset.clone(),
            extra_market_assets: cfg.extra_market_assets.clone(),
            taker_fee_rate: cfg.taker_fee_rate,
            window_min_secs: cfg.window_min_secs,
            window_max_secs: cfg.window_max_secs,
            price_min: cfg.price_min,
            price_max: cfg.price_max,
            high_price_max_secs: cfg.high_price_max_secs,
            student_t_df: cfg.student_t_df,
            student_t_scale_mode: cfg.student_t_scale_mode.clone(),
            pricing_dist: cfg.pricing_dist.clone(),
            sigma_min: cfg.sigma_min,
            vol_model: cfg.vol_model.clone(),
            har_rv_floor: cfg.har_rv_floor,
            oracle_noise_usd: cfg.oracle_noise_usd,
            oracle_noise_bps: cfg.oracle_noise_bps,
            base_edge: cfg.base_edge,
            pre_twap_min_edge: cfg.pre_twap_min_edge,
            value_min_edge: cfg.value_min_edge,
            min_roi_pct: cfg.min_roi_pct,
            market_prior_alpha: cfg.market_prior_alpha,
            market_prior_mode: cfg.market_prior_mode.clone(),
            max_model_market_divergence: cfg.max_model_market_divergence,
            max_entry_spread: cfg.max_entry_spread,
            entry_confirm_secs: cfg.entry_confirm_secs,
            entry_min_obi: cfg.entry_min_obi,
            entry_obi_min_depth: cfg.entry_obi_min_depth,
            max_ask_drop_2s: cfg.max_ask_drop_2s,
            max_adverse_fill_drop: cfg.max_adverse_fill_drop,
            max_adverse_fill_slippage: cfg.max_adverse_fill_slippage,
            vol_shock_ratio_max: cfg.vol_shock_ratio_max,
            kelly_multiplier: cfg.kelly_multiplier,
            max_exposure_pct: cfg.max_exposure_pct,
            max_value_exposure_pct: cfg.max_value_exposure_pct,
            max_high_price_exposure_pct: cfg.max_high_price_exposure_pct,
            max_bucket_exposure_pct: cfg.max_bucket_exposure_pct,
            max_trades_per_bucket: cfg.max_trades_per_bucket,
            maker_enabled: cfg.maker_enabled,
            maker_min_margin: cfg.maker_min_margin,
            maker_max_secs: cfg.maker_max_secs,
            maker_min_p_true: cfg.maker_min_p_true,
            maker_price_min: cfg.maker_price_min,
            maker_price_max: cfg.maker_price_max,
            maker_rebate_rate: cfg.maker_rebate_rate,
            maker_min_spread: cfg.maker_min_spread,
            maker_two_sided: cfg.maker_two_sided,
            maker_lot_shares: cfg.maker_lot_shares,
            maker_min_fv_edge: cfg.maker_min_fv_edge,
            maker_fill_cooldown_secs: cfg.maker_fill_cooldown_secs,
            perp_guard_enabled: cfg.perp_guard_enabled,
            latency_min_ms: cfg.latency_min_ms,
            latency_max_ms: cfg.latency_max_ms,
            sign_latency_min_ms: cfg.sign_latency_min_ms,
            sign_latency_max_ms: cfg.sign_latency_max_ms,
            submit_latency_min_ms: cfg.submit_latency_min_ms,
            submit_latency_max_ms: cfg.submit_latency_max_ms,
            queue_latency_min_ms: cfg.queue_latency_min_ms,
            queue_latency_max_ms: cfg.queue_latency_max_ms,
            tail_spike_prob: cfg.tail_spike_prob,
            tail_spike_min_ms: cfg.tail_spike_min_ms,
            tail_spike_max_ms: cfg.tail_spike_max_ms,
            clob_rtt_probe_enabled: cfg.clob_rtt_probe_enabled,
            watchdog_enabled: cfg.watchdog_enabled,
            watchdog_max_daily_drawdown_pct: cfg.watchdog_max_daily_drawdown_pct,
            watchdog_max_consec_losses: cfg.watchdog_max_consec_losses,
            watchdog_consec_cooldown_mins: cfg.watchdog_consec_cooldown_mins,
            live_trading_enabled: cfg.live_trading_enabled,
            live_require_gates: cfg.live_require_gates,
            live_allow_minsize_bump: cfg.live_allow_minsize_bump,
            live_max_order_usd: cfg.live_max_order_usd,
            live_max_daily_loss_usd: cfg.live_max_daily_loss_usd,
            live_min_order_shares: cfg.live_min_order_shares,
            live_order_type: cfg.live_order_type.clone(),
            live_signature_type: cfg.live_signature_type,
        }
    }
}

#[derive(Serialize)]
struct PaperSnapshotResponse {
    mode: &'static str,
    strategy_version: &'static str,
    ledger_epoch: String,
    uptime_secs: u64,
    eval_latency_us: u64,
    execution_latency: crate::state::ExecutionLatencyTelemetry,
    notifications: crate::notifier::NotificationTelemetry,
    live_status: crate::live_exec::LiveExecutionStatus,
    active_config: ActiveConfigSummary,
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
    extra_assets: Vec<crate::state::ExtraAssetSummary>,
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
        "mode": state.live_executor.mode_label(),
        "strategy_version": STRATEGY_VERSION,
        "ledger_epoch": state.cfg.ledger_epoch,
        "eval_latency_us": eval_latency_us,
        "feed_status": fh.status,
    }))
}

#[derive(Deserialize, Default)]
struct PaperQuery {
    trades_limit: Option<usize>,
    maker_limit: Option<usize>,
    events_limit: Option<usize>,
}

async fn paper_json_handler(
    State(state): State<AppState>,
    axum::extract::Query(query): axum::extract::Query<PaperQuery>,
) -> impl IntoResponse {
    let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
    let feed_health = state.feed_health();
    let notifications = state.notification_telemetry();
    let mut active_config = ActiveConfigSummary::from_cfg(&state.cfg);
    let initial = state.cfg.initial_bankroll;

    let trades_limit = query.trades_limit.unwrap_or(500).clamp(1, 2000);
    let maker_limit = query.maker_limit.unwrap_or(200).clamp(1, 2000);
    let events_limit = query.events_limit.unwrap_or(60).clamp(1, 500);
    let is_default_limits = trades_limit == 500 && maker_limit == 200 && events_limit == 60;

    let payload = {
        let mut inner = state.inner.lock().unwrap();
        active_config.watchdog_enabled = inner.watchdog.enabled;
        let cached = match &inner.metrics_cache {
            Some(c) if is_default_limits && (now_ts - c.cached_at_ts) < 5.0 => c.clone(),
            _ => {
                let fresh_res = (|| -> anyhow::Result<CachedApiMetrics> {
                    Ok(CachedApiMetrics {
                        cached_at_ts: now_ts,
                        plan_c: compute_ledger_metrics(&inner.db, "plan_c", initial)?,
                        plan_b: compute_ledger_metrics(&inner.db, "plan_b", initial)?,
                        probe: compute_ledger_metrics(&inner.db, "probe", initial)?,
                        maker: compute_ledger_metrics(&inner.db, "maker", initial)?,
                        trades: recent_trades(&inner.db, trades_limit)?,
                        maker_trades: recent_maker_trades(&inner.db, maker_limit)?,
                        events: recent_events(&inner.db, events_limit)?,
                    })
                })();
                let fresh = match fresh_res {
                    Ok(m) => m,
                    Err(e) => {
                        return (
                            StatusCode::INTERNAL_SERVER_ERROR,
                            Json(serde_json::json!({
                                "ok": false,
                                "error": format!("Database query error: {e}")
                            })),
                        )
                            .into_response();
                    }
                };
                if is_default_limits {
                    inner.metrics_cache = Some(fresh.clone());
                }
                fresh
            }
        };

        let gates = build_launch_gates(&cached.plan_c, initial);
        let all_gates_passed = gates.iter().all(|g| g.passed);
        let utc_day = crate::live_exec::utc_day_string(now_ts);
        let live_daily_stats =
            db::compute_live_daily_stats(&inner.db, &utc_day).unwrap_or_default();
        let live_recent_orders = db::recent_live_orders(&inner.db, 25).unwrap_or_default();
        let live_status = state
            .live_executor
            .status_snapshot(live_daily_stats, live_recent_orders);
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

        let extra_assets = state
            .cfg
            .extra_market_assets
            .iter()
            .filter_map(|a| inner.extra_assets.get(a).map(|ea| ea.summary(now_ts, &state.cfg)))
            .collect();

        PaperSnapshotResponse {
            mode: state.live_executor.mode_label(),
            strategy_version: STRATEGY_VERSION,
            ledger_epoch: state.cfg.ledger_epoch.clone(),
            uptime_secs: (now_ts - inner.started_at_ts).max(0.0) as u64,
            eval_latency_us: inner.last_eval_us,
            execution_latency,
            notifications,
            live_status,
            active_config,
            initial_bankroll: initial,
            calibration_version: inner.calibration.version_id.clone(),
            feed_health,
            spot_mid: inner.last_spot_mid,
            spot_spread: inner.last_spot_spread,
            basis_bn_cb: inner.ema_basis_bn_cb,
            sigma_ewma: inner
                .vol_tracker
                .pricing_sigma_for_mode(&state.cfg.vol_model, state.cfg.har_rv_floor),
            vol_quantile: inner.vol_tracker.current_quantile(),
            active_window,
            last_eval: inner.last_eval.clone(),
            extra_assets,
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

    Json(payload).into_response()
}

async fn paper_html_handler() -> Html<&'static str> {
    Html(
        r#"<!doctype html>
<html lang="zh-Hant">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Polymarket 5m Shadow Paper Trading (/paper)</title>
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
      <h1 id="title" style="font-size:22px;">Polymarket 5m 純影子紙上交易（方案 C）</h1>
      <div class="muted" id="sub">載入中...</div>
    </div>
    <span id="mode" class="badge pass">SHADOW_READ_ONLY</span>
  </div>
  <div class="card" id="evalbox" style="font-size:13px;"></div>
  <div class="grid4" id="gates"></div>
  <div class="card">
    <h2 style="font-size:15px;">方案 B（純公式對照）vs 方案 C（主帳本）vs Maker（Post-Only 歷史／對照）</h2>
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
const fmtOpt = (v, digits=4, signed=false) => v == null ? '--' : `${signed && v >= 0 ? '+' : ''}${Number(v).toFixed(digits)}`;
async function refresh(){
  const r = await fetch('/paper.json');
  const d = await r.json();
  const asset = ((d.active_config && d.active_config.market_asset) || 'eth').toUpperCase();
  const extras = ((d.active_config && d.active_config.extra_market_assets) || []).map(a => a.toUpperCase());
  const assetGroup = extras.length ? `${asset}+${extras.join('+')}` : asset;
  const feePct = (((d.active_config && d.active_config.taker_fee_rate) ?? 0.01) * 100).toFixed(1);
  const makerState = d.active_config && d.active_config.maker_enabled === false ? ' · Maker 已停用' : '';
  const modeEl = document.getElementById('mode');
  modeEl.textContent = d.mode || 'SHADOW_READ_ONLY';
  modeEl.className = `badge ${d.mode === 'LIVE_ARMED' ? 'fail' : d.mode === 'LIVE_DISARMED' ? 'warn' : 'pass'}`;
  document.getElementById('title').textContent = `Polymarket ${assetGroup} 5m 執行監控（${d.strategy_version || 'v12.5'} · Fee ${feePct}%${makerState}）`;
  const el = d.execution_latency;
  const rttTxt = el && el.probe && el.probe.ewma_rtt_ms != null ? `${el.probe.ewma_rtt_ms.toFixed(0)}ms (${el.probe.status})` : (el && el.probe ? el.probe.status : '--');
  const simLatTxt = el && el.sample_count > 0 ? `p50=${el.p50_ms}ms p95=${el.p95_ms}ms` : '--';
  const wdTxt = d.watchdog && d.watchdog.enabled === false ? 'OFF' : (d.watchdog && d.watchdog.kill_switch_active ? 'LOCKED (' + (d.watchdog.trigger_reason || '') + ')' : 'OK');
  document.getElementById('sub').textContent =
    `${asset} USD $${d.spot_mid.toFixed(2)} | BN-CB Basis ${d.basis_bn_cb!=null?d.basis_bn_cb.toFixed(2):'--'} | σ ${(d.sigma_ewma*100).toFixed(4)}% (q=${(d.vol_quantile*100).toFixed(0)}%) | CLOB RTT ${rttTxt} | 模擬延遲 ${simLatTxt} | ${d.feed_health.status} | Watchdog ${wdTxt}`;
  if(d.last_eval){
    const e = d.last_eval;
    const kTag = e.official_strike_locked ? '✓官方Chainlink' : '本地代理';
    document.getElementById('evalbox').textContent =
      `[${e.window_id}] T=${e.time_remaining_s.toFixed(1)}s | K=$${e.strike_k.toFixed(2)} (${kTag}) | E[TWAP60]=$${e.mu_twap.toFixed(2)} | T_eff=${e.t_eff_s.toFixed(1)}s | UP p=${(e.up_p_fair*100).toFixed(1)}% ask=${e.up_best_ask??'--'} ev=${e.up_ev!=null?(e.up_ev*100).toFixed(2)+'%':'--'} | DN p=${(e.dn_p_fair*100).toFixed(1)}% ask=${e.dn_best_ask??'--'} ev=${e.dn_ev!=null?(e.dn_ev*100).toFixed(2)+'%':'--'} | 狀態: ${e.status_reason}`;
  }
  document.getElementById('gates').innerHTML = d.gates.map(g =>
    `<div class="card"><div class="muted">${esc(g.label)}</div><div style="display:flex;justify-content:space-between;align-items:center;margin-top:8px;"><strong style="font-size:20px;">${esc(g.current_display)}</strong><span class="badge ${g.passed?'pass':'fail'}">${g.passed?'PASS':'FAIL'}</span></div></div>`
  ).join('');
  const m = d.maker || {filled_trades:0,skip_rate_pct:0,actual_win_rate_pct:0,avg_pred_prob_pct:0,calibration_error_pct:0,binned_ece_pct:0,brier_model:null,brier_market:null,brier_edge:null,t_stat:null,adverse_selection_rate_pct:0,blocked_by_bandit:0,net_pnl:0,max_drawdown_usd:0};
  const rows = [
    ['總成交筆數', d.plan_b.filled_trades, d.plan_c.filled_trades, m.filled_trades],
    ['跳過/未成交率', d.plan_b.skip_rate_pct.toFixed(1)+'%', d.plan_c.skip_rate_pct.toFixed(1)+'%', m.skip_rate_pct.toFixed(1)+'%'],
    ['實際勝率 / 預測勝率', `${d.plan_b.actual_win_rate_pct.toFixed(1)}% / ${d.plan_b.avg_pred_prob_pct.toFixed(1)}%`, `${d.plan_c.actual_win_rate_pct.toFixed(1)}% / ${d.plan_c.avg_pred_prob_pct.toFixed(1)}%`, `${m.actual_win_rate_pct.toFixed(1)}% / ${m.avg_pred_prob_pct.toFixed(1)}%`],
    ['平均校準偏差', d.plan_b.calibration_error_pct.toFixed(2)+'%', d.plan_c.calibration_error_pct.toFixed(2)+'%', m.calibration_error_pct.toFixed(2)+'%'],
    ['分箱 ECE (10-bin)', (d.plan_b.binned_ece_pct??0).toFixed(2)+'%', (d.plan_c.binned_ece_pct??0).toFixed(2)+'%', (m.binned_ece_pct??0).toFixed(2)+'%'],
    ['Brier (模型/盤口/差)', `${fmtOpt(d.plan_b.brier_model)} / ${fmtOpt(d.plan_b.brier_market)} (${fmtOpt(d.plan_b.brier_edge,4,true)})`, `${fmtOpt(d.plan_c.brier_model)} / ${fmtOpt(d.plan_c.brier_market)} (${fmtOpt(d.plan_c.brier_edge,4,true)})`, `${fmtOpt(m.brier_model)} / ${fmtOpt(m.brier_market)} (${fmtOpt(m.brier_edge,4,true)})`],
    ['顯著性 t-stat', fmtOpt(d.plan_b.t_stat,2,true), fmtOpt(d.plan_c.t_stat,2,true), fmtOpt(m.t_stat,2,true)],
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

use crate::notifier::{
    save_runtime_config, send_discord_test_now, validate_discord_webhook_url_strict,
};
use axum::http::{HeaderMap, StatusCode};
use serde::Deserialize;

#[derive(Deserialize)]
struct UpdateNotifyConfigReq {
    discord_webhook_url: Option<String>,
    #[serde(default)]
    clear_discord_url: bool,
    notify_on_fill: Option<bool>,
    notify_on_settle: Option<bool>,
    notify_on_alert: Option<bool>,
    summary_interval_mins: Option<u64>,
}

#[derive(Deserialize, Default)]
struct TestNotifyReq {
    discord_webhook_url: Option<String>,
}

fn ct_eq_str(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

fn check_admin_auth(
    state: &AppState,
    headers: &HeaderMap,
) -> Result<(), (StatusCode, Json<serde_json::Value>)> {
    if let Some(ref expected) = state.cfg.admin_token {
        let provided = headers
            .get("x-admin-token")
            .and_then(|v| v.to_str().ok())
            .map(|s| s.trim())
            .unwrap_or("");
        if !ct_eq_str(provided, expected.as_str()) {
            return Err((
                StatusCode::UNAUTHORIZED,
                Json(serde_json::json!({
                    "ok": false,
                    "error": "管理密碼（X-Admin-Token）不正確或未填寫"
                })),
            ));
        }
    }
    Ok(())
}

async fn update_notifications_config_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<UpdateNotifyConfigReq>,
) -> impl IntoResponse {
    if let Err(resp) = check_admin_auth(&state, &headers) {
        return resp;
    }

    if let Some(mins) = req.summary_interval_mins {
        if mins > 1440 {
            return (
                StatusCode::BAD_REQUEST,
                Json(serde_json::json!({
                    "ok": false,
                    "error": "定時戰報間隔必須介乎 0 至 1440 分鐘之間"
                })),
            );
        }
    }

    let validated_new_url = match req.discord_webhook_url.as_deref().map(str::trim) {
        Some(raw) if !raw.is_empty() => match validate_discord_webhook_url_strict(raw) {
            Some(clean) => Some(clean),
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({
                        "ok": false,
                        "error": "無效嘅 Discord Webhook 網址（必須為 https://discord.com/api/webhooks/數字ID/Token）"
                    })),
                );
            }
        },
        _ => None,
    };

    let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
    let updated_rc = {
        let mut inner = state.inner.lock().unwrap();
        let mut rc = inner.runtime_notify.clone();
        if req.clear_discord_url {
            rc.discord_webhook_url = None;
            rc.discord_url_overridden = true;
        } else if let Some(url) = validated_new_url {
            rc.discord_webhook_url = Some(url);
            rc.discord_url_overridden = true;
        }
        if let Some(v) = req.notify_on_fill {
            rc.notify_on_fill = v;
        }
        if let Some(v) = req.notify_on_settle {
            rc.notify_on_settle = v;
        }
        if let Some(v) = req.notify_on_alert {
            rc.notify_on_alert = v;
        }
        if let Some(v) = req.summary_interval_mins {
            rc.summary_interval_mins = v;
        }
        rc.updated_at = Some(now_ts);

        if let Err(e) = save_runtime_config(&state.cfg.notifier_config_path(), &rc) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "ok": false,
                    "error": format!("儲存通知設定失敗: {e}")
                })),
            );
        }

        let action_desc = if req.clear_discord_url {
            "Disconnected Discord Webhook via dashboard"
        } else if rc.effective_discord_url(&state.cfg).is_some() {
            "Updated Discord Webhook notification config via dashboard"
        } else {
            "Updated notification toggles via dashboard"
        };
        db::log_event(
            &inner.db,
            "NOTIFY_CONFIG_UPDATED",
            "INFO",
            &format!(
                "{action_desc} (fill={}, settle={}, alert={}, summary={}m)",
                rc.notify_on_fill,
                rc.notify_on_settle,
                rc.notify_on_alert,
                rc.summary_interval_mins
            ),
            None,
        );
        inner.runtime_notify = rc.clone();
        inner.metrics_cache = None;
        rc
    };

    state.notify_config_notify.notify_one();
    let telemetry = state.notification_telemetry();
    (
        StatusCode::OK,
        Json(serde_json::json!({
            "ok": true,
            "message": if updated_rc.effective_discord_url(&state.cfg).is_some() {
                "Discord 通知設定已儲存並即時生效"
            } else {
                "已更新通知設定（目前未連接 Discord Webhook）"
            },
            "notifications": telemetry,
        })),
    )
}

async fn test_notifications_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    payload: Option<Json<TestNotifyReq>>,
) -> impl IntoResponse {
    if let Err(resp) = check_admin_auth(&state, &headers) {
        return resp;
    }

    let req = payload.map(|j| j.0).unwrap_or_default();
    let target_url = match req.discord_webhook_url.as_deref().map(str::trim) {
        Some(raw) if !raw.is_empty() => match validate_discord_webhook_url_strict(raw) {
            Some(clean) => clean,
            None => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({
                        "ok": false,
                        "error": "測試網址格式錯誤（必須為 https://discord.com/api/webhooks/數字ID/Token）"
                    })),
                );
            }
        },
        _ => {
            let saved = {
                let inner = state.inner.lock().unwrap();
                inner.runtime_notify.effective_discord_url(&state.cfg)
            };
            match saved {
                Some(u) => u,
                None => {
                    return (
                        StatusCode::BAD_REQUEST,
                        Json(serde_json::json!({
                            "ok": false,
                            "error": "尚未設定 Discord Webhook 網址，請先貼上網址或儲存設定"
                        })),
                    );
                }
            }
        }
    };

    let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
    {
        let mut inner = state.inner.lock().unwrap();
        if (now_ts - inner.last_notify_test_ts) < 10.0 {
            let wait_s = (10.0 - (now_ts - inner.last_notify_test_ts)).ceil() as u64;
            return (
                StatusCode::TOO_MANY_REQUESTS,
                Json(serde_json::json!({
                    "ok": false,
                    "error": format!("測試發送過於頻繁，請於 {wait_s} 秒後再試")
                })),
            );
        }
        inner.last_notify_test_ts = now_ts;
    }

    match send_discord_test_now(&target_url, &state).await {
        Ok(()) => (
            StatusCode::OK,
            Json(serde_json::json!({
                "ok": true,
                "message": "測試卡片已成功送達 Discord 頻道！",
                "notifications": state.notification_telemetry(),
            })),
        ),
        Err(err) => (
            StatusCode::BAD_GATEWAY,
            Json(serde_json::json!({
                "ok": false,
                "error": err,
                "notifications": state.notification_telemetry(),
            })),
        ),
    }
}

#[derive(Debug, Default, Deserialize)]
struct ResetWatchdogReq {
    #[serde(default)]
    reset_drawdown_baseline: bool,
}

async fn reset_watchdog_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: axum::body::Bytes,
) -> impl IntoResponse {
    if let Err(resp) = check_admin_auth(&state, &headers) {
        return resp;
    }

    let req: ResetWatchdogReq = if body.iter().all(|b| b.is_ascii_whitespace()) {
        ResetWatchdogReq::default()
    } else {
        match serde_json::from_slice(&body) {
            Ok(parsed) => parsed,
            Err(err) => {
                return (
                    StatusCode::BAD_REQUEST,
                    Json(serde_json::json!({
                        "ok": false,
                        "error": format!("無效的 JSON 請求: {err}")
                    })),
                );
            }
        }
    };

    let (wd_snap, bankroll_c, prev_reason, alert_msg) = {
        let mut inner = state.inner.lock().unwrap();
        let bankroll_c = inner.plan_c_bankroll;
        let prev_reason = inner.watchdog.trigger_reason.clone();
        let mut wd_snap = inner.watchdog.clone();
        wd_snap.manual_reset(bankroll_c, req.reset_drawdown_baseline);
        if let Err(e) = db::save_watchdog(&inner.db, &wd_snap) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "ok": false,
                    "error": format!("儲存 Watchdog 狀態失敗: {e}")
                })),
            );
        }
        inner.watchdog = wd_snap.clone();
        let summary = format!(
            "Manual Watchdog reset (prev: {}, reset_drawdown_baseline={}, daily_dd={:.2}%)",
            prev_reason.as_deref().unwrap_or("NONE"),
            req.reset_drawdown_baseline,
            wd_snap.daily_drawdown_pct * 100.0
        );
        db::log_event(&inner.db, "WATCHDOG_MANUAL_RESET", "INFO", &summary, None);
        inner.metrics_cache = None;
        let alert_msg = if inner.runtime_notify.notify_on_alert {
            Some(crate::notifier::NotifyMessage {
                title: "🔓 Hard Watchdog 手動重置".to_string(),
                body: format!(
                    "{summary}\n最新本金: ${:.2} | 當日峰值: ${:.2}\n方案 C 已恢復評估新倉。",
                    bankroll_c, wd_snap.daily_peak_bankroll
                ),
                priority: crate::notifier::NotifyPriority::Normal,
                tag: "unlock",
            })
        } else {
            None
        };
        (wd_snap, bankroll_c, prev_reason, alert_msg)
    };

    if let Some(msg) = alert_msg {
        state.notify(msg);
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "ok": true,
            "previous_reason": prev_reason,
            "reset_drawdown_baseline": req.reset_drawdown_baseline,
            "bankroll_c": bankroll_c,
            "watchdog": wd_snap,
        })),
    )
}

#[derive(Debug, Deserialize)]
struct UpdateWatchdogConfigReq {
    enabled: bool,
}

async fn update_watchdog_config_handler(
    State(state): State<AppState>,
    headers: HeaderMap,
    Json(req): Json<UpdateWatchdogConfigReq>,
) -> impl IntoResponse {
    if let Err(resp) = check_admin_auth(&state, &headers) {
        return resp;
    }

    let (wd_snap, prev_enabled, bankroll_c, alert_msg) = {
        let mut inner = state.inner.lock().unwrap();
        let prev_enabled = inner.watchdog.enabled;
        let bankroll_c = inner.plan_c_bankroll;
        let mut wd_snap = inner.watchdog.clone();
        wd_snap.set_enabled(req.enabled);
        wd_snap.enabled_overridden = true;
        if let Err(e) = db::save_watchdog(&inner.db, &wd_snap) {
            return (
                StatusCode::INTERNAL_SERVER_ERROR,
                Json(serde_json::json!({
                    "ok": false,
                    "error": format!("儲存 Watchdog 開關狀態失敗: {e}")
                })),
            );
        }
        inner.watchdog = wd_snap.clone();
        let summary = format!(
            "Watchdog runtime toggle: {} -> {} (daily_dd={:.2}%, consec_losses={})",
            if prev_enabled { "ON" } else { "OFF" },
            if wd_snap.enabled { "ON" } else { "OFF" },
            wd_snap.daily_drawdown_pct * 100.0,
            wd_snap.consecutive_losses
        );
        db::log_event(&inner.db, "WATCHDOG_TOGGLED", "INFO", &summary, None);
        inner.metrics_cache = None;
        let alert_msg = if inner.runtime_notify.notify_on_alert && prev_enabled != wd_snap.enabled {
            Some(crate::notifier::NotifyMessage {
                title: if wd_snap.enabled {
                    "🛡️ Hard Watchdog 已於前端開啟".to_string()
                } else {
                    "🔓 Hard Watchdog 已於前端停用".to_string()
                },
                body: format!(
                    "{summary}\n最新本金: ${:.2} | 當日峰值: ${:.2}\n{}",
                    bankroll_c,
                    wd_snap.daily_peak_bankroll,
                    if wd_snap.enabled {
                        format!(
                            "方案 C 熔斷保護已恢復（回撤上限 {:.1}% / 連虧上限 {} 輪）。",
                            wd_snap.max_daily_drawdown_pct * 100.0,
                            wd_snap.max_consec_losses
                        )
                    } else {
                        "方案 C 不再因回撤或連虧鎖倉（當日回撤與連虧統計繼續記錄）。".to_string()
                    }
                ),
                priority: crate::notifier::NotifyPriority::Normal,
                tag: if wd_snap.enabled { "shield" } else { "unlock" },
            })
        } else {
            None
        };
        (wd_snap, prev_enabled, bankroll_c, alert_msg)
    };

    if let Some(msg) = alert_msg {
        state.notify(msg);
    }

    (
        StatusCode::OK,
        Json(serde_json::json!({
            "ok": true,
            "enabled": wd_snap.enabled,
            "previous_enabled": prev_enabled,
            "bankroll_c": bankroll_c,
            "message": if wd_snap.enabled {
                "Hard Watchdog 已啟用並即時生效"
            } else {
                "Hard Watchdog 已停用（已清除鎖定，保留當日回撤統計）"
            },
            "watchdog": wd_snap,
        })),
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
        .route(
            "/api/notifications/config",
            axum::routing::post(update_notifications_config_handler),
        )
        .route(
            "/api/notifications/test",
            axum::routing::post(test_notifications_handler),
        )
        .route(
            "/api/watchdog/config",
            axum::routing::post(update_watchdog_config_handler),
        )
        .route(
            "/api/watchdog/reset",
            axum::routing::post(reset_watchdog_handler),
        )
        .layer(cors)
        .with_state(state)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_config_summary_never_leaks_secrets() {
        let mut cfg = crate::config::AppConfig::from_env().expect("default config");
        cfg.admin_token = Some("SUPER_SECRET_ADMIN_999".to_string());
        cfg.discord_webhook_url =
            Some("https://discord.com/api/webhooks/123456/SECRET_HOOK_TOKEN".to_string());
        cfg.bark_url = Some("https://api.day.app/SECRET_BARK".to_string());
        cfg.ntfy_url = Some("https://ntfy.sh/SECRET_TOPIC".to_string());
        cfg.ntfy_token = Some("SECRET_NTFY_TOKEN".to_string());
        cfg.pm_private_key = Some(crate::config::RedactedSecret::new("0xSECRET_PM_PRIVATE_KEY_HEX".to_string()));
        cfg.pm_funder_address = Some("0xSECRET_PM_FUNDER_ADDR".to_string());
        cfg.pm_api_key = Some(crate::config::RedactedSecret::new("SECRET_PM_API_KEY".to_string()));
        cfg.pm_api_secret = Some(crate::config::RedactedSecret::new("SECRET_PM_API_SECRET".to_string()));
        cfg.pm_api_passphrase = Some(crate::config::RedactedSecret::new("SECRET_PM_API_PASS".to_string()));

        let summary = ActiveConfigSummary::from_cfg(&cfg);
        let json = serde_json::to_string(&summary).expect("serialize active_config");
        for forbidden in [
            "SUPER_SECRET_ADMIN_999",
            "SECRET_HOOK_TOKEN",
            "SECRET_BARK",
            "SECRET_TOPIC",
            "SECRET_NTFY_TOKEN",
            "SECRET_PM_PRIVATE_KEY_HEX",
            "SECRET_PM_FUNDER_ADDR",
            "SECRET_PM_API_KEY",
            "SECRET_PM_API_SECRET",
            "SECRET_PM_API_PASS",
            "admin_token",
            "discord_webhook",
            "bark_url",
            "ntfy_",
            "pm_private_key",
            "pm_funder_address",
            "pm_api_",
        ] {
            assert!(
                !json.contains(forbidden),
                "ActiveConfigSummary leaked forbidden content: {forbidden}"
            );
        }

        let val: serde_json::Value = serde_json::from_str(&json).unwrap();
        assert!((val["price_min"].as_f64().unwrap() - cfg.price_min).abs() < 1e-9);
        assert!((val["price_max"].as_f64().unwrap() - cfg.price_max).abs() < 1e-9);
        assert!((val["window_max_secs"].as_f64().unwrap() - cfg.window_max_secs).abs() < 1e-9);
        assert!((val["maker_min_margin"].as_f64().unwrap() - cfg.maker_min_margin).abs() < 1e-9);
        assert_eq!(val["latency_max_ms"].as_u64().unwrap(), cfg.latency_max_ms);
    }

    #[tokio::test]
    async fn watchdog_config_handler_enforces_auth_and_toggles_runtime_state() {
        let dir = format!("/tmp/pm_api_wd_toggle_{}", uuid::Uuid::new_v4());
        let mut cfg = crate::config::AppConfig::from_env().expect("default config");
        cfg.data_dir = dir.clone();
        cfg.calibration_file = format!("{dir}/calibration.json");
        cfg.admin_token = Some("TEST_ADMIN_42".to_string());
        cfg.watchdog_enabled = false;
        let (state, _rx) = AppState::new(cfg).unwrap();

        // Missing admin token -> 401 Unauthorized
        let resp_unauth = update_watchdog_config_handler(
            State(state.clone()),
            HeaderMap::new(),
            Json(UpdateWatchdogConfigReq { enabled: true }),
        )
        .await
        .into_response();
        assert_eq!(resp_unauth.status(), StatusCode::UNAUTHORIZED);
        assert!(!state.inner.lock().unwrap().watchdog.enabled);

        // Valid token -> enables watchdog and persists enabled_overridden
        let mut headers = HeaderMap::new();
        headers.insert("x-admin-token", "TEST_ADMIN_42".parse().unwrap());
        let resp_on = update_watchdog_config_handler(
            State(state.clone()),
            headers.clone(),
            Json(UpdateWatchdogConfigReq { enabled: true }),
        )
        .await
        .into_response();
        assert_eq!(resp_on.status(), StatusCode::OK);
        {
            let mut inner = state.inner.lock().unwrap();
            assert!(inner.watchdog.enabled);
            assert!(inner.watchdog.enabled_overridden);
            // Trip watchdog while enabled
            assert!(inner.watchdog.on_plan_c_settlement(false, 185.0).is_some());
            assert!(inner.watchdog.kill_switch_active);
        }

        // Toggle OFF -> clears kill_switch_active immediately and persists
        let resp_off = update_watchdog_config_handler(
            State(state.clone()),
            headers,
            Json(UpdateWatchdogConfigReq { enabled: false }),
        )
        .await
        .into_response();
        assert_eq!(resp_off.status(), StatusCode::OK);
        {
            let inner = state.inner.lock().unwrap();
            assert!(!inner.watchdog.enabled);
            assert!(inner.watchdog.enabled_overridden);
            assert!(!inner.watchdog.kill_switch_active);
            let persisted = db::load_watchdog(&inner.db).expect("persisted watchdog");
            assert!(!persisted.enabled);
            assert!(persisted.enabled_overridden);
            assert!(!persisted.kill_switch_active);
        }

        let _ = std::fs::remove_dir_all(&dir);
    }
}

