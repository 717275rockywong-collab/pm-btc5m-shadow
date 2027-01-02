use crate::config::AppConfig;
use crate::db::{self, LiveDailyStats, LiveOrderRow};
use crate::notifier::{NotifyMessage, NotifyPriority};
use crate::pricing::{dynamic_taker_fee_with_rate, net_ev};
use crate::state::AppState;
use polymarket_client_sdk_v2::auth::state::Authenticated;
use polymarket_client_sdk_v2::auth::{Credentials, LocalSigner, Normal, Signer as _};
use polymarket_client_sdk_v2::clob::types::{OrderStatusType, OrderType, Side, SignatureType, TickSize};
use polymarket_client_sdk_v2::clob::{Client as ClobClient, Config as ClobConfig};
use polymarket_client_sdk_v2::error::Status as ClobHttpStatus;
use polymarket_client_sdk_v2::types::{Address, Decimal, U256};
use polymarket_client_sdk_v2::POLYGON;
use rusqlite::params;
use serde::{Deserialize, Serialize};
use std::str::FromStr as _;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tracing::{error, info, warn};
use uuid::Uuid;

const GEOBLOCK_CACHE_SECS: f64 = 900.0;
const MAX_HARD_CHASE_CAP: f64 = 0.02;

#[derive(Debug, Clone)]
pub struct LiveOrderRequest {
    pub shadow_trade_uid: String,
    pub window_id: String,
    pub direction: &'static str,
    pub asset_id: String,
    pub is_v2_position: bool,
    pub neg_risk: bool,
    pub tick_size: f64,
    pub market_min_size: f64,
    pub best_ask_at_sig: f64,
    pub p_true: f64,
    pub min_edge_used: f64,
    pub fee_rate: f64,
    pub target_notional_usd: f64,
    pub all_gates_passed: bool,
    pub signal_ts: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LiveOrderPlan {
    pub cap_price: f64,
    pub shares: f64,
    pub notional_usd: f64,
    pub est_fee_usd: f64,
    pub total_reserved_usd: f64,
    pub tick_size_f64: f64,
    pub tick_decimals: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveExecutionStatus {
    pub enabled: bool,
    pub armed: bool,
    pub mode: String,
    pub disarm_reason: Option<String>,
    pub clob_host: String,
    pub signature_type: u8,
    pub signer_address_masked: Option<String>,
    pub funder_address_masked: Option<String>,
    pub order_type: String,
    pub require_gates: bool,
    pub allow_minsize_bump: bool,
    pub max_order_usd: f64,
    pub max_daily_loss_usd: f64,
    pub min_order_shares: f64,
    pub geoblock_checked: bool,
    pub geoblock_blocked: Option<bool>,
    pub geoblock_country: Option<String>,
    pub geoblock_last_checked_ts: Option<f64>,
    pub daily_utc_day: String,
    pub daily_realized_pnl_usd: f64,
    pub open_exposure_usd: f64,
    pub ambiguous_count: u64,
    pub submitted_count: u64,
    pub filled_count: u64,
    pub rejected_count: u64,
    pub skipped_count: u64,
    pub last_error: Option<String>,
    pub recent_orders: Vec<LiveOrderRow>,
}

struct LiveRuntimeState {
    armed: bool,
    disarm_reason: Option<String>,
    signer_address_masked: Option<String>,
    funder_address_masked: Option<String>,
    geoblock_checked: bool,
    geoblock_blocked: Option<bool>,
    geoblock_country: Option<String>,
    geoblock_last_checked_ts: Option<f64>,
    last_error: Option<String>,
    auth_client: Option<ClobClient<Authenticated<Normal>>>,
}

pub struct LiveExecutor {
    enabled: bool,
    clob_host: String,
    signature_type: u8,
    order_type: String,
    require_gates: bool,
    allow_minsize_bump: bool,
    max_order_usd: f64,
    max_daily_loss_usd: f64,
    min_order_shares: f64,
    runtime: Mutex<LiveRuntimeState>,
}

impl LiveExecutor {
    pub fn from_config(cfg: &AppConfig) -> Arc<Self> {
        let disarm_reason = if !cfg.live_trading_enabled {
            None
        } else {
            Some("INITIALIZING_PREFLIGHT".to_string())
        };
        Arc::new(Self {
            enabled: cfg.live_trading_enabled,
            clob_host: cfg.live_clob_host.clone(),
            signature_type: cfg.live_signature_type,
            order_type: cfg.live_order_type.clone(),
            require_gates: cfg.live_require_gates,
            allow_minsize_bump: cfg.live_allow_minsize_bump,
            max_order_usd: cfg.live_max_order_usd,
            max_daily_loss_usd: cfg.live_max_daily_loss_usd,
            min_order_shares: cfg.live_min_order_shares,
            runtime: Mutex::new(LiveRuntimeState {
                armed: false,
                disarm_reason,
                signer_address_masked: None,
                funder_address_masked: cfg.pm_funder_address.as_deref().map(mask_address),
                geoblock_checked: false,
                geoblock_blocked: None,
                geoblock_country: None,
                geoblock_last_checked_ts: None,
                last_error: None,
                auth_client: None,
            }),
        })
    }

    pub fn is_armed(&self) -> bool {
        self.enabled && self.runtime.lock().unwrap().armed
    }

    pub fn mode_label(&self) -> &'static str {
        if !self.enabled {
            "SHADOW_READ_ONLY"
        } else if self.runtime.lock().unwrap().armed {
            "LIVE_ARMED"
        } else {
            "LIVE_DISARMED"
        }
    }

    pub fn disarm(&self, reason: String) {
        let mut rt = self.runtime.lock().unwrap();
        rt.armed = false;
        rt.disarm_reason = Some(reason.clone());
        rt.last_error = Some(reason);
    }

    pub fn status_snapshot(
        &self,
        daily_stats: LiveDailyStats,
        recent_orders: Vec<LiveOrderRow>,
    ) -> LiveExecutionStatus {
        let rt = self.runtime.lock().unwrap();
        let mode = if !self.enabled {
            "SHADOW_READ_ONLY"
        } else if rt.armed {
            "LIVE_ARMED"
        } else {
            "LIVE_DISARMED"
        };
        LiveExecutionStatus {
            enabled: self.enabled,
            armed: self.enabled && rt.armed,
            mode: mode.to_string(),
            disarm_reason: rt.disarm_reason.clone(),
            clob_host: self.clob_host.clone(),
            signature_type: self.signature_type,
            signer_address_masked: rt.signer_address_masked.clone(),
            funder_address_masked: rt.funder_address_masked.clone(),
            order_type: self.order_type.clone(),
            require_gates: self.require_gates,
            allow_minsize_bump: self.allow_minsize_bump,
            max_order_usd: self.max_order_usd,
            max_daily_loss_usd: self.max_daily_loss_usd,
            min_order_shares: self.min_order_shares,
            geoblock_checked: rt.geoblock_checked,
            geoblock_blocked: rt.geoblock_blocked,
            geoblock_country: rt.geoblock_country.clone(),
            geoblock_last_checked_ts: rt.geoblock_last_checked_ts,
            daily_utc_day: daily_stats.utc_day,
            daily_realized_pnl_usd: daily_stats.realized_pnl_usd,
            open_exposure_usd: daily_stats.open_exposure_usd,
            ambiguous_count: daily_stats.ambiguous_count,
            submitted_count: daily_stats.submitted_count,
            filled_count: daily_stats.filled_count,
            rejected_count: daily_stats.rejected_count,
            skipped_count: daily_stats.skipped_count,
            last_error: rt.last_error.clone(),
            recent_orders,
        }
    }

    /// Runs startup geoblock verification and CLOB L1/L2 authentication when enabled.
    /// Fails closed (disarms executor) on any error, geoblock, or auth rejection.
    pub async fn startup_preflight(&self, state: &AppState) {
        if !self.enabled {
            return;
        }
        let cfg = &state.cfg;
        let now_ts = now_sec();

        // 0. Crash-recovery sweep: escalate stranded SUBMITTING -> AMBIGUOUS_TIMEOUT and RESERVED -> FAILED_BUILD
        let (stranded_submitting, stranded_reserved) = {
            let mut inner = state.inner.lock().unwrap();
            let sub_cnt = inner
                .db
                .execute(
                    "UPDATE live_orders SET status = 'AMBIGUOUS_TIMEOUT', error_msg = COALESCE(error_msg, 'Stranded SUBMITTING on restart; manual verification required'), updated_at = ?1 WHERE status = 'SUBMITTING'",
                    params![now_ts],
                )
                .unwrap_or(0);
            let res_cnt = inner
                .db
                .execute(
                    "UPDATE live_orders SET status = 'FAILED_BUILD', error_msg = COALESCE(error_msg, 'Stranded RESERVED on restart before submit'), updated_at = ?1 WHERE status = 'RESERVED'",
                    params![now_ts],
                )
                .unwrap_or(0);
            if sub_cnt > 0 || res_cnt > 0 {
                inner.metrics_cache = None;
            }
            (sub_cnt, res_cnt)
        };
        if stranded_submitting > 0 || stranded_reserved > 0 {
            let msg = format!(
                "Live startup recovery: escalated {stranded_submitting} SUBMITTING->AMBIGUOUS_TIMEOUT, cleaned {stranded_reserved} RESERVED->FAILED_BUILD"
            );
            warn!("[LIVE] {msg}");
            log_live_event(state, "LIVE_STARTUP_RECOVERY", "WARN", &msg);
        }

        let unauth = match ClobClient::new(&cfg.live_clob_host, ClobConfig::default()) {
            Ok(c) => c,
            Err(e) => {
                let reason = format!("CLOB_CLIENT_INIT_FAILED: {e}");
                error!("[LIVE] {reason}");
                self.disarm(reason.clone());
                log_live_event(state, "LIVE_PREFLIGHT_FAILED", "CRITICAL", &reason);
                return;
            }
        };

        // 1. Geoblock preflight (strictly fail-closed; never bypass)
        match tokio::time::timeout(Duration::from_secs(6), unauth.check_geoblock()).await {
            Ok(Ok(geo)) => {
                let mut rt = self.runtime.lock().unwrap();
                rt.geoblock_checked = true;
                rt.geoblock_blocked = Some(geo.blocked);
                rt.geoblock_country = Some(format!("{}/{}", geo.country, geo.region));
                rt.geoblock_last_checked_ts = Some(now_ts);
                drop(rt);
                if geo.blocked {
                    let reason = format!("GEOBLOCKED ({}/{})", geo.country, geo.region);
                    error!("[LIVE] Disarming executor: {reason}");
                    self.disarm(reason.clone());
                    log_live_event(state, "LIVE_GEOBLOCKED", "CRITICAL", &reason);
                    state.notify(NotifyMessage {
                        title: "🛑 Live Executor 已鎖定（地區限制）".to_string(),
                        body: format!("{reason}\n已自動保持停用，不會落任何真單。"),
                        priority: NotifyPriority::High,
                        tag: "octagonal_sign",
                    });
                    return;
                }
                info!(
                    "[LIVE] Geoblock check passed (country={}/{})",
                    geo.country, geo.region
                );
            }
            Ok(Err(e)) => {
                let reason = format!("GEOBLOCK_CHECK_FAILED: {e}");
                error!("[LIVE] Disarming executor: {reason}");
                self.disarm(reason.clone());
                log_live_event(state, "LIVE_PREFLIGHT_FAILED", "CRITICAL", &reason);
                return;
            }
            Err(_) => {
                let reason = "GEOBLOCK_CHECK_TIMEOUT".to_string();
                error!("[LIVE] Disarming executor: {reason}");
                self.disarm(reason.clone());
                log_live_event(state, "LIVE_PREFLIGHT_FAILED", "CRITICAL", &reason);
                return;
            }
        }

        // 2. Build signer in memory from env secret (never log or serialize key)
        let Some(ref pk_secret) = cfg.pm_private_key else {
            self.disarm("MISSING_PM_PRIVATE_KEY".to_string());
            return;
        };
        let signer = match LocalSigner::from_str(pk_secret.expose()) {
            Ok(s) => s.with_chain_id(Some(POLYGON)),
            Err(_) => {
                let reason = "INVALID_PM_PRIVATE_KEY_FORMAT".to_string();
                error!("[LIVE] Disarming executor: {reason}");
                self.disarm(reason.clone());
                log_live_event(state, "LIVE_PREFLIGHT_FAILED", "CRITICAL", &reason);
                return;
            }
        };
        let signer_masked = mask_address(&signer.address().to_string());
        let sig_type = parse_signature_type(cfg.live_signature_type);

        let mut auth_builder = unauth.authentication_builder(&signer).signature_type(sig_type);
        if let Some(ref funder_str) = cfg.pm_funder_address {
            match Address::from_str(funder_str) {
                Ok(addr) => {
                    auth_builder = auth_builder.funder(addr);
                }
                Err(_) => {
                    let reason = "INVALID_PM_FUNDER_ADDRESS".to_string();
                    self.disarm(reason.clone());
                    log_live_event(state, "LIVE_PREFLIGHT_FAILED", "CRITICAL", &reason);
                    return;
                }
            }
        }
        if let (Some(ref k), Some(ref sec), Some(ref pass)) =
            (&cfg.pm_api_key, &cfg.pm_api_secret, &cfg.pm_api_passphrase)
        {
            match Uuid::parse_str(k.expose()) {
                Ok(key_uuid) => {
                    auth_builder = auth_builder.credentials(Credentials::new(
                        key_uuid,
                        sec.expose().to_string(),
                        pass.expose().to_string(),
                    ));
                }
                Err(_) => {
                    let reason = "INVALID_PM_API_KEY_UUID".to_string();
                    self.disarm(reason.clone());
                    log_live_event(state, "LIVE_PREFLIGHT_FAILED", "CRITICAL", &reason);
                    return;
                }
            }
        }

        match tokio::time::timeout(Duration::from_secs(10), auth_builder.authenticate()).await {
            Ok(Ok(client)) => {
                let mut rt = self.runtime.lock().unwrap();
                rt.signer_address_masked = Some(signer_masked.clone());
                rt.auth_client = Some(client);
                rt.armed = true;
                rt.disarm_reason = None;
                rt.last_error = None;
                drop(rt);
                let summary = format!(
                    "Live executor ARMED (host={}, sig_type={}, signer={}, max_order=${:.2}, max_daily_loss=${:.2}, require_gates={}, min_shares={:.2}, order_type={})",
                    cfg.live_clob_host,
                    cfg.live_signature_type,
                    signer_masked,
                    cfg.live_max_order_usd,
                    cfg.live_max_daily_loss_usd,
                    cfg.live_require_gates,
                    cfg.live_min_order_shares,
                    cfg.live_order_type,
                );
                warn!("[LIVE] {summary}");
                log_live_event(state, "LIVE_ARMED", "WARN", &summary);
                state.notify(NotifyMessage {
                    title: "🟢 Live Executor 已就緒（Plan C Taker）".to_string(),
                    body: format!(
                        "錢包: {signer_masked} | SigType: {}\n單筆上限: `${:.2}` | 單日虧損上限: `${:.2}`\nLaunch Gates 鎖: {} | 委託: {}",
                        cfg.live_signature_type,
                        cfg.live_max_order_usd,
                        cfg.live_max_daily_loss_usd,
                        if cfg.live_require_gates { "ON" } else { "OFF" },
                        cfg.live_order_type
                    ),
                    priority: NotifyPriority::High,
                    tag: "shield",
                });
            }
            Ok(Err(e)) => {
                let reason = format!("CLOB_AUTH_FAILED: {e}");
                error!("[LIVE] Disarming executor: {reason}");
                self.disarm(reason.clone());
                log_live_event(state, "LIVE_PREFLIGHT_FAILED", "CRITICAL", &reason);
            }
            Err(_) => {
                let reason = "CLOB_AUTH_TIMEOUT".to_string();
                error!("[LIVE] Disarming executor: {reason}");
                self.disarm(reason.clone());
                log_live_event(state, "LIVE_PREFLIGHT_FAILED", "CRITICAL", &reason);
            }
        }
    }

    async fn ensure_geoblock_fresh(&self, state: &AppState, client: &ClobClient<Authenticated<Normal>>) -> bool {
        let now_ts = now_sec();
        let needs_refresh = {
            let rt = self.runtime.lock().unwrap();
            match (rt.geoblock_checked, rt.geoblock_blocked, rt.geoblock_last_checked_ts) {
                (true, Some(false), Some(ts)) if (now_ts - ts) < GEOBLOCK_CACHE_SECS => false,
                (true, Some(true), _) => return false,
                _ => true,
            }
        };
        if !needs_refresh {
            return true;
        }
        match tokio::time::timeout(Duration::from_secs(5), client.check_geoblock()).await {
            Ok(Ok(geo)) => {
                let mut rt = self.runtime.lock().unwrap();
                rt.geoblock_checked = true;
                rt.geoblock_blocked = Some(geo.blocked);
                rt.geoblock_country = Some(format!("{}/{}", geo.country, geo.region));
                rt.geoblock_last_checked_ts = Some(now_ts);
                drop(rt);
                if geo.blocked {
                    let reason = format!("GEOBLOCKED ({}/{})", geo.country, geo.region);
                    self.disarm(reason.clone());
                    log_live_event(state, "LIVE_GEOBLOCKED", "CRITICAL", &reason);
                    return false;
                }
                true
            }
            Ok(Err(e)) => {
                warn!("[LIVE] Geoblock refresh failed (fail-closed): {e}");
                self.runtime.lock().unwrap().last_error = Some(format!("GEOBLOCK_REFRESH_FAILED: {e}"));
                false
            }
            Err(_) => {
                warn!("[LIVE] Geoblock refresh timeout (fail-closed)");
                self.runtime.lock().unwrap().last_error = Some("GEOBLOCK_REFRESH_TIMEOUT".to_string());
                false
            }
        }
    }
}

/// Submits a single real `plan_c` Taker order (FAK/FOK) when `LiveExecutor` is armed.
/// Strictly enforces: Launch Gates, single-order-per-window idempotency, ambiguous-timeout lock,
/// daily loss budget, `LIVE_MAX_ORDER_USD`, Polymarket `orderMinSize`, tick alignment, EV cap,
/// and zero blind retries on timeouts.
pub async fn submit_plan_c_order(state: AppState, req: LiveOrderRequest) {
    if !state.live_executor.is_armed() {
        return;
    }
    let cfg = &state.cfg;
    let now_ts = now_sec();
    let utc_day = utc_day_string(now_ts);

    // 1. Optional Launch Gate lock (default ON) & stale-signal guard
    if cfg.live_require_gates && !req.all_gates_passed {
        record_skip_once(
            &state,
            &req,
            &utc_day,
            "SKIPPED_GATES_NOT_PASSED",
            "all_gates_passed is false while LIVE_REQUIRE_GATES=true",
            now_ts,
        );
        return;
    }
    if req.signal_ts <= 0.0 || (now_ts - req.signal_ts) > 2.5 {
        record_skip_once(
            &state,
            &req,
            &utc_day,
            "SKIPPED_STALE_SIGNAL",
            &format!("Signal too old ({:.2}s > 2.50s)", now_ts - req.signal_ts),
            now_ts,
        );
        return;
    }

    // 2. Check persistent idempotency, ambiguous-timeout lock, and daily loss cap atomically
    let daily_stats = {
        let inner = state.inner.lock().unwrap();
        match db::has_active_live_order_for_window(&inner.db, &req.window_id) {
            Ok(true) => return,
            Ok(false) => {}
            Err(e) => {
                error!("[LIVE] DB idempotency query failed (fail-closed): {e}");
                return;
            }
        }
        match db::compute_live_daily_stats(&inner.db, &utc_day) {
            Ok(s) => s,
            Err(e) => {
                error!("[LIVE] DB daily stats query failed (fail-closed): {e}");
                return;
            }
        }
    };

    if daily_stats.ambiguous_count > 0 {
        record_skip_once(
            &state,
            &req,
            &utc_day,
            "SKIPPED_AMBIGUOUS_LOCK",
            "Existing AMBIGUOUS_TIMEOUT order requires manual Polymarket verification",
            now_ts,
        );
        return;
    }

    // 3. Compute strict capped limit price and share size
    let plan = match compute_limit_order_plan(
        req.best_ask_at_sig,
        req.p_true,
        req.min_edge_used,
        req.fee_rate,
        req.target_notional_usd,
        req.tick_size,
        req.market_min_size,
        cfg.price_max,
        cfg.max_adverse_fill_slippage,
        cfg.live_max_order_usd,
        cfg.live_min_order_shares,
        cfg.live_allow_minsize_bump,
        cfg.live_max_daily_loss_usd,
        daily_stats.realized_pnl_usd,
        daily_stats.open_exposure_usd,
    ) {
        Ok(p) => p,
        Err((status, reason)) => {
            record_skip_once(&state, &req, &utc_day, status, &reason, now_ts);
            return;
        }
    };

    // 4. Grab authenticated SDK client and re-verify geoblock freshness
    let client = {
        let rt = state.live_executor.runtime.lock().unwrap();
        if !rt.armed {
            return;
        }
        match rt.auth_client.clone() {
            Some(c) => c,
            None => return,
        }
    };
    if !state.live_executor.ensure_geoblock_fresh(&state, &client).await {
        record_skip_once(
            &state,
            &req,
            &utc_day,
            "SKIPPED_GEOBLOCK_FAIL_CLOSED",
            "Geoblock blocked or refresh failed",
            now_ts,
        );
        return;
    }

    // 4b. Re-check signal staleness after potential async geoblock refresh
    let post_geo_ts = now_sec();
    if req.signal_ts <= 0.0 || (post_geo_ts - req.signal_ts) > 2.5 {
        record_skip_once(
            &state,
            &req,
            &utc_day,
            "SKIPPED_STALE_SIGNAL",
            &format!(
                "Signal too old after geoblock check ({:.2}s > 2.50s)",
                post_geo_ts - req.signal_ts
            ),
            post_geo_ts,
        );
        return;
    }

    // 5. Atomically re-check idempotency, ambiguous lock, and daily loss budget before RESERVED insert
    let live_uid = format!("live-{}", Uuid::new_v4());
    {
        let mut inner = state.inner.lock().unwrap();
        if db::has_active_live_order_for_window(&inner.db, &req.window_id).unwrap_or(true) {
            return;
        }
        let fresh_stats = match db::compute_live_daily_stats(&inner.db, &utc_day) {
            Ok(s) => s,
            Err(e) => {
                error!("[LIVE] DB daily stats re-check failed (fail-closed): {e}");
                return;
            }
        };
        if fresh_stats.ambiguous_count > 0 {
            return;
        }
        let rem_budget =
            cfg.live_max_daily_loss_usd + fresh_stats.realized_pnl_usd - fresh_stats.open_exposure_usd;
        if !rem_budget.is_finite() || plan.total_reserved_usd > rem_budget + 1e-9 {
            warn!(
                "[LIVE] Skipping order under lock: reserved=${:.2} > remaining_budget=${:.2}",
                plan.total_reserved_usd, rem_budget
            );
            return;
        }
        let res = inner.db.execute(
            r#"
            INSERT INTO live_orders (
                live_uid, shadow_trade_uid, window_id, direction, asset_id, is_v2_position,
                order_type, status, limit_price, requested_shares, requested_notional_usd,
                best_ask_at_sig, p_true, min_edge_used, fee_rate, utc_day, created_at, updated_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, 'RESERVED', ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16, ?16)
            "#,
            params![
                live_uid,
                req.shadow_trade_uid,
                req.window_id,
                req.direction,
                req.asset_id,
                if req.is_v2_position { 1 } else { 0 },
                cfg.live_order_type,
                plan.cap_price,
                plan.shares,
                plan.total_reserved_usd,
                req.best_ask_at_sig,
                req.p_true,
                req.min_edge_used,
                req.fee_rate,
                utc_day,
                post_geo_ts,
            ],
        );
        if let Err(e) = res {
            error!("[LIVE] Failed to reserve live_orders row (aborting order): {e}");
            return;
        }
        inner.metrics_cache = None;
    }

    // 6. Build order using official SDK (Exchange V3 automatically when position_id is set)
    let asset_u256 = match U256::from_str(&req.asset_id) {
        Ok(id) => id,
        Err(e) => {
            finalize_live_error(&state, &live_uid, "FAILED_BUILD", &format!("Invalid asset_id: {e}"));
            return;
        }
    };
    let price_dec = match Decimal::from_str(&format!(
        "{:.*}",
        plan.tick_decimals as usize, plan.cap_price
    )) {
        Ok(d) => d,
        Err(e) => {
            finalize_live_error(&state, &live_uid, "FAILED_BUILD", &format!("Invalid price: {e}"));
            return;
        }
    };
    let size_dec = match Decimal::from_str(&format!("{:.2}", plan.shares)) {
        Ok(d) => d,
        Err(e) => {
            finalize_live_error(&state, &live_uid, "FAILED_BUILD", &format!("Invalid size: {e}"));
            return;
        }
    };
    let sdk_tick = quantize_tick_size(plan.tick_size_f64);
    client.set_tick_size(asset_u256, sdk_tick);
    client.set_neg_risk(asset_u256, req.neg_risk);

    let ord_type = if cfg.live_order_type == "FOK" {
        OrderType::FOK
    } else {
        OrderType::FAK
    };
    let mut builder = client.limit_order();
    builder = if req.is_v2_position {
        builder.position_id(asset_u256)
    } else {
        builder.token_id(asset_u256)
    };
    let signable = match tokio::time::timeout(
        Duration::from_secs(5),
        builder
            .side(Side::Buy)
            .price(price_dec)
            .size(size_dec)
            .order_type(ord_type)
            .build(),
    )
    .await
    {
        Ok(Ok(o)) => o,
        Ok(Err(e)) => {
            finalize_live_error(&state, &live_uid, "FAILED_BUILD", &format!("Order build failed: {e}"));
            return;
        }
        Err(_) => {
            finalize_live_error(&state, &live_uid, "FAILED_BUILD", "Order build timed out (5s)");
            return;
        }
    };

    // 7. Sign order using env private key (zero key logging)
    let Some(ref pk_secret) = cfg.pm_private_key else {
        finalize_live_error(&state, &live_uid, "FAILED_SIGN", "Missing PM_PRIVATE_KEY");
        return;
    };
    let signer = match LocalSigner::from_str(pk_secret.expose()) {
        Ok(s) => s.with_chain_id(Some(POLYGON)),
        Err(_) => {
            finalize_live_error(&state, &live_uid, "FAILED_SIGN", "Invalid PM_PRIVATE_KEY format");
            return;
        }
    };
    let signed = match tokio::time::timeout(Duration::from_secs(5), client.sign(&signer, signable)).await {
        Ok(Ok(s)) => s,
        Ok(Err(e)) => {
            finalize_live_error(&state, &live_uid, "FAILED_SIGN", &format!("Order sign failed: {e}"));
            return;
        }
        Err(_) => {
            finalize_live_error(&state, &live_uid, "FAILED_SIGN", "Order sign timed out (5s)");
            return;
        }
    };

    // 8. Mark SUBMITTING in SQLite BEFORE network call (crash-safe anti-duplicate lock)
    {
        let mut inner = state.inner.lock().unwrap();
        let _ = inner.db.execute(
            "UPDATE live_orders SET status = 'SUBMITTING', updated_at = ?1 WHERE live_uid = ?2",
            params![now_sec(), live_uid],
        );
        inner.metrics_cache = None;
    }

    // 9. Submit POST /order with hard timeout and ZERO blind retries
    let submit_started = Instant::now();
    let timeout = Duration::from_millis(cfg.live_order_timeout_ms);
    let post_res = tokio::time::timeout(timeout, client.post_order(signed)).await;
    let submit_ms = submit_started.elapsed().as_secs_f64() * 1000.0;

    match post_res {
        Err(_) => {
            let msg = format!(
                "POST /order timed out after {}ms (NEVER blind-retrying; verify on Polymarket)",
                cfg.live_order_timeout_ms
            );
            error!("[LIVE] {live_uid} {msg}");
            finalize_live_error(&state, &live_uid, "AMBIGUOUS_TIMEOUT", &msg);
            state.notify(NotifyMessage {
                title: "🚨 Live Order 超時（AMBIGUOUS_TIMEOUT）".to_string(),
                body: format!(
                    "窗口: {} | 方向: {}\n{msg}\n已鎖定後續真單，請人工核對 Polymarket 倉位。",
                    req.window_id, req.direction
                ),
                priority: NotifyPriority::High,
                tag: "rotating_light",
            });
        }
        Ok(Err(e)) => {
            let err_text = format!("{e}");
            let http_code = e
                .downcast_ref::<ClobHttpStatus>()
                .map(|s| s.status_code.as_u16());
            let is_geo_block = matches!(http_code, Some(403 | 451))
                || err_text.to_ascii_lowercase().contains("geoblock")
                || err_text.to_ascii_lowercase().contains("restricted");
            if is_geo_block {
                state
                    .live_executor
                    .disarm(format!("HTTP_RESTRICTED: {err_text}"));
            }
            // Only explicit HTTP 4xx proves the matching engine rejected the order;
            // HTTP 5xx and transport drops could still have executed server-side.
            let status_label = if matches!(http_code, Some(400..=499)) {
                "REJECTED"
            } else {
                "AMBIGUOUS_TIMEOUT"
            };
            let mut inner = state.inner.lock().unwrap();
            let _ = inner.db.execute(
                "UPDATE live_orders SET status = ?1, submit_latency_ms = ?2, error_msg = ?3, updated_at = ?4 WHERE live_uid = ?5",
                params![status_label, submit_ms, err_text, now_sec(), live_uid],
            );
            inner.metrics_cache = None;
            drop(inner);
            state.live_executor.runtime.lock().unwrap().last_error = Some(err_text.clone());
            error!("[LIVE] {live_uid} {status_label} ({submit_ms:.0}ms): {err_text}");
            state.notify(NotifyMessage {
                title: format!("⚠️ Live Order {status_label} ({})", req.direction),
                body: format!("窗口: {}\n耗時: {submit_ms:.0}ms\n原因: {err_text}", req.window_id),
                priority: NotifyPriority::High,
                tag: "warning",
            });
        }
        Ok(Ok(resp)) => {
            let filled_shares = resp.taking_amount.to_string().parse::<f64>().unwrap_or(0.0);
            let filled_cost = resp.making_amount.to_string().parse::<f64>().unwrap_or(0.0);
            let avg_fill_px = if filled_shares > 1e-9 && filled_cost > 0.0 {
                Some(filled_cost / filled_shares)
            } else {
                None
            };
            let est_fee_usd = if let Some(px) = avg_fill_px {
                filled_shares * dynamic_taker_fee_with_rate(px, req.fee_rate)
            } else {
                0.0
            };
            let local_status = if !resp.success {
                "REJECTED"
            } else if filled_shares > 1e-9 {
                "FILLED"
            } else {
                match resp.status {
                    OrderStatusType::Live => "LIVE",
                    OrderStatusType::Delayed => "DELAYED",
                    OrderStatusType::Matched => "MATCHED",
                    _ => "UNMATCHED",
                }
            };
            let clob_status_str = resp.status.to_string();
            let trade_ids_json = serde_json::to_string(&resp.trade_ids).unwrap_or_else(|_| "[]".to_string());
            let tx_hashes_json = serde_json::to_string(
                &resp.transaction_hashes.iter().map(|h| h.to_string()).collect::<Vec<_>>(),
            )
            .unwrap_or_else(|_| "[]".to_string());

            {
                let mut inner = state.inner.lock().unwrap();
                let _ = inner.db.execute(
                    r#"
                    UPDATE live_orders
                    SET status = ?1,
                        clob_order_id = ?2,
                        clob_status = ?3,
                        filled_shares = ?4,
                        filled_cost_usd = ?5,
                        avg_fill_price = ?6,
                        estimated_fee_usd = ?7,
                        submit_latency_ms = ?8,
                        trade_ids_json = ?9,
                        tx_hashes_json = ?10,
                        error_msg = ?11,
                        updated_at = ?12
                    WHERE live_uid = ?13
                    "#,
                    params![
                        local_status,
                        resp.order_id,
                        clob_status_str,
                        filled_shares,
                        filled_cost,
                        avg_fill_px,
                        est_fee_usd,
                        submit_ms,
                        trade_ids_json,
                        tx_hashes_json,
                        resp.error_msg,
                        now_sec(),
                        live_uid,
                    ],
                );
                inner.metrics_cache = None;
            }
            if let Some(ref em) = resp.error_msg {
                if !em.is_empty() {
                    state.live_executor.runtime.lock().unwrap().last_error = Some(em.clone());
                }
            }
            info!(
                "[LIVE {}] {} {} {} oid={} clob_status={} shares={:.2} cost=${:.3} avg_px={:?} fee≈${:.4} submit={:.0}ms",
                local_status,
                req.window_id,
                req.direction,
                live_uid,
                resp.order_id,
                clob_status_str,
                filled_shares,
                filled_cost,
                avg_fill_px,
                est_fee_usd,
                submit_ms,
            );
            state.notify(NotifyMessage {
                title: format!(
                    "{} Live {} {} {}",
                    if local_status == "FILLED" { "💸" } else { "ℹ️" },
                    local_status,
                    req.direction,
                    avg_fill_px.map(|p| format!("@ ${p:.3}")).unwrap_or_default()
                ),
                body: format!(
                    "窗口: {} | OrderID: {}\n成交: {:.2} shares / `${:.2}` (估計手續費 `${:.4}`)\n提交耗時: {:.0}ms | CLOB: {}{}",
                    req.window_id,
                    resp.order_id,
                    filled_shares,
                    filled_cost,
                    est_fee_usd,
                    submit_ms,
                    clob_status_str,
                    resp.error_msg.as_deref().map(|m| format!("\nmsg: {m}")).unwrap_or_default()
                ),
                priority: if local_status == "REJECTED" {
                    NotifyPriority::High
                } else {
                    NotifyPriority::Normal
                },
                tag: "money_with_wings",
            });
        }
    }
}

fn record_skip_once(
    state: &AppState,
    req: &LiveOrderRequest,
    utc_day: &str,
    status: &str,
    reason: &str,
    now_ts: f64,
) {
    let mut inner = state.inner.lock().unwrap();
    if db::has_live_skip_for_window_dir_status(&inner.db, &req.window_id, req.direction, status) {
        return;
    }
    let live_uid = format!("live-skip-{}", Uuid::new_v4());
    let _ = inner.db.execute(
        r#"
        INSERT INTO live_orders (
            live_uid, shadow_trade_uid, window_id, direction, asset_id, is_v2_position,
            order_type, status, best_ask_at_sig, p_true, min_edge_used, fee_rate,
            error_msg, utc_day, created_at, updated_at
        ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?15)
        "#,
        params![
            live_uid,
            req.shadow_trade_uid,
            req.window_id,
            req.direction,
            req.asset_id,
            if req.is_v2_position { 1 } else { 0 },
            state.cfg.live_order_type,
            status,
            req.best_ask_at_sig,
            req.p_true,
            req.min_edge_used,
            req.fee_rate,
            reason,
            utc_day,
            now_ts,
        ],
    );
    inner.metrics_cache = None;
    info!(
        "[LIVE SKIP] {} {} {} status={} reason={}",
        req.window_id, req.direction, status, status, reason
    );
}

fn finalize_live_error(state: &AppState, live_uid: &str, status: &str, msg: &str) {
    let mut inner = state.inner.lock().unwrap();
    let _ = inner.db.execute(
        "UPDATE live_orders SET status = ?1, error_msg = ?2, updated_at = ?3 WHERE live_uid = ?4",
        params![status, msg, now_sec(), live_uid],
    );
    inner.metrics_cache = None;
    drop(inner);
    state.live_executor.runtime.lock().unwrap().last_error = Some(msg.to_string());
    warn!("[LIVE] {live_uid} {status}: {msg}");
}

fn log_live_event(state: &AppState, category: &str, severity: &str, summary: &str) {
    let mut inner = state.inner.lock().unwrap();
    db::log_event(&inner.db, category, severity, summary, None);
    inner.metrics_cache = None;
}

/// Computes the capped, tick-aligned marketable limit order parameters (`FAK`/`FOK`).
/// Pure function for thorough offline testing without keys or network calls.
#[allow(clippy::too_many_arguments)]
pub fn compute_limit_order_plan(
    best_ask_at_sig: f64,
    p_true: f64,
    min_edge_used: f64,
    fee_rate: f64,
    target_notional_usd: f64,
    raw_tick_size: f64,
    market_min_size: f64,
    price_max: f64,
    max_adverse_fill_slippage: f64,
    max_order_usd: f64,
    cfg_min_order_shares: f64,
    allow_minsize_bump: bool,
    max_daily_loss_usd: f64,
    daily_realized_pnl_usd: f64,
    open_exposure_usd: f64,
) -> Result<LiveOrderPlan, (&'static str, String)> {
    if !best_ask_at_sig.is_finite()
        || !p_true.is_finite()
        || !target_notional_usd.is_finite()
        || best_ask_at_sig <= 0.0
        || best_ask_at_sig >= 1.0
        || target_notional_usd <= 0.0
    {
        return Err((
            "SKIPPED_INVALID_INPUT",
            "Non-finite or out-of-range price/notional input".to_string(),
        ));
    }

    let remaining_budget = max_daily_loss_usd + daily_realized_pnl_usd - open_exposure_usd;
    if !remaining_budget.is_finite() || remaining_budget <= 0.0 {
        return Err((
            "SKIPPED_DAILY_LOSS_CAP",
            format!(
                "Daily loss budget exhausted (realized={daily_realized_pnl_usd:+.2}, open={open_exposure_usd:.2}, cap={max_daily_loss_usd:.2})"
            ),
        ));
    }

    let sdk_tick = quantize_tick_size(raw_tick_size);
    let tick_dec = sdk_tick.as_decimal();
    let tick_decimals = tick_dec.scale();
    let tick = tick_dec.to_string().parse::<f64>().unwrap_or(0.001);
    let slip_cap = max_adverse_fill_slippage.clamp(0.0, MAX_HARD_CHASE_CAP);
    let raw_cap = (best_ask_at_sig + slip_cap)
        .min(price_max)
        .min(1.0 - tick);
    let mut cap_price = floor_to_tick(raw_cap, tick);

    // Step down until worst-case fill at cap_price preserves required EV floor
    let max_steps = ((slip_cap / tick).ceil() as usize + 5).min(2000);
    let mut guard = 0usize;
    while cap_price >= best_ask_at_sig - 1e-9 && guard < max_steps {
        let fee = dynamic_taker_fee_with_rate(cap_price, fee_rate);
        if net_ev(p_true, cap_price, fee, 0.0) >= min_edge_used {
            break;
        }
        cap_price = floor_to_tick(cap_price - tick + 1e-12, tick);
        guard += 1;
    }

    let final_fee_check = dynamic_taker_fee_with_rate(cap_price, fee_rate);
    if cap_price < tick
        || cap_price > 1.0 - tick
        || cap_price < best_ask_at_sig - 1e-9
        || net_ev(p_true, cap_price, final_fee_check, 0.0) + 1e-12 < min_edge_used
    {
        return Err((
            "SKIPPED_NO_EV_AT_CAP",
            format!(
                "No tick-aligned cap price >= ask {best_ask_at_sig:.3} preserves EV >= {:.3}",
                min_edge_used
            ),
        ));
    }

    let fee_at_cap = dynamic_taker_fee_with_rate(cap_price, fee_rate);
    let unit_cost = cap_price + fee_at_cap;
    let max_allowed_usd = target_notional_usd.min(max_order_usd).min(remaining_budget);
    let mut shares = floor_to_2dp(max_allowed_usd / unit_cost);
    let eff_min_shares = market_min_size.max(cfg_min_order_shares).max(0.0);

    if shares + 1e-9 < eff_min_shares {
        let bump_shares = ceil_to_2dp(eff_min_shares);
        let bump_cost = bump_shares * unit_cost;
        if allow_minsize_bump
            && bump_cost <= max_order_usd + 1e-9
            && bump_cost <= remaining_budget + 1e-9
        {
            shares = bump_shares;
        } else {
            return Err((
                "SKIPPED_BELOW_MIN_SIZE",
                format!(
                    "computed={shares:.2}sh < min={eff_min_shares:.2}sh (need ${bump_cost:.2} @ ${cap_price:.3}, max=${max_order_usd:.2}, rem=${remaining_budget:.2}, bump={allow_minsize_bump})"
                ),
            ));
        }
    }

    if shares <= 0.0 {
        return Err((
            "SKIPPED_BELOW_MIN_SIZE",
            "Rounded shares <= 0.0".to_string(),
        ));
    }

    Ok(LiveOrderPlan {
        cap_price,
        shares,
        notional_usd: shares * cap_price,
        est_fee_usd: shares * fee_at_cap,
        total_reserved_usd: shares * unit_cost,
        tick_size_f64: tick,
        tick_decimals,
    })
}

pub fn quantize_tick_size(raw: f64) -> TickSize {
    let candidates = [
        (0.1, TickSize::Tenth),
        (0.01, TickSize::Hundredth),
        (0.005, TickSize::HalfCent),
        (0.0025, TickSize::QuarterCent),
        (0.001, TickSize::Thousandth),
        (0.0001, TickSize::TenThousandth),
    ];
    if !raw.is_finite() || raw <= 0.0 {
        return TickSize::Thousandth;
    }
    candidates
        .into_iter()
        .min_by(|a, b| (a.0 - raw).abs().partial_cmp(&(b.0 - raw).abs()).unwrap_or(std::cmp::Ordering::Equal))
        .map(|x| x.1)
        .unwrap_or(TickSize::Thousandth)
}

fn parse_signature_type(code: u8) -> SignatureType {
    match code {
        1 => SignatureType::Proxy,
        2 => SignatureType::GnosisSafe,
        3 => SignatureType::Poly1271,
        _ => SignatureType::Eoa,
    }
}

pub fn mask_address(addr: &str) -> String {
    let s = addr.trim();
    if s.len() <= 10 {
        return "***".to_string();
    }
    format!("{}...{}", &s[..6], &s[s.len() - 4..])
}

pub fn utc_day_string(ts: f64) -> String {
    chrono::DateTime::<chrono::Utc>::from_timestamp(ts as i64, 0)
        .unwrap_or_else(chrono::Utc::now)
        .format("%Y-%m-%d")
        .to_string()
}

fn floor_to_tick(price: f64, tick: f64) -> f64 {
    ((price + 1e-12) / tick).floor() * tick
}

fn floor_to_2dp(v: f64) -> f64 {
    ((v + 1e-12) * 100.0).floor() / 100.0
}

fn ceil_to_2dp(v: f64) -> f64 {
    ((v - 1e-12) * 100.0).ceil() / 100.0
}

fn now_sec() -> f64 {
    chrono::Utc::now().timestamp_millis() as f64 / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mask_address_hides_middle_bytes() {
        assert_eq!(
            mask_address("0x1234567890abcdef1234567890abcdef12345678"),
            "0x1234...5678"
        );
        assert_eq!(mask_address("short"), "***");
    }

    #[test]
    fn order_plan_respects_min_size_and_bump_flag() {
        // Risk-parity target $1.60 at $0.40 -> ~3.98sh < 5sh Polymarket minSize
        let err = compute_limit_order_plan(
            0.38, 0.50, 0.04, 0.01, 1.60, 0.001, 5.0, 0.75, 0.04, 2.50, 5.0, false, 6.0, 0.0, 0.0,
        )
        .unwrap_err();
        assert_eq!(err.0, "SKIPPED_BELOW_MIN_SIZE");

        // With explicit bump opt-in and max_order_usd=$2.50, 5 * ($0.40 + fee) = ~$2.01 <= $2.50
        let plan = compute_limit_order_plan(
            0.38, 0.50, 0.04, 0.01, 1.60, 0.001, 5.0, 0.75, 0.04, 2.50, 5.0, true, 6.0, 0.0, 0.0,
        )
        .expect("should bump cleanly within caps");
        assert!((plan.shares - 5.0).abs() < 1e-9);
        assert!((plan.cap_price - 0.40).abs() < 1e-9); // clamped by MAX_HARD_CHASE_CAP = 0.02
        assert!(plan.total_reserved_usd <= 2.50);

        // Even with bump=true, at ask=$0.60, 5 * $0.62 = $3.10 > $2.50 cap -> MUST skip!
        let err_cap = compute_limit_order_plan(
            0.60, 0.72, 0.04, 0.01, 1.60, 0.001, 5.0, 0.75, 0.04, 2.50, 5.0, true, 6.0, 0.0, 0.0,
        )
        .unwrap_err();
        assert_eq!(err_cap.0, "SKIPPED_BELOW_MIN_SIZE");
    }

    #[test]
    fn order_plan_steps_down_cap_to_preserve_ev_and_enforces_daily_loss() {
        // best_ask = 0.50, p_true = 0.555, min_edge = 0.04, fee ≈ 0.0025 -> EV@0.50 ≈ 0.0525, EV@0.52 ≈ 0.0325 (< 0.04)
        let plan = compute_limit_order_plan(
            0.50, 0.555, 0.04, 0.01, 5.00, 0.001, 5.0, 0.75, 0.04, 10.0, 5.0, false, 6.0, 0.0, 0.0,
        )
        .expect("should step cap down from 0.52 to EV-preserving tick");
        assert!(plan.cap_price >= 0.50 && plan.cap_price < 0.52);
        let fee = dynamic_taker_fee_with_rate(plan.cap_price, 0.01);
        assert!(net_ev(0.555, plan.cap_price, fee, 0.0) >= 0.04);

        // Exhausted daily loss budget fails closed
        let err_dd = compute_limit_order_plan(
            0.38, 0.55, 0.04, 0.01, 2.50, 0.001, 5.0, 0.75, 0.04, 5.0, 5.0, true, 6.0, -4.5, 1.6,
        )
        .unwrap_err();
        assert_eq!(err_dd.0, "SKIPPED_DAILY_LOSS_CAP");
    }

    #[test]
    fn disabled_executor_stays_shadow_read_only() {
        let cfg = AppConfig::from_env().unwrap();
        let exec = LiveExecutor::from_config(&cfg);
        assert!(!exec.is_armed());
        assert_eq!(exec.mode_label(), "SHADOW_READ_ONLY");
    }

    #[test]
    fn order_plan_fine_tick_post_loop_ev_check() {
        // Fine 0.0001 tick: 0.02 / 0.0001 = 200 steps — dynamic max_steps handles stepping all the way down cleanly
        let plan = compute_limit_order_plan(
            0.50, 0.542, 0.039, 0.01, 5.00, 0.0001, 5.0, 0.75, 0.02, 10.0, 5.0, false, 6.0, 0.0, 0.0,
        )
        .expect("fine tick should step down >200 steps cleanly");
        assert!((plan.cap_price - 0.50).abs() < 0.001);
        let fee = dynamic_taker_fee_with_rate(plan.cap_price, 0.01);
        assert!(net_ev(0.542, plan.cap_price, fee, 0.0) + 1e-12 >= 0.039);

        // If p_true fails min_edge even at best_ask, MUST reject with SKIPPED_NO_EV_AT_CAP
        let err = compute_limit_order_plan(
            0.50, 0.51, 0.039, 0.01, 5.00, 0.0001, 5.0, 0.75, 0.02, 10.0, 5.0, false, 6.0, 0.0, 0.0,
        )
        .unwrap_err();
        assert_eq!(err.0, "SKIPPED_NO_EV_AT_CAP");
    }
}
