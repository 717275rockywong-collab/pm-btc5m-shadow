use serde::{Deserialize, Serialize};
use std::collections::HashMap;

#[allow(non_camel_case_types, clippy::upper_case_acronyms)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BucketState {
    ALLOW,
    THROTTLE,
    SOFT_BAN,
}

impl BucketState {
    pub fn as_str(&self) -> &'static str {
        match self {
            BucketState::ALLOW => "ALLOW",
            BucketState::THROTTLE => "THROTTLE",
            BucketState::SOFT_BAN => "SOFT_BAN",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s {
            "THROTTLE" => BucketState::THROTTLE,
            "SOFT_BAN" => BucketState::SOFT_BAN,
            _ => BucketState::ALLOW,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BucketSnapshot {
    pub bucket_id: String,
    pub vol_regime: String,
    pub time_regime: String,
    pub w_k: f64,
    pub state: BucketState,
    pub min_edge_k: f64,
    pub sample_count: u64,
    pub probe_count: u64,
    pub consecutive_pos_probes: u32,
    pub adverse_count: u64,
}

/// Maps volatility quantile [0, 1] and time remaining [26, 200] to one of 6 Contextual Bandit buckets:
/// LATE (T <= 60s closing TWAP60 lock-in) vs MIDLATE (T > 60s pre-TWAP).
pub fn classify_bucket(vol_quantile: f64, time_remaining_s: f64) -> (&'static str, &'static str, String) {
    let vol_regime = if vol_quantile < 0.52 {
        "LOW"
    } else if vol_quantile <= 0.85 {
        "MID"
    } else {
        "HIGH"
    };
    let time_regime = if time_remaining_s <= 60.0 {
        "LATE"
    } else {
        "MIDLATE"
    };
    (vol_regime, time_regime, format!("{vol_regime}_{time_regime}"))
}

#[derive(Debug, Clone)]
pub struct BanditManager {
    pub base_edge: f64,
    pub buckets: HashMap<String, BucketSnapshot>,
}

impl BanditManager {
    pub fn new(base_edge: f64) -> Self {
        let mut buckets = HashMap::new();
        for vol in ["LOW", "MID", "HIGH"] {
            for tm in ["LATE", "MIDLATE"] {
                let id = format!("{vol}_{tm}");
                buckets.insert(
                    id.clone(),
                    BucketSnapshot {
                        bucket_id: id,
                        vol_regime: vol.to_string(),
                        time_regime: tm.to_string(),
                        w_k: 1.0,
                        state: BucketState::ALLOW,
                        min_edge_k: base_edge,
                        sample_count: 0,
                        probe_count: 0,
                        consecutive_pos_probes: 0,
                        adverse_count: 0,
                    },
                );
            }
        }
        Self { base_edge, buckets }
    }

    pub fn effective_min_edge(&self, w_k: f64, state: BucketState) -> f64 {
        let edge = match state {
            BucketState::ALLOW => self.base_edge,
            BucketState::THROTTLE | BucketState::SOFT_BAN => {
                self.base_edge * (1.0 + 1.5 * (1.0 - w_k))
            }
        };
        // Invariant: automatic adjustment may only widen Min_Edge, never below base_edge
        edge.max(self.base_edge)
    }

    pub fn kelly_throttle_factor(&self, bucket_id: &str) -> f64 {
        let Some(b) = self.buckets.get(bucket_id) else {
            return 1.0;
        };
        match b.state {
            BucketState::ALLOW => 1.0,
            BucketState::THROTTLE => b.w_k * b.w_k,
            BucketState::SOFT_BAN => 0.0,
        }
    }

    /// Updates W_k and state machine with hysteresis:
    /// - Drop < 0.40 -> SOFT_BAN
    /// - Recover >= 0.65 (from SOFT_BAN) -> THROTTLE
    /// - Recover >= 0.70 -> ALLOW
    pub fn apply_attribution(
        &mut self,
        bucket_id: &str,
        attribution: &str,
        is_probe: bool,
    ) -> Option<(BucketState, BucketState, f64)> {
        let base_edge = self.base_edge;
        let b = self.buckets.get_mut(bucket_id)?;
        let prev_state = b.state;

        if is_probe {
            b.probe_count += 1;
        } else {
            b.sample_count += 1;
        }

        let delta = match attribution {
            "ADVERSE_SELECTION" => {
                b.adverse_count += 1;
                b.consecutive_pos_probes = 0;
                -0.20
            }
            "NORMAL_VARIANCE" => {
                // Hard rule: never penalize normal variance
                0.0
            }
            "CALIBRATION_ERROR" => {
                // Log warning offline; do not aggressively crush W_k
                0.0
            }
            "WIN_WITH_ADVERSE" => {
                // Winning trade with noisy initial markout: record without crushing W_k
                0.0
            }
            "CLEAN_WIN" => {
                if is_probe {
                    b.consecutive_pos_probes += 1;
                }
                0.10
            }
            _ => 0.0,
        };

        b.w_k = ((b.w_k + delta).clamp(0.0, 1.0) * 10_000.0).round() / 10_000.0;

        // State transitions with hysteresis (+ 1e-9 float boundary guard)
        b.state = match b.state {
            BucketState::SOFT_BAN => {
                if b.w_k + 1e-9 >= 0.65 && b.consecutive_pos_probes >= 2 {
                    BucketState::THROTTLE
                } else {
                    BucketState::SOFT_BAN
                }
            }
            BucketState::THROTTLE => {
                if b.w_k + 1e-9 < 0.40 {
                    BucketState::SOFT_BAN
                } else if b.w_k + 1e-9 >= 0.70 {
                    BucketState::ALLOW
                } else {
                    BucketState::THROTTLE
                }
            }
            BucketState::ALLOW => {
                if b.w_k + 1e-9 < 0.40 {
                    BucketState::SOFT_BAN
                } else if b.w_k + 1e-9 < 0.70 {
                    BucketState::THROTTLE
                } else {
                    BucketState::ALLOW
                }
            }
        };

        let edge = match b.state {
            BucketState::ALLOW => base_edge,
            BucketState::THROTTLE | BucketState::SOFT_BAN => {
                base_edge * (1.0 + 1.5 * (1.0 - b.w_k))
            }
        };
        b.min_edge_k = edge.max(base_edge);

        Some((prev_state, b.state, delta))
    }

    pub fn snapshot_sorted(&self) -> Vec<BucketSnapshot> {
        let order = [
            "LOW_LATE",
            "LOW_MIDLATE",
            "MID_LATE",
            "MID_MIDLATE",
            "HIGH_LATE",
            "HIGH_MIDLATE",
        ];
        order
            .iter()
            .filter_map(|id| self.buckets.get(*id).cloned())
            .collect()
    }
}

/// Evaluates whether a trade suffered genuine adverse selection (toxic flow) using
/// realizable bid 3s/10s Markouts and volatility-scaled spot move thresholds (fixing
/// the old broken ~$0.75 BTC top-of-book spread threshold).
/// Winning trades with noisy early markouts emit WIN_WITH_ADVERSE instead of crushing W_k.
#[allow(clippy::too_many_arguments)]
pub fn classify_attribution_vol(
    won: bool,
    ev_at_sig: f64,
    markout_3s: Option<f64>,
    markout_10s: Option<f64>,
    adverse_spot_move_3s: f64,
    adverse_spot_move_10s: f64,
    spread_at_fill: f64,
    spot_at_fill: f64,
    sigma_1s: f64,
) -> (&'static str, bool) {
    let spot = spot_at_fill.max(0.01);
    let sig = sigma_1s.max(0.000035);
    let thresh_3s = (sig * 3.0_f64.sqrt() * spot * 1.3)
        .max(spread_at_fill * 2.0)
        .max(spot * 0.00010);
    let thresh_10s = (sig * 10.0_f64.sqrt() * spot * 1.3)
        .max(spread_at_fill * 2.0)
        .max(spot * 0.00015);

    let m3_bad = markout_3s.map(|m| m < -0.015).unwrap_or(false);
    let m10_bad = markout_10s.map(|m| m < -0.020).unwrap_or(false);
    let spot_jumped_adverse =
        (m3_bad && adverse_spot_move_3s > thresh_3s) || (m10_bad && adverse_spot_move_10s > thresh_10s);

    if spot_jumped_adverse {
        if won {
            return ("WIN_WITH_ADVERSE", true);
        }
        return ("ADVERSE_SELECTION", true);
    }
    if won {
        return ("CLEAN_WIN", false);
    }
    if ev_at_sig > 0.0
        && markout_3s.unwrap_or(0.0) >= 0.0
        && markout_10s.unwrap_or(0.0) >= 0.0
    {
        return ("NORMAL_VARIANCE", false);
    }
    ("NORMAL_VARIANCE", false)
}

fn default_consec_cooldown_mins() -> u64 {
    60
}

fn default_watchdog_enabled() -> bool {
    true
}

/// Independent Hard Watchdog monitoring Plan C main ledger using peak-to-trough equity drawdown.
/// When `enabled == false`, daily peak/drawdown and consecutive-loss telemetry remain tracked
/// without ever locking Plan C (`kill_switch_active` stays false).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardWatchdog {
    #[serde(default = "default_watchdog_enabled")]
    pub enabled: bool,
    /// True once explicitly toggled via runtime API so UI preference persists across restarts.
    #[serde(default)]
    pub enabled_overridden: bool,
    pub max_daily_drawdown_pct: f64,
    pub max_consec_losses: u32,
    #[serde(default = "default_consec_cooldown_mins")]
    pub consec_cooldown_mins: u64,
    pub kill_switch_active: bool,
    pub trigger_reason: Option<String>,
    #[serde(default)]
    pub trigger_kind: Option<String>,
    #[serde(default)]
    pub triggered_at_ts: Option<f64>,
    #[serde(default)]
    pub auto_reset_count: u32,
    pub daily_start_bankroll: f64,
    #[serde(default)]
    pub daily_peak_bankroll: f64,
    pub daily_drawdown_pct: f64,
    pub consecutive_losses: u32,
    pub day_utc: String,
}

impl HardWatchdog {
    pub fn new(initial_bankroll: f64, max_daily_drawdown_pct: f64, max_consec_losses: u32) -> Self {
        Self {
            enabled: true,
            enabled_overridden: false,
            max_daily_drawdown_pct,
            max_consec_losses,
            consec_cooldown_mins: default_consec_cooldown_mins(),
            kill_switch_active: false,
            trigger_reason: None,
            trigger_kind: None,
            triggered_at_ts: None,
            auto_reset_count: 0,
            daily_start_bankroll: initial_bankroll,
            daily_peak_bankroll: initial_bankroll,
            daily_drawdown_pct: 0.0,
            consecutive_losses: 0,
            day_utc: chrono::Utc::now().format("%Y-%m-%d").to_string(),
        }
    }

    /// Disables Hard Watchdog enforcement and clears any active kill-switch lock
    /// while preserving daily drawdown / streak telemetry.
    pub fn disable(&mut self) {
        self.enabled = false;
        self.kill_switch_active = false;
        self.trigger_reason = None;
        self.trigger_kind = None;
        self.triggered_at_ts = None;
    }

    /// Enables or disables Hard Watchdog enforcement at runtime.
    pub fn set_enabled(&mut self, enabled: bool) {
        if enabled {
            self.enabled = true;
        } else {
            self.disable();
        }
    }

    pub fn is_consec_limit_trip(&self) -> bool {
        self.trigger_kind.as_deref() == Some("CONSECUTIVE_LOSSES")
            || self
                .trigger_reason
                .as_deref()
                .is_some_and(|r| r.starts_with("CONSECUTIVE_LOSSES_LIMIT"))
    }

    pub fn maybe_rollover_day(&mut self, current_bankroll: f64) -> bool {
        let today = chrono::Utc::now().format("%Y-%m-%d").to_string();
        if today != self.day_utc {
            self.day_utc = today;
            self.daily_start_bankroll = current_bankroll;
            self.daily_peak_bankroll = current_bankroll;
            self.daily_drawdown_pct = 0.0;
            self.consecutive_losses = 0;
            self.kill_switch_active = false;
            self.trigger_reason = None;
            self.trigger_kind = None;
            self.triggered_at_ts = None;
            self.auto_reset_count = 0;
            return true;
        }
        false
    }

    /// Automatically resets a consecutive-loss lock after `consec_cooldown_mins` minutes
    /// while preserving `daily_peak_bankroll` and `daily_drawdown_pct` so the hard daily
    /// drawdown cap stays strictly enforced until UTC midnight or manual reset.
    pub fn maybe_auto_reset(&mut self) -> Option<String> {
        let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
        self.maybe_auto_reset_at(now_ts)
    }

    pub fn maybe_auto_reset_at(&mut self, now_ts: f64) -> Option<String> {
        if !self.enabled || !self.kill_switch_active || self.consec_cooldown_mins == 0 {
            return None;
        }
        if !self.is_consec_limit_trip() {
            return None;
        }
        if self.daily_drawdown_pct >= self.max_daily_drawdown_pct {
            return None;
        }
        let tripped_at = self.triggered_at_ts?;
        let cooldown_secs = (self.consec_cooldown_mins as f64) * 60.0;
        let elapsed_secs = now_ts - tripped_at;
        if elapsed_secs < cooldown_secs {
            return None;
        }
        let prev_reason = self
            .trigger_reason
            .clone()
            .unwrap_or_else(|| "CONSECUTIVE_LOSSES_LIMIT".to_string());
        self.kill_switch_active = false;
        self.trigger_reason = None;
        self.trigger_kind = None;
        self.triggered_at_ts = None;
        self.consecutive_losses = 0;
        self.auto_reset_count += 1;
        Some(format!(
            "Auto-reset after {:.1}m cooldown (prev: {}; daily drawdown {:.2}% preserved)",
            elapsed_secs / 60.0,
            prev_reason,
            self.daily_drawdown_pct * 100.0
        ))
    }

    /// Manual operator reset. When `reset_drawdown_baseline` is false (default), daily peak
    /// and drawdown remain intact so drawdown visibility is never hidden.
    pub fn manual_reset(&mut self, current_bankroll: f64, reset_drawdown_baseline: bool) {
        self.kill_switch_active = false;
        self.trigger_reason = None;
        self.trigger_kind = None;
        self.triggered_at_ts = None;
        self.consecutive_losses = 0;
        if reset_drawdown_baseline {
            self.daily_start_bankroll = current_bankroll;
            self.daily_peak_bankroll = current_bankroll;
            self.daily_drawdown_pct = 0.0;
        }
    }

    /// Evaluates settled trade outcome for Plan C ledger. Returns Some(reason) if Kill-Switch just tripped.
    pub fn on_plan_c_settlement(&mut self, won: bool, current_bankroll: f64) -> Option<String> {
        let now_ts = chrono::Utc::now().timestamp_millis() as f64 / 1000.0;
        self.on_plan_c_settlement_at(won, current_bankroll, now_ts)
    }

    pub fn on_plan_c_settlement_at(
        &mut self,
        won: bool,
        current_bankroll: f64,
        now_ts: f64,
    ) -> Option<String> {
        if won {
            self.consecutive_losses = 0;
        } else {
            self.consecutive_losses += 1;
        }

        let peak = self
            .daily_peak_bankroll
            .max(self.daily_start_bankroll)
            .max(current_bankroll);
        self.daily_peak_bankroll = peak;

        let prev_dd = self.daily_drawdown_pct;
        let dd = if peak > 0.0 {
            ((peak - current_bankroll) / peak).max(0.0)
        } else {
            0.0
        };
        self.daily_drawdown_pct = dd;

        if !self.enabled {
            self.kill_switch_active = false;
            self.trigger_reason = None;
            self.trigger_kind = None;
            self.triggered_at_ts = None;
            return None;
        }

        if self.kill_switch_active {
            return None;
        }

        if dd >= self.max_daily_drawdown_pct && (!won || dd > prev_dd) {
            let reason = format!(
                "DAILY_DRAWDOWN_LIMIT ({:.2}% >= {:.2}% from peak ${:.2})",
                dd * 100.0,
                self.max_daily_drawdown_pct * 100.0,
                peak
            );
            self.kill_switch_active = true;
            self.trigger_reason = Some(reason.clone());
            self.trigger_kind = Some("DAILY_DRAWDOWN".to_string());
            self.triggered_at_ts = Some(now_ts);
            return Some(reason);
        }

        if self.consecutive_losses >= self.max_consec_losses {
            let reason = format!(
                "CONSECUTIVE_LOSSES_LIMIT ({} >= {})",
                self.consecutive_losses, self.max_consec_losses
            );
            self.kill_switch_active = true;
            self.trigger_reason = Some(reason.clone());
            self.trigger_kind = Some("CONSECUTIVE_LOSSES".to_string());
            self.triggered_at_ts = Some(now_ts);
            return Some(reason);
        }

        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bandit_soft_ban_and_hysteresis_recovery() {
        let mut bm = BanditManager::new(0.03);
        // 4 adverse hits drop W_k from 1.0 -> 0.80 -> 0.60 -> 0.40 -> 0.20 (SOFT_BAN)
        bm.apply_attribution("LOW_LATE", "ADVERSE_SELECTION", false);
        assert_eq!(bm.buckets["LOW_LATE"].state, BucketState::ALLOW);
        bm.apply_attribution("LOW_LATE", "ADVERSE_SELECTION", false);
        assert_eq!(bm.buckets["LOW_LATE"].state, BucketState::THROTTLE);
        bm.apply_attribution("LOW_LATE", "ADVERSE_SELECTION", false);
        assert_eq!(bm.buckets["LOW_LATE"].state, BucketState::THROTTLE);
        bm.apply_attribution("LOW_LATE", "ADVERSE_SELECTION", false);
        assert_eq!(bm.buckets["LOW_LATE"].state, BucketState::SOFT_BAN);
        assert_eq!(bm.kelly_throttle_factor("LOW_LATE"), 0.0);

        // Normal variance never penalizes W_k
        let w_before = bm.buckets["LOW_LATE"].w_k;
        bm.apply_attribution("LOW_LATE", "NORMAL_VARIANCE", true);
        assert!((bm.buckets["LOW_LATE"].w_k - w_before).abs() < 1e-12);

        // Recover via 5 clean probes (0.20 + 5*0.10 = 0.70 >= 0.65 -> THROTTLE)
        for _ in 0..5 {
            bm.apply_attribution("LOW_LATE", "CLEAN_WIN", true);
        }
        assert_eq!(bm.buckets["LOW_LATE"].state, BucketState::THROTTLE);
        // One more clean win recovers to ALLOW
        bm.apply_attribution("LOW_LATE", "CLEAN_WIN", false);
        assert_eq!(bm.buckets["LOW_LATE"].state, BucketState::ALLOW);
    }

    #[test]
    fn watchdog_trips_on_consecutive_losses_and_drawdown() {
        let mut wd = HardWatchdog::new(200.0, 0.025, 3);
        assert!(wd.on_plan_c_settlement(false, 198.0).is_none());
        assert!(wd.on_plan_c_settlement(false, 196.0).is_none());
        assert!(wd.on_plan_c_settlement(false, 195.5).is_some());
        assert!(wd.kill_switch_active);

        let mut wd_dd = HardWatchdog::new(200.0, 0.025, 5);
        assert!(wd_dd.on_plan_c_settlement(false, 194.0).is_some()); // 3% DD
        assert!(wd_dd.kill_switch_active);

        // Peak-to-trough test: rises to 220 then drops 3% to 213.4 -> trips even above start 200
        let mut wd_peak = HardWatchdog::new(200.0, 0.025, 5);
        assert!(wd_peak.on_plan_c_settlement(true, 220.0).is_none());
        assert!(wd_peak.on_plan_c_settlement(false, 213.4).is_some());
    }

    #[test]
    fn attribution_uses_vol_scaled_threshold_and_protects_wins() {
        // $2 move on $96k BTC is noise (not toxic flow under vol-scaled threshold)
        let (attr, flag) = classify_attribution_vol(
            false,
            0.04,
            Some(-0.02),
            Some(-0.03),
            2.0,
            3.0,
            0.05,
            96000.0,
            0.00008,
        );
        assert_eq!(attr, "NORMAL_VARIANCE");
        assert!(!flag);

        // $80 adverse move + negative markout on a LOSS -> ADVERSE_SELECTION
        let (attr2, flag2) = classify_attribution_vol(
            false,
            0.04,
            Some(-0.03),
            Some(-0.04),
            80.0,
            100.0,
            0.05,
            96000.0,
            0.00008,
        );
        assert_eq!(attr2, "ADVERSE_SELECTION");
        assert!(flag2);

        // Same adverse move on a WIN -> WIN_WITH_ADVERSE (never crushes W_k)
        let (attr3, flag3) = classify_attribution_vol(
            true,
            0.04,
            Some(-0.03),
            Some(-0.04),
            80.0,
            100.0,
            0.05,
            96000.0,
            0.00008,
        );
        assert_eq!(attr3, "WIN_WITH_ADVERSE");
        assert!(flag3);
        let mut bm = BanditManager::new(0.03);
        let (_, _, delta) = bm.apply_attribution("LOW_LATE", attr3, false).unwrap();
        assert_eq!(delta, 0.0);
    }

    #[test]
    fn watchdog_consec_loss_auto_resets_but_daily_drawdown_stays_locked() {
        let mut wd = HardWatchdog::new(200.0, 0.035, 3);
        wd.consec_cooldown_mins = 60;
        let t0 = 1_798_700_000.0;

        assert!(wd.on_plan_c_settlement_at(false, 198.5, t0).is_none());
        assert!(wd.on_plan_c_settlement_at(false, 197.0, t0 + 10.0).is_none());
        assert!(wd.on_plan_c_settlement_at(false, 195.5, t0 + 20.0).is_some());
        assert!(wd.kill_switch_active);
        assert!(wd.is_consec_limit_trip());
        assert!((wd.daily_drawdown_pct - 0.0225).abs() < 1e-9);

        // Before 60m elapsed -> still locked
        assert!(wd.maybe_auto_reset_at(t0 + 20.0 + 3599.0).is_none());
        assert!(wd.kill_switch_active);

        // Disabled cooldown (0) -> stays locked
        wd.consec_cooldown_mins = 0;
        assert!(wd.maybe_auto_reset_at(t0 + 20.0 + 7200.0).is_none());
        wd.consec_cooldown_mins = 60;

        // After 60m elapsed -> auto-resets consec count & unlock, PRESERVES peak & drawdown
        let msg = wd.maybe_auto_reset_at(t0 + 20.0 + 3600.0).expect("auto reset");
        assert!(msg.contains("Auto-reset"));
        assert!(!wd.kill_switch_active);
        assert_eq!(wd.consecutive_losses, 0);
        assert_eq!(wd.auto_reset_count, 1);
        assert!((wd.daily_peak_bankroll - 200.0).abs() < 1e-9);
        assert!((wd.daily_drawdown_pct - 0.0225).abs() < 1e-9);

        // Daily drawdown breach -> MUST NOT auto-reset
        assert!(wd.on_plan_c_settlement_at(false, 192.0, t0 + 4000.0).is_some());
        assert!(!wd.is_consec_limit_trip());
        assert!(wd.maybe_auto_reset_at(t0 + 20_000.0).is_none());
        assert!(wd.kill_switch_active);

        // Manual reset keeping baseline clears lock without hiding drawdown
        wd.manual_reset(192.0, false);
        assert!(!wd.kill_switch_active);
        assert_eq!(wd.consecutive_losses, 0);
        assert!((wd.daily_drawdown_pct - 0.04).abs() < 1e-9);

        // Manual reset with baseline reset re-anchors peak/start
        wd.manual_reset(192.0, true);
        assert!((wd.daily_peak_bankroll - 192.0).abs() < 1e-9);
        assert_eq!(wd.daily_drawdown_pct, 0.0);
    }

    #[test]
    fn watchdog_deserializes_legacy_state_json() {
        let legacy = r#"{
            "max_daily_drawdown_pct": 0.035,
            "max_consec_losses": 4,
            "kill_switch_active": true,
            "trigger_reason": "CONSECUTIVE_LOSSES_LIMIT (4 >= 4)",
            "daily_start_bankroll": 209.5,
            "daily_peak_bankroll": 212.11,
            "daily_drawdown_pct": 0.0318,
            "consecutive_losses": 4,
            "day_utc": "2026-12-31"
        }"#;
        let wd: HardWatchdog = serde_json::from_str(legacy).expect("legacy json");
        assert!(wd.enabled);
        assert_eq!(wd.consec_cooldown_mins, 60);
        assert!(wd.is_consec_limit_trip());
        assert!(wd.triggered_at_ts.is_none());
    }

    #[test]
    fn watchdog_disabled_never_locks_but_keeps_telemetry() {
        let mut wd = HardWatchdog::new(200.0, 0.035, 3);
        // Simulate a persisted lock before disabling
        assert!(wd.on_plan_c_settlement_at(false, 190.0, 1_000.0).is_some());
        assert!(wd.kill_switch_active);

        wd.disable();
        assert!(!wd.enabled);
        assert!(!wd.kill_switch_active);
        assert!(wd.trigger_reason.is_none());
        assert!(wd.trigger_kind.is_none());
        assert!(wd.triggered_at_ts.is_none());

        // Subsequent severe losses and drawdown never re-lock, yet telemetry updates accurately
        let mut bankroll = 190.0;
        for i in 0..10 {
            bankroll -= 9.0;
            assert!(wd
                .on_plan_c_settlement_at(false, bankroll, 1_100.0 + (i as f64) * 60.0)
                .is_none());
            assert!(!wd.kill_switch_active);
            assert!(wd.trigger_reason.is_none());
        }
        assert_eq!(wd.consecutive_losses, 11);
        assert!((wd.daily_peak_bankroll - 200.0).abs() < 1e-9);
        assert!((wd.daily_drawdown_pct - 0.50).abs() < 1e-9);
        assert!(wd.maybe_auto_reset_at(99_999.0).is_none());

        // A win still resets consecutive_losses telemetry cleanly
        assert!(wd.on_plan_c_settlement_at(true, 110.0, 2_000.0).is_none());
        assert_eq!(wd.consecutive_losses, 0);
        assert!(!wd.kill_switch_active);
    }

    #[test]
    fn bandit_float_boundary_rounding_stays_exact() {
        let mut bm = BanditManager::new(0.01);
        // 1.0 -> 0.8 -> 0.6 -> 0.4 (in IEEE 754, 0.6 - 0.2 = 0.39999999999999997 without rounding)
        for _ in 0..3 {
            bm.apply_attribution("LOW_LATE", "ADVERSE_SELECTION", false);
        }
        let b = &bm.buckets["LOW_LATE"];
        assert!((b.w_k - 0.40).abs() < 1e-12, "expected exact 0.40, got {}", b.w_k);
        assert_eq!(b.state, BucketState::THROTTLE, "0.40 must stay THROTTLE, not falsely SOFT_BAN");
    }
}
