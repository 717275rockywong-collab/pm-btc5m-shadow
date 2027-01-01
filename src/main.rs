mod api;
mod config;
mod db;
mod defense;
mod engine;
mod feeds;
mod live_exec;
mod multi_asset;
mod notifier;
mod pricing;
mod simulator;
mod state;

use anyhow::Result;
use config::AppConfig;
use state::{AppState, STRATEGY_VERSION};
use std::net::SocketAddr;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[tokio::main]
async fn main() -> Result<()> {
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let _ = dotenvy::dotenv();
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let cfg = AppConfig::from_env()?;
    let extra_label = if cfg.extra_market_assets.is_empty() {
        "none".to_string()
    } else {
        cfg.extra_market_assets
            .iter()
            .map(|a| a.to_ascii_uppercase())
            .collect::<Vec<_>>()
            .join("+")
    };
    info!(
        "Starting pm-btc5m-shadow {} (asset={} extra={} fee={:.2}% epoch={} live_enabled={} require_gates={}) | bankroll=${:.2} | T=[{:.0},{:.0}]s | price=[{:.2},{:.2}] | smin={:.2}bp | edge={:.3} | cap={:.1}%/bkt={:.1}% | perp_guard={} | maker_enabled={} | port={}",
        STRATEGY_VERSION,
        cfg.asset_upper(),
        extra_label,
        cfg.taker_fee_rate * 100.0,
        cfg.ledger_epoch,
        cfg.live_trading_enabled,
        cfg.live_require_gates,
        cfg.initial_bankroll,
        cfg.window_min_secs,
        cfg.window_max_secs,
        cfg.price_min,
        cfg.price_max,
        cfg.sigma_min * 10_000.0,
        cfg.base_edge,
        cfg.max_exposure_pct * 100.0,
        cfg.max_bucket_exposure_pct * 100.0,
        cfg.perp_guard_enabled,
        cfg.maker_enabled,
        cfg.port
    );

    let (state, notify_rx) = AppState::new(cfg)?;

    if state.cfg.live_trading_enabled {
        state.live_executor.startup_preflight(&state).await;
    }

    // Seed volatility regimes and recent TWAP60 proxies concurrently for primary + extra assets
    tokio::join!(
        feeds::seed_candles_from_coinbase(state.clone()),
        multi_asset::seed_extra_candles_from_coinbase(state.clone()),
    );

    // Spawn read-only market data feeds, Binance Futures Perp lead/cancel feed, CLOB WS, CLOB RTT probe, settlement poller, recorder, notifier, and orchestrator
    tokio::spawn(feeds::run_binance_feed(state.clone()));
    tokio::spawn(feeds::run_binance_perp_feed(state.clone()));
    tokio::spawn(feeds::run_coinbase_feed(state.clone()));
    tokio::spawn(feeds::run_polymarket_poller(state.clone()));
    tokio::spawn(feeds::run_polymarket_ws(state.clone()));
    if !state.cfg.extra_market_assets.is_empty() {
        tokio::spawn(multi_asset::run_extra_binance_feed(state.clone()));
        tokio::spawn(multi_asset::run_extra_polymarket_poller(state.clone()));
        tokio::spawn(multi_asset::run_extra_polymarket_ws(state.clone()));
    }
    tokio::spawn(feeds::run_clob_rtt_probe(state.clone()));
    tokio::spawn(feeds::run_settlement_poller(state.clone()));
    tokio::spawn(feeds::run_raw_recorder(state.clone()));
    tokio::spawn(notifier::run_notifier(state.clone(), notify_rx));
    tokio::spawn(engine::run_shadow_orchestrator(state.clone()));

    let addr = SocketAddr::from(([0, 0, 0, 0], state.cfg.port));
    let app = api::build_router(state);
    info!("HTTP monitoring panel ready at http://{}/paper (JSON: /paper.json)", addr);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
