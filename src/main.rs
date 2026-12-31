mod api;
mod config;
mod db;
mod defense;
mod engine;
mod feeds;
mod live_exec;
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
    let _ = dotenvy::dotenv();
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")))
        .init();

    let cfg = AppConfig::from_env()?;
    info!(
        "Starting pm-btc5m-shadow {} (asset={} fee={:.2}% epoch={} live_enabled={} require_gates={}) | bankroll=${:.2} | T=[{:.0},{:.0}]s | price=[{:.2},{:.2}] | div<={:.2} | perp_guard={} | maker_enabled={} | port={}",
        STRATEGY_VERSION,
        cfg.asset_upper(),
        cfg.taker_fee_rate * 100.0,
        cfg.ledger_epoch,
        cfg.live_trading_enabled,
        cfg.live_require_gates,
        cfg.initial_bankroll,
        cfg.window_min_secs,
        cfg.window_max_secs,
        cfg.price_min,
        cfg.price_max,
        cfg.max_model_market_divergence,
        cfg.perp_guard_enabled,
        cfg.maker_enabled,
        cfg.port
    );

    let (state, notify_rx) = AppState::new(cfg)?;

    if state.cfg.live_trading_enabled {
        state.live_executor.startup_preflight(&state).await;
    }

    // Seed volatility regimes and recent TWAP60 proxy before/alongside live feeds
    feeds::seed_candles_from_coinbase(state.clone()).await;

    // Spawn read-only market data feeds, Binance Futures Perp lead/cancel feed, CLOB WS, CLOB RTT probe, settlement poller, recorder, notifier, and orchestrator
    tokio::spawn(feeds::run_binance_feed(state.clone()));
    tokio::spawn(feeds::run_binance_perp_feed(state.clone()));
    tokio::spawn(feeds::run_coinbase_feed(state.clone()));
    tokio::spawn(feeds::run_polymarket_poller(state.clone()));
    tokio::spawn(feeds::run_polymarket_ws(state.clone()));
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
