mod api;
mod config;
mod db;
mod defense;
mod engine;
mod feeds;
mod pricing;
mod simulator;
mod state;

use anyhow::Result;
use config::AppConfig;
use state::AppState;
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
        "Starting pm-btc5m-shadow v2 (TWAP60 READ-ONLY) | bankroll=${:.2} | sigma_min={:.6} | base_edge={:.3} | oracle_noise=${:.2} | port={}",
        cfg.initial_bankroll, cfg.sigma_min, cfg.base_edge, cfg.oracle_noise_usd, cfg.port
    );

    let state = AppState::new(cfg)?;

    // Seed volatility regimes and recent TWAP60 proxy before/alongside live feeds
    feeds::seed_candles_from_coinbase(state.clone()).await;

    // Spawn read-only market data feeds, official settlement poller, recorder, and Plan B/C orchestrator
    tokio::spawn(feeds::run_binance_feed(state.clone()));
    tokio::spawn(feeds::run_coinbase_feed(state.clone()));
    tokio::spawn(feeds::run_polymarket_poller(state.clone()));
    tokio::spawn(feeds::run_settlement_poller(state.clone()));
    tokio::spawn(feeds::run_raw_recorder(state.clone()));
    tokio::spawn(engine::run_shadow_orchestrator(state.clone()));

    let addr = SocketAddr::from(([0, 0, 0, 0], state.cfg.port));
    let app = api::build_router(state);
    info!("HTTP monitoring panel ready at http://{}/paper (JSON: /paper.json)", addr);

    let listener = tokio::net::TcpListener::bind(addr).await?;
    axum::serve(listener, app).await?;
    Ok(())
}
