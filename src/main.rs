mod api;
mod config;
mod db;
mod defense;
mod engine;
mod feeds;
mod notifier;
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
        "Starting pm-btc5m-shadow v9 (asset={} fee={:.2}% epoch={} READ-ONLY) | bankroll=${:.2} | T=[{:.0},{:.0}]s | price=[{:.2},{:.2}] | oracle=${:.2}/{:.1}bps | alpha={:.2} | edge={:.1}% | latency=[{},{}]ms | kelly={:.2} | cap={:.2}%/{:.2}% | port={}",
        cfg.asset_upper(),
        cfg.taker_fee_rate * 100.0,
        cfg.ledger_epoch,
        cfg.initial_bankroll,
        cfg.window_min_secs,
        cfg.window_max_secs,
        cfg.price_min,
        cfg.price_max,
        cfg.oracle_noise_usd,
        cfg.oracle_noise_bps,
        cfg.market_prior_alpha,
        cfg.base_edge * 100.0,
        cfg.latency_min_ms,
        cfg.latency_max_ms,
        cfg.kelly_multiplier,
        cfg.max_exposure_pct * 100.0,
        cfg.max_value_exposure_pct * 100.0,
        cfg.port
    );

    let (state, notify_rx) = AppState::new(cfg)?;

    // Seed volatility regimes and recent TWAP60 proxy before/alongside live feeds
    feeds::seed_candles_from_coinbase(state.clone()).await;

    // Spawn read-only market data feeds, CLOB WS, read-only CLOB RTT probe, official settlement poller, recorder, notifier, and Plan B/C orchestrator
    tokio::spawn(feeds::run_binance_feed(state.clone()));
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
