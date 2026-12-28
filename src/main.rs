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
        "Starting pm-btc5m-shadow v6 (epoch={} READ-ONLY, anti-knife) | bankroll=${:.2} | price=[{:.2},{:.2}] | oracle_bps={:.1} | alpha={:.2} | latency=[{},{}]ms sign=[{},{}]ms probe={} queue=[{},{}]ms tail={:.0}%+[{},{}]ms | kelly={:.2} | cap={:.1}%/{:.1}% | port={}",
        cfg.ledger_epoch,
        cfg.initial_bankroll,
        cfg.price_min,
        cfg.price_max,
        cfg.oracle_noise_bps,
        cfg.market_prior_alpha,
        cfg.latency_min_ms,
        cfg.latency_max_ms,
        cfg.sign_latency_min_ms,
        cfg.sign_latency_max_ms,
        cfg.clob_rtt_probe_enabled,
        cfg.queue_latency_min_ms,
        cfg.queue_latency_max_ms,
        cfg.tail_spike_prob * 100.0,
        cfg.tail_spike_min_ms,
        cfg.tail_spike_max_ms,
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
