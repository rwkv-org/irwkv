// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

mod auth;
mod config;
mod crypto;
mod metrics;
mod proxy;
mod router;
mod state;

#[cfg(test)]
mod tests;

use std::time::Duration;

use anyhow::Result;
use clap::Parser;
use tokio::net::TcpListener;
use tokio::signal::unix::{SignalKind, signal};
use tracing::info;

use config::Config;
use state::{Database, Gateway};

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt().init();
    let mut config = Config::parse();
    let master_key = config.master_key()?;
    let mut database = Database::default();
    let snapshot = database
        .load(
            &config.database_url,
            config.salt_key.as_deref().unwrap_or(&master_key),
        )
        .await?;
    let listener = TcpListener::bind(config.listen).await?;
    let mut terminate = signal(SignalKind::terminate())?;
    let mut interrupt = signal(SignalKind::interrupt())?;
    info!(listen = %listener.local_addr()?, deployments = snapshot.deployment_count(),
          keys = snapshot.keys.len(), "serving inference gateway");
    let gateway = Gateway::new(
        snapshot,
        master_key,
        config.control_plane_url,
        Duration::from_secs(config.max_timeout_secs),
        config.pool_max_idle_per_host,
    )?;
    let sync = tokio::spawn(database.sync(
        gateway.clone(),
        config.database_url,
        config.salt_key,
        Duration::from_secs(config.sync_interval_secs),
    ));
    axum::serve(listener, proxy::app(gateway))
        .with_graceful_shutdown(async move {
            tokio::select! {
                _ = terminate.recv() => (),
                _ = interrupt.recv() => (),
            }
            info!("draining active requests");
        })
        .await?;
    sync.abort();
    Ok(())
}
