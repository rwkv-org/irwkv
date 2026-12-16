// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::atomic::AtomicUsize;
use std::sync::{Arc, Weak};
use std::time::{Duration, Instant};

use anyhow::{Context, Result};
use arc_swap::ArcSwap;
use reqwest::{Client, Url, redirect};
use serde_json::Value;
use thiserror_ext::AsReport as _;
use tokio::sync::Notify;
use tokio_postgres::{IsolationLevel, NoTls};
use tracing::warn;

use crate::auth::VirtualKey;
use crate::metrics::Metrics;
use crate::router::{Deployment, Model};

pub struct Gateway {
    pub snapshot: ArcSwap<GatewaySnapshot>,
    pub refresh: Notify,
    pub metrics: Metrics,
    pub client: Client,
    pub master_key: String,
    pub control_plane_url: Url,
    pub max_timeout: Duration,
}

impl Gateway {
    pub fn new(
        snapshot: GatewaySnapshot,
        master_key: String,
        control_plane_url: Url,
        max_timeout: Duration,
        pool_max_idle_per_host: usize,
    ) -> Result<Arc<Self>> {
        let client = Client::builder()
            .no_proxy()
            .redirect(redirect::Policy::none())
            .pool_max_idle_per_host(pool_max_idle_per_host)
            .tcp_nodelay(true)
            .tcp_keepalive(Duration::from_secs(60))
            .build()?;
        Ok(Arc::new(Self {
            snapshot: ArcSwap::from_pointee(snapshot),
            refresh: Notify::new(),
            metrics: Metrics::default(),
            client,
            master_key,
            control_plane_url,
            max_timeout,
        }))
    }
}

pub struct GatewaySnapshot {
    pub models: HashMap<String, Model>,
    pub keys: HashMap<String, VirtualKey>,
    pub synced_at: Instant,
}

impl GatewaySnapshot {
    pub fn deployment_count(&self) -> usize {
        self.models.values().map(|model| model.deployments.len()).sum()
    }
}

/// Keep counters alive through snapshots and outstanding response bodies only.
#[derive(Default)]
struct Counters(HashMap<String, Weak<AtomicUsize>>);

impl Counters {
    fn get(&mut self, id: &str) -> Arc<AtomicUsize> {
        if let Some(counter) = self.0.get(id).and_then(Weak::upgrade) {
            return counter;
        }
        let counter = Arc::default();
        self.0.insert(id.to_owned(), Arc::downgrade(&counter));
        counter
    }
}

#[derive(Default)]
pub struct Database {
    client: Option<tokio_postgres::Client>,
    deployments: Counters,
    keys: Counters,
}

fn json_field(value: Option<Value>) -> Result<Value> {
    match value {
        Some(Value::String(json)) => Ok(serde_json::from_str(&json)?),
        other => Ok(other.unwrap_or_default()),
    }
}

impl Database {
    pub async fn load(&mut self, database_url: &str, signing_key: &str) -> Result<GatewaySnapshot> {
        if self.client.as_ref().is_none_or(tokio_postgres::Client::is_closed) {
            let (client, connection) = tokio_postgres::connect(database_url, NoTls)
                .await
                .context("connecting to LiteLLM PostgreSQL")?;
            tokio::spawn(async move {
                if let Err(error) = connection.await {
                    warn!(error = %error.as_report(), "PostgreSQL connection closed");
                }
            });
            self.client = Some(client);
        }
        let transaction = self
            .client
            .as_mut()
            .unwrap()
            .build_transaction()
            .isolation_level(IsolationLevel::RepeatableRead)
            .read_only(true)
            .start()
            .await?;
        let deployments = transaction
            .query(
                r#"SELECT model_id, model_name, litellm_params, model_info
               FROM "LiteLLM_ProxyModelTable" WHERE blocked IS NOT TRUE"#,
                &[],
            )
            .await?;
        let tokens = transaction
            .query(
                r#"SELECT token, models, max_parallel_requests, blocked, expires
               FROM "LiteLLM_VerificationToken""#,
                &[],
            )
            .await?;
        transaction.commit().await?;

        self.deployments.0.retain(|_, value| value.strong_count() > 0);
        self.keys.0.retain(|_, value| value.strong_count() > 0);
        let mut models = HashMap::<String, Model>::new();
        for row in deployments {
            let id: String = row.try_get("model_id")?;
            let name: String = row.try_get("model_name")?;
            let counter = self.deployments.get(&id);
            if let Some(deployment) = Deployment::from_params(
                id,
                &name,
                json_field(row.try_get("litellm_params")?)?,
                &json_field(row.try_get("model_info")?)?,
                signing_key,
                counter,
            ) {
                models.entry(name).or_default().deployments.push(deployment);
            }
        }
        let mut keys = HashMap::with_capacity(tokens.len());
        for row in tokens {
            let token: String = row.try_get("token")?;
            let limit: Option<i32> = row.try_get("max_parallel_requests")?;
            let key = VirtualKey {
                models: row.try_get::<_, Option<_>>("models")?.unwrap_or_default(),
                max_parallel_requests: limit.unwrap_or_default().max(0) as usize,
                blocked: row.try_get::<_, Option<_>>("blocked")?.unwrap_or_default(),
                expires: row.try_get("expires")?,
                in_flight: self.keys.get(&token),
            };
            keys.insert(token, key);
        }
        Ok(GatewaySnapshot {
            models,
            keys,
            synced_at: Instant::now(),
        })
    }

    pub async fn sync(
        mut self,
        gateway: Arc<Gateway>,
        database_url: String,
        salt_key: Option<String>,
        interval: Duration,
    ) {
        let signing_key = salt_key.as_deref().unwrap_or(&gateway.master_key);
        loop {
            tokio::select! {
                _ = gateway.refresh.notified() => (),
                _ = tokio::time::sleep(interval) => (),
            }
            match self.load(&database_url, signing_key).await {
                Ok(snapshot) => gateway.snapshot.store(Arc::new(snapshot)),
                Err(error) => {
                    gateway.metrics.sync_failures.inc();
                    warn!(error = %error.as_report(), "retaining previous LiteLLM snapshot");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::Ordering;

    #[test]
    fn active_stream_survives_deployment_refresh() {
        let mut counters = Counters::default();
        let mut reload = || {
            let mut model = Model::default();
            model.deployments.push(
                Deployment::from_params(
                    "id".into(),
                    "alias",
                    json!({"api_base":"http://localhost/v1"}),
                    &Value::Null,
                    "test-only",
                    counters.get("id"),
                )
                .unwrap(),
            );
            model
        };
        let guard = reload().acquire().1;
        let next = reload();
        let count = &next.deployments[0].in_flight;
        assert_eq!(count.load(Ordering::Relaxed), 1);
        drop(guard);
        assert_eq!(count.load(Ordering::Relaxed), 0);
    }
}
