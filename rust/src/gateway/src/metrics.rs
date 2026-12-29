// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::atomic::Ordering;

use axum::Json;
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use prometheus_client::encoding::EncodeLabelSet;
use prometheus_client::encoding::text::encode;
use prometheus_client::metrics::counter::Counter;
use prometheus_client::metrics::family::Family;
use prometheus_client::metrics::gauge::Gauge;
use prometheus_client::registry::Registry;
use serde_json::json;

use crate::state::GatewaySnapshot;

#[derive(Clone, Debug, Hash, PartialEq, Eq, EncodeLabelSet)]
struct RequestLabels {
    model: String,
    status: u16,
}

#[derive(Default)]
pub struct Metrics {
    requests: Family<RequestLabels, Counter>,
    pub sync_failures: Counter,
}

impl Metrics {
    pub fn record(&self, model: String, status: StatusCode) {
        self.requests
            .get_or_create(&RequestLabels {
                model,
                status: status.as_u16(),
            })
            .inc();
    }

    pub fn scrape(&self, snapshot: &GatewaySnapshot) -> Response {
        let mut registry = Registry::with_prefix("irwkv_gateway");
        let active = Family::<Vec<(&str, String)>, Gauge>::default();
        for model in snapshot.models.values() {
            for deployment in &model.deployments {
                active
                    .get_or_create(&vec![("model_id", deployment.id.clone())])
                    .set(deployment.in_flight.load(Ordering::Relaxed) as i64);
            }
        }
        registry.register(
            "in_flight",
            "Active inference streams by deployment",
            active,
        );
        registry.register(
            "requests",
            "Inference requests by model and status",
            self.requests.clone(),
        );
        registry.register(
            "sync_failures",
            "Failed snapshot refreshes",
            self.sync_failures.clone(),
        );
        let mut body = String::new();
        encode(&mut body, &registry).expect("encoding metrics to a string");
        (
            [(
                header::CONTENT_TYPE,
                "application/openmetrics-text; version=1.0.0; charset=utf-8",
            )],
            body,
        )
            .into_response()
    }
}

pub fn health(snapshot: &GatewaySnapshot) -> Response {
    Json(json!({
        "status": "ok",
        "deployments": snapshot.deployment_count(),
        "keys": snapshot.keys.len(),
        "last_sync_age_secs": snapshot.synced_at.elapsed().as_secs(),
    }))
    .into_response()
}
