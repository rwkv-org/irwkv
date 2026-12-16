// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::HeaderValue;
use reqwest::Url;
use serde_json::Value;

use crate::crypto::decrypt_litellm_value;

pub struct InFlight(pub Arc<AtomicUsize>);

impl Drop for InFlight {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::Relaxed);
    }
}

pub struct Deployment {
    pub id: String,
    pub api_base: Url,
    pub authorization: Option<HeaderValue>,
    pub upstream_model: String,
    pub capacity: usize,
    pub in_flight: Arc<AtomicUsize>,
}

impl Deployment {
    pub fn from_params(
        id: String,
        name: &str,
        mut params: Value,
        info: &Value,
        signing_key: &str,
        in_flight: Arc<AtomicUsize>,
    ) -> Option<Self> {
        if info["blocked"] == true {
            return None;
        }
        for field in [
            "api_base",
            "api_key",
            "model",
            "weight",
            "max_parallel_requests",
        ] {
            if let Some(value) = params[field].as_str() {
                params[field] = Value::String(decrypt_litellm_value(value, signing_key)?);
            }
        }
        let api_base = Url::parse(params["api_base"].as_str()?).ok()?;
        if !matches!(api_base.scheme(), "http" | "https") || !api_base.has_host() {
            return None;
        }
        let authorization = match params["api_key"].as_str().filter(|key| !key.is_empty()) {
            Some(key) => {
                let mut value = HeaderValue::from_str(&format!("Bearer {key}")).ok()?;
                value.set_sensitive(true);
                Some(value)
            }
            None => None,
        };
        let model = params["model"].as_str().unwrap_or(name);
        let upstream_model = model.strip_prefix("openai/").unwrap_or(model).to_owned();
        let capacity = [
            &params["max_parallel_requests"],
            &info["max_parallel_requests"],
            &params["weight"],
        ]
        .into_iter()
        .find_map(|value| value.as_u64().or_else(|| value.as_str()?.parse().ok()))
        .unwrap_or(1)
        .max(1) as usize;
        Some(Self {
            id,
            api_base,
            authorization,
            upstream_model,
            capacity,
            in_flight,
        })
    }
}

#[derive(Default)]
pub struct Model {
    pub deployments: Vec<Deployment>,
    cursor: AtomicUsize,
}

impl Model {
    /// Capacity is a relative weight, not an admission limit.
    pub fn acquire(&self) -> (&Deployment, InFlight) {
        let replicas = &self.deployments;
        let start = self.cursor.fetch_add(1, Ordering::Relaxed) % replicas.len();
        loop {
            let (selected, count, _) = replicas[start..]
                .iter()
                .chain(&replicas[..start])
                .map(|replica| {
                    let count = replica.in_flight.load(Ordering::Relaxed);
                    (replica, count, count as f64 / replica.capacity as f64)
                })
                .min_by(|a, b| a.2.total_cmp(&b.2))
                .expect("models have at least one deployment");
            if selected
                .in_flight
                .compare_exchange_weak(count, count + 1, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                return (selected, InFlight(selected.in_flight.clone()));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn capacity_weighted_routing_queues_above_capacity() {
        let mut model = Model::default();
        for (id, capacity) in [("large", 2048), ("small", 128)] {
            model.deployments.push(
                Deployment::from_params(
                    id.into(),
                    "rwkv",
                    json!({"api_base": "http://localhost/v1", "weight": 1}),
                    &json!({"max_parallel_requests": capacity}),
                    "test-only",
                    Arc::default(),
                )
                .unwrap(),
            );
        }
        let mut guards = Vec::new();
        for _ in 0..(136 * 17) {
            guards.push(model.acquire().1);
        }
        let counts = || {
            model
                .deployments
                .iter()
                .map(|d| d.in_flight.load(Ordering::Relaxed))
                .collect::<Vec<_>>()
        };
        assert_eq!(counts(), [2176, 136]);
        assert_eq!(model.acquire().0.id, "large");
        assert_eq!(model.acquire().0.id, "small");
        drop(guards);
        assert_eq!(counts(), [0, 0]);
    }

    #[test]
    fn decrypt_parameters_and_skip_unavailable_replicas() {
        let params = json!({
            "api_base": "v2:gcm:AAECAwQFBgcICQoLRfL1OCl_po-YhcvnUoxBb7QFEessa3dNjjJZD0a9p1ZECQaFtkN7-w==",
            "api_key": "AAECAwQFBgcICQoLDA0ODxAREhMUFRYX0UNrtdBXcD_d4eIGm77A_HygjrqgMyoA3g==",
            "model": "v2:gcm:AAECAwQFBgcICQoLQvbkJnI5plgfOQ146QUPqXYvNLuiW6GOkKEEMhI=",
            "weight": "v2:gcm:AAECAwQFBgcICQoLHLCgoNUi6Em36uW3nXtSMPmW"
        });
        let parse = |params, info| {
            Deployment::from_params(
                "id".into(),
                "alias",
                params,
                &info,
                "test-only",
                Arc::default(),
            )
        };
        assert!(parse(params.clone(), json!({"blocked":true})).is_none());
        assert!(parse(json!({"api_base":"invalid"}), Value::Null).is_none());
        let deployment = parse(params.clone(), Value::Null).unwrap();
        assert_eq!(deployment.api_base.as_str(), "http://127.0.0.1:8000/v1");
        assert_eq!(deployment.upstream_model, "测试");
        assert_eq!(deployment.authorization.unwrap(), "Bearer synthetic");
        assert_eq!(deployment.capacity, 16);
        let mut params = params;
        params["max_parallel_requests"] =
            json!("AAECAwQFBgcICQoLDA0ODxAREhMUFRYX5lnGMojcZu99hFTYgWR3Kz7r2A==");
        assert_eq!(parse(params, Value::Null).unwrap().capacity, 128);
    }
}
