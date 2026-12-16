// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::body::{Body, HttpBody as _};
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, HeaderValue, Method, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::{Json, RequestExt as _, Router};
use bytes::Bytes;
use futures::{StreamExt, TryStreamExt as _, stream};
use serde::Deserialize;
use serde_json::{json, value::RawValue};
use thiserror_ext::{AsReport as _, Macro};
use tracing::warn;
use uuid::Uuid;

use crate::auth::authenticate;
use crate::metrics;
use crate::router::InFlight;
use crate::state::Gateway;

const MAX_REQUEST_BODY_BYTES: usize = 32 * 1024 * 1024;

#[derive(Debug, thiserror::Error, Macro)]
pub enum ApiError {
    #[error("Authentication Error, invalid or missing API key")]
    Unauthorized,
    #[error("API key does not have access to this model")]
    Forbidden,
    #[error("Max parallel request limit reached")]
    RateLimited,
    #[error("{message}")]
    InvalidRequest { message: String },
    #[error("Request body exceeds the {} MiB limit", MAX_REQUEST_BODY_BYTES / (1024 * 1024))]
    PayloadTooLarge,
    #[error("Upstream request failed")]
    BadGateway,
    #[error("Upstream request timed out")]
    Timeout,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, kind) = match self {
            Self::Unauthorized => (StatusCode::UNAUTHORIZED, "authentication_error"),
            Self::Forbidden => (StatusCode::FORBIDDEN, "permission_error"),
            Self::RateLimited => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_error"),
            Self::InvalidRequest { .. } => (StatusCode::BAD_REQUEST, "invalid_request_error"),
            Self::PayloadTooLarge => (StatusCode::PAYLOAD_TOO_LARGE, "invalid_request_error"),
            Self::BadGateway => (StatusCode::BAD_GATEWAY, "api_error"),
            Self::Timeout => (StatusCode::GATEWAY_TIMEOUT, "timeout"),
        };
        (
            status,
            Json(json!({"error": {
                "message": self.to_report_string(),
                "type": kind,
                "param": null,
                "code": status.as_str(),
            }})),
        )
            .into_response()
    }
}

pub fn app(gateway: Arc<Gateway>) -> Router {
    Router::new().fallback(dispatch).with_state(gateway)
}

async fn dispatch(
    State(gateway): State<Arc<Gateway>>,
    request: Request,
) -> Result<Response, ApiError> {
    match (request.method(), request.uri().path()) {
        (&Method::GET, "/gateway/health") => Ok(metrics::health(&gateway.snapshot.load())),
        (&Method::GET, "/gateway/metrics") => Ok(gateway.metrics.scrape(&gateway.snapshot.load())),
        (&Method::POST, "/v1/chat/completions" | "/v1/completions") => {
            let mut label = String::new();
            let response = inference(&gateway, request, &mut label).await.into_response();
            gateway.metrics.record(label, response.status());
            Ok(response)
        }
        _ => control_plane(&gateway, request).await,
    }
}

#[derive(Deserialize)]
struct InferenceRequest<'a> {
    #[serde(borrow)]
    model: &'a RawValue,
    #[serde(borrow)]
    timeout: Option<&'a RawValue>,
}

impl InferenceRequest<'_> {
    fn timeout(&self, headers: &HeaderMap, max: Duration) -> Option<Duration> {
        let raw = headers
            .get("x-litellm-timeout")
            .and_then(|value| value.to_str().ok())
            .or_else(|| self.timeout.map(|value| value.get().trim_matches('"')))?;
        let secs = raw.parse::<f64>().ok()?;
        if !secs.is_finite() || secs <= 0.0 {
            return None;
        }
        Duration::try_from_secs_f64(secs.min(max.as_secs_f64())).ok()
    }

    fn body(&self, bytes: &Bytes, model: &str, upstream_model: &str) -> (reqwest::Body, usize) {
        if model == upstream_model {
            return (bytes.clone().into(), bytes.len());
        }
        // RawValue borrows exactly the top-level JSON token, including its quotes.
        let raw = self.model.get();
        let start = raw.as_ptr().addr() - bytes.as_ptr().addr();
        let replacement =
            Bytes::from(serde_json::to_vec(upstream_model).expect("serializing a string"));
        let len = bytes.len() - raw.len() + replacement.len();
        let parts = [
            bytes.slice(..start),
            replacement,
            bytes.slice(start + raw.len()..),
        ];
        (
            reqwest::Body::wrap_stream(stream::iter(parts.map(Ok::<_, Infallible>))),
            len,
        )
    }
}

pub(super) async fn inference_body(mut request: Request) -> Result<Bytes, ApiError> {
    if request.body().size_hint().lower() > MAX_REQUEST_BODY_BYTES as u64 {
        return Err(ApiError::PayloadTooLarge);
    }
    DefaultBodyLimit::max(MAX_REQUEST_BODY_BYTES).apply(&mut request);
    request.extract::<Bytes, _>().await.map_err(|error| match error.status() {
        StatusCode::PAYLOAD_TOO_LARGE => ApiError::PayloadTooLarge,
        _ => invalid_request!("Invalid request body"),
    })
}

async fn inference(
    gateway: &Gateway,
    mut request: Request,
    label: &mut String,
) -> Result<Response, ApiError> {
    let headers = std::mem::take(request.headers_mut());
    let uri = std::mem::take(request.uri_mut());
    let snapshot = gateway.snapshot.load_full();
    let key = authenticate(&headers, &gateway.master_key, &snapshot.keys)?;
    let bytes = inference_body(request).await?;
    let payload: InferenceRequest = serde_json::from_slice(&bytes)
        .map_err(|_| invalid_request!("Invalid JSON or missing model"))?;
    let name: String = serde_json::from_str(payload.model.get())
        .map_err(|_| invalid_request!("Expected a string model name"))?;
    // Only configured names may create metric labels.
    let model = snapshot.models.get(&name);
    if model.is_some() {
        label.clone_from(&name);
    }
    let key_guard = key.map(|key| key.acquire(&name)).transpose()?.flatten();
    let model =
        model.ok_or_else(|| invalid_request!("Invalid model name passed in model={name}"))?;
    let (deployment, guard) = model.acquire();
    let timeout = payload.timeout(&headers, gateway.max_timeout);
    let (body, len) = payload.body(&bytes, &name, &deployment.upstream_model);
    drop(bytes);
    let mut url = deployment.api_base.clone();
    let base = url.path().trim_end_matches('/');
    let endpoint = uri.path().strip_prefix("/v1").unwrap();
    url.set_path(&format!(
        "{}{endpoint}",
        if base.is_empty() { "/v1" } else { base }
    ));
    let mut upstream = gateway
        .client
        .post(url)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, len)
        .body(body);
    if let Some(auth) = &deployment.authorization {
        upstream = upstream.header(header::AUTHORIZATION, auth);
    }
    if let Some(id) = headers.get("x-request-id") {
        upstream = upstream.header("x-request-id", id);
    }
    let model_id = deployment.id.parse::<HeaderValue>().map_err(|error| {
        warn!(error = %error.as_report(), "Invalid deployment ID header");
        ApiError::BadGateway
    })?;
    drop(snapshot);
    forward(upstream, timeout, model_id, (guard, key_guard)).await
}

async fn with_timeout<T>(
    timeout: Option<Duration>,
    future: impl Future<Output = T>,
) -> Result<T, ApiError> {
    match timeout {
        Some(duration) => {
            tokio::time::timeout(duration, future).await.map_err(|_| ApiError::Timeout)
        }
        None => Ok(future.await),
    }
}

async fn forward(
    request: reqwest::RequestBuilder,
    timeout: Option<Duration>,
    model_id: HeaderValue,
    guards: (InFlight, Option<InFlight>),
) -> Result<Response, ApiError> {
    let mut upstream = with_timeout(timeout, request.send()).await?.map_err(|error| {
        warn!(?model_id, error = %error.without_url().as_report(), "Inference request failed");
        ApiError::BadGateway
    })?;
    let status = upstream.status();
    let mut headers = end_to_end(upstream.headers_mut());
    headers.insert(
        "x-litellm-call-id",
        Uuid::new_v4().to_string().parse().unwrap(),
    );
    headers.insert("x-litellm-model-id", model_id.clone());

    // The downstream body is the sole owner of both permits and the upstream
    // stream, even before its first poll. No forwarding task or chunk queue.
    let body = stream::try_unfold(
        (upstream.bytes_stream(), guards, model_id),
        move |(mut stream, guards, model_id)| async move {
            let chunk =
                with_timeout(timeout, stream.next()).await?.transpose().map_err(|error| {
                    warn!(
                        ?model_id,
                        error = %error.without_url().as_report(),
                        "Inference stream interrupted"
                    );
                    ApiError::BadGateway
                })?;
            Ok::<_, ApiError>(chunk.map(|bytes| (bytes, (stream, guards, model_id))))
        },
    );
    Ok((status, headers, Body::from_stream(body)).into_response())
}

fn end_to_end(headers: &mut HeaderMap) -> HeaderMap {
    let mut headers = std::mem::take(headers);
    let nominated: Vec<_> = headers
        .get_all(header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .filter_map(|name| header::HeaderName::from_bytes(name.trim().as_bytes()).ok())
        .collect();
    for name in nominated {
        headers.remove(name);
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-connection",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    ] {
        headers.remove(name);
    }
    headers
}

fn control_plane_log_path(path: &str) -> &str {
    // LiteLLM accepts raw virtual keys as path parameters.
    let Some((_, tail)) = path.split_once("/key/") else {
        return path;
    };
    match tail.trim_end_matches('/').rsplit_once('/') {
        Some((_, "regenerate")) => "/key/{key}/regenerate",
        Some((_, "reset_spend")) => "/key/{key}/reset_spend",
        None if !tail.starts_with("sk-") => path,
        _ => "/key/{key}",
    }
}

async fn control_plane(gateway: &Gateway, request: Request) -> Result<Response, ApiError> {
    let (mut parts, body) = request.into_parts();
    let uri = parts.uri;
    let path = uri.path().strip_prefix("/v1").unwrap_or(uri.path());
    let refresh = matches!(
        parts.method,
        Method::POST | Method::PATCH | Method::PUT | Method::DELETE
    ) && (path.starts_with("/model/") || path.starts_with("/key/"));
    let url = format!(
        "{}{}",
        gateway.control_plane_url.as_str().trim_end_matches('/'),
        uri.path_and_query().map_or("/", |path| path.as_str())
    );
    let mut upstream = gateway
        .client
        .request(parts.method, url)
        .headers(end_to_end(&mut parts.headers))
        .body(reqwest::Body::wrap_stream(body.into_data_stream()))
        .send()
        .await
        .map_err(|error| {
            warn!(
                path = control_plane_log_path(uri.path()),
                error = %error.without_url().as_report(),
                "Control plane request failed"
            );
            ApiError::BadGateway
        })?;
    if refresh && upstream.status().is_success() {
        gateway.refresh.notify_one();
    }
    Ok((
        upstream.status(),
        end_to_end(upstream.headers_mut()),
        Body::from_stream(upstream.bytes_stream().map_err(move |error| {
            let error = error.without_url();
            warn!(
                path = control_plane_log_path(uri.path()),
                error = %error.as_report(),
                "Control plane stream interrupted"
            );
            error
        })),
    )
        .into_response())
}
