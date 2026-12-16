// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::{Duration, Instant};

use axum::Router;
use axum::body::Body;
use axum::extract::Request;
use axum::http::{StatusCode, header};
use axum::response::IntoResponse as _;
use bytes::Bytes;
use expect_test::expect;
use futures::{StreamExt, stream};
use reqwest::{Client, RequestBuilder};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::net::TcpListener;
use tokio::sync::{Barrier, Notify, watch};
use tokio::time::timeout;
use uuid::Uuid;

use crate::auth::VirtualKey;
use crate::proxy;
use crate::router::{Deployment, Model};
use crate::state::{Gateway, GatewaySnapshot};

const CHAT: &str = "/v1/chat/completions";
const COMPLETIONS: &str = "/v1/completions";
const FIRST: &[u8] = b"data: {\"prompt_text\":\"rwkv\", \"choices\":[]}\n\n";
const LAST: &[u8] = b"data: {\"usage\": {\"total_tokens\": 7}}\n\ndata: [DONE]\n\n";

async fn serve(router: Router) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    url
}

struct Fixture {
    gateway: Arc<Gateway>,
    client: Client,
    url: String,
}

impl Fixture {
    async fn new(upstream: Router, limit: usize, name: &str) -> Self {
        let url = serve(upstream).await;
        let mut model = Model::default();
        model.deployments.push(Deployment::from_params(
            "deployment-1".into(), "rwkv",
            json!({"api_base": format!("{url}/v1/"), "api_key": "upstream", "model": "openai/rwkv"}),
            &Value::Null, "test-only", Arc::default(),
        ).unwrap());
        let key = VirtualKey {
            models: vec!["rwkv".into(), "alias".into()],
            max_parallel_requests: limit,
            ..Default::default()
        };
        let snapshot = GatewaySnapshot {
            keys: HashMap::from([(hex::encode(Sha256::digest("virtual")), key)]),
            models: HashMap::from([(name.into(), model)]),
            synced_at: Instant::now(),
        };
        let gateway = Gateway::new(
            snapshot,
            "master".into(),
            url.parse().unwrap(),
            Duration::from_secs(1),
            4096,
        )
        .unwrap();
        let url = serve(proxy::app(gateway.clone())).await;
        let client = Client::builder()
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .build()
            .unwrap();
        Self {
            gateway,
            client,
            url,
        }
    }

    fn chat(&self) -> RequestBuilder {
        self.client
            .post(format!("{}{CHAT}", self.url))
            .bearer_auth("virtual")
            .body(r#"{"model":"rwkv","stream":true}"#)
    }

    fn counts(&self) -> (usize, usize) {
        let snapshot = self.gateway.snapshot.load();
        let deployment = &snapshot.models.values().next().unwrap().deployments[0];
        let key = snapshot.keys.values().next().unwrap();
        (
            deployment.in_flight.load(Ordering::Relaxed),
            key.in_flight.load(Ordering::Relaxed),
        )
    }
}

#[tokio::test]
async fn forwards_chat_sse_and_rwkv_fields_byte_for_byte() {
    const INPUT: &str = r#"{ "messages":[{"model":"nested","content":"你好"}], "model" : "rwkv", "return_prompt_text":true,"penalty_decay":0.90,"chat_template_kwargs":{"x":1},"return_token_ids":true,"stream":true}"#;
    let next = Arc::new(Barrier::new(2));
    let release = next.clone();
    let fixture = Fixture::new(
        Router::new().fallback(move |request: Request| async move {
            assert_eq!(request.uri().path(), CHAT);
            assert_eq!(request.headers()[header::AUTHORIZATION], "Bearer upstream");
            assert_eq!(request.headers()[header::CONTENT_TYPE], "application/json");
            assert_eq!(request.headers()["x-request-id"], "client-request");
            assert_eq!(
                axum::body::to_bytes(request.into_body(), usize::MAX).await.unwrap(),
                INPUT
            );
            let chunks = stream::once(async { Ok::<_, Infallible>(FIRST) }).chain(stream::once(
                async move {
                    release.wait().await;
                    Ok(LAST)
                },
            ));
            (
                [(header::CONTENT_TYPE, "text/event-stream")],
                Body::from_stream(chunks),
            )
        }),
        1,
        "rwkv",
    )
    .await;
    let mut response = fixture
        .chat()
        .header("x-request-id", "client-request")
        .body(INPUT)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.headers()[header::CONTENT_TYPE],
        "text/event-stream"
    );
    assert_eq!(response.headers()["x-litellm-model-id"], "deployment-1");
    let id = Uuid::parse_str(response.headers()["x-litellm-call-id"].to_str().unwrap()).unwrap();
    assert_eq!(id.get_version_num(), 4);
    assert_eq!(response.chunk().await.unwrap().unwrap(), FIRST);
    assert_eq!(fixture.counts(), (1, 1));
    next.wait().await;
    assert_eq!(response.bytes().await.unwrap(), LAST);
    assert_eq!(fixture.counts(), (0, 0));
    let metrics = fixture
        .client
        .get(format!("{}/gateway/metrics", fixture.url))
        .send()
        .await
        .unwrap()
        .text()
        .await
        .unwrap();
    assert!(metrics.contains(r#"irwkv_gateway_in_flight{model_id="deployment-1"} 0"#));
    assert!(metrics.contains(r#"irwkv_gateway_requests_total{model="rwkv",status="200"} 1"#));
    assert!(metrics.contains("irwkv_gateway_sync_failures_total 0"));
}

#[tokio::test]
async fn alias_rewrites_only_top_level_model_and_preserves_logprobs() {
    const INPUT: &str = r#"{ "prompt":["alias","a"],"extra":{"model":"alias"}, "model" : "ali\u0061s", "prompt_logprobs":20, "penalty_decay":0.80 }"#;
    const OUTPUT: &str = r#"{"choices":[{"prompt_logprobs":[null,{"42":{"logprob":-0.500}}]}]}"#;
    let fixture = Fixture::new(
        Router::new().fallback(|request: Request| async move {
            assert_eq!(request.uri().path(), COMPLETIONS);
            let body = axum::body::to_bytes(request.into_body(), usize::MAX).await.unwrap();
            assert_eq!(body, INPUT.replace(r"ali\u0061s", "rwkv"));
            (StatusCode::CREATED, [(header::RETRY_AFTER, "7")], OUTPUT)
        }),
        1,
        "alias",
    )
    .await;
    let response = fixture
        .client
        .post(format!("{}{COMPLETIONS}", fixture.url))
        .header("x-api-key", "master")
        .body(INPUT)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::CREATED);
    assert_eq!(response.headers()[header::RETRY_AFTER], "7");
    assert_eq!(response.bytes().await.unwrap(), OUTPUT);
}

#[tokio::test]
async fn json_errors_and_model_permissions() {
    let fixture = Fixture::new(Router::new(), 1, "rwkv").await;
    let response = fixture.client.post(format!("{}{CHAT}", fixture.url)).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let response = fixture.chat().body(r#"{"model":"forbidden"}"#).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let response = fixture.chat().body(r#"{"model":"alias"}"#).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    let payload = response.text().await.unwrap();
    expect![[r#"{"error":{"message":"Invalid model name passed in model=alias","type":"invalid_request_error","param":null,"code":"400"}}"#]]
        .assert_eq(&payload);
    let response = fixture.chat().body(r#"{"model":"rwkv","model":"other"}"#).send().await.unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
}

#[tokio::test]
async fn rejects_chunked_inference_body_above_32_mib() {
    let chunk = Bytes::from_static(&[0; 64 * 1024]);
    let chunks = std::iter::repeat_n(chunk, 512).chain([Bytes::from_static(b"x")]);
    let body = Body::from_stream(stream::iter(chunks.map(Ok::<_, Infallible>)));
    let error = proxy::inference_body(Request::new(body)).await.unwrap_err();
    assert_eq!(
        error.into_response().status(),
        StatusCode::PAYLOAD_TOO_LARGE
    );
}

struct Cancelled(Arc<Notify>);

impl Drop for Cancelled {
    fn drop(&mut self) {
        self.0.notify_one();
    }
}

async fn pending_stream() -> (Fixture, Arc<Notify>) {
    let closed = Arc::new(Notify::new());
    let signal = closed.clone();
    let fixture = Fixture::new(
        Router::new().fallback(move || {
            let cancel = Cancelled(signal.clone());
            async move {
                let chunks = stream::once(async { Ok::<_, Infallible>(FIRST) }).chain(
                    stream::once(async move {
                        let _cancel = cancel;
                        std::future::pending().await
                    }),
                );
                Body::from_stream(chunks)
            }
        }),
        1,
        "rwkv",
    )
    .await;
    (fixture, closed)
}

#[tokio::test]
async fn disconnect_cancels_upstream_and_releases_both_permits() {
    let (fixture, closed) = pending_stream().await;
    let mut response = fixture.chat().send().await.unwrap();
    assert_eq!(response.chunk().await.unwrap().unwrap(), FIRST);
    assert_eq!(fixture.counts(), (1, 1));
    let limited = fixture.chat().send().await.unwrap();
    assert_eq!(limited.status(), StatusCode::TOO_MANY_REQUESTS);
    let disconnected = Instant::now();
    drop(response);
    timeout(Duration::from_secs(2), closed.notified()).await.unwrap();
    assert_eq!(fixture.counts(), (0, 0));
    eprintln!("upstream cancelled in {:?}", disconnected.elapsed());
}

#[tokio::test]
async fn upstream_body_error_propagates_and_releases_permits() {
    let fail = Arc::new(Notify::new());
    let ready = fail.clone();
    let fixture = Fixture::new(
        Router::new().fallback(move || async move {
            let chunks = stream::once(async { Ok(FIRST) }).chain(stream::once(async move {
                ready.notified().await;
                Err(std::io::Error::other("upstream stream interrupted"))
            }));
            (StatusCode::SERVICE_UNAVAILABLE, Body::from_stream(chunks))
        }),
        1,
        "rwkv",
    )
    .await;
    let mut response = fixture.chat().send().await.unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.chunk().await.unwrap().unwrap(), FIRST);
    assert_eq!(fixture.counts(), (1, 1));
    fail.notify_one();
    assert!(response.chunk().await.is_err());
    assert_eq!(fixture.counts(), (0, 0));
}

#[tokio::test]
async fn control_plane_preserves_requests_and_refreshes_only_successful_writes() {
    let fixture = Fixture::new(
        Router::new().fallback(|request: Request| async move {
            let (parts, body) = request.into_parts();
            assert_eq!(parts.headers[header::AUTHORIZATION], "Bearer management");
            let status = if parts.uri.path() == "/key/delete" {
                StatusCode::FORBIDDEN
            } else {
                StatusCode::ACCEPTED
            };
            let headers = [
                ("x-path", parts.uri.to_string()),
                ("x-method", parts.method.to_string()),
            ];
            (status, headers, body)
        }),
        1,
        "rwkv",
    )
    .await;
    let path = "/model/deploy/update?x=%2F&x=2";
    let response = fixture
        .client
        .patch(format!("{}{path}", fixture.url))
        .bearer_auth("management")
        .body("payload")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::ACCEPTED);
    assert_eq!(response.headers()["x-path"], path);
    assert_eq!(response.headers()["x-method"], "PATCH");
    assert_eq!(response.bytes().await.unwrap(), "payload");
    timeout(Duration::from_secs(1), fixture.gateway.refresh.notified())
        .await
        .unwrap();

    for path in [
        "/ui/",
        "/v1/models",
        "/metrics",
        "/health",
        "/v1/completions",
    ] {
        let response = fixture
            .client
            .get(format!("{}{path}", fixture.url))
            .bearer_auth("management")
            .send()
            .await
            .unwrap();
        assert_eq!(response.headers()["x-path"], path);
        assert_eq!(response.headers()["x-method"], "GET");
    }
    let response = fixture
        .client
        .post(format!("{}/key/delete", fixture.url))
        .bearer_auth("management")
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    assert!(futures::FutureExt::now_or_never(fixture.gateway.refresh.notified()).is_none());
}

#[tokio::test]
async fn timeout_releases_permits_before_headers_and_between_chunks() {
    let slow = Fixture::new(
        Router::new().fallback(std::future::pending::<StatusCode>),
        1,
        "rwkv",
    )
    .await;
    let response = timeout(
        Duration::from_secs(3),
        slow.chat().header("x-litellm-timeout", "99").send(),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
    assert_eq!(slow.counts(), (0, 0));

    let (fixture, closed) = pending_stream().await;
    let mut response =
        fixture.chat().body(r#"{"model":"rwkv","timeout":0.2}"#).send().await.unwrap();
    assert_eq!(response.chunk().await.unwrap().unwrap(), FIRST);
    assert!(response.chunk().await.is_err());
    timeout(Duration::from_secs(2), closed.notified()).await.unwrap();
    assert_eq!(fixture.counts(), (0, 0));
}

fn peak_rss_kib() -> Option<usize> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find(|line| line.starts_with("VmHWM:"))?
        .split_whitespace()
        .nth(1)?
        .parse()
        .ok()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn forwards_500_concurrent_streams_with_bounded_memory() {
    const N: usize = 500;
    const CHUNKS: usize = 64;
    let chunk = Bytes::from(format!("data: {{\"text\":\"{}\"}}\n\n", "x".repeat(8192)));
    let chunk_len = chunk.len();
    let expected = Bytes::from([FIRST, &chunk.repeat(CHUNKS), LAST].concat());
    let (release, wait) = watch::channel(());
    let fixture = Fixture::new(
        Router::new().fallback(move || {
            let wait = wait.clone();
            let chunk = chunk.clone();
            async move {
                let first = stream::once(async { Bytes::from_static(FIRST) });
                let chunks = std::iter::repeat_n(chunk, CHUNKS).chain([Bytes::from_static(LAST)]);
                let rest = stream::unfold((wait, chunks), |(mut wait, mut chunks)| async move {
                    let chunk = chunks.next()?;
                    wait.changed().await.unwrap();
                    Some((chunk, (wait, chunks)))
                });
                (
                    [(header::CONTENT_TYPE, "text/event-stream")],
                    Body::from_stream(first.chain(rest).map(Ok::<_, Infallible>)),
                )
            }
        }),
        N,
        "rwkv",
    )
    .await;
    let baseline = peak_rss_kib();
    let mut clients = tokio::task::JoinSet::new();
    let ready = Arc::new(Barrier::new(N + 1));
    for _ in 0..N {
        let request = fixture.chat();
        let expected = expected.clone();
        let ready = ready.clone();
        clients.spawn(async move {
            let mut response = request.send().await.unwrap();
            let mut offset = 0;
            while let Some(bytes) = response.chunk().await.unwrap() {
                let end = offset + bytes.len();
                assert_eq!(bytes, &expected[offset..end]);
                offset = end;
                if offset >= FIRST.len() && (offset - FIRST.len()).is_multiple_of(chunk_len) {
                    ready.wait().await;
                }
            }
            assert_eq!(offset, expected.len());
        });
    }
    // Simulate successive generation steps. All 500 clients must receive each
    // event before the upstreams generate the next, independent of TCP framing.
    timeout(Duration::from_secs(30), async {
        for _ in 0..=CHUNKS {
            ready.wait().await;
            assert_eq!(fixture.counts(), (N, N));
            release.send(()).unwrap();
        }
        clients.join_all().await;
    })
    .await
    .unwrap();
    assert_eq!(fixture.counts(), (0, 0));
    if let (Some(before), Some(after)) = (baseline, peak_rss_kib()) {
        let growth = after.saturating_sub(before);
        eprintln!(
            "{} bytes, peak RSS growth {growth} KiB across client, gateway and upstream",
            expected.len() * N
        );
        assert!(growth < N * 256, "peak RSS growth: {growth} KiB");
    }
}
