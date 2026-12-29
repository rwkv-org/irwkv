// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use std::collections::HashMap;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use axum::http::{HeaderMap, header};
use chrono::{NaiveDateTime, Utc};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use crate::proxy::ApiError;
use crate::router::InFlight;

#[derive(Default)]
pub struct VirtualKey {
    pub models: Vec<String>,
    pub blocked: bool,
    pub expires: Option<NaiveDateTime>,
    pub max_parallel_requests: usize,
    pub in_flight: Arc<AtomicUsize>,
}

pub fn authenticate<'a>(
    headers: &HeaderMap,
    master_key: &str,
    keys: &'a HashMap<String, VirtualKey>,
) -> Result<Option<&'a VirtualKey>, ApiError> {
    let token = headers
        .get(header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.split_once(' '))
        .filter(|(scheme, _)| scheme.eq_ignore_ascii_case("Bearer"))
        .map(|(_, token)| token)
        .or_else(|| headers.get("x-api-key")?.to_str().ok())
        .map(str::trim)
        .filter(|token| !token.is_empty())
        .ok_or(ApiError::Unauthorized)?;
    if bool::from(token.as_bytes().ct_eq(master_key.as_bytes())) {
        return Ok(None);
    }
    let mut hash = [0; 64];
    hex::encode_to_slice(Sha256::digest(token), &mut hash).expect("SHA-256 hex length");
    let key = keys
        .get(str::from_utf8(&hash).expect("hex is ASCII"))
        .ok_or(ApiError::Unauthorized)?;
    if key.blocked || key.expires.is_some_and(|expires| expires <= Utc::now().naive_utc()) {
        return Err(ApiError::Unauthorized);
    }
    Ok(Some(key))
}

impl VirtualKey {
    pub fn acquire(&self, model: &str) -> Result<Option<InFlight>, ApiError> {
        if !self.models.is_empty()
            && !self.models.iter().any(|name| name == "all-proxy-models" || name == model)
        {
            return Err(ApiError::Forbidden);
        }
        if self.max_parallel_requests == 0 {
            return Ok(None);
        }
        self.in_flight
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| {
                (n < self.max_parallel_requests).then_some(n + 1)
            })
            .map_err(|_| ApiError::RateLimited)?;
        Ok(Some(InFlight(self.in_flight.clone())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::http::HeaderValue;

    #[test]
    fn validate_bearer_and_api_keys() {
        let mut headers = HeaderMap::new();
        let hash = hex::encode(Sha256::digest("virtual"));
        let mut keys = HashMap::from([(hash.clone(), VirtualKey::default())]);
        for token in [
            None,
            Some("Bearer invalid"),
            Some("Basic virtual"),
            Some("Bearer "),
        ] {
            if let Some(token) = token {
                headers.insert(header::AUTHORIZATION, HeaderValue::from_static(token));
            }
            assert!(matches!(
                authenticate(&headers, "master", &keys),
                Err(ApiError::Unauthorized)
            ));
        }
        headers.insert(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer master"),
        );
        assert!(authenticate(&headers, "master", &keys).unwrap().is_none());
        headers.remove(header::AUTHORIZATION);
        headers.insert("x-api-key", HeaderValue::from_static("virtual"));
        assert!(authenticate(&headers, "master", &keys).unwrap().unwrap().acquire("any").is_ok());
        keys.get_mut(&hash).unwrap().blocked = true;
        assert!(matches!(
            authenticate(&headers, "master", &keys),
            Err(ApiError::Unauthorized)
        ));
        let key = keys.get_mut(&hash).unwrap();
        key.blocked = false;
        key.expires = Some(NaiveDateTime::MIN);
        assert!(matches!(
            authenticate(&headers, "master", &keys),
            Err(ApiError::Unauthorized)
        ));
    }

    #[test]
    fn allowlist_and_per_key_limits() {
        let mut key = VirtualKey {
            models: vec!["allowed".into()],
            max_parallel_requests: 1,
            ..Default::default()
        };
        assert!(matches!(key.acquire("other"), Err(ApiError::Forbidden)));
        let guard = key.acquire("allowed").unwrap();
        assert!(matches!(key.acquire("allowed"), Err(ApiError::RateLimited)));
        drop(guard);
        key.models = vec!["all-proxy-models".into()];
        assert!(key.acquire("other").is_ok());
    }
}
