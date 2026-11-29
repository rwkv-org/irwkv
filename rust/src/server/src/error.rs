// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use thiserror_ext::{AsReport as _, Construct, Macro};

use crate::routes::openai::utils::types::{ErrorDetail, ErrorResponse};

/// Small OpenAI-style error family used by the minimal HTTP layer.
#[derive(Debug, Construct, Macro)]
pub enum ApiError {
    /// The request is syntactically valid OpenAI JSON but asks for unsupported
    /// behavior.
    InvalidRequest {
        message: String,
        param: Option<&'static str>,
    },
    /// The requested model name does not match the single configured model.
    ModelNotFound { model: String },
    /// The request body could not be parsed as valid JSON.
    JsonParseError { message: String },
    /// The requested operation conflicts with current server state.
    Conflict { message: String },
    /// An unexpected internal failure happened before streaming started.
    ServerError { message: String },
}

impl ApiError {
    /// Return the HTTP status code associated with this API error.
    pub fn status_code(&self) -> StatusCode {
        match self {
            Self::InvalidRequest { .. } => StatusCode::BAD_REQUEST,
            Self::ModelNotFound { .. } => StatusCode::NOT_FOUND,
            Self::Conflict { .. } => StatusCode::CONFLICT,
            Self::ServerError { .. } => StatusCode::INTERNAL_SERVER_ERROR,
            Self::JsonParseError { .. } => StatusCode::BAD_REQUEST,
        }
    }

    /// Convert this error into the standard OpenAI-compatible JSON error
    /// payload.
    pub fn to_error_response(&self) -> ErrorResponse {
        let error = match self {
            Self::InvalidRequest { message, param } => ErrorDetail {
                message: message.clone(),
                error_type: "invalid_request_error".to_string(),
                param: param.map(|p| p.to_string()),
                code: Some("invalid_request_error".to_string()),
            },
            Self::ModelNotFound { model } => ErrorDetail {
                message: format!("The model `{model}` does not exist."),
                error_type: "invalid_request_error".to_string(),
                param: Some("model".to_string()),
                code: Some("model_not_found".to_string()),
            },
            Self::ServerError { message } => ErrorDetail {
                message: message.clone(),
                error_type: "server_error".to_string(),
                param: None,
                code: Some("server_error".to_string()),
            },
            Self::JsonParseError { message } => ErrorDetail {
                message: message.clone(),
                error_type: "invalid_request_error".to_string(),
                param: None,
                code: Some("json_parse_error".to_string()),
            },
            Self::Conflict { message } => ErrorDetail {
                message: message.clone(),
                error_type: "conflict_error".to_string(),
                param: None,
                code: Some("conflict_error".to_string()),
            },
        };

        ErrorResponse { error }
    }
}

impl From<JsonRejection> for ApiError {
    fn from(error: JsonRejection) -> Self {
        Self::json_parse_error(error.body_text())
    }
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.status_code(), Json(self.to_error_response())).into_response()
    }
}

/// Classify a text-pipeline submit failure: request validation failures are
/// the client's fault and map to HTTP 400, mirroring the Python frontend.
/// Everything else stays an internal 500.
pub fn text_submit_error(context: &'static str, error: irwkv_text::Error) -> ApiError {
    if error.is_request_validation_error() {
        return invalid_request!("{error}");
    }
    server_error!("{}: {}", context, error.to_report_string())
}

/// Like [`text_submit_error`], for the chat pipeline (which both wraps the
/// text errors and raises its own prompt-length variant).
pub fn chat_submit_error(context: &'static str, error: irwkv_chat::Error) -> ApiError {
    if error.is_request_validation_error() {
        return invalid_request!("{error}");
    }
    server_error!("{}: {}", context, error.to_report_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_validation_errors_map_to_bad_request() {
        let cases: [(irwkv_text::Error, &[&str]); 10] = [
            (
                irwkv_text::Error::PromptTooLong {
                    max_model_len: 8192,
                    prompt_len: 9000,
                },
                &["8192", "9000"],
            ),
            (
                irwkv_llm::Error::from(irwkv_engine_core_client::Error::RequestValidation {
                    message: "Invalid structured outputs: bad grammar".to_string(),
                })
                .into(),
                &["Invalid structured outputs: bad grammar"],
            ),
            (
                irwkv_text::Error::InvalidThinkingTokenBudget,
                &["thinking_token_budget"],
            ),
            (
                irwkv_text::Error::MinTokensExceedsMaxTokens {
                    min_tokens: 5,
                    max_tokens: 4,
                },
                &["min_tokens=5", "max_tokens=4"],
            ),
            (
                irwkv_text::Error::SamplingParams(irwkv_text::SamplingParamsError::OutOfRange {
                    parameter: "top_p",
                    value: 0.0,
                    expected: "(0, 1]",
                }),
                &["top_p"],
            ),
            (
                irwkv_text::Error::Llm(irwkv_llm::Error::EmptyPromptTokenIds {
                    request_id: "req-1".to_string(),
                }),
                &["req-1"],
            ),
            (
                irwkv_text::Error::Logprobs(irwkv_text::LogprobsError::TooManyCount {
                    parameter: "logprobs",
                    requested: 1000,
                    max_allowed: 20,
                }),
                &["logprobs"],
            ),
            (
                irwkv_text::Error::TokenIds(irwkv_text::TokenIdsError::OutOfVocab {
                    parameter: "logprob_token_ids",
                    token_ids: vec![1000],
                    vocab_size: 1000,
                }),
                &["logprob_token_ids"],
            ),
            (
                irwkv_text::Error::TokenIds(irwkv_text::TokenIdsError::EmptyAllowedTokenIds),
                &["allowed_token_ids"],
            ),
            (
                irwkv_text::Error::TruncatePromptTokensExceedsBudget {
                    value: 8000,
                    budget: 4000,
                },
                &["truncate_prompt_tokens=8000", "max_tokens = 4000"],
            ),
        ];

        for (error, expected_substrings) in cases {
            let api_error = text_submit_error("failed to submit completion request", error);
            assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
            let response = api_error.to_error_response();
            assert_eq!(response.error.error_type, "invalid_request_error");
            for needle in expected_substrings {
                assert!(
                    response.error.message.contains(needle),
                    "expected {:?} in {:?}",
                    needle,
                    response.error.message
                );
            }
        }

        let api_error = text_submit_error(
            "failed to submit completion request",
            irwkv_text::Error::InvalidTruncatePromptTokens { value: -2 },
        );
        assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
        assert!(api_error.to_error_response().error.message.contains("must be >= -1"));
    }

    #[test]
    fn chat_validation_errors_map_to_bad_request() {
        let cases = [
            irwkv_chat::Error::Text(irwkv_text::Error::PromptTooLong {
                max_model_len: 8192,
                prompt_len: 9000,
            }),
            irwkv_chat::Error::Text(irwkv_text::Error::Logprobs(
                irwkv_text::LogprobsError::TooManyCount {
                    parameter: "prompt_logprobs",
                    requested: 1000,
                    max_allowed: 20,
                },
            )),
            irwkv_chat::Error::InvalidReasoningEffort(
                "DeepSeek V4.1 reasoning_effort must be within [1, 100]".to_string(),
            ),
            irwkv_chat::Error::InvalidReasoningControl {
                message: "template kwarg `thinking` must be a boolean".to_string(),
            },
            irwkv_chat::Error::ChatTemplateThrown {
                message: "Unexpected reasoning effort high.".to_string(),
            },
        ];

        for error in cases {
            let api_error = chat_submit_error("failed to submit chat request", error);
            assert_eq!(api_error.status_code(), StatusCode::BAD_REQUEST);
            assert_eq!(
                api_error.to_error_response().error.error_type,
                "invalid_request_error"
            );
        }
    }

    #[test]
    fn non_validation_submit_errors_stay_internal() {
        let chat_err = chat_submit_error(
            "failed to submit chat request",
            irwkv_chat::Error::ChatTemplate(
                "failed to render jinja template: unknown function".to_string(),
            ),
        );
        assert_eq!(chat_err.status_code(), StatusCode::INTERNAL_SERVER_ERROR);

        let text_err = text_submit_error(
            "failed to submit completion request",
            irwkv_text::Error::Tokenizer("backend exploded".to_string()),
        );
        assert_eq!(text_err.status_code(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(
            text_err
                .to_error_response()
                .error
                .message
                .starts_with("failed to submit completion request:")
        );
    }
}
