use crate::{
    lane::{Broker, End, Error, Generation},
    stream::Events,
    text::{Codec, Detokenizer, Message, Prompt, Template},
};
use axum::{
    Json, Router,
    extract::{DefaultBodyLimit, State, rejection::JsonRejection},
    http::StatusCode,
    response::{IntoResponse, Response, Sse},
    routing::{get, post},
};
use infer_core::FinishReason;
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    fmt::Write as _,
    sync::Arc,
    time::{SystemTime, UNIX_EPOCH},
};
use tokenizers::Tokenizer;
use tokio::sync::Semaphore;

pub struct Model<T = Tokenizer> {
    pub id: String,
    pub tokenizer: T,
    pub eos: Option<u32>,
    pub template: Template,
    pub context: usize,
}

pub(crate) struct StateData {
    pub broker: Broker,
    pub model: Model<Codec>,
    tokenizer_slots: Arc<Semaphore>,
}
type Shared = Arc<StateData>;

#[derive(Debug)]
pub(crate) struct ApiError(StatusCode, &'static str);
impl ApiError {
    pub(crate) fn bad(message: &'static str) -> Self {
        Self(StatusCode::BAD_REQUEST, message)
    }
    pub(crate) fn decode() -> Self {
        Self(StatusCode::INTERNAL_SERVER_ERROR, "Token decoding failed")
    }
    pub(crate) fn aborted() -> Self {
        Self(StatusCode::SERVICE_UNAVAILABLE, "Generation interrupted")
    }
    pub(crate) fn body(&self) -> Value {
        let kind = if self.0.is_client_error() {
            "invalid_request_error"
        } else {
            "server_error"
        };
        json!({"error":{"message":self.1,"type":kind,"code":self.0.as_u16()}})
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(self.body())).into_response()
    }
}
impl From<Error> for ApiError {
    fn from(e: Error) -> Self {
        match e {
            Error::Full => Self(StatusCode::TOO_MANY_REQUESTS, "Admission queue full"),
            Error::Closed => Self::aborted(),
            Error::Invalid => Self::bad("Request exceeds context capacity"),
        }
    }
}

#[derive(Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct StreamOptions {
    #[serde(default)]
    include_usage: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Generate {
    model: String,
    prompt: Option<Prompt>,
    messages: Option<Vec<Message>>,
    max_tokens: Option<usize>,
    temperature: Option<f64>,
    n: Option<usize>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    return_token_ids: bool,
}

pub(crate) struct Reply {
    pub state: Shared,
    pub chat: bool,
    pub want_ids: bool,
    pub want_usage: bool,
    id: String,
    created: u64,
}

impl Reply {
    pub fn envelope(&self, stream: bool, choices: Value) -> Value {
        let object = match (self.chat, stream) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            (false, _) => "text_completion",
        };
        json!({"id":self.id,"object":object,"model":self.state.model.id,
            "created":self.created,"choices":choices})
    }
    pub fn finish(end: &End) -> Result<&'static str, ApiError> {
        match end.reason {
            FinishReason::Length => Ok("length"),
            FinishReason::Eos => Ok("stop"),
            FinishReason::Timeout => Err(ApiError(
                StatusCode::GATEWAY_TIMEOUT,
                "Generation timed out",
            )),
            _ => Err(ApiError::aborted()),
        }
    }
    pub fn usage(end: &End) -> Value {
        json!({"prompt_tokens":end.input,"completion_tokens":end.generated,
            "total_tokens":end.input+end.generated,"prompt_tokens_details":{"cached_tokens":end.reused}})
    }
    async fn collect(self, mut generation: Generation) -> Result<Response, ApiError> {
        let mut ids = vec![];
        while let Some(chunk) = generation.recv().await {
            ids.extend(chunk.ids);
            let Some(end) = chunk.end else { continue };
            let reason = Self::finish(&end)?;
            let text = Detokenizer::default().push(&self.state.model.tokenizer, &ids, true)?;
            let mut choice = json!({"index":0,"finish_reason":reason,"logprobs":null});
            if self.chat {
                choice["message"] = json!({"role":"assistant","content":text});
            } else {
                choice["text"] = text.into();
            }
            if self.want_ids {
                choice["token_ids"] = json!(ids);
                if let Some(stop) = end.stop_token_id {
                    choice["stop_token_id"] = json!(stop);
                }
            }
            let mut body = self.envelope(false, json!([choice]));
            body["usage"] = Self::usage(&end);
            return Ok(Json(body).into_response());
        }
        Err(ApiError::aborted())
    }
}

async fn submit(
    state: Shared,
    input: Result<Json<Generate>, JsonRejection>,
    chat: bool,
) -> Result<Response, ApiError> {
    let Json(req) = input.map_err(|_| ApiError::bad("Invalid JSON body or unsupported options"))?;
    if req.model != state.model.id {
        return Err(ApiError(StatusCode::NOT_FOUND, "Unknown model"));
    }
    if req.n.unwrap_or(1) != 1 || req.temperature.unwrap_or(0.0) != 0.0 {
        return Err(ApiError::bad("Only n=1 and temperature=0 are supported"));
    }
    if req.stream_options.is_some() && !req.stream {
        return Err(ApiError::bad("stream_options requires stream=true"));
    }
    let max = req.max_tokens.unwrap_or(16);
    if max == 0 || max >= state.model.context {
        return Err(ApiError::bad("Invalid generation limit"));
    }
    let prompt = match (chat, req.prompt, req.messages) {
        (true, None, Some(msg)) => {
            Prompt::Text(state.model.tokenizer.chat(msg, state.model.template)?)
        }
        (false, Some(p), None) => p,
        _ => {
            return Err(ApiError::bad(
                "Expected prompt for completions or messages for chat",
            ));
        }
    };
    let tokens = match prompt {
        Prompt::Text(text) => {
            let s = state.clone();
            let permit = s
                .tokenizer_slots
                .clone()
                .try_acquire_owned()
                .map_err(|_| Error::Full)?;
            tokio::task::spawn_blocking(move || {
                let _permit = permit;
                s.model.tokenizer.encode(text, chat)
            })
            .await
            .map_err(|_| ApiError::aborted())??
        }
        Prompt::Ids(ids) => {
            if ids.iter().any(|&t| !state.model.tokenizer.contains(t)) {
                return Err(ApiError::bad("Unknown token ID"));
            }
            ids
        }
    };
    if tokens.is_empty() || tokens.len() > state.model.context - max {
        return Err(ApiError::bad("Input is empty or exceeds context capacity"));
    }
    let eos = if req.ignore_eos {
        None
    } else {
        state.model.eos
    };
    let generation = state.broker.submit(tokens, max, eos).await?;
    let reply = Reply {
        state,
        chat,
        want_ids: req.return_token_ids,
        want_usage: req.stream_options.unwrap_or_default().include_usage,
        id: format!(
            "{}-{}",
            if chat { "chatcmpl" } else { "cmpl" },
            generation.id
        ),
        created: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
    };
    if req.stream {
        Ok(Sse::new(Events::new(generation, reply)).into_response())
    } else {
        reply.collect(generation).await
    }
}

async fn models(State(state): State<Shared>) -> Json<Value> {
    Json(
        json!({"object":"list","data":[{"id":state.model.id,"object":"model","owned_by":"local"}]}),
    )
}
async fn health(State(state): State<Shared>) -> StatusCode {
    if state.broker.available() {
        StatusCode::OK
    } else {
        StatusCode::SERVICE_UNAVAILABLE
    }
}
async fn metrics(State(state): State<Shared>) -> String {
    let m = state.broker.stats();
    let mut text = String::new();
    for (key, n) in [
        ("streams", m.streams as u64),
        ("owner_polls_total", m.polls),
        ("rejected_total", m.rejected),
        ("aborted_total", m.aborted),
        ("completed_total", m.completed),
        ("expired_total", m.expired),
        ("failed_total", m.failed),
        ("cached_tokens_total", m.reused),
    ] {
        writeln!(text, "deepinfer_{key} {n}").unwrap()
    }
    for (i, r) in m.replicas.iter().enumerate() {
        for (key, n) in [
            ("healthy", u64::from(r.healthy)),
            ("inflight", u64::from(r.busy)),
            ("submitted_total", r.submitted),
            ("finished_total", r.finished),
            ("output_tokens_total", r.output),
            ("computed_tokens_total", r.work),
            ("steps_total", r.jobs),
            ("prefix_wait_turns_total", r.coalesced_turns),
            ("pages", r.pages as u64),
            ("free_pages", r.free as u64),
            ("leases", r.leased as u64),
            ("graph_primes_total", r.graphs.primed),
            ("graph_captures_total", r.graphs.captures),
            ("graph_replays_total", r.graphs.launches),
            ("eager_total", r.graphs.eager),
        ] {
            writeln!(text, "deepinfer_{key}{{replica=\"{i}\"}} {n}").unwrap()
        }
    }
    text
}

pub fn router(broker: Broker, model: Model) -> Router {
    let Model {
        id,
        tokenizer,
        eos,
        template,
        context,
    } = model;
    build_router(
        broker,
        Model {
            id,
            tokenizer: Codec::Hf(Box::new(tokenizer)),
            eos,
            template,
            context,
        },
    )
}

/// Use the checkpoint's fixed single-turn template and byte-level decoder.
#[cfg(feature = "qwen4-text")]
pub fn qwen4_router(broker: Broker, id: String, q: Arc<infer_moe::tokenizer::TextCodec>) -> Router {
    build_router(
        broker,
        Model {
            id,
            eos: Some(q.eos()),
            context: infer_moe::qwen4::MAX_CONTEXT,
            tokenizer: Codec::Qwen4(q),
            template: Template::CompletionOnly,
        },
    )
}

fn build_router(broker: Broker, model: Model<Codec>) -> Router {
    Router::new()
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/v1/models", get(models))
        .route(
            "/v1/completions",
            post(|State(s): State<Shared>, r| submit(s, r, false)),
        )
        .route(
            "/v1/chat/completions",
            post(|State(s): State<Shared>, r| submit(s, r, true)),
        )
        .layer(DefaultBodyLimit::max(1024 * 1024))
        .with_state(Arc::new(StateData {
            broker,
            model,
            tokenizer_slots: Arc::new(Semaphore::new(16)),
        }))
}
