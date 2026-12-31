//! Encode directly from the bounded receiver. Dropping the HTTP response
//! drops Generation even before the first token arrives.
use crate::{
    http::{ApiError, Reply},
    lane::{Chunk, Generation},
    text::Detokenizer,
};
use axum::response::sse::Event;
use futures_core::Stream;
use serde_json::{Value, json};
use std::{
    convert::Infallible,
    pin::Pin,
    task::{Context, Poll, ready},
};

pub(crate) struct Events {
    generation: Generation,
    reply: Reply,
    decoder: Detokenizer,
    first: bool,
    usage: Option<Value>,
    done: bool,
    closed: bool,
}

impl Events {
    pub fn new(generation: Generation, reply: Reply) -> Self {
        Self {
            generation,
            reply,
            decoder: Detokenizer::default(),
            first: true,
            usage: None,
            done: false,
            closed: false,
        }
    }
    fn message(&mut self, chunk: Chunk) -> Result<Value, ApiError> {
        let reason = chunk.end.as_ref().map(Reply::finish).transpose()?;
        let text = self.decoder.push(
            &self.reply.state.model.tokenizer,
            &chunk.ids,
            reason.is_some(),
        )?;
        let mut choice = json!({"index":0,"finish_reason":reason,"logprobs":null});
        if self.reply.chat {
            let mut delta = json!({"content":text});
            if self.first {
                delta["role"] = "assistant".into();
            }
            choice["delta"] = delta;
        } else {
            choice["text"] = text.into();
        }
        self.first = false;
        if self.reply.want_ids {
            choice["token_ids"] = json!(chunk.ids);
            if let Some(stop) = chunk.end.as_ref().and_then(|end| end.stop_token_id) {
                choice["stop_token_id"] = json!(stop);
            }
        }
        let mut body = self.reply.envelope(true, json!([choice]));
        if let Some(end) = chunk.end {
            self.done = true;
            if self.reply.want_usage {
                self.usage = Some(Reply::usage(&end));
            }
        }
        if self.reply.want_usage {
            body["usage"] = Value::Null
        }
        Ok(body)
    }
}

impl Stream for Events {
    type Item = Result<Event, Infallible>;
    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.closed {
            return Poll::Ready(None);
        }
        let event = if let Some(usage) = self.usage.take() {
            let mut body = self.reply.envelope(true, json!([]));
            body["usage"] = usage;
            body.to_string()
        } else if self.done {
            self.closed = true;
            "[DONE]".to_owned()
        } else {
            let chunk = ready!(self.generation.poll_chunk(cx));
            match chunk
                .ok_or_else(ApiError::aborted)
                .and_then(|c| self.message(c))
            {
                Ok(body) => body.to_string(),
                Err(e) => {
                    self.done = true;
                    e.body().to_string()
                }
            }
        };
        Poll::Ready(Some(Ok(Event::default().data(event))))
    }
}
