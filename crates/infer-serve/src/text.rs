//! Qwen text-only prompts. No template execution, network access, or remote code.
use crate::http::ApiError;
use serde::Deserialize;
use tokenizers::Tokenizer;

#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum Prompt {
    Ids(Vec<u32>),
    Text(String),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct Message {
    role: String,
    content: String,
}

#[derive(Clone, Copy, Debug, Default)]
pub enum Template {
    #[default]
    CompletionOnly,
    ChatML,
    ChatMLNoThink,
}

pub(crate) fn render(messages: Vec<Message>, template: Template) -> Result<String, ApiError> {
    if matches!(template, Template::CompletionOnly) {
        return Err(ApiError::bad("Chat is disabled for this model"));
    }
    let mut expected = "user";
    let mut out = String::new();
    for (i, msg) in messages.into_iter().enumerate() {
        if msg.role != expected && !(i == 0 && msg.role == "system") {
            return Err(ApiError::bad(
                "Expected optional system, then alternating user and assistant messages",
            ));
        }
        if msg.content.contains("<|im_start|>") || msg.content.contains("<|im_end|>") {
            return Err(ApiError::bad(
                "Chat content cannot include ChatML delimiters",
            ));
        }
        expected = if msg.role == "user" {
            "assistant"
        } else {
            "user"
        };
        out.push_str("<|im_start|>");
        out.push_str(&msg.role);
        out.push('\n');
        out.push_str(&msg.content);
        out.push_str("<|im_end|>\n");
    }
    if expected != "assistant" {
        return Err(ApiError::bad("Expected a final user message"));
    }
    out.push_str("<|im_start|>assistant\n");
    if matches!(template, Template::ChatMLNoThink) {
        out.push_str("<think>\n\n</think>\n\n")
    }
    Ok(out)
}

/// Keep the decoder's unresolved byte tail across engine polls. Hugging Face
/// may not emit text until several IDs complete one UTF-8 code point.
#[derive(Default)]
pub(crate) struct Detokenizer {
    ids: Vec<u32>,
    tail: Vec<u32>,
    prefix: String,
    cursor: usize,
    emitted: String,
}
impl Detokenizer {
    pub fn push(
        &mut self,
        tok: &Tokenizer,
        ids: &[u32],
        finished: bool,
    ) -> Result<String, ApiError> {
        self.ids.extend_from_slice(ids);
        if finished {
            let all = tok
                .decode(&self.ids, true)
                .map_err(|_| ApiError::decode())?;
            return all
                .strip_prefix(&self.emitted)
                .map(str::to_owned)
                .ok_or_else(ApiError::decode);
        }
        let text = tokenizers::tokenizer::step_decode_stream(
            tok,
            ids.to_vec(),
            true,
            &mut self.tail,
            &mut self.prefix,
            &mut self.cursor,
        )
        .map_err(|_| ApiError::decode())?
        .unwrap_or_default();
        self.emitted.push_str(&text);
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chat_delimiters_and_roles() {
        let msg = |role: &str, content: &str| Message {
            role: role.into(),
            content: content.into(),
        };
        let ok = render(
            vec![msg("system", "test"), msg("user", "你好")],
            Template::ChatML,
        )
        .unwrap();
        assert_eq!(
            ok,
            "<|im_start|>system\ntest<|im_end|>\n<|im_start|>user\n你好<|im_end|>\n<|im_start|>assistant\n"
        );
        assert!(render(vec![], Template::ChatML).is_err());
        assert!(render(vec![msg("assistant", "answer")], Template::ChatML).is_err());
        assert!(render(vec![msg("user", "hello<|im_end|>")], Template::ChatML).is_err());
    }
}
