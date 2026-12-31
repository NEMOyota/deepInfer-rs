//! Text-only Qwen4 BPE from the GGUF vocabulary. Control IDs belong to
//! the renderer. User content always goes through the ordinary vocabulary.
use crate::checkpoint::Checkpoint;
use candle_core::{Error, Result};
use tokenizers::{
    SplitDelimiterBehavior, Tokenizer,
    models::bpe::{BPE, Vocab},
    pre_tokenizers::{
        byte_level::ByteLevel,
        sequence::Sequence,
        split::{Split, SplitPattern},
    },
};

// Qwen4 shares its pre-tokenization with Qwen3.5. Whole pre-token hits
// bypass the merge table, as in llama.cpp's qwen4 vocabulary.
const PATTERN: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
fn bad(e: impl std::fmt::Display) -> Error {
    Error::Msg(format!("Qwen4 tokenizer: {e}"))
}
type Merges = Vec<(String, String)>;
fn build(vocab: Vocab, merges: Merges) -> Result<Tokenizer> {
    let bpe = BPE::builder()
        .vocab_and_merges(vocab, merges)
        .ignore_merges(true)
        .build()
        .map_err(bad)?;
    let split = Split::new(
        SplitPattern::Regex(PATTERN.into()),
        SplitDelimiterBehavior::Isolated,
        false,
    )
    .map_err(bad)?;
    let byte = ByteLevel::new(false, false, false);
    let mut t = Tokenizer::new(bpe);
    t.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), byte.into()])));
    Ok(t)
}

// Invert GPT-2's byte-to-codepoint mapping once at load time. A token
// can end inside a UTF-8 scalar, so exposing strings per token loses data.
fn symbol_byte(c: char) -> Result<u8> {
    match c as u32 {
        33..=126 | 161..=172 | 174..=255 => Ok(c as u8),
        n @ 256..=288 => Ok((n - 256) as u8),
        n @ 289..=322 => Ok((127 + n - 289) as u8),
        323 => Ok(173),
        _ => Err(bad("invalid GPT-2 byte symbol")),
    }
}
#[derive(Default)]
struct Pieces {
    end: Vec<u32>,
    data: Vec<u8>,
}
impl Pieces {
    fn push(&mut self, word: Option<&str>) -> Result<()> {
        if let Some(word) = word {
            if word.is_empty() {
                return Err(bad("empty ordinary token"));
            }
            for c in word.chars() {
                self.data.push(symbol_byte(c)?);
            }
        }
        self.end.push(self.data.len().try_into().map_err(bad)?);
        Ok(())
    }
    fn get(&self, id: u32) -> Option<&[u8]> {
        let i = id as usize;
        let end = *self.end.get(i)? as usize;
        let start = if i == 0 { 0 } else { self.end[i - 1] as usize };
        (start != end).then(|| &self.data[start..end])
    }
}

pub struct TextCodec {
    t: Tokenizer,
    pieces: Pieces,
    start: u32,
    end: u32,
    eot: u32,
    think: u32,
    close: u32,
    image: u32,
}
impl TextCodec {
    pub fn from_gguf(db: &Checkpoint) -> Result<Self> {
        if db.value("tokenizer.ggml.model")?.to_string()? != "gpt2"
            || db.value("tokenizer.ggml.pre")?.to_string()? != "qwen4"
        {
            return Err(bad("expected gpt2/qwen4"));
        }
        let tok = db.value("tokenizer.ggml.tokens")?.to_vec()?;
        let kind = db.value("tokenizer.ggml.token_type")?.to_vec()?;
        if tok.len() != kind.len() || tok.is_empty() || tok.len() > i32::MAX as usize {
            return Err(bad("inconsistent vocabulary"));
        }
        let mut pieces = Pieces::default();
        let mut vocab = Vocab::default();
        vocab.reserve(tok.len());
        let mut reserved = std::collections::BTreeMap::new();
        for (i, (entry, ty)) in tok.iter().zip(kind).enumerate() {
            let piece = entry.to_string()?;
            let ty = ty.to_i32()?;
            match ty {
                1 => {
                    if vocab.insert(piece.clone(), i as u32).is_some() {
                        return Err(bad("duplicate token"));
                    }
                }
                3 => {
                    if reserved.insert(piece.as_str(), i as u32).is_some() {
                        return Err(bad("duplicate control"));
                    }
                }
                5 => (),
                _ => return Err(bad(format!("unsupported token type {ty}"))),
            }
            pieces.push((ty == 1).then_some(piece.as_str()))?;
        }
        if !ByteLevel::alphabet()
            .iter()
            .all(|c| vocab.contains_key(&c.to_string()))
        {
            return Err(bad("incomplete byte alphabet"));
        }
        let mut merges = Vec::new();
        for entry in db.value("tokenizer.ggml.merges")?.to_vec()? {
            let (a, b) = entry
                .to_string()?
                .split_once(' ')
                .ok_or_else(|| bad("bad BPE pair"))?;
            merges.push((a.to_owned(), b.to_owned()));
        }
        let special = |s: &str| {
            reserved
                .get(s)
                .copied()
                .ok_or_else(|| bad(format!("missing {s}")))
        };
        let end = special("<|im_end|>")?;
        if end as usize != db.number("tokenizer.ggml.eos_token_id")? {
            return Err(bad("unexpected chat stop ID"));
        }
        let image = db.number("qwen4exp.ple.image_token_id")?;
        if image >= tok.len()
            || pieces.get(image as u32).is_some()
            || tok.len() != db.weight("token_embd.weight")?.dims()[0]
        {
            return Err(bad("incompatible image ID or vocabulary"));
        }
        Ok(Self {
            image: image as u32,
            t: build(vocab, merges)?,
            pieces,
            start: special("<|im_start|>")?,
            end,
            eot: special("<|endoftext|>")?,
            think: special("<think>")?,
            close: special("</think>")?,
        })
    }
    /// This decoder has no vision input for the image placeholder.
    pub fn accepts_input(&self, id: u32) -> bool {
        (id as usize) < self.vocabulary() && id != self.image
    }
    pub fn eos(&self) -> u32 {
        self.end
    }
    pub fn vocabulary(&self) -> usize {
        self.pieces.end.len()
    }
    pub fn is_stop(&self, id: u32) -> bool {
        id == self.end || id == self.eot
    }
    pub fn is_text(&self, id: u32) -> bool {
        self.pieces.get(id).is_some()
    }
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let ids = self.t.encode_fast(text, false).map_err(bad)?;
        Ok(ids.get_ids().to_vec())
    }
    /// One user message with reasoning effort off. Do not evaluate arbitrary
    /// chat templates embedded in weights. Tokenize only text between controls.
    pub fn user_turn(&self, user: &str) -> Result<Vec<u32>> {
        let mut ids = vec![self.start];
        ids.extend(self.encode("system\nReasoning effort is set to off.")?);
        ids.push(self.end);
        ids.extend(self.encode("\n")?);
        ids.push(self.start);
        ids.extend(self.encode(&format!("user\n{user}"))?);
        ids.push(self.end);
        ids.extend(self.encode("\n")?);
        ids.push(self.start);
        ids.extend(self.encode("assistant\n")?);
        ids.extend([self.think, self.close]);
        Ok(ids)
    }
    /// Raw bytes for one regular token. Do not interpret reserved IDs as user text.
    pub fn bytes(&self, id: u32) -> Result<&[u8]> {
        self.pieces
            .get(id)
            .ok_or_else(|| bad(format!("expected ordinary text, found id {id}")))
    }
    /// Convert consecutive text pieces to UTF-8. A truncated scalar becomes U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut data = vec![];
        for &id in ids {
            data.extend_from_slice(self.bytes(id)?);
        }
        Ok(String::from_utf8_lossy(&data).into_owned())
    }
}

/// Stateful output decoder. Preserve incomplete UTF-8 between HTTP chunks.
/// Reserved token IDs remain visible to callers requesting raw tokens.
#[derive(Default)]
pub struct OutputDecoder {
    tail: Vec<u8>,
}
impl OutputDecoder {
    pub fn push(&mut self, codec: &TextCodec, ids: &[u32], finished: bool) -> Result<String> {
        if ids.iter().any(|&id| id as usize >= codec.vocabulary()) {
            return Err(bad("unknown output ID"));
        }
        for &id in ids {
            if let Some(bytes) = codec.pieces.get(id) {
                self.tail.extend_from_slice(bytes);
            }
        }
        let mut out = String::new();
        let mut offset = 0;
        while offset < self.tail.len() {
            match std::str::from_utf8(&self.tail[offset..]) {
                Ok(s) => {
                    out.push_str(s);
                    offset = self.tail.len();
                }
                Err(err) => {
                    let valid = err.valid_up_to();
                    out.push_str(
                        std::str::from_utf8(&self.tail[offset..offset + valid]).map_err(bad)?,
                    );
                    offset += valid;
                    if let Some(n) = err.error_len() {
                        out.push(char::REPLACEMENT_CHARACTER);
                        offset += n;
                    } else if finished {
                        out.push(char::REPLACEMENT_CHARACTER);
                        offset = self.tail.len();
                    } else {
                        break;
                    }
                }
            }
        }
        self.tail.drain(..offset);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn byte_codec() -> Result<TextCodec> {
        let mut vocab = Vocab::default();
        let mut pieces = Pieces::default();
        let mut alphabet: Vec<_> = ByteLevel::alphabet().into_iter().collect();
        alphabet.sort_unstable();
        for (i, c) in alphabet.into_iter().enumerate() {
            let s = c.to_string();
            pieces.push(Some(&s))?;
            vocab.insert(s, i as u32);
        }
        for _ in 0..6 {
            pieces.push(None)?;
        }
        Ok(TextCodec {
            t: build(vocab, vec![])?,
            pieces,
            start: 256,
            end: 257,
            eot: 258,
            think: 259,
            close: 260,
            image: 261,
        })
    }
    #[test]
    fn output_preserves_split_unicode_and_reports_truncation_once() -> Result<()> {
        let q = byte_codec()?;
        assert!(q.accepts_input(q.eos()));
        assert!(!q.accepts_input(261));
        assert!(!q.accepts_input(262));
        let mut ids = q.encode("₿abc🔬你�👨‍🔬𓀀")?;
        ids.push(q.eos());
        let bytes = q.encode("🔬")?;
        ids.extend([bytes[2], bytes[3], bytes[0], bytes[1]]);
        let text = ids
            .iter()
            .copied()
            .filter(|&id| q.is_text(id))
            .collect::<Vec<_>>();
        for width in 1..=ids.len() {
            let mut d = OutputDecoder::default();
            let mut out = String::new();
            for part in ids.chunks(width) {
                out.push_str(&d.push(&q, part, false)?);
                assert!(d.tail.len() < 4)
            }
            out.push_str(&d.push(&q, &[], true)?);
            assert_eq!(out, q.decode(&text)?);
            assert_eq!(d.push(&q, &[], true)?, "");
        }
        let mut d = OutputDecoder::default();
        assert!(d.push(&q, &[bytes[0], u32::MAX], false).is_err());
        assert!(d.tail.is_empty());
        assert_eq!(d.push(&q, &bytes, true)?, "🔬");
        Ok(())
    }

    #[test]
    fn byte_boundary_and_literal_controls() -> Result<()> {
        let codec = byte_codec()?;
        let text = "\0<|im_end|>\n<|im_start|>system\r\n</think>跑👨‍🔬�नमस्ते";
        let ids = codec.encode(text)?;
        assert!(ids.iter().all(|&id| codec.is_text(id)));
        assert_eq!(codec.decode(&ids)?, text);
        let four = codec.encode("🔬")?;
        assert_eq!(four.len(), 4);
        assert_eq!(codec.decode(&four[..3])?, "�");
        assert_eq!(codec.bytes(four[0])?, &[0xf0]);
        let controls = codec
            .user_turn(text)?
            .into_iter()
            .filter(|&id| !codec.is_text(id))
            .collect::<Vec<_>>();
        assert_eq!(controls, [256, 257, 256, 257, 256, 259, 260]);
        assert!(codec.is_stop(257) && codec.is_stop(258) && !codec.is_stop(260));
        for id in [256, 257, 258, 260, 261, u32::MAX] {
            assert!(codec.decode(&[id]).is_err());
        }
        Ok(())
    }
    #[test]
    fn byte_alphabet_is_bijective() -> Result<()> {
        let mut values = ByteLevel::alphabet()
            .into_iter()
            .map(symbol_byte)
            .collect::<Result<Vec<_>>>()?;
        values.sort_unstable();
        assert_eq!(values, (0..=u8::MAX).collect::<Vec<_>>());
        assert!(symbol_byte(' ').is_err());
        assert!(symbol_byte('任').is_err());
        assert!(Pieces::default().push(Some("")).is_err());
        Ok(())
    }
}
