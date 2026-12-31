//! Text layout and host lookup for the short-context Qwen4-Exp decoder.
//! Read 16 sparse Q8 rows per token. The full n-gram table stays on disk.
use crate::{
    ExpertShape,
    checkpoint::{Checkpoint, Weight},
};
use candle_core::{
    Error, Result,
    quantized::{GgmlDType, gguf_file::Value},
};

#[cfg(any(test, feature = "cuda"))]
pub(crate) mod rows;
mod split;
mod tiles;
pub use split::LayerSplit;
pub use tiles::ChunkCost;

const HEADS: usize = 16;
const HSIZE: usize = 128;
pub const TABLE_ROW_BYTES: usize = HSIZE / 32 * 34;
pub const INPUT_BYTES: usize = HEADS * TABLE_ROW_BYTES;
pub const MAX_CONTEXT: usize = 2048;
pub const MAX_CHUNK: usize = 512;
pub const LAYERS: usize = 40;
pub const HIDDEN: usize = 2048;

#[derive(Debug, Clone)]
struct Index {
    eos: u32,
    multiplier: [u64; 3],
    vocab: [u64; HEADS],
    offsets: [u64; HEADS],
}

/// State before the next lookup, including preceding tokens in other chunks.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct History {
    prev: [Option<u32>; 2],
}
impl Index {
    fn advance(&self, h: &mut History, id: u32) -> [usize; HEADS] {
        let [a, b] = h.prev;
        let mul = self.multiplier;
        let gram = u64::from(id).wrapping_mul(mul[0])
            ^ u64::from(a.unwrap_or(self.eos)).wrapping_mul(mul[1]);
        let trio = gram ^ u64::from(b.unwrap_or(self.eos)).wrapping_mul(mul[2]);
        // EOS still uses its own left context. It only cuts the context
        // visible to subsequent tokens.
        h.prev = if id == self.eos {
            [None, None]
        } else {
            [Some(id), a]
        };
        std::array::from_fn(|i| {
            let mixed = if i < HEADS / 2 { gram } else { trio };
            ((mixed % self.vocab[i]) + self.offsets[i]) as usize
        })
    }
}

pub struct TextLayout {
    index: Index,
    table: Weight,
    vocab: usize,
    image: u32,
    eos: u32,
}
fn natural(v: &Value) -> Result<u64> {
    match v {
        Value::I32(x) => u64::try_from(*x).map_err(Error::wrap),
        Value::I64(x) => u64::try_from(*x).map_err(Error::wrap),
        _ => v.to_u64(),
    }
}
fn numbers<const N: usize>(db: &Checkpoint, key: &str) -> Result<[u64; N]> {
    let mut out = [0; N];
    let raw = db.value(&format!("qwen4exp.{key}"))?.to_vec()?;
    if raw.len() != N {
        candle_core::bail!("unexpected {key} length")
    }
    for (slot, v) in out.iter_mut().zip(raw) {
        *slot = natural(v)?;
    }
    Ok(out)
}

impl TextLayout {
    pub fn open(db: &Checkpoint) -> Result<Self> {
        let shape = ExpertShape {
            experts: 256,
            top: 8,
            hidden: HIDDEN,
            intermediate: 512,
        };
        if db.value("general.architecture")?.to_string()? != "qwen4exp"
            || db.shape()? != shape
            || db.layers()? != LAYERS
        {
            candle_core::bail!("expected a Qwen4-Exp 35B text checkpoint")
        }
        let int = |s: &str| db.number(&format!("qwen4exp.{s}"));
        for (name, v) in [
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
            ("attention.value_length", 256),
            ("attention.indexer.top_k", MAX_CONTEXT),
            ("expert_shared_feed_forward_length", 512),
            ("rope.dimension_count", 64),
            ("ssm.conv_kernel", 4),
            ("ssm.state_size", 128),
            ("ssm.group_count", 16),
            ("ssm.time_step_rank", 32),
            ("ssm.inner_size", 4096),
            ("full_attention_interval", 4),
            ("hyper_connection.count", 4),
            ("hyper_connection.low_rank", 256),
            ("ple.ngram_size", 3),
            ("ple.heads_per_ngram", 8),
            ("ple.conv_kernel", 4),
            ("embedding_length_per_layer_input", HSIZE),
        ] {
            if int(name)? != v {
                candle_core::bail!("unsupported qwen4exp.{name}")
            }
        }
        let recurrent = db.value("qwen4exp.attention.recurrent_layers")?.to_vec()?;
        if recurrent.len() < LAYERS
            || (0..LAYERS).any(|i| recurrent[i].to_bool().ok() != Some(i % 4 != 3))
            || numbers(db, "ple.layers")? != [1]
            || int("context_length")? < MAX_CONTEXT
            || db.value("qwen4exp.rope.freq_base")?.to_f32()? != 1e7
            || db
                .value("qwen4exp.attention.layer_norm_rms_epsilon")?
                .to_f32()?
                != 1e-6
        {
            candle_core::bail!("unsupported Qwen4-Exp layer layout")
        }
        let vocab = db.weight("token_embd.weight")?.dims()[0];
        if vocab > i32::MAX as usize / HIDDEN {
            candle_core::bail!("token projection too large")
        }
        for key in ["token_embd.weight", "output.weight"] {
            db.expect(key, GgmlDType::Q8_0, &[vocab, HIDDEN])?;
        }
        let index = Index {
            eos: u32::try_from(int("ple.eos_token_id")?).map_err(Error::wrap)?,
            multiplier: numbers(db, "ple.layer_multipliers")?,
            vocab: numbers(db, "ple.head_vocab_sizes")?,
            offsets: numbers(db, "ple.head_offsets")?,
        };
        let image = u32::try_from(int("ple.image_token_id")?).map_err(Error::wrap)?;
        let rows = db.weight("per_layer_token_embd.weight")?.dims()[0];
        let table = db
            .expect(
                "per_layer_token_embd.weight",
                GgmlDType::Q8_0,
                &[rows, HSIZE],
            )?
            .clone();
        for (n, offset) in index.vocab.iter().zip(index.offsets) {
            if *n == 0 || !offset.checked_add(*n).is_some_and(|end| end <= rows as u64) {
                candle_core::bail!("invalid n-gram table range")
            }
        }
        let eos = u32::try_from(db.number("tokenizer.ggml.eos_token_id")?).map_err(Error::wrap)?;
        if eos as usize >= vocab || index.eos as usize >= vocab || image as usize >= vocab {
            candle_core::bail!("invalid special token")
        }
        Ok(Self {
            index,
            table,
            vocab,
            image,
            eos,
        })
    }
    pub fn vocabulary(&self) -> usize {
        self.vocab
    }
    /// The tokenizer stop ID can differ from the n-gram reset token.
    pub fn eos(&self) -> u32 {
        self.eos
    }
    /// Look up a single prefill chunk or decode token. Return the next history
    /// separately so the caller commits it only after a successful forward.
    pub fn lookup(&self, mut history: History, ids: &[u32], out: &mut [u8]) -> Result<History> {
        if ids.is_empty()
            || ids.len() > MAX_CHUNK
            || out.len() != ids.len() * INPUT_BYTES
            || ids
                .iter()
                .any(|&i| i as usize >= self.vocab || i == self.image)
        {
            candle_core::bail!("invalid Qwen4 text chunk or image placeholder")
        }
        let entries = ids
            .iter()
            .flat_map(|&id| self.index.advance(&mut history, id));
        if ids.len() == 1 {
            for (row, buf) in entries.zip(out.as_chunks_mut::<TABLE_ROW_BYTES>().0) {
                self.table.read_row(row, buf)?;
            }
        } else {
            let mut jobs: Vec<_> = entries.enumerate().map(|(pos, row)| (row, pos)).collect();
            jobs.sort_unstable();
            let mut prev = None;
            for (row, pos) in jobs {
                let off = pos * TABLE_ROW_BYTES;
                if let Some((i, start)) = prev
                    && i == row
                {
                    out.copy_within(start..start + TABLE_ROW_BYTES, off);
                } else {
                    self.table
                        .read_row(row, &mut out[off..off + TABLE_ROW_BYTES])?;
                    prev = Some((row, off));
                }
            }
        }
        Ok(history)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn idx() -> Index {
        Index {
            eos: 3,
            multiplier: [1, 7, 11],
            vocab: [103; HEADS],
            offsets: std::array::from_fn(|i| (i * 103) as u64),
        }
    }
    #[test]
    fn history_tracks_chunk_boundaries_and_eos() {
        let ix = idx();
        let mut h = History::default();
        assert_eq!(ix.advance(&mut h, 7)[0], 7 ^ (3 * 7));
        assert_eq!(ix.advance(&mut h, 9)[8], 8 * 103 + 25);
        let saved = h;
        assert_eq!(ix.advance(&mut h, 3)[8], 8 * 103 + 10);
        assert_eq!(h, History::default());
        let mut branched = saved;
        assert_eq!(ix.advance(&mut branched, 2)[8], 8 * 103 + 9);
        assert_eq!(ix.advance(&mut h, 2)[8], 8 * 103 + 54);
    }
    #[test]
    fn products_wrap_like_unsigned_64_bit_indexer() {
        let mut ix = idx();
        ix.multiplier[0] = u64::MAX;
        let mixed = (u64::MAX - 1) ^ 21;
        assert_eq!(
            ix.advance(&mut History::default(), 2)[0],
            (mixed % 103) as usize
        );
    }
}
