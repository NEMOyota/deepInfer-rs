//! Single-file Qwen3 text checkpoints. Map GGUF names onto the same reader as
//! safetensors so rank partitioning always happens before expansion on device.
use super::{Config, Encoding, Record, Source};
use candle_core::quantized::{
    GgmlDType, ggml_file,
    gguf_file::{Content, Value},
};
use candle_core::{DType, Device, Error, Result, Tensor};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs::File,
    io::{Cursor, Read},
    path::Path,
};

fn weight_name(name: &str) -> Result<String> {
    let path = match name {
        "output.weight" => "lm_head.weight".into(),
        "token_embd.weight" => "model.embed_tokens.weight".into(),
        "output_norm.weight" => "model.norm.weight".into(),
        _ => {
            let Some((layer, part)) = name
                .strip_prefix("blk.")
                .and_then(|s| s.strip_suffix(".weight"))
                .and_then(|s| s.split_once('.'))
            else {
                candle_core::bail!("unexpected Qwen3 weight {name}")
            };
            let layer = layer.parse::<usize>().map_err(Error::wrap)?;
            let module = match part {
                "attn_q" => "self_attn.q_proj",
                "attn_k" => "self_attn.k_proj",
                "attn_v" => "self_attn.v_proj",
                "attn_q_norm" => "self_attn.q_norm",
                "attn_k_norm" => "self_attn.k_norm",
                "attn_output" => "self_attn.o_proj",
                "attn_norm" => "input_layernorm",
                "ffn_norm" => "post_attention_layernorm",
                "ffn_gate" => "mlp.gate_proj",
                "ffn_up" => "mlp.up_proj",
                "ffn_down" => "mlp.down_proj",
                _ => candle_core::bail!("unexpected Qwen3 module {part}"),
            };
            format!("model.layers.{layer}.{module}.weight")
        }
    };
    Ok(path)
}

fn model(c: &Content) -> Result<Config> {
    let m = &c.metadata;
    let get = |key: &str| {
        m.get(key)
            .ok_or_else(|| Error::Msg(format!("missing GGUF key {key}")))
    };
    let count = |key: &str| -> Result<usize> { Ok(get(key)?.to_u32()? as usize) };
    if get("general.architecture")?.to_string()? != "qwen3"
        || m.keys().any(|k| {
            k.starts_with("qwen3.rope.scaling.") || k.starts_with("qwen3.attention.sliding_window")
        })
        || m.get("qwen3.attention.causal")
            .map(Value::to_bool)
            .transpose()?
            == Some(false)
        || m.get("split.count")
            .map(Value::to_u64)
            .transpose()?
            .unwrap_or(1)
            != 1
    {
        candle_core::bail!(
            "expected single-file dense Qwen3 with standard RoPE and causal attention"
        )
    }
    let d = count("qwen3.attention.key_length")?;
    if count("qwen3.attention.value_length")? != d
        || m.get("qwen3.rope.dimension_count")
            .map(Value::to_u32)
            .transpose()?
            .is_some_and(|n| n as usize != d)
    {
        candle_core::bail!("Qwen3 needs equal Q/K/V dimensions and full rotary width")
    }
    let embedding = c
        .tensor_infos
        .get("token_embd.weight")
        .ok_or_else(|| Error::Msg("missing token_embd.weight".into()))?;
    let (vocab_size, hidden) = embedding.shape.dims2()?;
    let eos_token_id = m
        .get("tokenizer.ggml.eos_token_id")
        .map(Value::to_u32)
        .transpose()?;
    if hidden != count("qwen3.embedding_length")?
        || eos_token_id.is_some_and(|id| id as usize >= vocab_size)
    {
        candle_core::bail!("inconsistent GGUF embedding metadata")
    }
    let config = Config {
        model_type: "qwen3".into(),
        hidden_act: "silu".into(),
        vocab_size,
        hidden_size: hidden,
        intermediate_size: count("qwen3.feed_forward_length")?,
        num_hidden_layers: count("qwen3.block_count")?,
        num_attention_heads: count("qwen3.attention.head_count")?,
        num_key_value_heads: count("qwen3.attention.head_count_kv")?,
        max_position_embeddings: count("qwen3.context_length")?,
        rms_norm_eps: f64::from(get("qwen3.attention.layer_norm_rms_epsilon")?.to_f32()?),
        rope_theta: f64::from(get("qwen3.rope.freq_base")?.to_f32()?),
        tie_word_embeddings: !c.tensor_infos.contains_key("output.weight"),
        use_sliding_window: false,
        rope_scaling: None,
        head_dim: Some(d),
        attention_bias: Some(false),
        eos_token_id,
    };
    config.validate()?;
    Ok(config)
}

pub(super) fn open(path: &Path) -> Result<(Config, Source)> {
    if cfg!(target_endian = "big") {
        candle_core::bail!("GGUF requires little endian")
    }
    let mut file = File::open(path)?;
    let len = file.metadata()?.len();
    // Bound header parsing. Reading the tokenizer with a file cursor otherwise
    // makes a stream_position syscall for every token and merge.
    let mut prefix = Vec::new();
    file.by_ref().take(32 << 20).read_to_end(&mut prefix)?;
    // Candle 0.11.1 divides by general.alignment even if a bad file sets it to zero.
    let content = std::panic::catch_unwind(|| Content::read(&mut Cursor::new(&prefix)))
        .map_err(|_| Error::Msg("malformed GGUF header".into()))??;
    let config = model(&content)?;
    let align = content
        .metadata
        .get("general.alignment")
        .map(Value::to_u64)
        .transpose()?
        .unwrap_or(32);
    if !align.is_power_of_two() || align < 8 {
        candle_core::bail!("invalid GGUF alignment")
    }
    let offset = content.tensor_data_offset;
    let mut records = BTreeMap::new();
    for (name, info) in content.tensor_infos {
        let shape = info.shape.dims().to_vec();
        if !(1..=2).contains(&shape.len()) || shape.contains(&0) || info.offset % align != 0 {
            candle_core::bail!("invalid GGUF shape or offset in {name}")
        }
        let (encoding, block, bytes) = match info.ggml_dtype {
            GgmlDType::Q8_0 if shape.len() == 2 && shape[1].is_multiple_of(32) => {
                (Encoding::Q8, 32, 34)
            }
            GgmlDType::F32 => (Encoding::Float(safetensors::Dtype::F32), 1, 4),
            GgmlDType::F16 => (Encoding::Float(safetensors::Dtype::F16), 1, 2),
            t => candle_core::bail!("unsupported GGUF type or block width for {name}: {t:?}"),
        };
        let start = usize::try_from(info.offset).map_err(Error::wrap)?;
        let end = shape
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .and_then(|n| (n / block).checked_mul(bytes))
            .and_then(|len| start.checked_add(len))
            .filter(|&end| end as u64 <= len.saturating_sub(offset))
            .ok_or_else(|| Error::Msg(format!("invalid GGUF interval {name}")))?;
        let record = Record {
            shape,
            encoding,
            data_offsets: (start, end),
        };
        if records.insert(weight_name(&name)?, record).is_some() {
            candle_core::bail!("duplicate GGUF tensor {name}")
        }
    }
    let mut ranges = records.values().map(|r| r.data_offsets).collect::<Vec<_>>();
    ranges.sort_unstable();
    if ranges.windows(2).any(|w| w[0].1 > w[1].0) {
        candle_core::bail!("overlapping GGUF tensors")
    }
    Ok((
        config,
        Source {
            file: RefCell::new(file),
            records,
            offset,
        },
    ))
}

pub(super) fn expand(
    data: &[u8],
    dims: Vec<usize>,
    dtype: DType,
    device: &Device,
) -> Result<Tensor> {
    // qtensor_from_ggml casts the slice to aligned blocks internally.
    if !(data.as_ptr() as usize).is_multiple_of(2)
        || data.len() != dims.iter().product::<usize>() / 32 * 34
    {
        candle_core::bail!("invalid Q8_0 payload")
    }
    let q = ggml_file::qtensor_from_ggml(GgmlDType::Q8_0, data, dims, device)?;
    if dtype == DType::F16 && dims_aligned(data.len()) {
        q.dequantize_f16(device)
    } else {
        q.dequantize(device)?.to_dtype(dtype)
    }
}

// One CUDA dequantize_block_q8_0_f16 CTA writes eight blocks.
fn dims_aligned(bytes: usize) -> bool {
    bytes.is_multiple_of(8 * 34)
}

#[cfg(test)]
mod tests {
    use super::super::{Checkpoint, Slice};
    use super::*;
    use candle_core::quantized::{QTensor, gguf_file::write};

    fn sample(file: &mut File, arch: &str) -> Result<Tensor> {
        let data = Tensor::arange(-128f32, 128f32, &Device::Cpu)?.reshape((4, 64))?;
        let q = QTensor::quantize(&data, GgmlDType::Q8_0)?;
        let norm = QTensor::quantize(&Tensor::ones(64, DType::F32, &Device::Cpu)?, GgmlDType::F32)?;
        write(
            file,
            &[
                ("general.architecture", &Value::String(arch.into())),
                ("qwen3.embedding_length", &Value::U32(64)),
                ("qwen3.attention.head_count", &Value::U32(2)),
                ("qwen3.attention.head_count_kv", &Value::U32(1)),
                ("qwen3.attention.key_length", &Value::U32(32)),
                ("qwen3.attention.value_length", &Value::U32(32)),
                ("qwen3.feed_forward_length", &Value::U32(128)),
                ("qwen3.context_length", &Value::U32(2048)),
                ("qwen3.block_count", &Value::U32(1)),
                ("qwen3.attention.layer_norm_rms_epsilon", &Value::F32(1e-6)),
                ("qwen3.rope.freq_base", &Value::F32(1e6)),
                ("tokenizer.ggml.eos_token_id", &Value::U32(3)),
            ],
            &[
                ("token_embd.weight", &q),
                ("blk.0.ffn_down.weight", &q),
                ("output_norm.weight", &norm),
            ],
        )?;
        q.dequantize(&Device::Cpu)
    }

    #[test]
    fn q8_rank_reads_preserve_blocks_and_scale_boundaries() -> Result<()> {
        let mut file = tempfile::NamedTempFile::new()?;
        let expected = sample(file.as_file_mut(), "qwen3")?;
        let (cfg, db) = Checkpoint::load(file.path(), DType::F32, &Device::Cpu)?;
        assert!(cfg.tie_word_embeddings);
        assert_eq!(
            (cfg.vocab_size, cfg.eos_token_id, cfg.dim()),
            (4, Some(3), 32)
        );
        assert_eq!(
            db.tensor("model.norm.weight", &[64], None)?
                .to_vec1::<f32>()?,
            vec![1.; 64]
        );
        for axis in [0, 1] {
            for rank in 0..2 {
                let size = expected.dims()[axis] / 2;
                let part = db.tensor(
                    "model.layers.0.mlp.down_proj.weight",
                    &[4, 64],
                    Some(Slice {
                        axis,
                        rank,
                        parts: 2,
                    }),
                )?;
                assert_eq!(
                    part.to_vec2::<f32>()?,
                    expected.narrow(axis, rank * size, size)?.to_vec2::<f32>()?
                );
            }
        }
        assert!(
            db.tensor(
                "model.embed_tokens.weight",
                &[4, 64],
                Some(Slice {
                    axis: 1,
                    rank: 0,
                    parts: 4
                })
            )
            .is_err()
        );
        Ok(())
    }

    #[test]
    fn reject_incompatible_or_partial_gguf_before_device_allocation() -> Result<()> {
        let mut file = tempfile::NamedTempFile::new()?;
        let _ = sample(file.as_file_mut(), "qwen3vl")?;
        assert!(open(file.path()).is_err());
        let mut file = tempfile::NamedTempFile::new()?;
        let _ = sample(file.as_file_mut(), "qwen3")?;
        file.as_file()
            .set_len(file.as_file().metadata()?.len() - 64)?;
        assert!(open(file.path()).is_err());
        Ok(())
    }
}
