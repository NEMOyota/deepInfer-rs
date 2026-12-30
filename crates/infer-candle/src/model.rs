//! Dense Qwen2 and Qwen3 forward. Linear layers operate on packed token rows from the entire plan.
use crate::Kernels;
use crate::attention::{Attention, Cache};
use crate::checkpoint::Weights;
use crate::shard::Parallel;
use candle_core::{DType, Device, Result, Tensor};
use candle_nn::{Embedding, Linear, RmsNorm};
use infer_core::BatchPlan;
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Config {
    pub model_type: String,
    pub hidden_act: String,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    #[serde(default)]
    pub tie_word_embeddings: bool,
    #[serde(default)]
    pub use_sliding_window: bool,
    pub rope_scaling: Option<serde_json::Value>,
    pub head_dim: Option<usize>,
    pub attention_bias: Option<bool>,
    pub eos_token_id: Option<u32>,
}
impl Config {
    pub fn dim(&self) -> usize {
        self.head_dim
            .unwrap_or_else(|| self.hidden_size / self.num_attention_heads)
    }
    pub fn validate(&self) -> Result<()> {
        if !matches!(self.model_type.as_str(), "qwen2" | "qwen3")
            || self.hidden_act != "silu"
            || self.use_sliding_window
            || self.rope_scaling.is_some()
        {
            candle_core::bail!(
                "requires dense Qwen2 or Qwen3 with SiLU, standard RoPE and full causal attention"
            )
        }
        if self.num_key_value_heads == 0
            || self.num_attention_heads == 0
            || self.hidden_size == 0
            || self.num_hidden_layers == 0
            || self.intermediate_size == 0
            || self.vocab_size == 0
            || self.max_position_embeddings == 0
            || !self
                .num_attention_heads
                .is_multiple_of(self.num_key_value_heads)
            || (self.head_dim.is_none()
                && !self.hidden_size.is_multiple_of(self.num_attention_heads))
            || self.dim() == 0
            || self.num_attention_heads.checked_mul(self.dim()).is_none()
            || !self.rope_theta.is_finite()
            || self.rope_theta <= 0.
            || !self.rms_norm_eps.is_finite()
            || self.rms_norm_eps <= 0.
            || !self.dim().is_multiple_of(2)
        {
            candle_core::bail!("invalid Qwen model dimensions or normalization settings")
        }
        Ok(())
    }
}
pub(crate) enum Matrix {
    Dense(Linear),
    #[cfg(feature = "flashinfer")]
    Q8(crate::flash::Q8),
}

impl candle_core::Module for Matrix {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense(op) => op.forward(x),
            #[cfg(feature = "flashinfer")]
            Self::Q8(op) => op.forward(x),
        }
    }
}

struct Layer {
    input: RmsNorm,
    post: RmsNorm,
    qk_norm: Option<(RmsNorm, RmsNorm)>,
    q: Matrix,
    k: Matrix,
    v: Matrix,
    o: Matrix,
    gate: Matrix,
    up: Matrix,
    down: Matrix,
    cache: Cache,
}
pub struct Model {
    pub config: Config,
    pub device: Device,
    embed: Embedding,
    norm: RmsNorm,
    head: Linear,
    pub(crate) projection: crate::Projection,
    layers: Vec<Layer>,
    cos: Tensor,
    sin: Tensor,
    attention: Attention,
    kernels: Kernels,
    pub(crate) parallel: Parallel,
}
impl Model {
    pub fn load(
        mut config: Config,
        vb: Weights<'_>,
        pages: usize,
        page_size: usize,
        attention: Attention,
        kernels: Kernels,
        parallel: Parallel,
    ) -> Result<Self> {
        config.validate()?;
        let d = config.dim();
        let h = config.hidden_size;
        let kv = config.num_key_value_heads * d;
        let q_width = config.num_attention_heads * d;
        let qwen3 = config.model_type == "qwen3";
        let bias = config.attention_bias.unwrap_or(!qwen3);
        let shard = parallel.layout(
            config.num_attention_heads,
            config.num_key_value_heads,
            config.intermediate_size,
        )?;
        config.head_dim = Some(d);
        config.num_attention_heads = shard.q_heads;
        config.num_key_value_heads = shard.kv_heads;
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let base = vb.pp("model");
        let embed = Embedding::new(
            base.pp("embed_tokens")
                .get(&[config.vocab_size, h], "weight", None)?,
            h,
        );
        let norm = base.pp("norm").norm(h, config.rms_norm_eps)?;
        let projection = parallel.projection;
        let head = if projection == crate::Projection::Sharded {
            let (rank, world) = parallel.rank_world();
            let split = crate::shard::Partition::new(world, rank, config.vocab_size)?;
            if config.tie_word_embeddings {
                let n = config.vocab_size / world;
                Linear::new(embed.embeddings().narrow(0, rank * n, n)?, None)
            } else {
                Linear::new(
                    vb.pp("lm_head")
                        .get(&[config.vocab_size, h], "weight", split.slice(0))?,
                    None,
                )
            }
        } else if config.tie_word_embeddings {
            Linear::new(embed.embeddings().clone(), None)
        } else {
            Linear::new(
                vb.pp("lm_head")
                    .get(&[config.vocab_size, h], "weight", None)?,
                None,
            )
        };
        let rows = pages
            .checked_mul(page_size)
            .ok_or_else(|| candle_core::Error::Msg("cache size overflow".into()))?;
        let max_pos = config.max_position_embeddings.min(rows);
        let mut angles = Vec::with_capacity(max_pos * (d / 2));
        for pos in 0..max_pos {
            for i in 0..d / 2 {
                angles.push((pos as f64 / config.rope_theta.powf((2 * i) as f64 / d as f64)) as f32)
            }
        }
        let angles = Tensor::from_vec(angles, (max_pos, d / 2), &device)?;
        let cos = angles.cos()?.to_dtype(dtype)?;
        let sin = angles.sin()?.to_dtype(dtype)?;
        let mut layers = Vec::new();
        let blocks = base.pp("layers").compact(matches!(kernels, Kernels::Q8(_)));
        for n in 0..config.num_hidden_layers {
            let layer = blocks.pp(n);
            let attn = layer.pp("self_attn");
            let mlp = layer.pp("mlp");
            let ff = config.intermediate_size;
            layers.push(Layer {
                input: layer.pp("input_layernorm").norm(h, config.rms_norm_eps)?,
                post: layer
                    .pp("post_attention_layernorm")
                    .norm(h, config.rms_norm_eps)?,
                qk_norm: if qwen3 {
                    Some((
                        attn.pp("q_norm").norm(d, config.rms_norm_eps)?,
                        attn.pp("k_norm").norm(d, config.rms_norm_eps)?,
                    ))
                } else {
                    None
                },
                q: shard.q.column(attn.pp("q_proj"), h, q_width, bias)?,
                k: shard.kv.column(attn.pp("k_proj"), h, kv, bias)?,
                v: shard.kv.column(attn.pp("v_proj"), h, kv, bias)?,
                o: shard.q.row(attn.pp("o_proj"), q_width, h)?,
                gate: shard.q.column(mlp.pp("gate_proj"), h, ff, false)?,
                up: shard.q.column(mlp.pp("up_proj"), h, ff, false)?,
                down: shard.q.row(mlp.pp("down_proj"), ff, h)?,
                cache: Cache::new(rows, config.num_key_value_heads, d, dtype, &device, kernels)?,
            });
        }
        Ok(Self {
            config,
            device,
            embed,
            norm,
            head,
            projection,
            layers,
            cos,
            sin,
            attention,
            kernels,
            parallel,
        })
    }
    #[cfg(feature = "flashinfer")]
    pub(crate) fn score_columns(&self) -> usize {
        self.head.weight().dims()[0]
    }
    #[cfg(feature = "flashinfer")]
    pub(crate) fn kernel_mode(&self) -> Kernels {
        self.kernels
    }
    fn swiglu(&self, gate: Tensor, up: Tensor) -> Result<Tensor> {
        // Qwen3 uses the wider SiLU intermediate. Keep the original Qwen2
        // numerical contract until its precision option is selected explicitly.
        if gate.dtype() == DType::F16 && self.config.model_type == "qwen3" {
            #[cfg(feature = "flashinfer")]
            if self.kernels != Kernels::Reference {
                return crate::flash::swiglu(&gate, &up);
            }
            let activated = gate.to_dtype(DType::F32)?.silu()?.to_dtype(DType::F16)?;
            return activated * up;
        }
        gate.silu()? * up
    }

    pub fn forward(&self, plan: &BatchPlan) -> Result<Option<Tensor>> {
        let ids: Vec<_> = plan
            .items
            .iter()
            .flat_map(|i| i.tokens.iter().copied())
            .collect();
        let positions: Vec<_> = plan
            .items
            .iter()
            .flat_map(|i| (i.start..i.start + i.tokens.len()).map(|p| p as u32))
            .collect();
        let n = ids.len();
        let pos = Tensor::from_vec(positions, n, &self.device)?;
        let tokens = Tensor::from_vec(ids, n, &self.device)?;
        let attention = self
            .attention
            .prepare(plan, &self.config, &self.device, self.kernels)?;
        let mut offset = 0;
        let mut ends = Vec::new();
        for item in &plan.items {
            offset += item.tokens.len();
            if item.sample {
                ends.push((offset - 1) as u32);
            }
        }
        let len = ends.len();
        let indices = if len == 0 {
            None
        } else {
            Some(Tensor::from_vec(ends, len, &self.device)?)
        };
        self.run_prepared(plan, &tokens, &pos, &attention, indices.as_ref())
    }

    /// Device-only computation shared by eager execution and exact-width capture.
    pub(crate) fn run_prepared(
        &self,
        plan: &BatchPlan,
        ids: &Tensor,
        pos: &Tensor,
        attention: &crate::attention::AttentionPlan<'_>,
        indices: Option<&Tensor>,
    ) -> Result<Option<Tensor>> {
        let n = ids.dim(0)?;
        let cos = self.cos.index_select(pos, 0)?;
        let sin = self.sin.index_select(pos, 0)?;
        let cfg = &self.config;
        let d = cfg.dim();
        let rope = |x: Tensor, heads| -> Result<Tensor> {
            let x = x
                .reshape((n, heads, d))?
                .transpose(0, 1)?
                .unsqueeze(0)?
                .contiguous()?;
            candle_nn::rotary_emb::rope(&x, &cos, &sin)?
                .squeeze(0)?
                .transpose(0, 1)?
                .contiguous()
        };
        let mut x = ids.apply(&self.embed)?;
        for layer in &self.layers {
            let hidden = x.apply(&layer.input)?;
            let (q, k, v) = (
                hidden.apply(&layer.q)?,
                hidden.apply(&layer.k)?,
                hidden.apply(&layer.v)?,
            );
            let (q, k) = if let Some((qn, kn)) = &layer.qk_norm {
                // The normalizers share weights across heads and run before RoPE.
                let norm =
                    |t: Tensor, op: &RmsNorm| t.reshape(((), d))?.apply(op)?.reshape(t.shape());
                (norm(q, qn)?, norm(k, kn)?)
            } else {
                (q, k)
            };
            let q = match attention {
                #[cfg(feature = "flashinfer")]
                crate::attention::AttentionPlan::Flash(f) if self.kernels.rotary() => {
                    f.rotary(&layer.cache, [&q, &k, &v], [&cos, &sin])?
                }
                _ => {
                    let q = rope(q, cfg.num_attention_heads)?;
                    let k = rope(k, cfg.num_key_value_heads)?;
                    let v = v.reshape((n, cfg.num_key_value_heads, d))?;
                    layer.cache.append(plan, attention, &k, &v)?;
                    q
                }
            };
            let context = layer
                .cache
                .attend(attention, &q)?
                .reshape((n, cfg.num_attention_heads * d))?;
            x = (x + self.parallel.reduce(context.apply(&layer.o)?)?)?;
            let hidden = x.apply(&layer.post)?;
            let intermediate = self.swiglu(hidden.apply(&layer.gate)?, hidden.apply(&layer.up)?)?;
            x = (x + self.parallel.reduce(intermediate.apply(&layer.down)?)?)?;
        }
        let Some(idx) = indices else { return Ok(None) };
        let output = x.index_select(idx, 0)?.apply(&self.norm)?;
        #[cfg(feature = "flashinfer")]
        if self.projection != crate::Projection::Model {
            return crate::flash::project(&output, self.head.weight()).map(Some);
        }
        output.apply(&self.head)?.to_dtype(DType::F32).map(Some)
    }
}

#[cfg(all(test, feature = "flashinfer"))]
impl Model {
    pub(crate) fn snapshot(&self) -> Result<Vec<f32>> {
        let mut kv = Vec::new();
        for layer in &self.layers {
            for tensor in [&layer.cache.k, &layer.cache.v] {
                kv.extend(
                    tensor
                        .flatten_all()?
                        .to_dtype(DType::F32)?
                        .to_vec1::<f32>()?,
                );
            }
        }
        Ok(kv)
    }
}
