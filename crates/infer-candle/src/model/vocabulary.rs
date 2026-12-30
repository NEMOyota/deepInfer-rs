//! Embeddings are replicated. Only the score table is sliced for sharded
//! sampling, so rank-local row counts need not be multiples of a CUDA tile.
use super::{Config, Parallel, Weights};
use crate::{Projection, shard::Partition};
use candle_core::{DType, Result, Tensor};
use candle_nn::{Embedding, Linear};

pub(super) enum Vocabulary {
    Dense {
        embed: Embedding,
        head: Linear,
    },
    #[cfg(feature = "flashinfer")]
    Compact {
        embed: crate::flash::Q8Table,
        head: crate::flash::Q8Table,
    },
}

impl Vocabulary {
    pub fn load(
        vb: &Weights<'_>,
        config: &Config,
        parallel: &Parallel,
        compact: bool,
    ) -> Result<Self> {
        let shape = [config.vocab_size, config.hidden_size];
        let (rank, world) = if parallel.projection == Projection::Sharded {
            parallel.rank_world()
        } else {
            (0, 1)
        };
        let slice = Partition::new(world, rank, config.vocab_size)?.slice(0);
        let input = vb.pp("model.embed_tokens");
        let output = vb.pp("lm_head");
        if compact {
            #[cfg(feature = "flashinfer")]
            {
                let embed = input.table(shape, None)?;
                let head = if !config.tie_word_embeddings {
                    output.table(shape, slice)?
                } else if slice.is_none() {
                    embed.clone()
                } else {
                    input.table(shape, slice)?
                };
                return Ok(Self::Compact { embed, head });
            }
            #[cfg(not(feature = "flashinfer"))]
            candle_core::bail!("Q8_0 needs the FlashInfer CUDA backend")
        }
        let embed = Embedding::new(input.get(&shape, "weight", None)?, config.hidden_size);
        let weights = if config.tie_word_embeddings {
            let n = config.vocab_size / world;
            embed.embeddings().narrow(0, rank * n, n)?
        } else {
            output.get(&shape, "weight", slice)?
        };
        Ok(Self::Dense {
            embed,
            head: Linear::new(weights, None),
        })
    }

    #[cfg(feature = "flashinfer")]
    pub fn columns(&self) -> usize {
        match self {
            Self::Dense { head, .. } => head.weight().dims()[0],
            Self::Compact { head, .. } => head.rows,
        }
    }

    pub fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::Dense { embed, .. } => ids.apply(embed),
            #[cfg(feature = "flashinfer")]
            Self::Compact { embed, .. } => embed.embed(ids),
        }
    }

    pub fn project(&self, x: &Tensor, projection: Projection) -> Result<Tensor> {
        match self {
            Self::Dense { head, .. } if projection == Projection::Model => {
                x.apply(head)?.to_dtype(DType::F32)
            }
            #[cfg(feature = "flashinfer")]
            Self::Dense { head, .. } => crate::flash::project(x, head.weight()),
            #[cfg(not(feature = "flashinfer"))]
            Self::Dense { .. } => candle_core::bail!("requires the FlashInfer CUDA backend"),
            #[cfg(feature = "flashinfer")]
            Self::Compact { head, .. } => {
                let scores = head.project(x)?;
                if projection == Projection::Model {
                    scores.to_dtype(DType::F16)?.to_dtype(DType::F32)
                } else {
                    Ok(scores)
                }
            }
        }
    }
}
