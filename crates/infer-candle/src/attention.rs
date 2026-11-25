use candle_core::{DType, Device, Result, Tensor};
use infer_core::{BatchItem, BatchPlan};
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    Candle,
    FlashInfer,
}
pub(super) enum AttentionPlan<'a> {
    Candle(&'a BatchPlan),
    #[cfg(feature = "flashinfer")]
    Flash(crate::flash::FlashPlan),
}
impl Attention {
    pub(super) fn prepare<'a>(
        self,
        plan: &'a BatchPlan,
        config: &crate::model::Config,
        dev: &Device,
    ) -> Result<AttentionPlan<'a>> {
        match self {
            Self::Candle => Ok(AttentionPlan::Candle(plan)),
            Self::FlashInfer => {
                #[cfg(feature = "flashinfer")]
                {
                    Ok(AttentionPlan::Flash(crate::flash::FlashPlan::new(
                        plan,
                        config.num_attention_heads,
                        config.num_key_value_heads,
                        dev,
                    )?))
                }
                #[cfg(not(feature = "flashinfer"))]
                {
                    let _ = (config, dev);
                    candle_core::bail!("rebuild with the flashinfer feature")
                }
            }
        }
    }
}
pub(crate) struct Cache {
    pub k: Tensor,
    pub v: Tensor,
}
impl Cache {
    pub fn new(rows: usize, heads: usize, dim: usize, dtype: DType, dev: &Device) -> Result<Self> {
        let shape = (rows, heads, dim);
        Ok(Self {
            k: Tensor::zeros(shape, dtype, dev)?,
            v: Tensor::zeros(shape, dtype, dev)?,
        })
    }
    pub fn append(&self, plan: &BatchPlan, k: &Tensor, v: &Tensor) -> Result<()> {
        let mut base = 0;
        for item in &plan.items {
            let mut done = 0;
            while done < item.tokens.len() {
                let pos = item.start + done;
                let within = pos % plan.page_size;
                let len = (plan.page_size - within).min(item.tokens.len() - done);
                let slot = item.pages[pos / plan.page_size].slot;
                let dst = slot * plan.page_size + within;
                self.k
                    .slice_set(&k.narrow(0, base + done, len)?.contiguous()?, 0, dst)?;
                self.v
                    .slice_set(&v.narrow(0, base + done, len)?.contiguous()?, 0, dst)?;
                done += len
            }
            base += item.tokens.len()
        }
        Ok(())
    }
    pub(super) fn attend(&self, prepared: &AttentionPlan<'_>, q: &Tensor) -> Result<Tensor> {
        match prepared {
            AttentionPlan::Candle(plan) => self.gather_attention(plan, q),
            #[cfg(feature = "flashinfer")]
            AttentionPlan::Flash(f) => f.run(self, q),
        }
    }
    fn gather_attention(&self, plan: &BatchPlan, q: &Tensor) -> Result<Tensor> {
        let mut outputs = Vec::new();
        let mut offset = 0;
        for item in &plan.items {
            let len = item.tokens.len();
            outputs.push(self.reference(item, plan.page_size, &q.narrow(0, offset, len)?)?);
            offset += len
        }
        Tensor::cat(&outputs, 0)
    }
    fn reference(&self, i: &BatchItem, size: usize, q: &Tensor) -> Result<Tensor> {
        let (nq, heads, dim) = q.dims3()?;
        let total = i.start + nq;
        let kvheads = self.k.dim(1)?;
        let gather = |pool: &Tensor| -> Result<Tensor> {
            let mut slices = Vec::new();
            for (n, h) in i.pages.iter().enumerate() {
                slices.push(pool.narrow(0, h.slot * size, (total - n * size).min(size))?)
            }
            Tensor::cat(&slices, 0)?
                .transpose(0, 1)?
                .unsqueeze(1)?
                .expand((kvheads, heads / kvheads, total, dim))?
                .contiguous()?
                .reshape((heads, total, dim))
        };
        let k = gather(&self.k)?;
        let v = gather(&self.v)?;
        let q = q.transpose(0, 1)?.contiguous()?;
        let mut scores =
            (q.matmul(&k.transpose(1, 2)?)? * (1.0 / (dim as f64).sqrt()))?.to_dtype(DType::F32)?;
        if nq > 1 {
            let mask: Vec<f32> = (0..nq)
                .flat_map(|r| {
                    (0..total).map(move |c| {
                        if c <= i.start + r {
                            0.
                        } else {
                            f32::NEG_INFINITY
                        }
                    })
                })
                .collect();
            scores = scores.broadcast_add(&Tensor::from_vec(mask, (nq, total), q.device())?)?
        }
        candle_nn::ops::softmax_last_dim(&scores)?
            .to_dtype(v.dtype())?
            .matmul(&v)?
            .transpose(0, 1)?
            .contiguous()
    }
}
