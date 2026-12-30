//! Tensor-parallel geometry. Narrow projection weights before H2D. Both Q and KV
//! are assigned in contiguous head ranges so each local query group is complete.
use crate::checkpoint::{Slice, Weights};
use crate::model::Matrix;
use candle_core::{Result, Tensor};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Partition {
    parts: usize,
    part: usize,
}

impl Partition {
    pub(crate) fn new(world: usize, rank: usize, units: usize) -> Result<Self> {
        if world == 0 || rank >= world || units == 0 || !units.is_multiple_of(world) {
            candle_core::bail!("cannot split {units} units across {world} ranks at rank {rank}")
        }
        Ok(Self {
            parts: world,
            part: rank,
        })
    }

    fn kv(self, heads: usize) -> Result<Self> {
        if heads == 0 {
            candle_core::bail!("missing KV heads")
        }
        if heads >= self.parts {
            return Self::new(self.parts, self.part, heads);
        }
        // More ranks than KV heads. Share one KV projection between ranks
        // belonging to the same GQA group, never across groups.
        if !self.parts.is_multiple_of(heads) {
            candle_core::bail!(
                "cannot replicate {heads} KV heads across {} ranks",
                self.parts
            )
        }
        Ok(Self {
            parts: heads,
            part: self.part / (self.parts / heads),
        })
    }

    pub(crate) fn slice(self, axis: usize) -> Option<Slice> {
        (self.parts > 1).then_some(Slice {
            axis,
            rank: self.part,
            parts: self.parts,
        })
    }

    pub(crate) fn column(
        &self,
        vb: Weights<'_>,
        h: usize,
        out: usize,
        bias: bool,
    ) -> Result<Matrix> {
        vb.matrix([out, h], self.slice(0), bias)
    }

    pub(crate) fn row(&self, vb: Weights<'_>, h: usize, out: usize) -> Result<Matrix> {
        vb.matrix([out, h], self.slice(1), false)
    }
}

pub(crate) struct Layout {
    pub q: Partition,
    pub kv: Partition,
    pub q_heads: usize,
    pub kv_heads: usize,
}

#[derive(Default)]
pub(crate) struct Parallel {
    pub projection: crate::Projection,
    #[cfg(feature = "parallel")]
    pub collect_logits: bool,
    #[cfg(feature = "parallel")]
    pub reduction: crate::group::Reduction,
    #[cfg(feature = "parallel")]
    pub comm: Option<cudarc::nccl::Comm>,
}

impl Parallel {
    pub(crate) fn rank_world(&self) -> (usize, usize) {
        #[cfg(feature = "parallel")]
        if let Some(comm) = &self.comm {
            return (comm.rank(), comm.world_size());
        }
        (0, 1)
    }

    pub fn layout(&self, q: usize, kv: usize, ff: usize) -> Result<Layout> {
        let (rank, world) = self.rank_world();
        Layout::for_rank(rank, world, q, kv, ff)
    }

    #[inline]
    pub fn reduce(&self, value: Tensor) -> Result<Tensor> {
        #[cfg(feature = "parallel")]
        if let Some(comm) = &self.comm {
            if self.reduction == crate::group::Reduction::F32 {
                let wide = value.to_dtype(candle_core::DType::F32)?;
                wide.inplace_op1(&Sum(comm))?;
                return wide.to_dtype(value.dtype());
            }
            value.inplace_op1(&Sum(comm))?;
        }
        Ok(value)
    }
}

impl Layout {
    pub(crate) fn for_rank(
        rank: usize,
        world: usize,
        q: usize,
        kv: usize,
        ff: usize,
    ) -> Result<Self> {
        let qs = Partition::new(world, rank, q)?;
        let ks = qs.kv(kv)?;
        if !q.is_multiple_of(kv) || ff == 0 || !ff.is_multiple_of(world) {
            candle_core::bail!("invalid GQA or MLP partition for TP{world}")
        }
        Ok(Self {
            q: qs,
            kv: ks,
            q_heads: q / world,
            kv_heads: kv / ks.parts,
        })
    }
}

#[cfg(feature = "parallel")]
struct Sum<'a>(&'a cudarc::nccl::Comm);

#[cfg(feature = "parallel")]
impl candle_core::InplaceOp1 for Sum<'_> {
    fn name(&self) -> &'static str {
        "tp-sum"
    }
    fn cpu_fwd(&self, _: &mut candle_core::CpuStorage, _: &candle_core::Layout) -> Result<()> {
        candle_core::bail!("NCCL needs CUDA")
    }
    fn cuda_fwd(
        &self,
        storage: &mut candle_core::CudaStorage,
        layout: &candle_core::Layout,
    ) -> Result<()> {
        use cudarc::nccl::{ReduceOp, result::NcclStatus};
        let stream = storage.device.cuda_stream();
        if !layout.is_contiguous()
            || layout.start_offset() != 0
            || !std::sync::Arc::ptr_eq(&stream, &self.0.stream())
        {
            candle_core::bail!("NCCL requires a complete tensor on the rank stream")
        }
        use candle_core::cuda_backend::CudaStorageSlice;
        let n = layout.shape().elem_count();
        let status = match &mut storage.slice {
            CudaStorageSlice::F16(v) if v.len() == n => {
                self.0.all_reduce_in_place(v, &ReduceOp::Sum)
            }
            CudaStorageSlice::F32(v) if v.len() == n => {
                self.0.all_reduce_in_place(v, &ReduceOp::Sum)
            }
            _ => candle_core::bail!("NCCL needs a complete f16 or f32 tensor"),
        }
        .map_err(|e| candle_core::Error::Msg(format!("ncclAllReduce: {:?}", e.0)))?;
        if status != NcclStatus::Success {
            candle_core::bail!("unexpected nonblocking NCCL status")
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_geometry_shards_or_replicates_whole_groups() {
        for world in [1, 2, 4, 8, 16] {
            for rank in 0..world {
                let l = Layout::for_rank(rank, world, 32, 8, 9728).unwrap();
                assert_eq!(l.q_heads, 32 / world);
                assert_eq!(l.kv_heads, (8 / world).max(1));
                assert_eq!(l.kv.part * l.kv_heads, rank * l.q_heads / 4);
            }
        }
        assert!(Layout::for_rank(0, 4, 14, 2, 4864).is_err());
        assert!(Layout::for_rank(2, 2, 32, 8, 9728).is_err());
        assert!(Layout::for_rank(0, 0, 32, 8, 9728).is_err());
        assert!(Layout::for_rank(0, 4, 24, 6, 9728).is_err());
        assert!(Layout::for_rank(0, 2, 32, 8, 201).is_err());
    }

    #[test]
    fn sum_of_partial_outputs_matches_dense_projection() -> Result<()> {
        use candle_core::{DType, Device, Tensor};
        use std::collections::HashMap;
        let d = &Device::Cpu;
        let weight = |n| Tensor::arange(0f32, n as f32, d);
        let vars: HashMap<String, Tensor> = HashMap::from([
            ("first.weight".into(), weight(32)?.reshape((8, 4))?),
            ("first.bias".into(), weight(8)?),
            ("second.weight".into(), weight(24)?.reshape((3, 8))?),
        ]);
        let dir = tempfile::tempdir()?;
        candle_core::safetensors::save(&vars, dir.path().join("model.safetensors"))?;
        let checkpoint = crate::checkpoint::Checkpoint::open(dir.path(), DType::F32, d)?;
        let vb = checkpoint.root();
        let x = weight(12)?.reshape((3, 4))?;
        let project = |world, rank| {
            let split = Partition::new(world, rank, 8)?;
            x.apply(&split.column(vb.pp("first"), 4, 8, true)?)?
                .apply(&split.row(vb.pp("second"), 8, 3)?)
        };
        let expected = project(1, 0)?.to_vec2::<f32>()?;
        for world in [2, 4, 8] {
            let mut total = Tensor::zeros((3, 3), DType::F32, d)?;
            for rank in 0..world {
                total = (total + project(world, rank)?)?;
            }
            assert_eq!(total.to_vec2::<f32>()?, expected);
        }
        Ok(())
    }
}
