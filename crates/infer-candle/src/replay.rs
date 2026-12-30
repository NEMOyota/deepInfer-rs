//! Exact-width decode graph. The page indirection budget bounds every graph's
//! dynamic table. No captured object refers to host requests or host leases.
use super::{Model, ReplayStats, attention::AttentionPlan, flash::FlashPlan};
use candle_core::{
    DType, Result, Tensor,
    cuda_backend::cudarc::driver::{CudaGraph, sys},
};
use infer_core::{BatchPlan, Phase};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) struct Replay {
    widths: BTreeSet<usize>,
    index_limit: usize,
    frames: BTreeMap<usize, Frame>,
}

// The executable must drop before its inputs, outputs and model-owned KV.
struct Frame {
    executable: Option<CudaGraph>,
    ids: Tensor,
    pos: Tensor,
    ends: Tensor,
    attention: AttentionPlan<'static>,
    logits: Tensor,
}

impl Replay {
    pub fn new(widths: &[usize], index_limit: usize) -> Result<Self> {
        if widths.is_empty() || widths.iter().any(|&w| w == 0 || w > index_limit) {
            candle_core::bail!("invalid graph widths for KV capacity")
        }
        Ok(Self {
            widths: widths.iter().copied().collect(),
            index_limit,
            frames: BTreeMap::new(),
        })
    }

    pub fn eligible(&self, p: &BatchPlan) -> bool {
        let mut left = self.index_limit;
        self.widths.contains(&p.items.len())
            && p.items.iter().all(|i| {
                if i.phase != Phase::Decode
                    || i.tokens.len() != 1
                    || !i.sample
                    || i.pages.len() > left
                {
                    return false;
                }
                left -= i.pages.len();
                true
            })
    }

    pub fn execute(&mut self, m: &Model, p: &BatchPlan, stats: &mut ReplayStats) -> Result<Tensor> {
        let n = p.items.len();
        let d = &m.device;
        let tokens = p.items.iter().map(|i| i.tokens[0]).collect();
        let positions = p.items.iter().map(|i| i.start as u32).collect();
        let ids = Tensor::from_vec(tokens, n, d)?;
        let pos = Tensor::from_vec(positions, n, d)?;
        let cfg = &m.config;
        let flash = FlashPlan::new(
            p,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            d,
            m.kernel_mode(),
            Some(self.index_limit),
        )?;
        // Removing the frame first prevents reuse after a partial refresh, failed
        // capture, or launch error. A failed step must never retry as eager.
        let Some(mut frame) = self.frames.remove(&n) else {
            let ends = Tensor::from_vec((0..n as u32).collect(), n, d)?;
            let frame = Frame {
                executable: None,
                ids,
                pos,
                ends,
                attention: AttentionPlan::Flash(flash),
                logits: Tensor::zeros((n, m.score_columns()), DType::F32, d)?,
            };
            let _cache = d.as_cuda_device()?.enable_cuda_graph_htod_cache();
            let output = frame.run(m, p)?;
            self.frames.insert(n, frame);
            stats.primed += 1;
            return Ok(output);
        };
        frame.ids.inplace_op2(&ids, &Refresh)?;
        frame.pos.inplace_op2(&pos, &Refresh)?;
        let AttentionPlan::Flash(bound) = &frame.attention else {
            unreachable!()
        };
        if bound.metadata.shape() != flash.metadata.shape() {
            candle_core::bail!("replay metadata size changed")
        }
        bound.metadata.inplace_op2(&flash.metadata, &Refresh)?;
        if frame.executable.is_none() {
            frame.capture(m, p)?;
            stats.captures += 1;
        }
        frame
            .executable
            .as_ref()
            .unwrap()
            .launch()
            .map_err(candle_core::Error::wrap)?;
        stats.launches += 1;
        // last_logits can outlive this step via Tensor::clone. Never hand its
        // caller a buffer that a future graph launch can silently overwrite.
        let output = frame.logits.copy()?;
        self.frames.insert(n, frame);
        Ok(output)
    }
}

impl Frame {
    fn run(&self, m: &Model, p: &BatchPlan) -> Result<Tensor> {
        m.run_prepared(p, &self.ids, &self.pos, &self.attention, Some(&self.ends))?
            .ok_or_else(|| candle_core::Error::Msg("decode requires logits".into()))
    }
    fn capture(&mut self, m: &Model, p: &BatchPlan) -> Result<()> {
        let d = m.device.as_cuda_device()?;
        let stream = d.cuda_stream();
        let _cache = d.enable_cuda_graph_htod_cache();
        stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(candle_core::Error::wrap)?;
        // End capture even when preparing the forward fails. Output and all
        // graph-owned allocations are released in-stream inside capture.
        let recorded = self
            .run(m, p)
            .and_then(|out| self.logits.slice_set(&out, 0, 0));
        let end = stream.end_capture(sys::CUgraphInstantiate_flags(0));
        recorded?;
        self.executable = end.map_err(candle_core::Error::wrap)?;
        if self.executable.is_none() {
            candle_core::bail!("empty decode capture")
        }
        Ok(())
    }
}

// Candle 0.11.1 does not ship copy2d_i32. Device-to-device memcpy also
// avoids another kernel launch for these full contiguous parameter buffers.
struct Refresh;
impl candle_core::InplaceOp2 for Refresh {
    fn name(&self) -> &'static str {
        "replay-refresh"
    }
    fn cpu_fwd(
        &self,
        _: &mut candle_core::CpuStorage,
        _: &candle_core::Layout,
        _: &candle_core::CpuStorage,
        _: &candle_core::Layout,
    ) -> Result<()> {
        candle_core::bail!("CUDA only")
    }
    fn cuda_fwd(
        &self,
        dst: &mut candle_core::CudaStorage,
        dl: &candle_core::Layout,
        src: &candle_core::CudaStorage,
        sl: &candle_core::Layout,
    ) -> Result<()> {
        if !dl.is_contiguous()
            || !sl.is_contiguous()
            || dl.start_offset() != 0
            || sl.start_offset() != 0
            || dl.shape() != sl.shape()
        {
            candle_core::bail!("graph parameter layout changed")
        }
        let device = &src.device;
        match src.slice {
            candle_core::cuda_backend::CudaStorageSlice::I32(_) => {
                device.memcpy_dtod(src.as_cuda_slice::<i32>()?, dst.as_cuda_slice_mut::<i32>()?)
            }
            candle_core::cuda_backend::CudaStorageSlice::U32(_) => {
                device.memcpy_dtod(src.as_cuda_slice::<u32>()?, dst.as_cuda_slice_mut::<u32>()?)
            }
            _ => candle_core::bail!("unsupported input dtype"),
        }
    }
}
