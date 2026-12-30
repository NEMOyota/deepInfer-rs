//! One stream per rank. A rank's packed weights, staging buffers, CUDA Graph
//! and collective must live on the same stream for their entire lifetime.
use super::{
    Partition,
    checkpoint::{Checkpoint, Projection},
};
use candle_core::{Error, Result};
use cudarc::{
    driver::{CudaContext, CudaGraph, CudaSlice, CudaStream, DevicePtr, DevicePtrMut, sys},
    nccl::{Comm, ReduceOp},
};
use half::f16;
use std::ffi::c_void;
use std::sync::Arc;

pub use cudarc::nccl::Id;
mod route;
mod staging;
pub use route::{Dispatch, Experts, Frame, Reduction};

fn check(rc: i32) -> Result<()> {
    if rc != 0 {
        candle_core::bail!("expert kernel failed with CUDA status {rc}")
    }
    Ok(())
}
fn collective(err: cudarc::nccl::result::NcclError) -> Error {
    Error::Msg(format!("NCCL error {:?}", err.0))
}
pub struct Rank {
    comm: Option<Comm>,
    stream: Arc<CudaStream>,
    part: Partition,
}
impl Rank {
    pub fn id() -> Result<Id> {
        Id::new().map_err(collective)
    }

    // A multi-rank run supplies the same ID to one thread per GPU.
    pub fn new(device: usize, part: Partition, id: Option<Id>) -> Result<Self> {
        let ep = part.shape.experts / part.experts().len();
        let tp = part.shape.intermediate / part.channels().len();
        let world = ep * tp;
        if id.is_some() != (world > 1) {
            candle_core::bail!("inconsistent communicator and partition")
        }
        let n = part.experts().start / part.experts().len() * tp
            + part.channels().start / part.channels().len();
        let ctx = CudaContext::new(device).map_err(Error::wrap)?;
        if ctx.compute_capability().map_err(Error::wrap)?.0 < 8 {
            candle_core::bail!("Q6_K kernels require SM80 or newer")
        }
        // SAFETY: this private context wrapper creates exactly one stream. No
        // slice or stream escapes the rank. Per-allocation events would make
        // capture wait on uncaptured work, invalidating the CUDA Graph.
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(Error::wrap)?;
        let comm = id
            .map(|i| Comm::from_rank(stream.clone(), n, world, i))
            .transpose()
            .map_err(collective)?;
        Ok(Self { comm, stream, part })
    }
    pub fn synchronize(&self) -> Result<()> {
        self.stream.synchronize().map_err(Error::wrap)
    }
    pub fn partition(&self) -> &Partition {
        &self.part
    }
    fn sum<T: cudarc::nccl::NcclType>(&self, v: &mut CudaSlice<T>) -> Result<()> {
        if let Some(c) = &self.comm {
            c.all_reduce_in_place(v, &ReduceOp::Sum)
                .map_err(collective)?;
        }
        Ok(())
    }
    /// Measure work submitted to this stream. Callers warm up and, if
    /// applicable, capture before the measurement, and read results after.
    pub fn elapsed_us(&self, mut enqueue: impl FnMut() -> Result<()>) -> Result<f32> {
        let flags = Some(sys::CUevent_flags::CU_EVENT_DEFAULT);
        let a = self
            .stream
            .context()
            .new_event(flags)
            .map_err(Error::wrap)?;
        let b = self
            .stream
            .context()
            .new_event(flags)
            .map_err(Error::wrap)?;
        a.record(&self.stream).map_err(Error::wrap)?;
        enqueue()?;
        b.record(&self.stream).map_err(Error::wrap)?;
        b.synchronize().map_err(Error::wrap)?;
        Ok(a.elapsed_ms(&b).map_err(Error::wrap)? * 1000.)
    }
    fn capture(&self, launch: impl FnOnce() -> Result<()>) -> Result<CudaGraph> {
        self.synchronize()?;
        self.stream
            .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)
            .map_err(Error::wrap)?;
        let result = launch();
        // End capture even if a kernel launch failed.
        let end = self.stream.end_capture(sys::CUgraphInstantiate_flags(0));
        result?;
        end.map_err(Error::wrap)?
            .ok_or_else(|| Error::Msg("empty graph".into()))
    }
}
pub mod qwen;
