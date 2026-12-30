use super::*;
use candle_core::{CudaStorage, InplaceOp1, Layout, op::BackpropOp};

unsafe extern "C" {
    fn infer_rotary(
        q: u64,
        k: u64,
        v: u64,
        cos: u64,
        sin: u64,
        slots: u64,
        out: u64,
        pool: u64,
        plane: usize,
        rows: i32,
        heads: i32,
        kv_heads: i32,
        dim: i32,
        stream: *mut c_void,
    ) -> *const c_char;
}

struct PoolWrite<'a> {
    reference: &'a Tensor,
    launch: &'a dyn Fn(u64) -> Result<()>,
}

impl InplaceOp1 for PoolWrite<'_> {
    fn name(&self) -> &'static str {
        "rotary-store"
    }
    fn cpu_fwd(&self, _: &mut candle_core::CpuStorage, _: &Layout) -> Result<()> {
        candle_core::bail!("CUDA only")
    }
    fn cuda_fwd(&self, pool: &mut CudaStorage, layout: &Layout) -> Result<()> {
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            candle_core::bail!("expected complete KV storage")
        }
        let stream = self.reference.device().as_cuda_device()?.cuda_stream();
        let (ptr, _guard) = pool.as_cuda_slice_mut::<f16>()?.device_ptr_mut(&stream);
        (self.launch)(ptr)
    }
}

impl FlashPlan {
    pub(crate) fn rotary(
        &self,
        cache: &Cache,
        [q, k, v]: [&Tensor; 3],
        [cos, sin]: [&Tensor; 2],
    ) -> Result<Tensor> {
        let (Some(pool), Some(slots)) = (&cache.pool, &self.slots) else {
            candle_core::bail!("missing packed cache or token slots")
        };
        let rows = slots.dim(0)?;
        let heads = self.heads as usize;
        let d = pool.dim(3)?;
        let kv = self.kv_heads as usize;
        if !matches!(d, 64 | 128)
            || q.dims() != [rows, heads * d]
            || k.dims() != [rows, kv * d]
            || v.dims() != k.dims()
            || cos.dims() != [rows, d / 2]
            || sin.dims() != cos.dims()
            || pool.dims4()?.0 != 2
            || pool.dims()[2..] != [kv, d]
        {
            candle_core::bail!("inconsistent rotary buffer layout")
        }
        let n = i32::try_from(rows).map_err(candle_core::Error::wrap)?;
        let device = q.device().as_cuda_device()?;
        let stream = device.cuda_stream();
        pointer!(stream, qp, q, f16);
        pointer!(stream, kp, k, f16);
        pointer!(stream, vp, v, f16);
        pointer!(stream, cp, cos, f16);
        pointer!(stream, sp, sin, f16);
        pointer!(stream, mp, slots, i32);
        // SAFETY: every lane of this fresh contiguous buffer is initialized by
        // the launch below. Errors drop it before it can escape as a Tensor.
        let mut dst = unsafe { device.alloc::<f16>(q.elem_count())? };
        {
            let (out, _guard) = dst.device_ptr_mut(&stream);
            let launch = |target| {
                // SAFETY: all operands are checked FP16 or i32 and remain bound
                // to a single stream. Only the leased rows of the private pool are mutated.
                let msg = unsafe {
                    infer_rotary(
                        qp,
                        kp,
                        vp,
                        cp,
                        sp,
                        mp,
                        out,
                        target,
                        pool.elem_count() / 2,
                        n,
                        self.heads,
                        self.kv_heads,
                        d as i32,
                        stream.cu_stream().cast(),
                    )
                };
                if !msg.is_null() {
                    // SAFETY: static NUL-terminated CUDA status string.
                    candle_core::bail!(
                        "rotary-store: {}",
                        unsafe { CStr::from_ptr(msg) }.to_string_lossy()
                    )
                }
                Ok(())
            };
            pool.inplace_op1(&PoolWrite {
                reference: q,
                launch: &launch,
            })?;
        }
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, device.clone())),
            (rows, heads, d),
            BackpropOp::none(),
            false,
        ))
    }
}
