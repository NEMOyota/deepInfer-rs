use super::*;
use candle_core::{CudaStorage, op::BackpropOp};

unsafe extern "C" {
    fn infer_swiglu(
        gate: u64,
        up: u64,
        out: u64,
        length: usize,
        stream: *mut c_void,
    ) -> *const c_char;
}

pub(crate) fn swiglu(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let n = gate.elem_count();
    if n == 0
        || n > i32::MAX as usize
        || gate.shape() != up.shape()
        || !gate.device().same_device(up.device())
    {
        candle_core::bail!("incompatible SwiGLU inputs")
    }
    let device = gate.device().as_cuda_device()?;
    let stream = device.cuda_stream();
    pointer!(stream, gp, gate, f16);
    pointer!(stream, up_ptr, up, f16);
    // SAFETY: one thread per element, and the destination cannot escape if
    // launching the kernel fails.
    let mut dst = unsafe { device.alloc::<f16>(n)? };
    {
        let (out, _guard) = dst.device_ptr_mut(&stream);
        // SAFETY: the shape, dtype, layout, length and device agree. The three
        // buffers and their stream dependencies are live through submission.
        let error = unsafe { infer_swiglu(gp, up_ptr, out, n, stream.cu_stream().cast()) };
        if !error.is_null() {
            // SAFETY: CUDA returns a static NUL-terminated error description.
            candle_core::bail!(
                "SwiGLU: {}",
                unsafe { CStr::from_ptr(error) }.to_string_lossy()
            )
        }
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, device.clone())),
        gate.shape().clone(),
        BackpropOp::none(),
        false,
    ))
}
