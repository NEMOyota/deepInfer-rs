//! FP16 weights and inputs, FP32 accumulator and output. Converting the
//! result of an FP16 linear to float cannot recover ties in the vocabulary.
use super::*;
use candle_core::{
    CudaStorage,
    cuda_backend::cudarc::cublas::{result, sys::*},
    op::BackpropOp,
};

pub(crate) fn project(input: &Tensor, weight: &Tensor) -> Result<Tensor> {
    let (rows, width) = input.dims2()?;
    let (vocab, columns) = weight.dims2()?;
    if rows == 0
        || width == 0
        || vocab == 0
        || width != columns
        || !input.device().same_device(weight.device())
        || [rows, width, vocab].iter().any(|n| *n > i32::MAX as usize)
    {
        candle_core::bail!("unsupported wide projection shape or device")
    }
    let dev = input.device().as_cuda_device()?;
    let stream = dev.cuda_stream();
    let blas = dev.cublas_handle();
    pointer!(stream, x, input, f16);
    pointer!(stream, w, weight, f16);
    let count = rows
        .checked_mul(vocab)
        .and_then(|n| n.checked_mul(size_of::<f32>()))
        .ok_or_else(|| candle_core::Error::Msg("projection buffer overflow".into()))?;
    // SAFETY: GemmEx initializes all rows before the allocation escapes.
    let mut dst = unsafe { dev.alloc::<f32>(count / size_of::<f32>())? };
    {
        let (out, _guard) = dst.device_ptr_mut(&stream);
        let m = vocab as i32;
        let n = rows as i32;
        let k = width as i32;
        let alpha = 1.0f32;
        let beta = 0.0f32;
        // SAFETY: contiguous row-major X[n,k] and W[m,k] are column-major
        // X'[k,n] and W'[k,m]. C[m,n]=transpose(W')*X', ldc=m. All buffers
        // remain valid on the Candle device's stream through submission.
        unsafe {
            result::gemm_ex(
                *blas.handle(),
                cublasOperation_t::CUBLAS_OP_T,
                cublasOperation_t::CUBLAS_OP_N,
                m,
                n,
                k,
                (&alpha as *const f32).cast(),
                w as *const _,
                cudaDataType_t::CUDA_R_16F,
                k,
                x as *const _,
                cudaDataType_t::CUDA_R_16F,
                k,
                (&beta as *const f32).cast(),
                out as *mut _,
                cudaDataType_t::CUDA_R_32F,
                m,
                cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        }
        .map_err(candle_core::Error::wrap)?;
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, dev.clone())),
        (rows, vocab),
        BackpropOp::none(),
        false,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "CUDA mixed output precision"]
    fn small_weight_difference_survives_tied_half_logits() {
        let device = candle_core::Device::new_cuda(0).unwrap();
        let x = Tensor::from_vec(vec![1f32, 1., 1., 2.], (2, 2), &device)
            .unwrap()
            .to_dtype(candle_core::DType::F16)
            .unwrap();
        let w = Tensor::from_vec(vec![1f32, 0., 1., 1. / 4096., -1., 0.], (3, 2), &device)
            .unwrap()
            .to_dtype(candle_core::DType::F16)
            .unwrap();
        let z = project(&x, &w).unwrap().to_vec2::<f32>().unwrap();
        assert_eq!(
            z,
            vec![
                vec![1., 1. + 1. / 4096., -1.],
                vec![1., 1. + 1. / 2048., -1.]
            ]
        );
        assert_eq!(f16::from_f32(z[0][0]), f16::from_f32(z[0][1]));
        assert!(project(&x, &w.t().unwrap()).is_err());
        assert!(project(&x.t().unwrap(), &w).is_err());
    }
}
