//! W8A16, 32 signed codes per FP16 scale. Dense expansion and small-M MMA
//! read the same immutable layout. Neither needs a shared mutable workspace.
use super::*;
use candle_core::{CudaStorage, Device, Module, op::BackpropOp};

unsafe extern "C" {
    fn infer_q8_pack(raw: u64, dst: u64, n: i32, k: i32, stream: *mut c_void) -> *const c_char;
    fn infer_q8_linear(
        w: u64,
        x: u64,
        dst: u64,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> *const c_char;
}

fn status(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // SAFETY: CUDA returns a static NUL-terminated error description.
        candle_core::bail!("Q8: {}", unsafe { CStr::from_ptr(error) }.to_string_lossy())
    }
    Ok(())
}

pub(crate) struct Q8 {
    packed: Tensor,
    out: usize,
    width: usize,
}

impl Q8 {
    pub(crate) fn pack(raw: &[u8], n: usize, k: usize, dev: &Device) -> Result<Self> {
        if n == 0
            || k == 0
            || !n.is_multiple_of(16)
            || !k.is_multiple_of(32)
            || n.checked_mul(k)
                .is_none_or(|s| s > i32::MAX as usize || raw.len() != s / 32 * 34)
        {
            candle_core::bail!("Q8_0 linear needs complete 16x32 tiles")
        }
        let device = dev.as_cuda_device()?;
        let stream = device.cuda_stream();
        let src = Tensor::from_slice(raw, raw.len(), dev)?;
        pointer!(stream, input, src, u8);
        // SAFETY: each tile writes all 512 codes and 16 two-byte scales.
        let mut dst = unsafe { device.alloc::<u8>(raw.len())? };
        {
            let (output, _guard) = dst.device_ptr_mut(&stream);
            // SAFETY: source and destination have identical sizes, own their
            // allocations and use this device's stream through launch.
            status(unsafe {
                infer_q8_pack(input, output, n as i32, k as i32, stream.cu_stream().cast())
            })?;
        }
        let packed = Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, device.clone())),
            (raw.len(),),
            BackpropOp::none(),
            false,
        );
        Ok(Self {
            packed,
            out: n,
            width: k,
        })
    }

    fn dispatch(&self, x: Option<&Tensor>, rows: usize) -> Result<Tensor> {
        let device = self.packed.device().as_cuda_device()?;
        let stream = device.cuda_stream();
        pointer!(stream, w, &self.packed, u8);
        let dims = if x.is_some() {
            (rows, self.out)
        } else {
            (self.out, self.width)
        };
        // SAFETY: the tiled unpack covers all weights and MMA writes exactly
        // the real output rows. Neither result escapes after a launch failure.
        let mut dst = unsafe { device.alloc::<f16>(dims.0 * dims.1)? };
        {
            let (out, _guard) = dst.device_ptr_mut(&stream);
            let run = |act: u64| {
                // SAFETY: pack validated tile alignment and size. forward checked
                // the input's dtype, device, strides and bounds before launch.
                status(unsafe {
                    infer_q8_linear(
                        w,
                        act,
                        out,
                        rows as i32,
                        self.out as i32,
                        self.width as i32,
                        stream.cu_stream().cast(),
                    )
                })
            };
            if let Some(input) = x {
                pointer!(stream, act, input, f16);
                if !act.is_multiple_of(16) {
                    candle_core::bail!("Q8 needs aligned activations")
                }
                run(act)?;
            } else {
                run(0)?;
            }
        }
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, device.clone())),
            dims,
            BackpropOp::none(),
            false,
        ))
    }

    fn dense(&self) -> Result<Tensor> {
        self.dispatch(None, 0)
    }
}

impl Module for Q8 {
    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (m, k) = x.dims2()?;
        if m == 0
            || k != self.width
            || !x.device().same_device(self.packed.device())
            || x.dtype() != candle_core::DType::F16
        {
            candle_core::bail!("incompatible Q8 input")
        }
        // CTA indices are 32-bit, with at most 65,535 tiles in grid.y.
        if m <= 32 * 65535
            && m <= i32::MAX as usize / k.max(self.out)
            && (m <= 32 || self.out.is_multiple_of(64))
            && x.is_contiguous()
            && x.layout().start_offset().is_multiple_of(8)
        {
            self.dispatch(Some(x), m)
        } else {
            x.matmul(&self.dense()?.t()?)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires SM80+"]
    fn q8_mma_handles_signed_extremes_distinct_scales_and_tails() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for (n, k) in [
            (16, 32),
            (48, 96),
            (256, 1024),
            (128, 4096),
            (32, 12288),
            (2048, 256),
            (1088, 96),
        ] {
            let mut bytes = Vec::new();
            let mut dense = Vec::new();
            for b in 0..n * k / 32 {
                let scale = f16::from_f32(((b * 7) % 23 + 1) as f32 / 2048.);
                bytes.extend_from_slice(&scale.to_le_bytes());
                for j in 0..32 {
                    let value = match j {
                        0 => -128,
                        1 => 127,
                        _ => ((b * 811 + j * 131 + (j + 9) * b * 23) as u8) as i8,
                    };
                    bytes.push(value as u8);
                    dense.push(f16::from_f32((value as f32) * scale.to_f32()));
                }
            }
            let matrix = Q8::pack(&bytes, n, k, &dev)?;
            assert_eq!(matrix.dense()?.flatten_all()?.to_vec1::<f16>()?, dense);
            let weight =
                Tensor::from_vec(dense, (n, k), &dev)?.to_dtype(candle_core::DType::F32)?;
            for m in [
                1, 2, 5, 8, 9, 16, 25, 32, 33, 63, 64, 65, 128, 129, 256, 257, 512,
            ] {
                let x = Tensor::from_vec(
                    (0..m * k)
                        .map(|i| f16::from_f32((((i * 71 + i / 163) % 89) as f32 - 44.) / 256.))
                        .collect(),
                    (m, k),
                    &dev,
                )?;
                let reference = x.to_dtype(candle_core::DType::F32)?.matmul(&weight.t()?)?;
                // Exercise the kernel even on dense fallback shapes. For those
                // shapes also require bit equality with an ordinary dense F16 call.
                let actual = x.apply(&matrix)?;
                let fused = matrix.dispatch(Some(&x), m)?;
                let expected = if m <= 32 || n.is_multiple_of(64) {
                    fused.clone()
                } else {
                    x.matmul(&weight.to_dtype(candle_core::DType::F16)?.t()?)?
                };
                assert_eq!(actual.to_vec2::<f16>()?, expected.to_vec2::<f16>()?);
                let y = fused.to_dtype(candle_core::DType::F32)?;
                let max_scaled = ((y - &reference)?.abs()? / (reference.abs()? + 1.)?)?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(max_scaled < 0.002, "m={m},n={n},k={k}: {max_scaled}");
            }
            assert!(Q8::pack(&bytes[1..], n, k, &dev).is_err());
        }
        Ok(())
    }
}
