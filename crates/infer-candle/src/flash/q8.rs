//! W8A16, 32 signed codes per FP16 scale. Dense expansion and small-M MMA
//! read the same immutable layout. Neither needs a shared mutable workspace.
use super::*;
use candle_core::{CudaStorage, Device, Module, op::BackpropOp};

unsafe extern "C" {
    fn infer_q8_pack(raw: u64, dst: u64, n: i32, k: i32, stream: *mut c_void) -> *const c_char;
    fn infer_q8_gather(
        w: u64,
        input: u64,
        dst: u64,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> *const c_char;
    fn infer_q8_project(
        w: u64,
        input: u64,
        dst: u64,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> *const c_char;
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

// Both the aligned transformer matrices and a vocabulary with partial
// tiles use this representation. Only the vocabulary kernels mask tail rows.
fn pack_tiles(raw: &[u8], n: usize, k: usize, dev: &Device) -> Result<Tensor> {
    let padded = n
        .checked_next_multiple_of(16)
        .and_then(|rows| rows.checked_mul(k));
    let Some(count) = padded.filter(|&s| s <= i32::MAX as usize) else {
        candle_core::bail!("Q8_0 weight exceeds the CUDA indexing range")
    };
    if n == 0 || k == 0 || !k.is_multiple_of(32) || raw.len() != n * k / 32 * 34 {
        candle_core::bail!("invalid Q8_0 table")
    }
    let device = dev.as_cuda_device()?;
    let stream = device.cuda_stream();
    let src = Tensor::from_slice(raw, raw.len(), dev)?;
    pointer!(stream, input, src, u8);
    let len = count / 32 * 34;
    // SAFETY: each tile writes all 512 codes and 16 two-byte scales.
    let mut dst = unsafe { device.alloc::<u8>(len)? };
    {
        let (output, _guard) = dst.device_ptr_mut(&stream);
        // SAFETY: pack clamps source row indices to n-1. The owned destination
        // includes storage for the padded rows. Both use the same stream.
        status(unsafe {
            infer_q8_pack(input, output, n as i32, k as i32, stream.cu_stream().cast())
        })?;
    }
    Ok(Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, device.clone())),
        (len,),
        BackpropOp::none(),
        false,
    ))
}

#[derive(Clone)]
pub(crate) struct Q8Table {
    packed: Tensor,
    pub(crate) rows: usize,
    width: usize,
}

impl Q8Table {
    pub(crate) fn pack(raw: &[u8], rows: usize, width: usize, dev: &Device) -> Result<Self> {
        Ok(Self {
            packed: pack_tiles(raw, rows, width, dev)?,
            rows,
            width,
        })
    }

    pub(crate) fn embed(&self, ids: &Tensor) -> Result<Tensor> {
        let m = ids.dims1()?;
        if m == 0
            || m > i32::MAX as usize / self.width
            || !ids.device().same_device(self.packed.device())
        {
            candle_core::bail!("incompatible Q8_0 token ids")
        }
        let device = self.packed.device().as_cuda_device()?;
        let stream = device.cuda_stream();
        pointer!(stream, w, &self.packed, u8);
        pointer!(stream, input, ids, u32);
        // SAFETY: gather covers every vector, including the defensive invalid-id branch.
        let mut dst = unsafe { device.alloc::<f16>(m * self.width)? };
        {
            let (out, _guard) = dst.device_ptr_mut(&stream);
            // SAFETY: contiguous u32 ids, all indices checked on the device, no aliasing.
            status(unsafe {
                infer_q8_gather(
                    w,
                    input,
                    out,
                    m as i32,
                    self.rows as i32,
                    self.width as i32,
                    stream.cu_stream().cast(),
                )
            })?;
        }
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, device.clone())),
            (m, self.width),
            BackpropOp::none(),
            false,
        ))
    }

    pub(crate) fn project(&self, x: &Tensor) -> Result<Tensor> {
        let (m, k) = x.dims2()?;
        if k != self.width
            || m == 0
            || m > 32 * 65535
            || m > i32::MAX as usize / k.max(self.rows)
            || !x.device().same_device(self.packed.device())
        {
            candle_core::bail!("incompatible Q8_0 vocabulary input")
        }
        let device = self.packed.device().as_cuda_device()?;
        let stream = device.cuda_stream();
        pointer!(stream, w, &self.packed, u8);
        pointer!(stream, input, x, f16);
        if !input.is_multiple_of(16) {
            candle_core::bail!("unaligned Q8_0 vocabulary input")
        }
        // SAFETY: the masked stores cover exactly the unpadded vocabulary.
        let mut dst = unsafe { device.alloc::<f32>(m * self.rows)? };
        {
            let (out, _guard) = dst.device_ptr_mut(&stream);
            // SAFETY: K is a multiple of 32. Both operands remain live on this stream.
            status(unsafe {
                infer_q8_project(
                    w,
                    input,
                    out,
                    m as i32,
                    self.rows as i32,
                    k as i32,
                    stream.cu_stream().cast(),
                )
            })?;
        }
        Ok(Tensor::from_storage(
            Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, device.clone())),
            (m, self.rows),
            BackpropOp::none(),
            false,
        ))
    }
}

impl Q8 {
    pub(crate) fn pack(raw: &[u8], n: usize, k: usize, dev: &Device) -> Result<Self> {
        if !n.is_multiple_of(16) {
            candle_core::bail!("Q8_0 linear needs complete 16x32 tiles")
        }
        Ok(Self {
            packed: pack_tiles(raw, n, k, dev)?,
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
                1, 2, 5, 8, 9, 16, 25, 32, 33, 63, 64, 65, 72, 96, 97, 127, 128, 129, 136, 191,
                192, 193, 255, 256, 257, 288, 289, 385, 512, 513,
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

    #[test]
    #[ignore = "requires SM80+"]
    fn q8_mma_vocabulary_masks_tail_rows_and_preserves_token_order() -> Result<()> {
        let dev = Device::new_cuda(0)?;
        for (n, k) in [
            (1usize, 32usize),
            (7, 96),
            (8, 128),
            (15, 96),
            (16, 64),
            (17, 256),
            (33, 4096),
            (49, 1024),
        ] {
            let mut bytes = Vec::new();
            let mut dense = Vec::new();
            for b in 0..n * k / 32 {
                let scale = f16::from_f32(((b * 7) % 19 + 1) as f32 / 8192.);
                bytes.extend_from_slice(&scale.to_le_bytes());
                for j in 0..32 {
                    let code = ((b * 31 + j * 157) as u8) as i8;
                    bytes.push(code as u8);
                    dense.push(f16::from_f32(code as f32 * scale.to_f32()));
                }
            }
            let table = Q8Table::pack(&bytes, n, k, &dev)?;
            let cpu = Tensor::from_vec(dense, (n, k), &Device::Cpu)?;
            let w = cpu.to_dtype(candle_core::DType::F32)?.to_device(&dev)?;
            let mut first = None;
            for m in [1, 8, 9, 16, 17, 32, 33, 61] {
                let ids = Tensor::from_vec(
                    (0..m)
                        .map(|j| ((n - 1 + j * 7) % n) as u32)
                        .collect::<Vec<_>>(),
                    m,
                    &Device::Cpu,
                )?;
                let x = table.embed(&ids.to_device(&dev)?)?;
                assert_eq!(
                    x.to_vec2::<f16>()?,
                    cpu.index_select(&ids, 0)?.to_vec2::<f16>()?
                );
                let actual = table.project(&x)?;
                assert_eq!(actual.dims2()?, (m, n));
                let row = actual.get(0)?.to_vec1::<f32>()?;
                assert_eq!(first.get_or_insert(row.clone()), &row);
                let reference = x.to_dtype(candle_core::DType::F32)?.matmul(&w.t()?)?;
                let error = ((&actual - &reference)?.abs()? / (reference.abs()? + 1.)?)?
                    .max_all()?
                    .to_scalar::<f32>()?;
                assert!(error < 0.0003, "m={m},n={n},k={k}: {error}");
            }
            let bad = Tensor::new(&[n as u32, u32::MAX], &dev)?;
            assert!(
                table
                    .embed(&bad)?
                    .flatten_all()?
                    .to_vec1::<f16>()?
                    .iter()
                    .all(|v| *v == f16::ZERO)
            );
            assert!(Q8Table::pack(&bytes[1..], n, k, &dev).is_err());
        }
        Ok(())
    }
}
