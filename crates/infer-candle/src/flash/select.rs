//! Greedy vocabulary-parallel sampling with one 64-bit collective per row.
//! Keep the complete matrix off the wire unless a diagnostic explicitly needs it.
use super::*;
use candle_core::{CudaStorage, op::BackpropOp};
use cudarc::nccl::{Comm, ReduceOp, result::NcclStatus};
use std::sync::Arc;
unsafe extern "C" {
    fn infer_best_vocab(
        scores: u64,
        out: u64,
        rows: i32,
        width: i32,
        first: u32,
        stream: *mut c_void,
    ) -> *const c_char;
}

pub fn pick(logits: &Tensor, comm: Option<&Comm>) -> Result<Vec<u32>> {
    let (rows, width) = logits.dims2()?;
    let device = logits.device().as_cuda_device()?;
    let stream = device.cuda_stream();
    let (rank, world) = comm.map(|c| (c.rank(), c.world_size())).unwrap_or((0, 1));
    if rows == 0
        || rows > 65535
        || width == 0
        || width > i32::MAX as usize
        || width
            .checked_mul(world)
            .is_none_or(|n| n > u32::MAX as usize)
        || comm.is_some_and(|c| !Arc::ptr_eq(&stream, &c.stream()))
    {
        candle_core::bail!("invalid vocabulary reduction layout or stream")
    }
    pointer!(stream, scores, logits, f32);
    let mut keys = device.alloc_zeros::<u64>(rows)?;
    {
        let (dst, _guard) = keys.device_ptr_mut(&stream);
        // SAFETY: each block accesses one validated row of the contiguous
        // matrix, and writes one atomic 64-bit value in the zeroed output.
        let err = unsafe {
            infer_best_vocab(
                scores,
                dst,
                rows as i32,
                width as i32,
                (width * rank) as u32,
                stream.cu_stream().cast(),
            )
        };
        if !err.is_null() {
            // SAFETY: cudaGetErrorString returns a static NUL-terminated string.
            candle_core::bail!(
                "vocab select: {}",
                unsafe { CStr::from_ptr(err) }.to_string_lossy()
            )
        }
    }
    if let Some(c) = comm {
        let status = c
            .all_reduce_in_place(&mut keys, &ReduceOp::Max)
            .map_err(|e| candle_core::Error::Msg(format!("ncclMax: {:?}", e.0)))?;
        if status != NcclStatus::Success {
            candle_core::bail!("unexpected nonblocking sampling status")
        }
    }
    let host = stream.clone_dtoh(&keys).map_err(candle_core::Error::wrap)?;
    stream.synchronize().map_err(candle_core::Error::wrap)?;
    host.into_iter()
        .map(|key| {
            let id = !(key as u32);
            if key == u64::MAX || key == 0 || id as usize >= width * world {
                candle_core::bail!("invalid score in sharded projection")
            }
            Ok(id)
        })
        .collect()
}

/// All ranks enter this path together, only for diagnostics. Rank-major
/// all-gather needs a transpose before merging the vocabulary dimension.
pub fn gather(local: &Tensor, comm: &Comm) -> Result<Tensor> {
    let (rows, cols) = local.dims2()?;
    let dev = local.device().as_cuda_device()?;
    let (storage, layout) = local.storage_and_layout();
    if !layout.is_contiguous()
        || layout.start_offset() != 0
        || !Arc::ptr_eq(&dev.cuda_stream(), &comm.stream())
    {
        candle_core::bail!("expected full local scores on the NCCL stream")
    }
    let Storage::Cuda(s) = &*storage else {
        candle_core::bail!("expected CUDA scores")
    };
    let src = s.as_cuda_slice::<f32>()?;
    let world = comm.world_size();
    let count = local
        .elem_count()
        .checked_mul(world)
        .filter(|n| n.checked_mul(4).is_some())
        .ok_or_else(|| candle_core::Error::Msg("oversized logits".into()))?;
    if src.len() != local.elem_count() {
        candle_core::bail!("logits must own their storage")
    }
    let mut dst = dev.alloc_zeros::<f32>(count)?;
    let status = comm
        .all_gather(src, &mut dst)
        .map_err(|e| candle_core::Error::Msg(format!("all-gather logits: {:?}", e.0)))?;
    if status != NcclStatus::Success {
        candle_core::bail!("unexpected nonblocking diagnostic status")
    }
    Tensor::from_storage(
        Storage::Cuda(CudaStorage::wrap_cuda_slice(dst, dev.clone())),
        (world, rows, cols),
        BackpropOp::none(),
        false,
    )
    .transpose(0, 1)?
    .contiguous()?
    .reshape((rows, world * cols))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[ignore = "GPU vocabulary reduction"]
    fn exact_ties_negative_scores_partial_tiles_and_bad_values() {
        let d = candle_core::Device::new_cuda(0).unwrap();
        let width = 2053;
        let mut input = vec![-14f32; width * 4];
        input[111] = -2.;
        input[2048] = -2.;
        input[width + 1999] = 0.;
        input[width + 11] = -0.;
        input[3 * width - 1] = 0.00001;
        let data = Tensor::from_slice(&input, (4, width), &d).unwrap();
        assert_eq!(pick(&data, None).unwrap(), vec![111, 11, 2052, 0]);
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            input[1500] = bad;
            assert!(pick(&Tensor::from_slice(&input, (4, width), &d).unwrap(), None).is_err());
        }
    }
}
