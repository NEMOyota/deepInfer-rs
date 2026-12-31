//! A single pinned mailbox per stage boundary. The streams can run
//! different chunks concurrently even when GPU peer access is unavailable.
use super::*;
use cudarc::driver::{CudaEvent, PinnedHostSlice};

pub(super) struct Link {
    host: PinnedHostSlice<f32>,
    ready: CudaEvent,
    consumed: CudaEvent,
    writer: Arc<CudaStream>,
    reader: Arc<CudaStream>,
}
impl Link {
    pub(super) fn new(a: &Rank, b: &Rank, rows: usize) -> Result<Self> {
        let writer = a.stream.clone();
        let reader = b.stream.clone();
        let ready = writer.context().new_event(None).map_err(Error::wrap)?;
        let consumed = reader.context().new_event(None).map_err(Error::wrap)?;
        // SAFETY: accessed only by the two ordered DMA calls in copy.
        // No value is read until the producer finishes writing the whole range.
        let host = unsafe {
            writer
                .context()
                .alloc_pinned_with_flags(rows * HIDDEN * 4, sys::CU_MEMHOSTALLOC_PORTABLE)
        }
        .map_err(Error::wrap)?;
        Ok(Self {
            host,
            ready,
            consumed,
            writer,
            reader,
        })
    }
    pub(super) fn copy(
        &mut self,
        src: &storage::Buffer<f32>,
        dst: &mut storage::Buffer<f32>,
        rows: usize,
    ) -> Result<()> {
        let n = rows * HIDDEN * 4;
        if n == 0 || n > self.host.len() || n > src.len() || n > dst.len() {
            candle_core::bail!("invalid Qwen4 stage transfer")
        }
        let bytes = n * size_of::<f32>();
        let host = self.host.as_mut_ptr().map_err(Error::wrap)?.cast();
        // A wait on an unrecorded CUDA event is a no-op. Later waits refer
        // to the most recent record at submission time, even across contexts.
        self.writer.wait(&self.consumed).map_err(Error::wrap)?;
        // SAFETY: src is used on writer only. The next write to the mailbox
        // must wait for the preceding HtoD, including when the chunk shrinks.
        unsafe { sys::cuMemcpyDtoHAsync_v2(host, src.ptr(), bytes, self.writer.cu_stream()) }
            .result()
            .map_err(Error::wrap)?;
        self.ready.record(&self.writer).map_err(Error::wrap)?;
        self.reader.wait(&self.ready).map_err(Error::wrap)?;
        // SAFETY: the reader owns dst. This copy is ordered after all
        // earlier consumers of dst and before the next stage runs.
        unsafe { sys::cuMemcpyHtoDAsync_v2(dst.ptr(), host, bytes, self.reader.cu_stream()) }
            .result()
            .map_err(Error::wrap)?;
        self.consumed.record(&self.reader).map_err(Error::wrap)?;
        Ok(())
    }
}
impl Drop for Link {
    fn drop(&mut self) {
        // Also drain on partial enqueue failures, where the last event
        // may never have been recorded. Driver allocation outlives both.
        let _ = self.writer.synchronize();
        let _ = self.reader.synchronize();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExpertShape;
    use storage::Buffer;
    #[test]
    #[ignore = "requires two CUDA devices"]
    fn cross_device_mailbox_wraps_at_changing_widths() -> Result<()> {
        let part = ExpertShape {
            experts: 1,
            top: 1,
            hidden: 256,
            intermediate: 256,
        }
        .partition(1, 1, 0)?;
        let a = Rank::new(0, part.clone(), None)?;
        let b = Rank::new(1, part, None)?;
        let mut link = Link::new(&a, &b, 17)?;
        let mut src = Vec::new();
        let mut dst = Vec::new();
        let mut cases = Vec::new();
        for (i, n) in [1, 17, 3, 16, 1, 2, 5, 9, 1, 13, 17, 16]
            .into_iter()
            .enumerate()
        {
            let v: Vec<_> = (0..n * HIDDEN * 4)
                .map(|k| (k + 1 + i * 17 * HIDDEN * 4) as f32)
                .collect();
            src.push(Buffer::new(&a, &v)?);
            dst.push(Buffer::zeros(&b, 17 * HIDDEN * 4)?);
            cases.push((n, v));
        }
        for (i, (n, _)) in cases.iter().enumerate() {
            link.copy(&src[i], &mut dst[i], *n)?;
        }
        assert!(link.copy(&src[0], &mut dst[0], 2).is_err());
        assert!(link.copy(&src[1], &mut dst[0], 0).is_err());
        drop(link);
        for (i, (_, v)) in cases.iter().enumerate() {
            let out = dst[i].read(&b, 17 * HIDDEN * 4)?;
            assert_eq!(&out[..v.len()], v);
            assert!(out[v.len()..].iter().all(|x| *x == 0.));
        }
        Ok(())
    }
}
