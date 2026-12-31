//! One host buffer per submission. Inputs are read-only from the first
//! HtoD until every pipeline stage drains, including partial failure paths.
use super::*;
use cudarc::driver::{DeviceRepr, PinnedHostSlice, ValidAsZeroBits};

pub(super) struct Uploads {
    // Only stage zero reads these. Every GPU reads the same position.
    ids: PinnedHostSlice<u32>,
    features: PinnedHostSlice<u8>,
    positions: PinnedHostSlice<i32>,
    locations: PinnedHostSlice<i32>,
}
pub(super) fn pin<T: DeviceRepr + ValidAsZeroBits>(
    rank: &Rank,
    len: usize,
) -> Result<PinnedHostSlice<T>> {
    // SAFETY: initialize the complete allocation before creating slices.
    let mut buf: PinnedHostSlice<T> = unsafe {
        rank.stream
            .context()
            .alloc_pinned_with_flags(len, sys::CU_MEMHOSTALLOC_PORTABLE)
    }
    .map_err(Error::wrap)?;
    unsafe {
        std::ptr::write_bytes(buf.as_mut_ptr().map_err(Error::wrap)?, 0, len);
    }
    Ok(buf)
}
impl Uploads {
    pub(super) fn new(rank: &Rank) -> Result<Self> {
        let mut positions = pin(rank, MAX_CONTEXT)?;
        for (i, p) in positions
            .as_mut_slice()
            .map_err(Error::wrap)?
            .iter_mut()
            .enumerate()
        {
            *p = i as i32;
        }
        Ok(Self {
            positions,
            locations: pin(rank, crate::qwen4::rows::MAX_SLOTS * 2)?,
            ids: pin(rank, MAX_CONTEXT)?,
            features: pin(rank, MAX_CONTEXT * INPUT_BYTES)?,
        })
    }
    pub(super) fn prepare(&mut self, ids: &[u32]) -> Result<&mut [u8]> {
        let n = ids.len();
        if n > MAX_CONTEXT {
            candle_core::bail!("Qwen4 staging overflow")
        }
        self.ids.as_mut_slice().map_err(Error::wrap)?[..n].copy_from_slice(ids);
        Ok(&mut self.features.as_mut_slice().map_err(Error::wrap)?[..n * INPUT_BYTES])
    }

    pub(super) fn prepare_group(
        &mut self,
        plan: &crate::qwen4::rows::DecodeRows,
    ) -> Result<&mut [u8]> {
        let map = plan.locations();
        self.locations.as_mut_slice().map_err(Error::wrap)?[..map.len()].copy_from_slice(map);
        self.prepare(plan.ids())
    }
    pub(super) fn enqueue_group(&self, stage: &mut Stage<'_>, width: usize) -> Result<()> {
        if !(2..=crate::qwen4::rows::MAX_SLOTS).contains(&width) || width > stage.scratch.id.len() {
            candle_core::bail!("invalid packed staging width")
        }
        let map = self.locations.as_ptr().map_err(Error::wrap)?;
        self.copy(stage, 0, width, map, 2 * width)
    }

    pub(super) fn enqueue(
        &self,
        stage: &mut Stage<'_>,
        start: usize,
        offset: usize,
        n: usize,
    ) -> Result<()> {
        if n == 0
            || start > MAX_CONTEXT
            || offset > start
            || n > MAX_CONTEXT - start
            || n > stage.scratch.id.len()
        {
            candle_core::bail!("Qwen4 input outside host staging")
        }
        // PinnedHostSlice::as_ptr synchronizes an event on the allocating
        // device. Re-enter the destination before submitting the DMA.
        let positions = self.positions.as_ptr().map_err(Error::wrap)?;
        // SAFETY: start is in the immutable positions array.
        self.copy(stage, offset, n, unsafe { positions.add(start) }, 1)
    }
    fn copy(
        &self,
        stage: &mut Stage<'_>,
        offset: usize,
        n: usize,
        pos: *const i32,
        words: usize,
    ) -> Result<()> {
        stage.enter()?;
        let stream = stage.rank.stream.cu_stream();
        let b = &mut stage.scratch;
        // SAFETY: buffers hold max_chunk rows. Session drains all streams
        // before calling prepare again or dropping this storage. This also
        // applies to the first slot's pinned row map for a decode group.
        unsafe {
            sys::cuMemcpyHtoDAsync_v2(b.pos.ptr(), pos.cast(), words * size_of::<i32>(), stream)
                .result()
                .map_err(Error::wrap)?;
            if stage.input.is_some() {
                sys::cuMemcpyHtoDAsync_v2(
                    b.id.ptr(),
                    self.ids.as_ptr().map_err(Error::wrap)?.add(offset).cast(),
                    n * size_of::<u32>(),
                    stream,
                )
                .result()
                .map_err(Error::wrap)?;
                sys::cuMemcpyHtoDAsync_v2(
                    b.bytes.ptr(),
                    self.features
                        .as_ptr()
                        .map_err(Error::wrap)?
                        .add(offset * INPUT_BYTES)
                        .cast(),
                    n * INPUT_BYTES,
                    stream,
                )
                .result()
                .map_err(Error::wrap)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExpertShape;
    #[test]
    #[ignore = "requires two SM80+ CUDA devices"]
    fn position_upload_reenters_the_destination_device() -> Result<()> {
        let part = ExpertShape {
            experts: 1,
            top: 1,
            hidden: 256,
            intermediate: 256,
        }
        .partition(1, 1, 0)?;
        let a = Rank::new(0, part.clone(), None)?;
        let b = Rank::new(1, part, None)?;
        let frame = Uploads::new(&a)?;
        let mut stage = Stage {
            rank: &b,
            input: None,
            head: None,
            layers: vec![],
            graphs: Vec::new(),
            group: None,
            scratch: Scratch::new(&b, 3, 64, ReductionOrder::Fixed)?,
        };
        for (start, n) in [(0, 3), (17, 1), (31, 2), (MAX_CONTEXT - 1, 1)] {
            frame.enqueue(&mut stage, start, 0, n)?;
            assert_eq!(stage.scratch.pos.read(&b, 1)?, [start as i32]);
        }
        for (start, off, n) in [
            (0, 1, 1),
            (0, 0, 4),
            (3, 0, 0),
            (usize::MAX, 0, 1),
            (MAX_CONTEXT - 1, 0, 2),
        ] {
            assert!(frame.enqueue(&mut stage, start, off, n).is_err());
        }
        Ok(())
    }
}
