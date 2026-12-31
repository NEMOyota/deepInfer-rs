//! One contiguous allocation for each per-sequence tensor of a layer.
//! The captured address includes a slot offset. A slot cannot be reused
//! until all stages have completed the previous request.
use super::*;
use cudarc::driver::{DeviceRepr, ValidAsZeroBits};
use storage::Buffer;

pub(super) struct Bank<T> {
    buffer: Buffer<T>,
    words: usize,
}

impl<T: DeviceRepr + ValidAsZeroBits> Bank<T> {
    pub(super) fn new(r: &Rank, words: usize, slots: usize) -> Result<Self> {
        let n = words
            .checked_mul(slots)
            .ok_or_else(|| Error::Msg("Qwen4 state too large".into()))?;
        Ok(Self {
            buffer: Buffer::zeros(r, n)?,
            words,
        })
    }

    pub(super) fn ptr(&self, slot: usize) -> u64 {
        assert!(slot < self.buffer.len() / self.words);
        self.buffer.ptr() + (slot * self.words * size_of::<T>()) as u64
    }

    pub(super) fn clear(&mut self, r: &Rank, slot: usize) -> Result<()> {
        let ptr = self.ptr(slot);
        // SAFETY: the slot indexes a complete slab on this rank. All writes
        // to it (including graph launches) use the same stream.
        unsafe { sys::cuMemsetD8Async(ptr, 0, self.words * size_of::<T>(), r.stream.cu_stream()) }
            .result()
            .map_err(Error::wrap)
    }
}
