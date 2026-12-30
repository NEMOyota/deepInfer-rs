//! Bounded GGUF uploads. One slot can be filled while CUDA consumes another.
//! Both the host slots and the views into the temporary GPU buffer are tied
//! to this rank's loading stream. No layer retains the staging area.
use super::*;
use crate::checkpoint::Weight;
use cudarc::driver::{CudaEvent, PinnedHostSlice};

const BYTES: usize = 2 * 1024 * 1024;

// Per-slice event tracking is off for graph capture. Fence each host
// buffer explicitly before CPU reuse, including on an early return.
struct Slot {
    data: PinnedHostSlice<u8>,
    ready: CudaEvent,
}
impl Drop for Slot {
    fn drop(&mut self) {
        let _ = self.ready.synchronize();
    }
}
#[derive(Default)]
pub(super) struct Staging {
    slots: Vec<Slot>,
    next: usize,
}
impl Staging {
    pub fn new(r: &Rank) -> Result<Self> {
        let mut pool = Self::default();
        for _ in 0..2 {
            // SAFETY: zero the entire allocation before taking any references.
            // Pageable transfers work on hosts with limited locked memory.
            let Ok(mut slot) =
                (unsafe { r.stream.context().alloc_pinned_with_flags::<u8>(BYTES, 0) })
            else {
                return Ok(Self::default());
            };
            let addr = slot.as_mut_ptr().map_err(Error::wrap)?;
            // SAFETY: the allocation is fresh, private and BYTES long.
            unsafe { addr.write_bytes(0, BYTES) };
            let ready = r
                .stream
                .context()
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DISABLE_TIMING))
                .map_err(Error::wrap)?;
            pool.slots.push(Slot { data: slot, ready });
        }
        Ok(pool)
    }
    pub fn upload(&mut self, r: &Rank, parts: &[&Weight]) -> Result<CudaSlice<u8>> {
        let size = parts
            .iter()
            .try_fold(0usize, |n, w| n.checked_add(w.bytes()))
            .ok_or_else(|| Error::Msg("weight extent overflow".into()))?;
        let mut temp = r.stream.alloc_zeros(size).map_err(Error::wrap)?;
        let mut pos = 0;
        for w in parts {
            let mut src = 0;
            while !self.slots.is_empty() && w.bytes() - src >= BYTES {
                let slot = &mut self.slots[self.next];
                slot.ready.synchronize().map_err(Error::wrap)?;
                w.read_into(src, slot.data.as_mut_slice().map_err(Error::wrap)?)?;
                r.stream
                    .memcpy_htod(&slot.data, &mut temp.slice_mut(pos..pos + BYTES))
                    .map_err(Error::wrap)?;
                if let Err(e) = slot.ready.record(&r.stream) {
                    let _ = r.synchronize();
                    return Err(Error::wrap(e));
                }
                self.next = (self.next + 1) % self.slots.len();
                src += BYTES;
                pos += BYTES;
            }
            if src < w.bytes() {
                let tail = w.range(src..w.bytes())?;
                r.stream
                    .memcpy_htod(&tail, &mut temp.slice_mut(pos..pos + tail.len()))
                    .map_err(Error::wrap)?;
                pos += tail.len();
            }
        }
        Ok(temp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExpertShape;
    use candle_core::{
        Device, Tensor,
        quantized::{GgmlDType, QTensor, gguf_file::write},
    };
    use tempfile::NamedTempFile;

    #[test]
    #[ignore = "requires an SM80+ GPU and 4 MiB of pinned memory"]
    fn wraps_and_reads_dissimilar_stripes_on_a_graph_rank() -> Result<()> {
        let mut f = NamedTempFile::new()?;
        // Distinct values per offset detect stale data on each slot wrap.
        let n = 5 * BYTES / 4 + 19;
        let t = Tensor::arange(0f32, n as f32, &Device::Cpu)?.reshape((1, n))?;
        let q = QTensor::quantize(&t, GgmlDType::F32)?;
        write(f.as_file_mut(), &[], &[("source", &q)])?;
        let db = Checkpoint::open(&[f.path()])?;
        let w = db.weight("source")?;
        let s = ExpertShape {
            experts: 1,
            top: 1,
            hidden: 256,
            intermediate: 256,
        };
        let r = Rank::new(0, s.partition(1, 1, 0)?, None)?;
        assert!(!r.stream.context().is_event_tracking());
        let expected = w.read()?;
        let mut pinned = Staging::new(&r)?;
        assert_eq!(pinned.slots.len(), 2);
        for pool in [&mut pinned, &mut Staging::default()] {
            let uploaded = pool.upload(&r, &[w, w])?;
            let got = r.stream.clone_dtoh(&uploaded).map_err(Error::wrap)?;
            r.synchronize()?;
            assert_eq!(got.len(), expected.len() * 2);
            for segment in got.chunks_exact(expected.len()) {
                assert!(segment == expected);
            }
        }
        Ok(())
    }
}
