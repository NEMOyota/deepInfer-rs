//! Width-specific graphs use one immutable device address for the row map.
//! Slot identities and positions are supplied anew for every replay.
use super::*;
use std::collections::BTreeMap;
use storage::Buffer;

struct Readout {
    logits: Buffer<f32>,
    best: Buffer<u32>,
    vocab: usize,
}

/// This memory is only reserved if grouped decode is enabled explicitly.
pub(super) struct GroupStage {
    graphs: BTreeMap<usize, CudaGraph>,
    head: Option<Readout>,
    width: usize,
}

impl Stage<'_> {
    pub(super) fn allocate_group(&mut self, width: usize, vocab: usize) -> Result<()> {
        self.enter()?;
        let head = if self.head.is_some() {
            Some(Readout {
                logits: Buffer::zeros(self.rank, width * vocab)?,
                best: Buffer::zeros(self.rank, width * OUTPUT_WORDS)?,
                vocab,
            })
        } else {
            None
        };
        self.group = Some(GroupStage {
            graphs: BTreeMap::new(),
            head,
            width,
        });
        Ok(())
    }

    pub(super) fn capacity(&self) -> usize {
        self.group.as_ref().map_or(0, |g| g.width)
    }
    pub(super) fn group_graphs(&self) -> usize {
        self.group.as_ref().map_or(0, |g| g.graphs.len())
    }

    fn run_group(&mut self, m: usize) -> Result<()> {
        self.layers_forward(m, Slots::Independent)?;
        if let Some(head) = &self.head {
            let readout = self.group.as_ref().unwrap().head.as_ref().unwrap();
            head.decode_rows(&mut self.scratch, m, &readout.logits)?;
            reduce_rows(self.rank, &readout.logits, &readout.best, readout.vocab, m)?;
        }
        Ok(())
    }

    pub(super) fn capture_group(&mut self, m: usize) -> Result<()> {
        self.enter()?;
        let graph = self.rank.capture(|| self.run_group(m))?;
        self.group.as_mut().unwrap().graphs.insert(m, graph);
        Ok(())
    }

    pub(super) fn forward_group(&mut self, m: usize) -> Result<bool> {
        if let Some(g) = self.group.as_ref().unwrap().graphs.get(&m) {
            g.launch().map_err(Error::wrap)?;
            Ok(true)
        } else {
            self.run_group(m)?;
            Ok(false)
        }
    }

    pub(super) fn group_readout(&self, row: usize) -> (u64, u64) {
        let head = self.group.as_ref().unwrap().head.as_ref().unwrap();
        assert!(row < self.capacity());
        (
            head.best.ptr() + (row * OUTPUT_WORDS * size_of::<u32>()) as u64,
            head.logits.ptr() + (row * head.vocab * size_of::<f32>()) as u64,
        )
    }
}
