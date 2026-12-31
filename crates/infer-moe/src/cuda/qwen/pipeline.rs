//! Multiple independent sequences on one model replica. A ticket protects
//! all per-slot state and pinned memory until every stage has completed it.
use super::*;
use cudarc::driver::{CudaEvent, PinnedHostSlice};
use std::sync::atomic::{AtomicU64, Ordering};

static NEXT_ID: AtomicU64 = AtomicU64::new(0);
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ticket {
    engine: u64,
    slot: usize,
    generation: u64,
    dispatched: Dispatch,
}
impl Ticket {
    /// Counts physical stage forwards issued for this submission. A
    /// grouped forward is charged only to the first ticket.
    pub fn graph_launches(&self) -> u64 {
        self.dispatched.graph
    }
    /// As for graph launches, count each physical stage only once.
    pub fn eager_forwards(&self) -> u64 {
        self.dispatched.eager
    }
    pub fn slot(&self) -> usize {
        self.slot
    }
}

#[derive(Clone, Copy, Default)]
struct Prefix {
    history: History,
    cursor: usize,
}

struct Lane {
    prefix: Prefix,
    pending: Option<(Ticket, Prefix)>,
    input: uploads::Uploads,
    output: PinnedHostSlice<u32>,
    #[cfg(feature = "snapshots")]
    logits: Option<PinnedHostSlice<f32>>,
    complete: Vec<CudaEvent>,
}
impl Lane {
    fn new(ranks: &[Rank]) -> Result<Self> {
        Ok(Self {
            prefix: Prefix::default(),
            pending: None,
            input: uploads::Uploads::new(&ranks[0])?,
            output: uploads::pin(ranks.last().unwrap(), 2)?,
            #[cfg(feature = "snapshots")]
            logits: None,
            complete: ranks
                .iter()
                .map(|r| r.stream.context().new_event(None).map_err(Error::wrap))
                .collect::<Result<_>>()?,
        })
    }
    fn record(&mut self, stages: &[Stage<'_>]) -> Result<()> {
        let last = stages.last().expect("checked rank count");
        let b = &last.scratch;
        reduce_scores(last.rank, &b.logits, &b.best)?;
        self.record_row(stages, b.best.ptr(), b.logits.ptr())
    }
    fn record_row(&mut self, stages: &[Stage<'_>], best: u64, logits: u64) -> Result<()> {
        #[cfg(not(feature = "snapshots"))]
        let _ = logits;
        let stream = stages.last().unwrap().rank.stream.cu_stream();
        // SAFETY: only one outstanding step per slot. The owner cannot
        // reuse or inspect these words until the last completion event.
        unsafe {
            sys::cuMemcpyDtoHAsync_v2(
                self.output.as_mut_ptr().map_err(Error::wrap)?.cast(),
                best,
                2 * size_of::<u32>(),
                stream,
            )
            .result()
            .map_err(Error::wrap)?;
            #[cfg(feature = "snapshots")]
            if let Some(dst) = &mut self.logits {
                sys::cuMemcpyDtoHAsync_v2(
                    dst.as_mut_ptr().map_err(Error::wrap)?.cast(),
                    logits,
                    dst.num_bytes(),
                    stream,
                )
                .result()
                .map_err(Error::wrap)?;
            }
        }
        // Waiting for a successor's input event alone does not propagate
        // producer failures. Each device must acknowledge the step.
        for (f, s) in self.complete.iter_mut().zip(stages) {
            f.record(&s.rank.stream).map_err(Error::wrap)?;
        }
        Ok(())
    }
    fn drain(&self) -> Result<()> {
        for e in &self.complete {
            e.synchronize().map_err(Error::wrap)?;
        }
        Ok(())
    }
}

pub struct Pipeline<'r> {
    // Drop order matters on error: stage streams drain before mailboxes
    // and pinned input and output allocations are released.
    stages: Vec<Stage<'r>>,
    links: Vec<link::Link>,
    lanes: Vec<Lane>,
    layout: TextLayout,
    max_chunk: usize,
    engine: u64,
    generation: u64,
    poisoned: bool,
}
mod decode;
impl<'r> Pipeline<'r> {
    /// Fixed reduction order and one shared scratch buffer per device.
    /// Pass a valid token to capture one decode graph per slot and device.
    pub fn load(
        db: &Checkpoint,
        ranks: &'r [Rank],
        max_chunk: usize,
        slots: usize,
        graph_seed: Option<u32>,
    ) -> Result<Self> {
        Self::load_split(
            db,
            ranks,
            max_chunk,
            slots,
            graph_seed,
            &LayerSplit::even(ranks.len())?,
        )
    }

    /// Override the contiguous partition to compensate for unequal stage
    /// times, for instance when the last stage also projects a large vocab.
    pub fn load_split(
        db: &Checkpoint,
        ranks: &'r [Rank],
        max_chunk: usize,
        slots: usize,
        graph_seed: Option<u32>,
        split: &LayerSplit,
    ) -> Result<Self> {
        if ranks.len() < 2 || !(1..=crate::qwen4::rows::MAX_SLOTS).contains(&slots) {
            candle_core::bail!("pipeline requires at least two ranks and 1..=32 slots")
        }
        let (layout, stages) =
            load_stages(db, ranks, max_chunk, ReductionOrder::Fixed, slots, split)?;
        let links = ranks
            .windows(2)
            .map(|r| link::Link::new(&r[0], &r[1], max_chunk))
            .collect::<Result<_>>()?;
        let lanes = (0..slots)
            .map(|_| Lane::new(ranks))
            .collect::<Result<_>>()?;
        let engine = NEXT_ID
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .map_err(|_| Error::Msg("pipeline id exhausted".into()))?;
        let mut p = Self {
            stages,
            links,
            lanes,
            layout,
            max_chunk,
            engine,
            generation: 0,
            poisoned: false,
        };
        if let Some(seed) = graph_seed {
            let t = p.submit(0, &[seed])?;
            p.wait(t)?;
            p.reset(0)?;
            for stage in &mut p.stages {
                stage.enter()?;
                stage.rank.synchronize()?;
                for slot in 0..slots {
                    let graph = stage.rank.capture(|| stage.submit(1, true, slot))?;
                    stage.graphs.push(graph);
                }
            }
        }
        Ok(p)
    }
    pub fn slots(&self) -> usize {
        self.lanes.len()
    }
    pub fn graphs(&self) -> usize {
        self.stages.iter().map(|s| s.graphs.len()).sum()
    }

    fn lane(&self, slot: usize) -> Result<&Lane> {
        if self.poisoned || slot >= self.slots() {
            candle_core::bail!("invalid pipeline or slot")
        }
        Ok(&self.lanes[slot])
    }
    fn idle(&self, slot: usize) -> Result<Prefix> {
        let l = self.lane(slot)?;
        if l.pending.is_some() {
            candle_core::bail!("slot {slot} has work in flight")
        }
        Ok(l.prefix)
    }
    fn pending(&self, t: Ticket) -> Result<&Lane> {
        let l = self.lane(t.slot)?;
        if !matches!(l.pending,Some((current,_)) if current==t) {
            candle_core::bail!("stale pipeline receipt")
        }
        Ok(l)
    }
    pub fn position(&self, slot: usize) -> Result<usize> {
        Ok(self.lane(slot)?.prefix.cursor)
    }

    /// Append prefill or one decode token. Call wait or cancel exactly
    /// once before submitting more input to this slot.
    pub fn submit(&mut self, slot: usize, ids: &[u32]) -> Result<Ticket> {
        self.submit_chunked(slot, ids, self.max_chunk)
    }

    /// Limit only this submission's chunk width. The allocated buffers,
    /// slot offsets and graph inventory do not change.
    pub fn submit_chunked(&mut self, slot: usize, ids: &[u32], limit: usize) -> Result<Ticket> {
        let prefix = self.idle(slot)?;
        if !(1..=self.max_chunk).contains(&limit) {
            candle_core::bail!("invalid chunk limit")
        }
        if ids.is_empty() || ids.len() > MAX_CONTEXT - prefix.cursor {
            candle_core::bail!("invalid pipeline input")
        }
        let lane = &mut self.lanes[slot];
        let mut history = prefix.history;
        let features = lane.input.prepare(ids)?;
        for (part, bytes) in ids
            .chunks(limit)
            .zip(features.chunks_mut(INPUT_BYTES * limit))
        {
            history = self.layout.lookup(history, part, bytes)?;
        }
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| Error::Msg("ticket space exhausted".into()))?;
        let mut ticket = Ticket {
            engine: self.engine,
            slot,
            generation: self.generation,
            dispatched: Dispatch::default(),
        };
        self.poisoned = true;
        for (i, part) in ids.chunks(limit).enumerate() {
            let offset = i * limit;
            let count = enqueue(
                &mut self.stages,
                &mut self.links,
                Chunk {
                    ids: part,
                    features: &[],
                    staged: Some(&lane.input),
                    cursor: prefix.cursor,
                    start: prefix.cursor + offset,
                    slot,
                    output: offset + part.len() == ids.len(),
                },
            )?;
            ticket.dispatched.graph += count.graph;
            ticket.dispatched.eager += count.eager;
        }
        lane.record(&self.stages)?;
        lane.pending = Some((
            ticket,
            Prefix {
                history,
                cursor: prefix.cursor + ids.len(),
            },
        ));
        self.poisoned = false;
        Ok(ticket)
    }
    /// Check all producer events. CUDA errors poison the entire replica.
    pub fn ready(&mut self, t: Ticket) -> Result<bool> {
        self.pending(t)?;
        self.poisoned = true;
        let mut ready = true;
        for e in &self.lanes[t.slot].complete {
            ready &= e.try_is_complete().map_err(Error::wrap)?;
        }
        self.poisoned = false;
        Ok(ready)
    }
    pub fn wait(&mut self, t: Ticket) -> Result<Greedy> {
        self.pending(t)?;
        self.poisoned = true;
        let lane = &mut self.lanes[t.slot];
        lane.drain()?;
        let out = choice(
            lane.output.as_slice().map_err(Error::wrap)?,
            self.layout.vocabulary(),
        )?;
        lane.prefix = lane.pending.take().unwrap().1;
        self.poisoned = false;
        Ok(out)
    }
    /// Discard the reply only after all work using its slot has drained.
    pub fn cancel(&mut self, t: Ticket) -> Result<()> {
        self.pending(t)?;
        self.poisoned = true;
        let lane = &mut self.lanes[t.slot];
        lane.drain()?;
        lane.pending = None;
        self.poisoned = false;
        self.reset(t.slot)
    }
    /// Clear recurrent history in stream order. There is no global barrier.
    pub fn reset(&mut self, slot: usize) -> Result<()> {
        self.idle(slot)?;
        self.poisoned = true;
        for s in &mut self.stages {
            s.enter()?;
            for layer in &mut s.layers {
                layer.reset(s.rank, slot)?;
            }
        }
        self.lanes[slot].prefix = Prefix::default();
        self.poisoned = false;
        Ok(())
    }
    #[cfg(feature = "snapshots")]
    pub fn enable_logit_copies(&mut self) -> Result<()> {
        for i in 0..self.slots() {
            self.idle(i)?;
        }
        for lane in &mut self.lanes {
            lane.logits = Some(uploads::pin(
                self.stages.last().unwrap().rank,
                self.layout.vocabulary(),
            )?);
        }
        Ok(())
    }
    #[cfg(feature = "snapshots")]
    pub fn wait_with_logits(&mut self, t: Ticket) -> Result<(Greedy, Vec<f32>)> {
        if self.pending(t)?.logits.is_none() {
            candle_core::bail!("enable logit copies before submitting a step")
        }
        let choice = self.wait(t)?;
        let vec = self.lanes[t.slot]
            .logits
            .as_ref()
            .unwrap()
            .as_slice()
            .map_err(Error::wrap)?
            .to_vec();
        Ok((choice, vec))
    }
}
