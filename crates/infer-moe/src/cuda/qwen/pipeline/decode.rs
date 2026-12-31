//! A joint forward has one independent receipt per sequence. Host reads
//! and cancellations can arrive in an arbitrary order.
use super::*;
use crate::qwen4::rows::{DecodeRows, MAX_SLOTS, check_buckets};

impl Pipeline<'_> {
    /// Opt in on an idle, empty pipeline. Only the requested widths use
    /// graphs. All other valid groups run with exactly their actual width.
    pub fn enable_decode_groups(
        &mut self,
        width: usize,
        capture: &[usize],
        seed: u32,
    ) -> Result<()> {
        check_buckets(width, self.max_chunk.min(self.slots()), capture)?;
        if self.group_capacity() != 0 {
            candle_core::bail!("grouped decode already configured")
        }
        for slot in 0..self.slots() {
            if self.idle(slot)?.cursor != 0 {
                candle_core::bail!("enable grouped decode before accepting prompts")
            }
        }
        // Validate the seed before reserving buffers for the warmup.
        if !capture.is_empty() {
            self.layout
                .lookup(History::default(), &[seed], &mut [0; INPUT_BYTES])?;
        }
        self.poisoned = true;
        for stage in &mut self.stages {
            stage.allocate_group(width, self.layout.vocabulary())?;
            stage.rank.synchronize()?;
        }
        self.poisoned = false;
        for &m in capture {
            let rows: Vec<_> = (0..m).map(|slot| (slot, seed)).collect();
            let tickets = self.submit_decode_group(&rows)?;
            for t in tickets {
                self.wait(t)?;
                self.reset(t.slot)?;
            }
            self.poisoned = true;
            for stage in &mut self.stages {
                stage.capture_group(m)?;
            }
            self.poisoned = false;
        }
        Ok(())
    }

    pub fn group_capacity(&self) -> usize {
        self.stages[0].capacity()
    }
    pub fn group_graphs(&self) -> usize {
        self.stages.iter().map(|stage| stage.group_graphs()).sum()
    }

    /// Submit one token per distinct idle slot. The returned tickets are in
    /// input order. As in submit(), retire each ticket via wait or cancel.
    /// A malformed group leaves every sequence and in-flight ticket intact.
    pub fn submit_decode_group(&mut self, tokens: &[(usize, u32)]) -> Result<Vec<Ticket>> {
        let plan = DecodeRows::plan(tokens, self.group_capacity(), |s| Ok(self.idle(s)?.cursor))?;
        let m = tokens.len();
        let generation = self
            .generation
            .checked_add(1)
            .ok_or_else(|| Error::Msg("ticket space exhausted".into()))?;

        // The first lane owns all pinned input for this launch. Every rank
        // records its completion after consuming the entire map and inputs.
        let first = tokens[0].0;
        let mut prefixes = [Prefix::default(); MAX_SLOTS];
        for (next, &(slot, _)) in prefixes.iter_mut().zip(tokens) {
            *next = self.lanes[slot].prefix;
        }
        let input = &mut self.lanes[first].input;
        let bytes = input.prepare_group(&plan)?;
        for ((next, id), dst) in prefixes
            .iter_mut()
            .zip(plan.ids())
            .zip(bytes.as_chunks_mut::<INPUT_BYTES>().0)
        {
            next.history = self
                .layout
                .lookup(next.history, std::slice::from_ref(id), dst)?;
            next.cursor += 1;
        }

        let mut issued = Dispatch::default();
        let mut tickets = Vec::with_capacity(m);
        self.poisoned = true;
        for i in 0..self.stages.len() {
            let (prev, rest) = self.stages.split_at_mut(i);
            let stage = &mut rest[0];
            input.enqueue_group(stage, m)?;
            if let Some(src) = prev.last() {
                self.links[i - 1].copy(&src.scratch.hidden, &mut stage.scratch.hidden, m)?;
            }
            if stage.forward_group(m)? {
                issued.graph += 1
            } else {
                issued.eager += 1
            }
        }
        let last = self.stages.last().unwrap();
        last.enter()?;
        for (i, &(slot, _)) in tokens.iter().enumerate() {
            let (best, logits) = last.group_readout(i);
            let lane = &mut self.lanes[slot];
            lane.record_row(&self.stages, best, logits)?;
            let t = Ticket {
                engine: self.engine,
                slot,
                generation,
                dispatched: std::mem::take(&mut issued),
            };
            lane.pending = Some((t, prefixes[i]));
            tickets.push(t);
        }
        self.generation = generation;
        self.poisoned = false;
        Ok(tickets)
    }
}
