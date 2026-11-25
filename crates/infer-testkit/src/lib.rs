use infer_core::*;
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug)]
pub enum Fault {
    Reject,
    Unknown,
    LostAck,
    PartialWrite,
    Duplicate,
    BadShape,
}
#[derive(Default)]
pub struct Simulator {
    pub scripts: BTreeMap<Id, Vec<Token>>,
    pub latency: Tick,
    pub faults: BTreeMap<Id, Fault>,
    // Store one current generation per physical slot, including partially written failed pages.
    memory: BTreeMap<usize, (u64, Vec<Option<Token>>)>,
    pub separate_phases: bool,
    active: Option<Id>,
    pending: Vec<(Tick, Completion)>,
}
impl Simulator {
    fn validate(&self, p: &BatchPlan) -> Result<(), String> {
        let head = p.items.first().ok_or("empty batch")?;
        if self.active.is_some() {
            return Err("backend busy".into());
        }
        if p.page_size == 0 {
            return Err("zero page size".into());
        }
        for i in &p.items {
            if self.separate_phases && i.phase != head.phase {
                return Err("mixed batch unsupported".into());
            }
            let end = i
                .start
                .checked_add(i.tokens.len())
                .ok_or("position overflow")?;
            if i.tokens.is_empty() || end.div_ceil(p.page_size) > i.pages.len() {
                return Err("invalid token span".into());
            }
        }
        Ok(())
    }
    fn execute(
        &mut self,
        p: &BatchPlan,
        fault: Option<Fault>,
    ) -> Result<Vec<ItemCompletion>, String> {
        let mut results = Vec::new();
        for i in &p.items {
            let mut digest = 0u32;
            for pos in 0..i.start + i.tokens.len() {
                let h = i.pages.get(pos / p.page_size).ok_or("missing page")?;
                let (generation, cells) = self
                    .memory
                    .entry(h.slot)
                    .or_insert_with(|| (h.generation, vec![None; p.page_size]));
                if *generation > h.generation {
                    return Err("stale generation".into());
                }
                if *generation < h.generation {
                    *generation = h.generation;
                    *cells = vec![None; p.page_size]
                }
                let cell = cells
                    .get_mut(pos % p.page_size)
                    .ok_or("incompatible page size")?;
                let value = if pos < i.start {
                    cell.ok_or("unwritten KV read")?
                } else {
                    if cell.is_some() {
                        return Err("KV overwrite".into());
                    }
                    let value = i.tokens[pos - i.start];
                    *cell = Some(value);
                    if matches!(fault, Some(Fault::PartialWrite)) {
                        return Err("injected partial KV write".into());
                    }
                    value
                };
                digest = digest.rotate_left(5).wrapping_add(value).wrapping_mul(17);
            }
            results.push(ItemCompletion {
                id: i.id,
                token: i.sample.then(|| {
                    self.scripts
                        .get(&i.id)
                        .and_then(|s| s.get(i.generated))
                        .copied()
                        .unwrap_or(digest)
                }),
            })
        }
        Ok(results)
    }
}
impl Backend for Simulator {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            mixed: !self.separate_phases,
            paged_storage: true,
            direct_paged_attention: false,
            max_inflight: 1,
        }
    }
    fn submit(&mut self, p: &BatchPlan, now: Tick) -> SubmitOutcome {
        if let Err(e) = self.validate(p) {
            return SubmitOutcome::Rejected(e);
        }
        let fault = self.faults.remove(&p.job);
        if matches!(fault, Some(Fault::Reject)) {
            return SubmitOutcome::Rejected("injected refusal".into());
        }
        self.active = Some(p.job);
        let mut result = self.execute(p, fault);
        if matches!(fault, Some(Fault::BadShape)) {
            result = Ok(vec![])
        }
        let c = Completion { job: p.job, result };
        let due = now.saturating_add(self.latency.max(1));
        if !matches!(fault, Some(Fault::LostAck)) {
            self.pending.push((due, c.clone()));
        }
        if matches!(fault, Some(Fault::Duplicate)) {
            self.pending.push((due.saturating_add(1), c))
        }
        if matches!(fault, Some(Fault::Unknown | Fault::LostAck)) {
            SubmitOutcome::Unknown
        } else {
            SubmitOutcome::Accepted
        }
    }
    fn poll(&mut self, now: Tick) -> Vec<Completion> {
        let (ready, pending) = self
            .pending
            .drain(..)
            .partition::<Vec<_>, _>(|(at, _)| *at <= now);
        if ready.iter().any(|(_, c)| Some(c.job) == self.active) {
            self.active = None
        }
        self.pending = pending;
        ready.into_iter().map(|(_, c)| c).collect()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn eos_priority_and_pending_position() {
        let mut sim = Simulator::default();
        sim.scripts.insert(1, vec![7, 9]);
        let mut e = Engine::new(sim);
        e.enqueue(
            Request {
                id: 1,
                prompt: vec![4, 5],
                max_new_tokens: 2,
                eos: Some(9),
                deadline: None,
            },
            0,
        )
        .unwrap();
        for t in 0..5 {
            e.step(t)
        }
        let s = e.sequence(1).unwrap();
        assert_eq!(s.state, RequestState::Terminal(FinishReason::Eos));
        assert_eq!(s.progress.computed, 3);
        assert_eq!(s.progress.generated, 2);
        assert_eq!(s.progress.output, 1);
        assert_eq!(
            e.drain_events()
                .iter()
                .filter(|e| matches!(e.kind, EventKind::Finished(_)))
                .count(),
            1
        );
    }
}
mod hybrid;
pub use hybrid::HybridSimulator;
