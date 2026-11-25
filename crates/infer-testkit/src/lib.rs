use infer_core::*;
use std::collections::BTreeMap;

#[derive(Default)]
pub struct Simulator {
    pub scripts: BTreeMap<Id, Vec<Token>>,
    pub latency: Tick,
    pub separate_phases: bool,
    pending: Vec<(Tick, Completion)>,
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
        let items = p
            .items
            .iter()
            .map(|i| ItemCompletion {
                id: i.id,
                token: i.sample.then(|| {
                    self.scripts
                        .get(&i.id)
                        .and_then(|s| s.get(i.generated))
                        .copied()
                        .unwrap_or(i.generated as Token + 1)
                }),
            })
            .collect();
        self.pending.push((
            now.saturating_add(self.latency.max(1)),
            Completion {
                job: p.job,
                result: Ok(items),
            },
        ));
        SubmitOutcome::Accepted
    }
    fn poll(&mut self, now: Tick) -> Vec<Completion> {
        let (ready, pending) = self
            .pending
            .drain(..)
            .partition::<Vec<_>, _>(|(at, _)| *at <= now);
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
