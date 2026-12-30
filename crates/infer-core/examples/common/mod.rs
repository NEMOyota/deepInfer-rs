use infer_core::*;
#[derive(Default)]
pub struct Ack(Option<Completion>);
impl Backend for Ack {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            mixed: true,
            paged_storage: true,
            direct_paged_attention: false,
            max_inflight: 1,
        }
    }
    fn submit(&mut self, p: &BatchPlan, _: Tick) -> SubmitOutcome {
        assert!(self.0.is_none());
        self.0 = Some(Completion {
            job: p.job,
            result: Ok(p
                .items
                .iter()
                .map(|i| ItemCompletion {
                    id: i.id,
                    token: i.sample.then_some(1),
                })
                .collect()),
        });
        SubmitOutcome::Accepted
    }
    fn poll(&mut self, _: Tick) -> Vec<Completion> {
        self.0.take().into_iter().collect()
    }
}
