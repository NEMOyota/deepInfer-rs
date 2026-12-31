use super::*;

#[derive(Default)]
struct Alias(Option<Completion>);
impl Backend for Alias {
    fn is_eos(&self, expected: Token, sampled: Token) -> bool {
        expected == sampled || (expected == 17 && sampled == 18)
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            mixed: false,
            paged_storage: true,
            direct_paged_attention: false,
            max_inflight: 1,
        }
    }
    fn submit(&mut self, plan: &BatchPlan, _now: Tick) -> SubmitOutcome {
        assert!(self.0.is_none());
        let item = &plan.items[0];
        assert!(item.sample);
        self.0 = Some(Completion {
            job: plan.job,
            result: Ok(vec![ItemCompletion {
                id: item.id,
                token: Some(18),
            }]),
        });
        SubmitOutcome::Accepted
    }
    fn poll(&mut self, _now: Tick) -> Vec<Completion> {
        self.0.take().into_iter().collect()
    }
}
#[test]
fn honor_eos_alias_only_for_opted_in_requests() {
    for eos in [Some(17), Some(11), None, Some(18)] {
        let mut engine = Engine::new(Alias::default());
        engine
            .enqueue(
                Request {
                    id: 1,
                    prompt: vec![1],
                    max_new_tokens: 2,
                    eos,
                    deadline: None,
                },
                0,
            )
            .unwrap();
        for t in 1..=4 {
            engine.step(t);
        }
        let stop = matches!(eos, Some(17 | 18));
        let want = if stop {
            FinishReason::Eos
        } else {
            FinishReason::Length
        };
        assert_eq!(
            engine.sequence(1).unwrap().state,
            RequestState::Terminal(want)
        );
        assert_eq!(engine.sequence(1).unwrap().stop_token(), stop.then_some(18));
        assert_eq!(
            engine.drain_output(1),
            if stop { vec![] } else { vec![18, 18] }
        );
    }
}
