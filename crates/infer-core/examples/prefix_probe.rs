//! Host-only directory costs. Immediate fake acknowledgements exclude model execution.
use infer_core::*;
use std::time::Instant;

#[derive(Default)]
struct Ack(Option<Completion>);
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

fn main() {
    println!("tokens,repeat,phase,wall_ns,computed,reused,live_pages");
    for n in [1024, 4096, 8192, 16384, 32768] {
        for rep in 0..6 {
            let prompt: Vec<_> = (0..n).map(|i| (i % 4091) as u32).collect();
            let pages = n / 16 + 1;
            let mut e = Engine::with_limits(
                Ack::default(),
                Limits {
                    pages,
                    page_size: 16,
                    work_tokens: 512,
                    chunk: 512,
                    prefix_pages: n / 16,
                    ..Limits::default()
                },
            );
            for phase in ["publish", "hit", "release"] {
                let mut computed = 0;
                let mut reused = 0;
                let request = Request {
                    id: 1,
                    prompt: prompt.clone(),
                    max_new_tokens: 1,
                    eos: None,
                    deadline: None,
                };
                let start = Instant::now();
                if phase == "release" {
                    e.clear_prefix();
                    assert_eq!(e.kv().free(), pages);
                } else {
                    e.enqueue(request, 0).unwrap();
                    for step in 0..n {
                        e.step(step as u64);
                        if let Some(seq) = e.take_terminal(1) {
                            assert_eq!(seq.state, RequestState::Terminal(FinishReason::Length));
                            computed = seq.progress.scheduled;
                            reused = seq.progress.reused;
                            break;
                        }
                    }
                    assert_eq!(computed + reused, n);
                    assert_eq!(reused, if phase == "hit" { n - 16 } else { 0 });
                }
                let ns = start.elapsed().as_nanos();
                println!(
                    "{n},{rep},{phase},{ns},{computed},{reused},{}",
                    pages - e.kv().free()
                );
            }
        }
    }
}
