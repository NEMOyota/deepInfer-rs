//! Host cost of admitting a burst after all replicas have served the common prefix.
mod common;
use common::Ack;
use infer_core::*;
use std::time::Instant;
fn main() {
    println!("tokens,requests,replicas,repeat,admission_ns");
    for n in [0, 1024, 8192] {
        for count in [16, 64, 128] {
            let limits = Limits {
                pages: 4096,
                page_size: 16,
                prefix_pages: n / 16,
                work_tokens: 512,
                chunk: 512,
                queue: 128,
                active: 128,
                events: 32,
                ..Limits::default()
            };
            let seed = vec![7; n];
            for repeat in 0..5 {
                let backends = (0..4).map(|_| Ack::default()).collect();
                let mut p = ReplicaSet::new(backends, limits.clone(), Routing::RoundRobin).unwrap();
                if n > 0 {
                    for id in 0..4 {
                        p.enqueue(
                            Request {
                                id,
                                prompt: seed.clone(),
                                max_new_tokens: 1,
                                eos: None,
                                deadline: None,
                            },
                            0,
                        )
                        .unwrap();
                    }
                    for t in 0..=n / 512 {
                        p.step(t as u64)
                    }
                    for id in 0..4 {
                        p.take_terminal(id).unwrap();
                    }
                }
                p.set_routing(Routing::Prefix { max_skew: 2 }).unwrap();
                let requests: Vec<_> = (0..count)
                    .map(|id| {
                        let mut prompt = seed.clone();
                        prompt.extend([id as u32; 32]);
                        Request {
                            id,
                            prompt,
                            max_new_tokens: 16,
                            eos: None,
                            deadline: None,
                        }
                    })
                    .collect();
                let start = Instant::now();
                for req in requests {
                    let expected = req.id as usize % 4;
                    let a = p.enqueue(req, 100).unwrap();
                    assert_eq!((a.replica, a.cached_tokens), (expected, n));
                }
                let ns = start.elapsed().as_nanos();
                println!("{n},{count},4,{repeat},{ns}");
            }
        }
    }
}
