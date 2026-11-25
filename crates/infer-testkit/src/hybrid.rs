use crate::{Fault, Simulator};
use infer_core::*;
use infer_hybrid::{Config, Coordinator, Dispatch, Mode, Stats, Work};
use std::collections::VecDeque;

struct Running {
    plan: BatchPlan,
    fault: Option<Fault>,
}
/// Logical device adapter for the coordinator. All lanes acknowledge individual operations.
pub struct HybridSimulator {
    sim: Simulator,
    coordinator: Coordinator,
    pub mode: Mode,
    rate: usize,
    running: Option<Running>,
    device: Vec<(Tick, Dispatch)>,
    trace: VecDeque<(Tick, Dispatch, bool)>,
    pub dropped_ops: u64,
}
impl HybridSimulator {
    pub fn new(sim: Simulator, config: Config, rate: usize) -> Result<Self, String> {
        if rate == 0 {
            return Err("simulation transfer rate must be positive".into());
        }
        Ok(Self {
            sim,
            mode: config.mode,
            coordinator: Coordinator::new(config)?,
            rate,
            running: None,
            device: Vec::new(),
            trace: VecDeque::new(),
            dropped_ops: 0,
        })
    }
    pub fn stats(&self) -> &Stats {
        &self.coordinator.stats
    }
    fn record(&mut self, t: Tick, op: Dispatch, ack: bool) {
        if self.trace.len() == 1024 {
            self.trace.pop_front();
            self.dropped_ops += 1
        }
        self.trace.push_back((t, op, ack))
    }
    fn launch(&mut self, now: Tick) {
        for op in self.coordinator.dispatch() {
            let duration = if op.kind.copy() {
                op.bytes.div_ceil(self.rate) as Tick
            } else {
                2
            };
            self.device.push((now.saturating_add(duration), op));
            self.record(now, op, false)
        }
    }
}
impl TraceSource for HybridSimulator {
    type Entry = (Tick, Dispatch, bool);
    fn drain_trace(&mut self) -> impl Iterator<Item = Self::Entry> {
        self.trace.drain(..)
    }
}
impl Backend for HybridSimulator {
    fn capabilities(&self) -> Capabilities {
        self.sim.capabilities()
    }
    fn submit(&mut self, p: &BatchPlan, now: Tick) -> SubmitOutcome {
        if self.running.is_some() {
            return SubmitOutcome::Rejected("busy".into());
        }
        if let Err(e) = self.sim.validate(p) {
            return SubmitOutcome::Rejected(e);
        }
        let fault = self.sim.faults.remove(&p.job);
        if matches!(fault, Some(Fault::Reject)) {
            return SubmitOutcome::Rejected("injected refusal".into());
        }
        // A fixed synthetic router exercises both hot and cold experts; logits are supplied by the KV oracle.
        let work = p
            .items
            .iter()
            .flat_map(|i| {
                [0, (i.id.wrapping_add(i.start as u64) % 5) + 1].map(|expert| Work {
                    expert,
                    phase: i.phase,
                    weight_bytes: 1 << 20,
                    activation_bytes: 4096 * i.tokens.len(),
                    result_bytes: 4096 * i.tokens.len(),
                })
            })
            .collect();
        if let Err(e) = self.coordinator.start(p.job, work) {
            return SubmitOutcome::Rejected(e);
        }
        self.running = Some(Running {
            plan: p.clone(),
            fault,
        });
        self.launch(now);
        if matches!(fault, Some(Fault::Unknown | Fault::LostAck)) {
            SubmitOutcome::Unknown
        } else {
            SubmitOutcome::Accepted
        }
    }
    fn poll(&mut self, now: Tick) -> Vec<Completion> {
        let mut ready = self.sim.poll(now);
        let (done, pending) = self
            .device
            .drain(..)
            .partition::<Vec<_>, _>(|(t, _)| *t <= now);
        self.device = pending;
        for (_, op) in done {
            self.record(now, op, true);
            self.coordinator.acknowledge(op.op, Ok(()))
        }
        self.launch(now);
        if let Some((job, status)) = self.coordinator.take_result() {
            let Running { plan, fault } = self.running.take().unwrap();
            let mut result = status.and_then(|_| self.sim.execute(&plan, fault));
            if matches!(fault, Some(Fault::BadShape)) {
                result = Ok(vec![])
            }
            let completion = Completion { job, result };
            if matches!(fault, Some(Fault::Duplicate)) {
                self.sim
                    .pending
                    .push((now.saturating_add(1), completion.clone()))
            }
            if !matches!(fault, Some(Fault::LostAck)) {
                ready.push(completion)
            }
        }
        ready
    }
}
