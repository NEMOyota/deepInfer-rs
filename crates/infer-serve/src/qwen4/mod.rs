//! Each process owns the whole pipeline for one replica. Each active
//! sequence has one full-context page and a GPU state slot there. No
//! prefix sharing: the attention KV alone cannot restore the recurrent state.
mod peer;
mod wire;
#[cfg(feature = "qwen4")]
mod worker;
#[cfg(feature = "qwen4")]
pub use worker::worker_main;
#[cfg(test)]
mod tests;

use crate::lane::{Broker, Monitor, Options, Supervisor};
use infer_candle::ReplayStats;
use infer_core::{
    Backend, BatchPlan, Capabilities, Completion, Limits, ReplicaSet, Routing, SubmitOutcome, Tick,
    Token,
};
use infer_moe::{
    checkpoint::Checkpoint,
    qwen4::{ChunkCost, LayerSplit, MAX_CHUNK, MAX_CONTEXT},
    tokenizer::TextCodec,
};
use peer::Peer;
use serde::Deserialize;
use std::{
    collections::BTreeSet,
    path::PathBuf,
    process::Command,
    sync::{Arc, mpsc},
    time::Duration,
};
use wire::{Start, Step};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub model: String,
    pub shards: Vec<PathBuf>,
    pub devices: Vec<usize>,
    pub layers: Vec<usize>,
    pub slots_per_replica: usize,
    pub chunk: usize,
    pub admission_chunk: Option<usize>,
    pub setup_rows: Option<usize>,
    pub graphs: bool,
    pub port: Option<u16>,
    pub watchdog_seconds: Option<u64>,
    pub request_timeout_seconds: Option<u64>,
}

impl Settings {
    fn validate(&self) -> Result<()> {
        let unique: BTreeSet<_> = self.devices.iter().collect();
        if self.model.trim().is_empty()
            || self.shards.len() != 2
            || self.devices.is_empty()
            || self.devices.len() != unique.len()
            || self.layers.len() < 2
            || !self.devices.len().is_multiple_of(self.layers.len())
            || !(1..=MAX_CHUNK).contains(&self.chunk)
            || !(1..=32).contains(&self.slots_per_replica)
            || !(1..=MAX_CONTEXT).contains(&self.admission_chunk.unwrap_or(MAX_CONTEXT))
            || !(1..=300).contains(&self.watchdog_seconds.unwrap_or(30))
            || !(1..=3600).contains(&self.request_timeout_seconds.unwrap_or(120))
        {
            return Err("invalid model, device, slot, chunk or deadline settings".into());
        }
        LayerSplit::from_counts(&self.layers)?;
        if let Some(rows) = self.setup_rows {
            ChunkCost::from_rows(rows)?;
        }
        Ok(())
    }
    fn workers(&self, seed: u32) -> impl Iterator<Item = Start> + '_ {
        self.devices
            .chunks_exact(self.layers.len())
            .map(move |gpus| Start {
                shards: self.shards.clone(),
                devices: gpus.to_vec(),
                layers: self.layers.clone(),
                slots: self.slots_per_replica,
                chunk: self.chunk,
                graphs: self.graphs,
                seed,
                setup_rows: self.setup_rows,
            })
    }

    /// Call from the binary that handles --pipeline-worker on its own stdin.
    pub fn start(&self) -> Result<(axum::Router, Supervisor)> {
        self.validate()?;
        let codec = Arc::new(TextCodec::from_gguf(&Checkpoint::open(&self.shards)?)?);
        let seed = codec.user_turn("")?[0];
        let watchdog = Duration::from_secs(self.watchdog_seconds.unwrap_or(30));
        let exe = std::env::current_exe()?;
        // Load disjoint pipeline replicas concurrently. A partial launch
        // drops the successful peers too before returning an error.
        let mut copies = std::thread::scope(|scope| -> Result<Vec<_>> {
            let launches = self
                .workers(seed)
                .map(|init| {
                    let codec = codec.clone();
                    let mut child = Command::new(&exe);
                    child.arg("--pipeline-worker");
                    std::thread::Builder::new().spawn_scoped(scope, move || -> Result<_> {
                        let lanes = Peer::launch(child, &init, watchdog, Some(codec))?;
                        eprintln!(
                            "pipeline ready pid={} devices={:?} layers={:?} slots={} graphs={}",
                            lanes[0].peer.pid, init.devices, init.layers, init.slots, init.graphs
                        );
                        Ok(lanes.into_iter())
                    })
                })
                .collect::<std::io::Result<Vec<_>>>()?;
            launches
                .into_iter()
                .map(|h| h.join().map_err(|_| "pipeline loader panicked")?)
                .collect()
        })?;
        // Rotate across physical replicas before using another slot on a
        // busy pipeline. One engine per slot lets replies retire independently.
        let mut lanes = Vec::new();
        for _ in 0..self.slots_per_replica {
            for copy in &mut copies {
                lanes.push(copy.next().unwrap());
            }
        }
        let limits = Limits {
            pages: 1,
            page_size: MAX_CONTEXT,
            active: 1,
            work_tokens: MAX_CONTEXT,
            chunk: self.admission_chunk.unwrap_or(MAX_CONTEXT),
            namespace: self.model.clone(),
            ..Default::default()
        };
        let pool = ReplicaSet::new(lanes, limits, Routing::LeastWork)?;
        let (broker, owner) = Broker::start_monitored(
            pool,
            Options {
                watchdog: watchdog + Duration::from_secs(10),
                deadline: Duration::from_secs(self.request_timeout_seconds.unwrap_or(120)),
                ..Default::default()
            },
            Monitor {
                attach: Some(Lane::attach),
                counters: |l| l.stats,
            },
        )?;
        Ok((
            crate::qwen4_router(broker, self.model.clone(), codec),
            owner,
        ))
    }
}

struct Ack {
    completion: Completion,
    graphs: u64,
    eager: u64,
}
struct Lane {
    peer: Arc<Peer>,
    codec: Option<Arc<TextCodec>>,
    slot: usize,
    flight: Option<u64>,
    done: mpsc::Receiver<Ack>,
    stats: ReplayStats,
}
impl Lane {
    fn attach(&self) -> std::result::Result<(), &'static str> {
        self.peer.attach()
    }
}
impl Backend for Lane {
    fn healthy(&self) -> bool {
        self.peer.online()
    }
    fn is_eos(&self, expected: Token, sampled: Token) -> bool {
        // Match qwen4_chat: any non-text control ends a text-only turn.
        // Clients asking for IDs also see which control terminated it.
        expected == sampled
            || self
                .codec
                .as_ref()
                .is_some_and(|c| expected == c.eos() && !c.is_text(sampled))
    }
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            mixed: false,
            paged_storage: true,
            direct_paged_attention: false,
            max_inflight: 1,
        }
    }
    fn submit(&mut self, plan: &BatchPlan, _: Tick) -> SubmitOutcome {
        let [item] = plan.items.as_slice() else {
            return SubmitOutcome::Rejected("one sequence per pipeline slot".into());
        };
        let [page] = item.pages.as_slice() else {
            return SubmitOutcome::Rejected("expected one state page".into());
        };
        if self.flight.is_some()
            || !self.healthy()
            || page.slot != 0
            || plan.page_size != MAX_CONTEXT
            || item.tokens.is_empty()
            || item.start >= MAX_CONTEXT
            || item.tokens.len() > MAX_CONTEXT - item.start
            || self
                .codec
                .as_ref()
                .is_some_and(|c| item.tokens.iter().any(|&id| !c.accepts_input(id)))
        {
            return SubmitOutcome::Rejected("pipeline unavailable or invalid state page".into());
        }
        let step = Step {
            slot: self.slot,
            job: plan.job,
            id: item.id,
            generation: page.generation,
            start: item.start,
            tokens: item.tokens.clone(),
            sample: item.sample,
        };
        if self.peer.submit(step).is_err() {
            return SubmitOutcome::Rejected("pipeline mailbox closed".into());
        }
        self.flight = Some(plan.job);
        SubmitOutcome::Accepted
    }
    fn poll(&mut self, _: Tick) -> Vec<Completion> {
        let Some(job) = self.flight else {
            return vec![];
        };
        let ack = match self.done.try_recv() {
            Ok(r) => r,
            Err(_) if self.peer.drained() => {
                self.flight = None;
                return vec![Completion {
                    job,
                    result: Err("pipeline lost, worker reaped".into()),
                }];
            }
            Err(_) => return vec![],
        };
        self.flight = None;
        self.stats.launches += ack.graphs;
        self.stats.eager += ack.eager;
        vec![ack.completion]
    }
}
