//! Local tensor parallelism. One child owns each device and its entire CUDA
//! context. A failed rank is fenced by reaping the whole group before the
//! engine sees a terminal error. A live group's page leases span all ranks.
mod rank;
mod wire;
pub use rank::rank_main;

use crate::{Kernels, ReplayStats, shard::Layout};
use candle_core::{Device, Tensor};
use infer_core::{
    Backend, BatchPlan, Capabilities, Completion, ItemCompletion, SubmitOutcome, Tick,
};
use std::{
    collections::BTreeSet,
    error::Error,
    io::{Read, Write},
    os::{fd::OwnedFd, unix::net::UnixStream},
    path::{Path, PathBuf},
    process::{Child, Command, Stdio},
    sync::{Arc, OnceLock, mpsc},
    thread,
    time::{Duration, Instant},
};
use wire::{Init, Response};

#[cfg(all(test, target_os = "linux"))]
mod tests;

/// Only partial sums from the row-parallel output and down projections
/// use this precision. Input weights, KV storage and score projection do not change.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Reduction {
    #[default]
    F16,
    /// An explicit accuracy control that doubles the NCCL payload.
    F32,
}

#[derive(Clone, Debug)]
pub struct GroupConfig {
    pub worker: PathBuf,
    pub checkpoint: PathBuf,
    pub devices: Vec<usize>,
    pub pages: usize,
    pub page_size: usize,
    pub kernels: Kernels,
    pub projection: crate::Projection,
    pub reduction: Reduction,
    pub graphs: Vec<usize>,
    /// Opt in to expensive full-vocabulary transfers for numerical validation.
    pub collect_logits: bool,
    pub timeout: Duration,
}

struct Peer {
    child: Child,
    command: UnixStream,
}
impl Drop for Peer {
    fn drop(&mut self) {
        if !matches!(self.child.try_wait(), Ok(Some(_))) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

struct Message {
    rank: usize,
    reply: Response,
    logits: Option<Vec<f32>>,
}

#[derive(Clone)]
struct Mailbox {
    tx: mpsc::Sender<Message>,
    notify: Arc<OnceLock<thread::Thread>>,
}
impl Mailbox {
    fn send(&self, msg: Message) -> Result<(), ()> {
        self.tx.send(msg).map_err(|_| ())?;
        // Publish first. The park token covers a receipt racing the owner's
        // transition from its last empty poll to thread::park_timeout.
        if let Some(owner) = self.notify.get() {
            owner.unpark();
        }
        Ok(())
    }
}

fn read_replies(
    mut socket: UnixStream,
    rank: usize,
    sender: &Mailbox,
) -> Result<(), Box<dyn Error>> {
    let mut vocab = 0;
    while let Some(reply) = wire::read_frame::<Response>(&mut socket)? {
        let mut logits = None;
        match &reply {
            Response::Ready { vocab: v, .. } => vocab = *v,
            Response::Done { logit_rows, .. } if *logit_rows > 0 => {
                let mut data = vec![0; wire::logit_bytes(*logit_rows, vocab)?];
                socket.read_exact(&mut data)?;
                logits = Some(
                    data.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|chunk| f32::from_le_bytes(*chunk))
                        .collect(),
                );
            }
            _ => (),
        }
        let terminal = matches!(reply, Response::Error(_));
        if sender
            .send(Message {
                rank,
                reply,
                logits,
            })
            .is_err()
            || terminal
        {
            return Ok(());
        }
    }
    Err("worker closed the reply socket".into())
}

impl Peer {
    fn launch(worker: &Path, init: Init, sender: Mailbox) -> Result<Self, Box<dyn Error>> {
        let (mut cmd, child_end) = UnixStream::pair()?;
        cmd.set_write_timeout(Some(Duration::from_secs(5)))?;
        cmd.write_all(&wire::encode(&init)?)?;
        let child = Command::new(worker)
            .stdin(Stdio::from(OwnedFd::from(child_end)))
            .spawn()?;
        let rank = init.rank;
        let peer = Self {
            child,
            command: cmd,
        };
        let rx = peer.command.try_clone()?;
        thread::Builder::new()
            .name(format!("receipt-{rank}"))
            .spawn(move || {
                if let Err(error) = read_replies(rx, rank, &sender) {
                    let _ = sender.send(Message {
                        rank,
                        reply: Response::Error(error.to_string()),
                        logits: None,
                    });
                }
            })?;
        Ok(peer)
    }
}

struct InFlight {
    job: u64,
    sample_ids: Vec<(u64, bool)>,
    since: Instant,
    seen: Vec<bool>,
    outcome: Option<(Vec<u32>, ReplayStats)>,
}

pub struct GroupBackend {
    peers: Vec<Peer>,
    replies: mpsc::Receiver<Message>,
    notify: Arc<OnceLock<thread::Thread>>,
    active: Option<InFlight>,
    eos: Option<u32>,
    vocab: usize,
    context: usize,
    timeout: Duration,
    diagnostics: bool,
    logits: Option<Tensor>,
    stats: ReplayStats,
    failed: Option<String>,
    unfenced: bool,
    reaping: Option<mpsc::Receiver<Result<(), String>>>,
}

impl GroupBackend {
    pub fn load(cfg: GroupConfig) -> Result<Self, Box<dyn Error>> {
        let mut group = Self::launch(cfg)?;
        group.handshake(Instant::now())?;
        Ok(group)
    }

    /// Split an ordered device list into independent TP groups. Launch on the
    /// supervising thread, then let all ranks load weights concurrently.
    pub fn load_replicas(cfg: GroupConfig, tp: usize) -> Result<Vec<Self>, Box<dyn Error>> {
        if tp == 0
            || cfg.devices.is_empty()
            || !cfg.devices.len().is_multiple_of(tp)
            || cfg.devices.iter().collect::<BTreeSet<_>>().len() != cfg.devices.len()
        {
            return Err("replicas require distinct devices in complete groups".into());
        }
        let mut groups = Vec::new();
        for devices in cfg.devices.chunks_exact(tp) {
            groups.push(Self::launch(GroupConfig {
                devices: devices.to_vec(),
                ..cfg.clone()
            })?);
        }
        let start = Instant::now();
        for group in &mut groups {
            group.handshake(start)?;
        }
        Ok(groups)
    }

    fn launch(cfg: GroupConfig) -> Result<Self, Box<dyn Error>> {
        let world = cfg.devices.len();
        if world == 0
            || world > i32::MAX as usize
            || cfg.timeout.is_zero()
            || cfg.devices.iter().collect::<BTreeSet<_>>().len() != world
        {
            return Err("expected distinct GPU ordinals and a positive deadline".into());
        }
        let model = crate::checkpoint::config(&cfg.checkpoint)?;
        model.validate()?;
        Layout::for_rank(
            0,
            world,
            model.num_attention_heads,
            model.num_key_value_heads,
            model.intermediate_size,
        )?;
        let id = if world == 1 {
            vec![]
        } else {
            cudarc::nccl::Id::new()
                .map_err(|e| format!("NCCL bootstrap: {:?}", e.0))?
                .internal()
                .to_vec()
        };
        let (tx, replies) = mpsc::channel();
        let notify = Arc::new(OnceLock::new());
        let tx = Mailbox {
            tx,
            notify: notify.clone(),
        };
        let mut peers = Vec::with_capacity(world);
        for (rank, &device) in cfg.devices.iter().enumerate() {
            peers.push(Peer::launch(
                &cfg.worker,
                Init {
                    device,
                    rank,
                    world,
                    id: id.clone(),
                    parent: std::process::id(),
                    dir: cfg.checkpoint.clone(),
                    pages: cfg.pages,
                    page_size: cfg.page_size,
                    kernels: cfg.kernels,
                    projection: cfg.projection,
                    reduction: cfg.reduction,
                    graphs: cfg.graphs.clone(),
                    collect_logits: cfg.collect_logits,
                },
                tx.clone(),
            )?);
        }
        drop(tx);
        Ok(Self {
            peers,
            replies,
            notify,
            active: None,
            eos: model.eos_token_id,
            vocab: model.vocab_size,
            context: model.max_position_embeddings,
            timeout: cfg.timeout,
            diagnostics: cfg.collect_logits,
            logits: None,
            stats: ReplayStats::default(),
            failed: None,
            unfenced: false,
            reaping: None,
        })
    }

    fn handshake(&mut self, start: Instant) -> Result<(), Box<dyn Error>> {
        let world = self.peers.len();
        let mut ready = vec![false; world];
        for _ in 0..world {
            let budget = Duration::from_secs(180).saturating_sub(start.elapsed());
            let Message { rank, reply, .. } = self.replies.recv_timeout(budget)?;
            match reply {
                Response::Ready { eos, vocab }
                    if !ready[rank] && vocab == self.vocab && eos == self.eos =>
                {
                    ready[rank] = true
                }
                other => return Err(format!("rank {rank} startup: {other:?}").into()),
            }
        }
        Ok(())
    }

    /// Register the sole polling thread once after loading. Benchmarks
    /// that poll synchronously can omit this and incur no notifications.
    pub fn wake_on_receipt(&self) -> Result<(), &'static str> {
        self.notify
            .set(thread::current())
            .map_err(|_| "an owner is already registered")
    }
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }
    pub fn context_limit(&self) -> usize {
        self.context
    }
    pub fn eos(&self) -> Option<u32> {
        self.eos
    }
    pub fn last_logits(&self) -> Option<&Tensor> {
        self.logits.as_ref()
    }
    pub fn replay_stats(&self) -> ReplayStats {
        self.stats
    }
    pub fn fence_error(&self) -> Option<&str> {
        self.failed.as_deref().filter(|_| self.unfenced)
    }
    pub fn failure(&self) -> Option<&str> {
        self.failed.as_deref()
    }
    pub fn worker_ids(&self) -> Vec<u32> {
        self.peers.iter().map(|p| p.child.id()).collect()
    }

    fn fence(&mut self, why: String) {
        self.failed = Some(why);
        // Signal everyone before waiting for anyone. Another rank could be
        // blocked in the collective whose peer just died.
        for p in &mut self.peers {
            let _ = p.child.kill();
        }
        // Waiting for CUDA teardown can take hundreds of milliseconds.
        // Quarantine this replica immediately while the owner keeps polling
        // healthy groups. The error receipt still needs a completed fence.
        let mut peers = std::mem::take(&mut self.peers);
        let (done, rx) = mpsc::sync_channel(1);
        let notify = self.notify.clone();
        match thread::Builder::new()
            .name("tp-reaper".into())
            .spawn(move || {
                let mut status = Ok(());
                for p in &mut peers {
                    if let Err(e) = p.child.wait() {
                        status = Err(format!("wait failed: {e}"));
                    }
                }
                drop(peers);
                let _ = done.send(status);
                if let Some(t) = notify.get() {
                    t.unpark();
                }
            }) {
            Ok(_) => self.reaping = Some(rx),
            Err(e) => self.fail_fence(format!("reaper unavailable: {e}")),
        }
    }

    fn fail_fence(&mut self, reason: String) {
        self.unfenced = true;
        if let Some(why) = &mut self.failed {
            why.push_str(&format!(", {reason}"));
        }
    }

    fn poll_fence(&mut self) -> bool {
        if let Some(rx) = &self.reaping {
            match rx.try_recv() {
                Err(mpsc::TryRecvError::Empty) => return false,
                Err(mpsc::TryRecvError::Disconnected) => self.fail_fence("lost reaper".into()),
                Ok(Err(reason)) => self.fail_fence(reason),
                Ok(Ok(())) => {}
            }
            self.reaping = None;
        }
        !self.unfenced
    }

    fn take_reply(&mut self, msg: Message) -> Result<bool, String> {
        let flight = self.active.as_mut().ok_or("spurious completion")?;
        let Message {
            rank,
            reply,
            logits,
        } = msg;
        let Response::Done {
            job,
            samples,
            replay,
            logit_rows,
        } = reply
        else {
            return Err(format!("rank {rank}: {reply:?}"));
        };
        if job != flight.job
            || flight.seen[rank]
            || flight.sample_ids.iter().filter(|(_, s)| *s).count() != samples.len()
            || samples.iter().any(|&s| s as usize >= self.vocab)
        {
            return Err(format!(
                "rank {rank} returned malformed acknowledgement for {job}"
            ));
        }
        let rows = if self.diagnostics && rank == 0 {
            samples.len()
        } else {
            0
        };
        if logit_rows != rows || logits.is_some() != (rows > 0) {
            return Err(format!("rank {rank}: invalid logit payload"));
        }
        if let Some(data) = logits {
            self.logits = Some(
                Tensor::from_vec(data, (rows, self.vocab), &Device::Cpu)
                    .map_err(|e| e.to_string())?,
            );
        }
        if let Some((other, stats)) = &flight.outcome {
            if *other != samples || *stats != replay {
                return Err(format!("rank disagreement at job {job}"));
            }
        } else {
            flight.outcome = Some((samples, replay));
        }
        flight.seen[rank] = true;
        Ok(flight.seen.iter().all(|x| *x))
    }

    fn retire(&mut self) -> Vec<Completion> {
        if self.failed.is_some() && !self.poll_fence() {
            return vec![];
        }
        let flight = self.active.take().unwrap();
        let result = match &self.failed {
            Some(why) => Err(why.clone()),
            None => {
                let (tokens, stats) = flight.outcome.unwrap();
                self.stats = stats;
                let mut ids = tokens.into_iter();
                Ok(flight
                    .sample_ids
                    .into_iter()
                    .map(|(id, sample)| ItemCompletion {
                        id,
                        token: if sample { ids.next() } else { None },
                    })
                    .collect())
            }
        };
        vec![Completion {
            job: flight.job,
            result,
        }]
    }
}

impl Backend for GroupBackend {
    fn healthy(&self) -> bool {
        self.failed.is_none()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            mixed: true,
            paged_storage: true,
            direct_paged_attention: true,
            max_inflight: 1,
        }
    }

    fn submit(&mut self, p: &BatchPlan, _: Tick) -> SubmitOutcome {
        if let Some(why) = &self.failed {
            return SubmitOutcome::Rejected(why.clone());
        }
        if self.active.is_some() || p.items.is_empty() {
            return SubmitOutcome::Rejected("empty plan or busy group".into());
        }
        let bytes = match wire::encode(p) {
            Ok(b) => b,
            Err(e) => return SubmitOutcome::Rejected(e.to_string()),
        };
        self.logits = None;
        self.active = Some(InFlight {
            job: p.job,
            since: Instant::now(),
            seen: vec![false; self.peers.len()],
            outcome: None,
            sample_ids: p.items.iter().map(|i| (i.id, i.sample)).collect(),
        });
        for (rank, peer) in self.peers.iter_mut().enumerate() {
            if let Err(e) = peer.command.write_all(&bytes) {
                self.fence(format!("rank {rank} submission: {e}"));
                return SubmitOutcome::Unknown;
            }
        }
        SubmitOutcome::Accepted
    }

    fn poll(&mut self, _: Tick) -> Vec<Completion> {
        let Some(flight) = &self.active else {
            // An idle peer may die while another replica is serving.
            if self.failed.is_some() {
                self.poll_fence();
            } else {
                match self.replies.try_recv() {
                    Ok(msg) => self.fence(format!(
                        "unexpected idle reply from rank {}: {:?}",
                        msg.rank, msg.reply
                    )),
                    Err(mpsc::TryRecvError::Disconnected) => {
                        self.fence("idle workers disconnected".into())
                    }
                    Err(mpsc::TryRecvError::Empty) => {}
                }
            }
            return vec![];
        };
        let (since, job) = (flight.since, flight.job);
        while self.failed.is_none() {
            match self.replies.try_recv() {
                Ok(msg) => match self.take_reply(msg) {
                    Ok(false) => continue,
                    Ok(true) => break,
                    Err(e) => self.fence(e),
                },
                // A slow caller may poll after the deadline even though every
                // receipt is already buffered. Drain those before declaring a stall.
                Err(mpsc::TryRecvError::Empty) if since.elapsed() >= self.timeout => {
                    self.fence(format!("timeout on job {job}"))
                }
                Err(mpsc::TryRecvError::Empty) => return vec![],
                Err(mpsc::TryRecvError::Disconnected) => self.fence("workers disconnected".into()),
            }
        }
        self.retire()
    }
}

impl Drop for GroupBackend {
    fn drop(&mut self) {
        if self.failed.is_none() && self.active.is_some() {
            self.fence("shutdown during pending execution".into());
        }
        if self.failed.is_some() {
            if let Some(rx) = self.reaping.take() {
                let _ = rx.recv();
            }
            return;
        }
        for peer in &mut self.peers {
            let _ = peer.command.write_all(&[0; 4]);
        }
        let until = Instant::now() + Duration::from_secs(5);
        while Instant::now() < until {
            if self
                .peers
                .iter_mut()
                .all(|p| matches!(p.child.try_wait(), Ok(Some(_))))
            {
                break;
            }
            // EOF from the ranks wakes the readers. Use a timeout so a stalled
            // destructor does not hold shutdown indefinitely.
            if matches!(
                self.replies.recv_timeout(Duration::from_millis(50)),
                Err(mpsc::RecvTimeoutError::Disconnected)
            ) {
                break;
            }
        }
    }
}
