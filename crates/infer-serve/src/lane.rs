//! A single owner serializes admission, cancellation, device retirement and KV
//! release. Request consumers never block the owner and cannot reuse an ID.
use crate::trace::StepTrace;
use infer_candle::ReplayStats;
use infer_core::{Backend, FinishReason, Id, ReplicaSet, Request, RequestState, Token};
use std::{
    collections::BTreeMap,
    sync::{
        Arc, Mutex,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc as input,
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};
use tokio::sync::{mpsc, oneshot};

#[derive(Clone, Debug)]
pub struct Options {
    /// Extra submissions waiting for the owner. The engine also bounds queues
    /// and records on each replica. Stream channel capacity is independent.
    pub pending: usize,
    pub channel: usize,
    pub deadline: Duration,
    /// Stop reporting a healthy engine if all receipts go missing.
    pub watchdog: Duration,
    /// Write a bounded, token-free schedule trace at shutdown for diagnostics.
    pub step_trace: Option<std::path::PathBuf>,
}
impl Default for Options {
    fn default() -> Self {
        Self {
            pending: 128,
            channel: 8,
            deadline: Duration::from_secs(120),
            watchdog: Duration::from_secs(60),
            step_trace: None,
        }
    }
}

#[derive(Debug)]
pub struct End {
    pub stop_token_id: Option<Token>,
    pub reason: FinishReason,
    pub input: usize,
    pub reused: usize,
    pub generated: usize,
}
#[derive(Debug)]
pub struct Chunk {
    pub ids: Vec<Token>,
    pub end: Option<End>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Full,
    Closed,
    Invalid,
}

#[derive(Default, Clone, Debug)]
pub struct ReplicaStats {
    pub healthy: bool,
    pub submitted: u64,
    pub finished: u64,
    pub output: u64,
    pub work: u64,
    pub jobs: u64,
    pub coalesced_turns: u64,
    pub pages: usize,
    pub free: usize,
    pub leased: usize,
    pub busy: bool,
    pub graphs: ReplayStats,
}

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub replicas: Vec<ReplicaStats>,
    pub streams: usize,
    pub polls: u64,
    pub rejected: u64,
    pub aborted: u64,
    pub expired: u64,
    pub completed: u64,
    pub failed: u64,
    pub reused: u64,
}

struct Shared {
    origin: Instant,
    stopped: AtomicBool,
    stats: Mutex<Stats>,
    seq: AtomicU64,
    overflow: AtomicU64,
    opts: Options,
}

impl Shared {
    fn elapsed(&self) -> u64 {
        self.origin.elapsed().as_micros() as u64
    }
    fn stopping(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }
}

struct Submit {
    request: Request,
    tx: mpsc::Sender<Chunk>,
    accepted: oneshot::Sender<Result<usize, Error>>,
}

#[derive(Clone)]
pub struct Broker {
    shared: Arc<Shared>,
    owner: thread::Thread,
    tx: input::SyncSender<Submit>,
}

pub struct Generation {
    pub id: Id,
    pub replica: usize,
    rx: mpsc::Receiver<Chunk>,
    owner: thread::Thread,
}
impl Generation {
    pub(crate) fn poll_chunk(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Chunk>> {
        let item = self.rx.poll_recv(cx);
        if item.is_ready() {
            self.wake_if_writable();
        }
        item
    }
    pub async fn recv(&mut self) -> Option<Chunk> {
        let c = self.rx.recv().await;
        self.wake_if_writable();
        c
    }

    fn wake_if_writable(&self) {
        // There is one receiver. Only the first read after a full channel
        // can unblock the owner. A concurrent refill keeps the channel full
        // and the next read will perform the wake instead.
        if self.rx.capacity() == 1 {
            self.owner.unpark();
        }
    }
}
impl Drop for Generation {
    fn drop(&mut self) {
        if !self.rx.is_closed() {
            self.rx.close();
            self.owner.unpark();
        }
    }
}

/// Join the owner on shutdown so that worker processes get a chance to
/// finish a pending collective before their command sockets close.
pub struct Supervisor {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<Result<(), String>>>,
}
impl Supervisor {
    pub fn shutdown(mut self) -> Result<(), String> {
        self.stop()
    }
    fn stop(&mut self) -> Result<(), String> {
        if let Some(handle) = self.thread.take() {
            self.shared.stopped.store(true, Ordering::Release);
            handle.thread().unpark();
            handle.join().map_err(|_| "engine thread panicked")??;
        }
        Ok(())
    }
}
impl Drop for Supervisor {
    fn drop(&mut self) {
        let _ = self.stop();
    }
}

struct Client {
    deadline: u64,
    tx: mpsc::Sender<Chunk>,
    abandoned: bool,
}

pub type RegisterOwner<B> = fn(&B) -> Result<(), &'static str>;

/// An optional device notification path. A deadline still bounds waits
/// if a rank never manages to send its receipt.
pub struct Monitor<B> {
    pub attach: Option<RegisterOwner<B>>,
    pub counters: fn(&B) -> ReplayStats,
}
struct Owner<B> {
    monitor: Monitor<B>,
    pool: ReplicaSet<B>,
    clients: BTreeMap<Id, Client>,
    terminal: Vec<(mpsc::Sender<Chunk>, Chunk)>,
    shared: Arc<Shared>,
    input: input::Receiver<Submit>,
    stats: Stats,
    watchdogs: Vec<(u64, Instant)>,
    trace: Option<StepTrace>,
}

impl Broker {
    pub fn start<B: Backend + Send + 'static>(
        pool: ReplicaSet<B>,
        opts: Options,
    ) -> Result<(Self, Supervisor), String> {
        Self::start_monitored(
            pool,
            opts,
            Monitor {
                attach: None,
                counters: |_| ReplayStats::default(),
            },
        )
    }
    pub fn start_monitored<B: Backend + Send + 'static>(
        pool: ReplicaSet<B>,
        opts: Options,
        monitor: Monitor<B>,
    ) -> Result<(Self, Supervisor), String> {
        if opts.pending == 0
            || opts.channel == 0
            || opts.deadline.is_zero()
            || opts.watchdog.is_zero()
        {
            return Err("queue capacities and timeouts must be positive".into());
        }
        let trace = opts
            .step_trace
            .as_deref()
            .map(StepTrace::create)
            .transpose()
            .map_err(|e| format!("create engine trace: {e}"))?;
        let (tx, input) = input::sync_channel(opts.pending);
        let shared = Arc::new(Shared {
            origin: Instant::now(),
            stopped: AtomicBool::new(false),
            stats: Mutex::default(),
            seq: AtomicU64::new(1),
            overflow: AtomicU64::new(0),
            opts,
        });
        let mut owner = Owner {
            trace,
            monitor,
            watchdogs: vec![(0, Instant::now()); pool.engines().len()],
            pool,
            clients: BTreeMap::new(),
            terminal: Vec::new(),
            shared: shared.clone(),
            input,
            stats: Stats::default(),
        };
        owner.publish();
        let th = thread::Builder::new()
            .name("infer-owner".into())
            .spawn(move || owner.run())
            .map_err(|e| e.to_string())?;
        Ok((
            Self {
                shared: shared.clone(),
                owner: th.thread().clone(),
                tx,
            },
            Supervisor {
                shared,
                thread: Some(th),
            },
        ))
    }

    pub fn stats(&self) -> Stats {
        let mut stats = self.shared.stats.lock().unwrap().clone();
        stats.rejected += self.shared.overflow.load(Ordering::Relaxed);
        stats
    }
    pub fn available(&self) -> bool {
        !self.shared.stopping()
            && self
                .shared
                .stats
                .lock()
                .unwrap()
                .replicas
                .iter()
                .any(|r| r.healthy)
    }
    pub async fn submit(
        &self,
        prompt: Vec<Token>,
        max_new_tokens: usize,
        eos: Option<Token>,
    ) -> Result<Generation, Error> {
        if prompt.is_empty() || max_new_tokens == 0 {
            return Err(Error::Invalid);
        }
        if self.shared.stopping() {
            return Err(Error::Closed);
        }
        let (tx, rx) = mpsc::channel(self.shared.opts.channel);
        let (accepted, result) = oneshot::channel();
        let id = self.shared.seq.fetch_add(1, Ordering::Relaxed);
        let deadline = self
            .shared
            .elapsed()
            .saturating_add(self.shared.opts.deadline.as_micros().min(u64::MAX as u128) as u64);
        let request = Request {
            id,
            prompt,
            max_new_tokens,
            eos,
            deadline: Some(deadline),
        };
        self.tx
            .try_send(Submit {
                request,
                accepted,
                tx,
            })
            .map_err(|err| match err {
                input::TrySendError::Full(_) => {
                    self.shared.overflow.fetch_add(1, Ordering::Relaxed);
                    Error::Full
                }
                input::TrySendError::Disconnected(_) => Error::Closed,
            })?;
        self.owner.unpark();
        let replica = result.await.map_err(|_| Error::Closed)??;
        Ok(Generation {
            id,
            replica,
            rx,
            owner: self.owner.clone(),
        })
    }
}

impl<B: Backend> Owner<B> {
    fn admit(&mut self, now: u64) {
        // A constantly refilled submission queue cannot starve worker receipts.
        for _ in 0..self.shared.opts.pending {
            let Ok(Submit {
                request,
                tx,
                accepted,
            }) = self.input.try_recv()
            else {
                break;
            };
            if tx.is_closed() || accepted.is_closed() {
                continue;
            }
            let id = request.id;
            let deadline = request.deadline.unwrap();
            let too_large = request.capacity().map_or(true, |n| {
                let l = self.pool.engines()[0].limits();
                n.div_ceil(l.page_size) > l.pages
            });
            let result = if too_large {
                Err(Error::Invalid)
            } else if self.pool.engines().iter().all(|e| !e.backend().healthy()) {
                Err(Error::Closed)
            } else {
                self.pool
                    .enqueue(request, now)
                    .map(|r| {
                        self.clients.insert(
                            id,
                            Client {
                                tx,
                                deadline,
                                abandoned: false,
                            },
                        );
                        r.replica
                    })
                    .map_err(|_| Error::Full)
            };
            if result.is_err() {
                self.stats.rejected += 1;
            }
            let _ = accepted.send(result);
        }
    }

    fn publish(&mut self) {
        self.stats.replicas.clear();
        self.stats
            .replicas
            .extend(self.pool.engines().iter().map(|e| ReplicaStats {
                healthy: e.backend().healthy(),
                submitted: e.metrics.received,
                finished: e.metrics.finished,
                output: e.metrics.output,
                work: e.metrics.work,
                jobs: e.metrics.jobs,
                coalesced_turns: e.metrics.prefix_waits,
                pages: e.kv().capacity(),
                free: e.kv().free(),
                leased: e.kv().leases(),
                busy: e.inflight(),
                graphs: (self.monitor.counters)(e.backend()),
            }));
        self.stats.streams = self.clients.len();
        self.shared.stats.lock().unwrap().clone_from(&self.stats);
    }

    fn poll(&mut self, now: u64, closing: bool) -> Result<bool, String> {
        for (&id, c) in &mut self.clients {
            if !c.abandoned && c.tx.is_closed() {
                c.abandoned = true;
                self.pool.cancel(id, now);
            }
        }
        self.stats.polls += 1;
        self.pool.step(now);
        if let Some(trace) = &mut self.trace {
            // Borrow the counter snapshots before draining the event queues.
            let end = self
                .pool
                .engines()
                .iter()
                .map(|e| (self.monitor.counters)(e.backend()))
                .collect::<Vec<_>>();
            for (idx, event) in self.pool.drain_events() {
                trace.record(idx, event, || (self.stats.replicas[idx].graphs, end[idx]));
            }
        } else {
            self.pool.drain_events().for_each(drop);
        }
        let output_limit = self.pool.engines()[0].limits().output;
        let mut retry = false;
        let pool = &mut self.pool;
        for (idx, (e, (jobs, since))) in pool.engines().iter().zip(&mut self.watchdogs).enumerate()
        {
            if e.metrics.jobs != *jobs || !e.inflight() || !self.stats.replicas[idx].busy {
                *jobs = e.metrics.jobs;
                *since = Instant::now();
            } else if since.elapsed() > self.shared.opts.watchdog {
                return Err(format!("replica {idx} stalled before device retirement"));
            }
        }
        self.clients.retain(|&id, c| {
            let stalled = c.tx.capacity() == 0;
            if stalled && !c.abandoned && now < c.deadline && !closing {
                return true;
            }
            let s = pool.sequence(id).expect("stream lost its engine record");
            if matches!(s.state, RequestState::Terminal(_)) {
                // take_terminal also checks for a late device receipt.
                let Some(s) = pool.take_terminal(id) else {
                    return true;
                };
                let stop_token_id = s.stop_token();
                let RequestState::Terminal(reason) = s.state else {
                    unreachable!()
                };
                self.stats.reused += s.progress.reused as u64;
                if c.abandoned || closing {
                    self.stats.aborted += 1;
                } else if stalled || reason == FinishReason::Timeout {
                    self.stats.expired += 1;
                } else if matches!(reason, FinishReason::Eos | FinishReason::Length) {
                    self.stats.completed += 1;
                } else {
                    self.stats.failed += 1;
                }
                if !stalled && !c.abandoned {
                    self.terminal.push((
                        c.tx.clone(),
                        Chunk {
                            ids: s.output.into(),
                            end: Some(End {
                                stop_token_id,
                                reason,
                                input: s.request.prompt.len(),
                                reused: s.progress.reused,
                                generated: s.progress.generated,
                            }),
                        },
                    ));
                }
                retry = true;
                return false;
            }
            if !s.output.is_empty() && !c.abandoned && !stalled {
                // A new scheduling pass helps only when the just-completed
                // step filled the output queue and the scheduler skipped it.
                retry |= s.output.len() >= output_limit;
                // Single sender. When the channel fills, the engine's own
                // bounded output queue stops scheduling this sequence.
                let _ = c.tx.try_send(Chunk {
                    ids: pool.drain_output(id),
                    end: None,
                });
            }
            true
        });
        // A client may read /metrics immediately upon receiving its last
        // chunk. Publish the corresponding retirement first, without holding
        // the stats lock while waking clients.
        self.publish();
        for (tx, chunk) in self.terminal.drain(..) {
            let _ = tx.try_send(chunk);
        }
        Ok(retry)
    }

    fn run(mut self) -> Result<(), String> {
        struct Guard(Arc<Shared>);
        impl Drop for Guard {
            fn drop(&mut self) {
                self.0.stopped.store(true, Ordering::Release)
            }
        }
        let _guard = Guard(self.shared.clone());
        if let Some(attach) = self.monitor.attach {
            for engine in self.pool.engines() {
                attach(engine.backend())?;
            }
        }
        loop {
            let now = self.shared.elapsed();
            let closing = self.shared.stopping();
            if closing {
                self.pool.close(now);
            } else {
                self.admit(now);
            }
            if self.clients.is_empty() && !self.pool.inflight() {
                if closing {
                    self.pool.clear_prefix();
                    self.publish();
                    if let Some(trace) = self.trace.take() {
                        trace
                            .flush()
                            .map_err(|e| format!("finish engine trace: {e}"))?;
                    }
                    break;
                }
                // A worker can exit even when no request is in flight.
                self.pool.step(now);
                self.publish();
                thread::park();
                continue;
            }
            if !self.poll(now, closing)? {
                let wait = if self.monitor.attach.is_some() {
                    // Incoming submissions, disconnects, consumption and rank
                    // feedback all wake the owner. The timer is a safety net.
                    let now = self.shared.elapsed();
                    let remaining = self
                        .clients
                        .values()
                        .filter(|c| c.deadline > now)
                        .map(|c| c.deadline - now)
                        .min()
                        .unwrap_or(100_000);
                    Duration::from_micros(remaining.min(100_000)).min(self.shared.opts.watchdog)
                } else {
                    Duration::from_micros(50)
                };
                thread::park_timeout(wait);
            }
        }
        Ok(())
    }
}
