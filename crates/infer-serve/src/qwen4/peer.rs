//! A slot failure fences its whole physical replica. Retire a lost receipt
//! only after wait(2) confirms the child can no longer access its pages.
use super::{
    Ack, Lane, ReplayStats, Result, Start, Step, TextCodec,
    wire::{self, Command, Response},
};
use infer_core::{Completion, ItemCompletion};
use std::{
    io,
    os::{fd::OwnedFd, unix::net::UnixStream},
    process::{self, Child, Stdio},
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
        mpsc::{self, Receiver, SyncSender},
    },
    thread::{self, JoinHandle, Thread},
    time::{Duration, Instant},
};
#[derive(Default)]
struct State {
    closing: AtomicBool,
    reaped: AtomicBool,
    owner: OnceLock<Thread>,
}
impl State {
    fn notify(&self) {
        if let Some(owner) = self.owner.get() {
            owner.unpark();
        }
    }
}
enum Event {
    Submit(Step),
    Reply(io::Result<Response>),
    Shutdown,
}

pub(super) struct Peer {
    pub(super) pid: u32,
    events: SyncSender<Event>,
    state: Arc<State>,
    worker: Option<JoinHandle<()>>,
}
impl Drop for Peer {
    fn drop(&mut self) {
        let _ = self.events.send(Event::Shutdown);
        if let Some(w) = self.worker.take() {
            let _ = w.join();
        }
    }
}

struct Process {
    child: Child,
    state: Arc<State>,
}
impl Drop for Process {
    fn drop(&mut self) {
        self.state.closing.store(true, Ordering::Release);
        let _ = self.child.kill();
        match self.child.wait() {
            Ok(_) => self.state.reaped.store(true, Ordering::Release),
            Err(e) => eprintln!("cannot reap pipeline {}: {e}", self.child.id()),
        }
        self.state.notify();
    }
}

impl Peer {
    pub(super) fn launch(
        mut launch: process::Command,
        init: &Start,
        watchdog: Duration,
        codec: Option<Arc<TextCodec>>,
    ) -> Result<Vec<Lane>> {
        let (mut stream, child_end) = UnixStream::pair()?;
        let state = Arc::new(State::default());
        let child = launch
            .stdin(Stdio::from(OwnedFd::from(child_end)))
            .spawn()?;
        // Command retains its copy of the child's socket after spawn.
        // Close it now so a startup failure gives us EOF without a timeout.
        drop(launch);
        let process = Process {
            child,
            state: state.clone(),
        };
        let pid = process.child.id();
        stream.set_read_timeout(Some(Duration::from_secs(100)))?;
        stream.set_write_timeout(Some(watchdog.min(Duration::from_secs(2))))?;
        wire::send(&mut stream, &Command::Start(init.clone()))?;
        let Response::Online { graphs } = wire::recv(&mut stream)? else {
            return Err("worker did not acknowledge startup".into());
        };
        let per_slot = if init.graphs { init.devices.len() } else { 0 };
        if graphs != per_slot * init.slots {
            return Err("unexpected pipeline graph count".into());
        }
        stream.set_read_timeout(None)?;
        let mut reader = stream.try_clone()?;
        let (events, rx) = mpsc::sync_channel(2 * init.slots + 3);
        let (senders, mailboxes): (Vec<_>, Vec<_>) =
            (0..init.slots).map(|_| mpsc::sync_channel(1)).unzip();
        let vocab = codec.as_ref().map(|c| c.vocabulary());
        let replies = events.clone();
        let worker = thread::Builder::new()
            .name(format!("pipeline-{pid}"))
            .spawn(move || {
                let mut process = process;
                let join = thread::Builder::new()
                    .name(format!("reply-{pid}"))
                    .spawn(move || {
                        loop {
                            let reply = wire::recv::<Response>(&mut reader);
                            let last = !matches!(reply, Ok(Response::Done { .. }));
                            if replies.send(Event::Reply(reply)).is_err() || last {
                                break;
                            }
                        }
                    });
                let Ok(handle) = join else {
                    eprintln!("failed to start pipeline reader {pid}");
                    return;
                };
                match oversee(stream, rx, senders, &process.state, watchdog, vocab) {
                    Ok(()) => {
                        // A normal shutdown has already drained CUDA. Give the
                        // process a bounded interval to exit before killing it.
                        let end = Instant::now() + Duration::from_secs(2);
                        while matches!(process.child.try_wait(), Ok(None)) && Instant::now() < end {
                            thread::park_timeout(Duration::from_millis(5));
                        }
                    }
                    Err(e) => eprintln!("fencing pipeline {pid}: {e}"),
                }
                drop(process);
                let _ = handle.join();
            })?;
        let peer = Arc::new(Self {
            events,
            pid,
            state,
            worker: Some(worker),
        });
        Ok(mailboxes
            .into_iter()
            .enumerate()
            .map(|(slot, done)| Lane {
                peer: peer.clone(),
                codec: codec.clone(),
                slot,
                flight: None,
                done,
                stats: ReplayStats {
                    captures: per_slot as u64,
                    ..Default::default()
                },
            })
            .collect())
    }
    pub(super) fn online(&self) -> bool {
        !self.state.closing.load(Ordering::Acquire)
    }
    pub(super) fn drained(&self) -> bool {
        self.state.reaped.load(Ordering::Acquire)
    }
    pub(super) fn attach(&self) -> std::result::Result<(), &'static str> {
        if self.state.owner.get_or_init(thread::current).id() != thread::current().id() {
            return Err("pipeline has another owner");
        }
        Ok(())
    }
    pub(super) fn submit(&self, step: Step) -> std::result::Result<(), ()> {
        self.events.try_send(Event::Submit(step)).map_err(|_| ())
    }
}

struct Pending {
    id: u64,
    job: u64,
    generation: u64,
    sample: bool,
    deadline: Instant,
}

fn oversee(
    mut stream: UnixStream,
    events: Receiver<Event>,
    senders: Vec<SyncSender<Ack>>,
    state: &State,
    watchdog: Duration,
    vocab: Option<usize>,
) -> Result<()> {
    let mut pending: Vec<Option<Pending>> = (0..senders.len()).map(|_| None).collect();
    let mut closing = None;
    loop {
        let due = pending
            .iter()
            .flatten()
            .map(|r| r.deadline)
            .chain(closing)
            .min();
        let event = if let Some(t) = due {
            let limit = t
                .checked_duration_since(Instant::now())
                .ok_or("worker missed deadline")?;
            events.recv_timeout(limit)?
        } else {
            events.recv()?
        };
        match event {
            Event::Submit(s) => {
                if closing.is_some() || pending[s.slot].is_some() {
                    return Err("slot already submitted".into());
                }
                pending[s.slot] = Some(Pending {
                    id: s.id,
                    job: s.job,
                    generation: s.generation,
                    sample: s.sample,
                    deadline: Instant::now() + watchdog,
                });
                wire::send(&mut stream, &Command::Step(s))?;
            }
            Event::Reply(r) => match r? {
                Response::Done {
                    slot,
                    job,
                    id,
                    generation,
                    token,
                    graph_launches,
                    eager,
                } => {
                    let p = pending
                        .get_mut(slot)
                        .and_then(Option::take)
                        .ok_or("receipt for idle slot")?;
                    if (job, id, generation, token.is_some())
                        != (p.job, p.id, p.generation, p.sample)
                    {
                        return Err("receipt does not match submitted slot generation".into());
                    }
                    if token.zip(vocab).is_some_and(|(t, n)| t as usize >= n) {
                        return Err("receipt token outside vocabulary".into());
                    }
                    let result = Ok(vec![ItemCompletion { id, token }]);
                    let ack = Ack {
                        completion: Completion { job, result },
                        graphs: graph_launches,
                        eager,
                    };
                    if let Err(mpsc::TrySendError::Full(_)) = senders[slot].try_send(ack) {
                        return Err("duplicate pipeline receipt".into());
                    }
                    state.notify();
                }
                Response::Drained if closing.is_some() && pending.iter().all(Option::is_none) => {
                    return Ok(());
                }
                _ => return Err("unexpected worker transition".into()),
            },
            Event::Shutdown => {
                state.closing.store(true, Ordering::Release);
                closing = Some(Instant::now() + watchdog);
                wire::send(&mut stream, &Command::Finish)?;
            }
        }
    }
}
