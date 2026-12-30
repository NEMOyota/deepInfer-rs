//! Independent replicas. One engine owns the pages and all subsequent steps
//! of a request. A replica can itself be a tensor-parallel group.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Routing {
    RoundRobin,
    LeastRequests,
    /// Approximate uncomputed prompt and output tokens. Saturate the output
    /// estimate at one chunk so a generous length cap cannot pin a replica.
    LeastWork,
    /// Credit only complete pages already published by the target engine.
    /// Limit skew in outstanding requests before choosing by estimated work.
    Prefix {
        max_skew: usize,
    },
    /// Allow a hotter target to accept more work only in proportion to
    /// input it can reuse. On a cold miss, use the work estimate directly.
    Adaptive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Assignment {
    pub replica: usize,
    pub live_requests: usize,
    pub pending_tokens: usize,
    pub cached_tokens: usize,
    pub projected_pages: usize,
}

#[derive(Clone, Copy, Default)]
struct Load {
    live: usize,
    pending: usize,
    pages: usize,
}

impl Load {
    fn charge(&mut self, request: &Request, valid: usize, generated: usize, limits: &Limits) {
        let remaining = request.prompt.len().saturating_sub(valid);
        let output = (request.max_new_tokens - generated).min(limits.chunk);
        self.pending = self
            .pending
            .saturating_add(remaining)
            .saturating_add(output);
        // Conservative demand. Never use this estimate to allocate KV.
        self.pages = self
            .pages
            .saturating_add(request.capacity().unwrap().div_ceil(limits.page_size));
        self.live += 1;
    }

    fn of<B: Backend>(e: &Engine<B>, credit: bool) -> Self {
        let mut result = Self::default();
        for s in e.sequences.values() {
            if matches!(s.state, RequestState::Terminal(_)) {
                continue;
            }
            let valid = if credit && s.state == RequestState::Waiting {
                e.cached_tokens(&s.request.prompt)
            } else {
                s.progress.computed
            };
            result.charge(&s.request, valid, s.progress.generated, &e.limits);
        }
        result
    }
}

pub struct ReplicaSet<B> {
    // Between polls, only new admissions can change the projected work.
    // Reuse this snapshot across the burst instead of rescanning all queued prefixes.
    estimates: Vec<Option<Load>>,
    engines: Vec<Engine<B>>,
    owners: BTreeMap<Id, usize>,
    next: usize,
    policy: Routing,
}

impl<B: Backend> ReplicaSet<B> {
    /// Backends must serve the same checkpoint. Async backends overlap device
    /// work when step polls all replicas from a single control thread.
    pub fn new(backends: Vec<B>, limits: Limits, policy: Routing) -> Result<Self, &'static str> {
        if backends.is_empty() {
            return Err("no replicas");
        }
        Ok(Self {
            estimates: vec![None; backends.len()],
            engines: backends
                .into_iter()
                .map(|b| Engine::with_limits(b, limits.clone()))
                .collect(),
            owners: BTreeMap::new(),
            next: 0,
            policy,
        })
    }

    /// Switch the admission policy only between drained bursts.
    pub fn set_routing(&mut self, policy: Routing) -> Result<(), &'static str> {
        if !self.owners.is_empty() || self.inflight() {
            return Err("cannot reset routing with outstanding requests");
        }
        self.estimates.fill(None);
        self.policy = policy;
        self.next = 0;
        Ok(())
    }

    pub fn engines(&self) -> &[Engine<B>] {
        &self.engines
    }

    pub fn owner(&self, id: Id) -> Option<usize> {
        self.owners.get(&id).copied()
    }

    pub fn sequence(&self, id: Id) -> Option<&Sequence> {
        self.engines[self.owner(id)?].sequence(id)
    }

    fn candidate(&mut self, replica: usize, r: &Request, capacity: usize) -> Option<Assignment> {
        let e = &self.engines[replica];
        if !e.backend.healthy()
            || e.closed
            || e.sequences.len() >= e.limits.records
            || e.waiting.len() >= e.limits.queue
        {
            return None;
        }
        let credit = matches!(self.policy, Routing::Prefix { .. } | Routing::Adaptive);
        let load = self.estimates[replica].get_or_insert_with(|| Load::of(e, credit));
        Some(Assignment {
            replica,
            live_requests: load.live,
            pending_tokens: load.pending,
            cached_tokens: e.cached_tokens(&r.prompt),
            projected_pages: load
                .pages
                .saturating_add(capacity.div_ceil(e.limits.page_size)),
        })
    }

    fn choose(&mut self, r: &Request) -> Result<Assignment, String> {
        if self.owners.contains_key(&r.id) {
            return Err("duplicate request".into());
        }
        let capacity = r.capacity()?;
        let limits = &self.engines[0].limits;
        if r.max_new_tokens > 0 && capacity.div_ceil(limits.page_size) > limits.pages {
            return Err("request exceeds KV capacity".into());
        }
        // Preserve rotating ties, even if a group was removed by its watchdog.
        let active_slots = limits.active;
        let (next, len, policy, budget, chunk) = (
            self.next,
            self.engines.len(),
            self.policy,
            limits.pages,
            limits.chunk,
        );
        let mut candidates = (0..len).filter_map(|i| self.candidate((next + i) % len, r, capacity));
        let by_work = |a: &Assignment| {
            (
                a.projected_pages > budget,
                a.pending_tokens,
                a.live_requests,
            )
        };
        let chosen = match policy {
            Routing::RoundRobin => candidates.next(),
            Routing::LeastRequests => candidates.min_by_key(|a| a.live_requests),
            Routing::LeastWork => candidates.min_by_key(by_work),
            Routing::Prefix { .. } | Routing::Adaptive => {
                let pool: Vec<_> = candidates.collect();
                let min = pool.iter().map(|a| a.live_requests).min().unwrap_or(0);
                let eligible = |a: &Assignment| {
                    let skew = match policy {
                        Routing::Prefix { max_skew } => max_skew,
                        _ if a.live_requests >= active_slots && min < active_slots => return false,
                        _ if a.cached_tokens == 0 => return true,
                        _ => {
                            let tail =
                                r.prompt.len() - a.cached_tokens + r.max_new_tokens.min(chunk);
                            a.cached_tokens.div_ceil(tail)
                        }
                    };
                    a.live_requests <= min.saturating_add(skew)
                };
                pool.into_iter().filter(eligible).min_by_key(|a| {
                    let work = a
                        .pending_tokens
                        .saturating_add(r.prompt.len() - a.cached_tokens);
                    (a.projected_pages > budget, work, a.live_requests)
                })
            }
        };
        chosen.ok_or_else(|| "no available replica".into())
    }

    pub fn enqueue(&mut self, request: Request, now: Tick) -> Result<Assignment, String> {
        let chosen = self.choose(&request)?;
        let id = request.id;
        let engine = &mut self.engines[chosen.replica];
        engine.enqueue(request, now)?;
        let seq = engine.sequence(id).unwrap();
        if seq.state == RequestState::Waiting {
            let valid = if matches!(self.policy, Routing::Prefix { .. } | Routing::Adaptive) {
                chosen.cached_tokens
            } else {
                0
            };
            self.estimates[chosen.replica].as_mut().unwrap().charge(
                &seq.request,
                valid,
                0,
                &engine.limits,
            );
        }
        self.owners.insert(id, chosen.replica);
        self.next = (chosen.replica + 1) % self.engines.len();
        Ok(chosen)
    }

    pub fn step(&mut self, now: Tick) {
        self.estimates.fill(None);
        for engine in &mut self.engines {
            engine.step(now)
        }
    }

    pub fn inflight(&self) -> bool {
        self.engines.iter().any(Engine::inflight)
    }

    pub fn cancel(&mut self, id: Id, now: Tick) {
        if let Some(idx) = self.owner(id) {
            self.estimates[idx] = None;
            self.engines[idx].cancel(id, now);
        }
    }

    /// A timed-out or cancelled request retains its identity until the last
    /// device receipt has been drained. Do not retry a live decode on a peer.
    pub fn take_terminal(&mut self, id: Id) -> Option<Sequence> {
        let idx = self.owner(id)?;
        let seq = self.engines[idx].take_terminal(id)?;
        self.owners.remove(&id);
        Some(seq)
    }

    pub fn drain_output(&mut self, id: Id) -> Vec<Token> {
        self.owner(id)
            .map(|i| self.engines[i].drain_output(id))
            .unwrap_or_default()
    }

    pub fn drain_events(&mut self) -> impl Iterator<Item = (usize, Event)> + '_ {
        self.engines
            .iter_mut()
            .enumerate()
            .flat_map(|(i, e)| e.events.drain(..).map(move |ev| (i, ev)))
    }

    pub fn clear_prefix(&mut self) {
        self.estimates.fill(None);
        for e in &mut self.engines {
            e.clear_prefix()
        }
    }

    pub fn close(&mut self, now: Tick) {
        for e in &mut self.engines {
            e.close(now)
        }
    }
}
