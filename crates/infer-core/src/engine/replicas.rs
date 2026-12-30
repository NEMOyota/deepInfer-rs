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
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Assignment {
    pub replica: usize,
    pub live_requests: usize,
    pub pending_tokens: usize,
    pub cached_tokens: usize,
    pub projected_pages: usize,
}

pub struct ReplicaSet<B> {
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

    fn candidate(&self, replica: usize, r: &Request, capacity: usize) -> Option<Assignment> {
        let e = &self.engines[replica];
        if !e.backend.healthy()
            || e.closed
            || e.sequences.len() >= e.limits.records
            || e.waiting.len() >= e.limits.queue
        {
            return None;
        }
        let size = e.limits.page_size;
        let credit = matches!(self.policy, Routing::Prefix { .. });
        let mut live = 0;
        let mut work = 0usize;
        // Conservative demand. Never use this estimate to allocate KV.
        let mut pages = capacity.div_ceil(size);
        for s in e.sequences.values() {
            if matches!(s.state, RequestState::Terminal(_)) {
                continue;
            }
            live += 1;
            let valid = if credit && s.state == RequestState::Waiting {
                e.cached_tokens(&s.request.prompt)
            } else {
                s.progress.computed
            };
            let remaining = s.request.prompt.len().saturating_sub(valid);
            let output = (s.request.max_new_tokens - s.progress.generated).min(e.limits.chunk);
            work = work.saturating_add(remaining).saturating_add(output);
            pages = pages.saturating_add(s.request.capacity().unwrap().div_ceil(size));
        }
        Some(Assignment {
            replica,
            live_requests: live,
            pending_tokens: work,
            cached_tokens: e.cached_tokens(&r.prompt),
            projected_pages: pages,
        })
    }

    fn choose(&self, r: &Request) -> Result<Assignment, String> {
        if self.owners.contains_key(&r.id) {
            return Err("duplicate request".into());
        }
        let capacity = r.capacity()?;
        let limits = &self.engines[0].limits;
        if r.max_new_tokens > 0 && capacity.div_ceil(limits.page_size) > limits.pages {
            return Err("request exceeds KV capacity".into());
        }
        // Preserve rotating ties, even if a group was removed by its watchdog.
        let mut candidates = (0..self.engines.len())
            .filter_map(|i| self.candidate((self.next + i) % self.engines.len(), r, capacity));
        let chosen = match self.policy {
            Routing::RoundRobin => candidates.next(),
            Routing::LeastRequests => candidates.min_by_key(|a| a.live_requests),
            Routing::LeastWork => candidates.min_by_key(|a| {
                (
                    a.projected_pages > limits.pages,
                    a.pending_tokens,
                    a.live_requests,
                )
            }),
            Routing::Prefix { max_skew } => {
                let pool: Vec<_> = candidates.collect();
                let min = pool.iter().map(|a| a.live_requests).min().unwrap_or(0);
                pool.into_iter()
                    .filter(|a| a.live_requests <= min.saturating_add(max_skew))
                    .min_by_key(|a| {
                        let work = a
                            .pending_tokens
                            .saturating_add(r.prompt.len() - a.cached_tokens);
                        (a.projected_pages > limits.pages, work, a.live_requests)
                    })
            }
        };
        chosen.ok_or_else(|| "no available replica".into())
    }

    pub fn enqueue(&mut self, request: Request, now: Tick) -> Result<Assignment, String> {
        let chosen = self.choose(&request)?;
        let id = request.id;
        self.engines[chosen.replica].enqueue(request, now)?;
        self.owners.insert(id, chosen.replica);
        self.next = (chosen.replica + 1) % self.engines.len();
        Ok(chosen)
    }

    pub fn step(&mut self, now: Tick) {
        for engine in &mut self.engines {
            engine.step(now)
        }
    }

    pub fn inflight(&self) -> bool {
        self.engines.iter().any(Engine::inflight)
    }

    pub fn cancel(&mut self, id: Id, now: Tick) {
        if let Some(idx) = self.owner(id) {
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
