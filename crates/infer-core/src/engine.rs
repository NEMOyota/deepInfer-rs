mod coalesce;
mod replicas;
pub use replicas::*;
mod scheduler;
use crate::*;
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EventKind {
    Received,
    Timing {
        job: Id,
        predicted: Option<Tick>,
        observed: Tick,
        over_target: bool,
    },
    Submitted(Id, usize),
    Output(Token),
    Finished(FinishReason),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Event {
    pub tick: Tick,
    pub id: Id,
    pub kind: EventKind,
}
pub struct Sequence {
    pub request: Request,
    pub state: RequestState,
    pub progress: Progress,
    pub output: VecDeque<Token>,
    pending: Option<Token>,
    last_service: Id,
    pages: Vec<PageHandle>,
    prefix_cursor: Option<PageHandle>,
    /// Admission opportunities spent waiting for an identical unpublished page.
    pub prefix_waits: usize,
}
impl Sequence {
    /// The sampled terminator is counted in usage but excluded from text.
    pub fn stop_token(&self) -> Option<Token> {
        if self.state == RequestState::Terminal(FinishReason::Eos) {
            self.pending
        } else {
            None
        }
    }
}

#[derive(Clone, Debug)]
pub struct Limits {
    pub pages: usize,
    pub page_size: usize,
    pub queue: usize,
    pub active: usize,
    pub work_tokens: usize,
    pub chunk: usize,
    /// Tighter total token limit when both phases can make progress in one
    /// step. Zero retains the ordinary work budget.
    pub mixed_budget: usize,
    /// Reserve token slots for runnable decodes, leaving at least one
    /// prompt token eligible. A configured cost limit still wins.
    pub reserve_decode: bool,
    pub prefix_pages: usize,
    /// Max admission turns to wait for another request computing a shared prefix.
    /// Zero keeps ordinary independent admission.
    pub prefix_wait_steps: usize,
    /// Minimum aggregate duplicate input tokens a cohort should avoid in
    /// one chunk before deferring admission. Zero waits on any matching page.
    pub prefix_min_saved: usize,
    pub events: usize,
    pub records: usize,
    pub namespace: String,
    pub cost: Option<CostModel>,
    pub output: usize,
}
impl Default for Limits {
    fn default() -> Self {
        Self {
            pages: 128,
            page_size: 4,
            queue: 64,
            active: 8,
            work_tokens: 64,
            chunk: 16,
            mixed_budget: 0,
            reserve_decode: false,
            prefix_pages: 0,
            prefix_wait_steps: 0,
            prefix_min_saved: 0,
            events: 1024,
            records: 256,
            namespace: "sim-v1".into(),
            cost: None,
            output: 16,
        }
    }
}
#[derive(Default, Debug)]
pub struct Metrics {
    pub peak_work: usize,
    pub peak_active: usize,
    pub peak_waiting: usize,
    pub peak_leases: usize,
    pub prefix_waits: u64,
    pub events_dropped: u64,
    pub received: u64,
    pub rejected: u64,
    pub finished: u64,
    pub output: u64,
    pub work: u64,
    pub jobs: u64,
    pub observed_ticks: u64,
    pub predicted_ticks: u64,
    pub prediction_abs_error: u64,
    pub over_target: u64,
}
pub struct Engine<B> {
    pub metrics: Metrics,
    kv: KvManager,
    cache: crate::prefix::PrefixCache,
    limits: Limits,
    closed: bool,
    waiting: VecDeque<Id>,
    backend: B,
    sequences: BTreeMap<Id, Sequence>,
    flight: Option<BatchPlan>,
    next_job: Id,
    submitted_at: Tick,
    events: VecDeque<Event>,
}
impl<B: Backend> Engine<B> {
    pub fn new(backend: B) -> Self {
        Self::with_limits(backend, Limits::default())
    }
    pub fn with_limits(backend: B, limits: Limits) -> Self {
        assert!(
            limits.output > 0
                && limits.active > 0
                && limits.work_tokens > 0
                && limits.chunk > 0
                && backend.capabilities().max_inflight > 0
                && backend.capabilities().paged_storage
        );
        Self {
            cache: Default::default(),
            kv: KvManager::new(limits.pages, limits.page_size),
            limits,
            closed: false,
            metrics: Metrics::default(),
            waiting: VecDeque::new(),
            backend,
            sequences: BTreeMap::new(),
            flight: None,
            next_job: 1,
            submitted_at: 0,
            events: VecDeque::new(),
        }
    }
    pub fn sequence(&self, id: Id) -> Option<&Sequence> {
        self.sequences.get(&id)
    }
    pub fn drain_events(&mut self) -> Vec<Event> {
        self.events.drain(..).collect()
    }
    fn event(&mut self, id: Id, tick: Tick, kind: EventKind) {
        match &kind {
            EventKind::Received => self.metrics.received += 1,
            EventKind::Output(_) => self.metrics.output += 1,
            EventKind::Submitted(_, n) => self.metrics.work += *n as u64,
            EventKind::Finished(_) => self.metrics.finished += 1,
            EventKind::Timing {
                predicted,
                observed,
                over_target,
                ..
            } => {
                self.metrics.jobs += 1;
                self.metrics.observed_ticks += observed;
                if let Some(p) = predicted {
                    self.metrics.predicted_ticks = self.metrics.predicted_ticks.saturating_add(*p);
                    self.metrics.prediction_abs_error = self
                        .metrics
                        .prediction_abs_error
                        .saturating_add(p.abs_diff(*observed))
                }
                self.metrics.over_target += u64::from(*over_target)
            }
        }
        if self.events.len() == self.limits.events {
            self.events.pop_front();
            self.metrics.events_dropped += 1;
            if self.limits.events == 0 {
                return;
            }
        }
        self.events.push_back(Event { id, tick, kind });
    }
    pub fn enqueue(&mut self, request: Request, now: Tick) -> Result<(), String> {
        let result = self.accept(request, now);
        if result.is_err() {
            self.metrics.rejected += 1
        }
        result
    }
    pub fn take_terminal(&mut self, id: Id) -> Option<Sequence> {
        if self
            .flight
            .as_ref()
            .is_some_and(|p| p.items.iter().any(|i| i.id == id))
        {
            return None;
        }
        if matches!(self.sequence(id)?.state, RequestState::Terminal(_)) {
            self.sequences.remove(&id)
        } else {
            None
        }
    }
    fn accept(&mut self, request: Request, now: Tick) -> Result<(), String> {
        if self.sequences.len() >= self.limits.records {
            return Err("request records full".into());
        }
        let capacity = request.capacity()?;
        if self.closed {
            return Err("engine closed".into());
        }
        if request.max_new_tokens > 0
            && capacity.div_ceil(self.limits.page_size) > self.limits.pages
        {
            return Err("request exceeds KV capacity".into());
        }
        if self.waiting.len() >= self.limits.queue {
            return Err("queue full".into());
        }
        let id = request.id;
        if self.sequences.contains_key(&id) {
            return Err("duplicate request".into());
        }
        let zero = request.max_new_tokens == 0;
        self.sequences.insert(
            id,
            Sequence {
                request,
                state: RequestState::Waiting,
                pages: Vec::new(),
                prefix_cursor: None,
                prefix_waits: 0,
                progress: Progress::default(),
                output: VecDeque::new(),
                pending: None,
                last_service: 0,
            },
        );
        self.event(id, now, EventKind::Received);
        if zero {
            self.finish(id, FinishReason::Length, now)
        } else {
            self.waiting.push_back(id);
            self.metrics.peak_waiting = self.metrics.peak_waiting.max(self.waiting.len());
        }
        Ok(())
    }
    fn finish(&mut self, id: Id, reason: FinishReason, now: Tick) {
        let Some(s) = self.sequences.get_mut(&id) else {
            return;
        };
        if matches!(s.state, RequestState::Terminal(_)) {
            return;
        }
        for h in s.pages.drain(..) {
            assert!(self.kv.release(h, Reference::Owner))
        }
        self.waiting.retain(|i| *i != id);
        s.state = RequestState::Terminal(reason.clone());
        self.event(id, now, EventKind::Finished(reason));
    }
    fn complete(&mut self, c: Completion, now: Tick) {
        if self.flight.as_ref().map(|p| p.job) != Some(c.job) {
            return;
        }
        let plan = self.flight.take().unwrap();
        self.lease(&plan, false);
        let predicted = self
            .limits
            .cost
            .as_ref()
            .and_then(|m| m.predict(&plan.items));
        self.event(
            plan.items[0].id,
            now,
            EventKind::Timing {
                job: plan.job,
                predicted,
                observed: now.saturating_sub(self.submitted_at),
                over_target: predicted
                    .zip(self.limits.cost.as_ref())
                    .is_some_and(|(p, m)| p > m.target),
            },
        );
        let result = c.result.map_err(FinishReason::Failed).and_then(|items| {
            let mut tokens = BTreeMap::new();
            for item in items {
                if tokens.insert(item.id, item.token).is_some() {
                    return Err(FinishReason::Protocol("duplicate item".into()));
                }
            }
            if tokens.len() != plan.items.len()
                || plan
                    .items
                    .iter()
                    .any(|i| tokens.get(&i.id).is_none_or(|t| t.is_some() != i.sample))
            {
                return Err(FinishReason::Protocol("completion shape".into()));
            }
            Ok(tokens)
        });
        for item in plan.items {
            let id = item.id;
            let s = self.sequences.get_mut(&id).unwrap();
            if s.state != RequestState::Active {
                continue;
            }
            let tokens = match &result {
                Ok(v) => v,
                Err(e) => {
                    self.finish(id, e.clone(), now);
                    continue;
                }
            };
            s.progress.computed += item.tokens.len();
            s.progress.kv_valid = s.progress.computed;
            let sz = self.limits.page_size;
            if self.limits.prefix_pages > 0 {
                for page in item.start / sz..s.progress.kv_valid.min(s.request.prompt.len()) / sz {
                    if page > 0 && s.prefix_cursor.is_none() {
                        break;
                    }
                    s.prefix_cursor = self.cache.publish(
                        s.prefix_cursor,
                        &s.request.prompt[page * sz..(page + 1) * sz],
                        s.pages[page],
                        self.limits.prefix_pages,
                        &mut self.kv,
                    );
                }
            }
            if let Some(t) = tokens[&id] {
                s.pending = Some(t);
                s.progress.generated += 1;
                if s.request.eos.is_some_and(|e| self.backend.is_eos(e, t)) {
                    self.finish(id, FinishReason::Eos, now);
                    continue;
                }
                s.output.push_back(t);
                s.progress.output += 1;
                let done = s.progress.generated == s.request.max_new_tokens;
                self.event(id, now, EventKind::Output(t));
                if done {
                    self.finish(id, FinishReason::Length, now)
                }
            }
        }
    }
    pub fn kv(&self) -> &KvManager {
        &self.kv
    }
    pub fn drain_backend_trace(&mut self) -> impl Iterator<Item = B::Entry>
    where
        B: TraceSource,
    {
        self.backend.drain_trace()
    }
    pub fn limits(&self) -> &Limits {
        &self.limits
    }
    pub fn backend(&self) -> &B {
        &self.backend
    }
    pub fn inflight(&self) -> bool {
        self.flight.is_some()
    }
    pub fn cancel(&mut self, id: Id, now: Tick) {
        self.finish(id, FinishReason::Cancelled, now)
    }
    pub fn close(&mut self, now: Tick) {
        self.closed = true;
        for id in self.sequences.keys().copied().collect::<Vec<_>>() {
            self.finish(id, FinishReason::Closed, now)
        }
    }
    pub fn drain_output(&mut self, id: Id) -> Vec<Token> {
        self.sequences
            .get_mut(&id)
            .map(|s| s.output.drain(..).collect())
            .unwrap_or_default()
    }
    fn lease(&mut self, p: &BatchPlan, acquire: bool) {
        for h in p.items.iter().flat_map(|i| &i.pages) {
            let ok = if acquire {
                self.kv.retain(*h, Reference::Lease)
            } else {
                self.kv.release(*h, Reference::Lease)
            };
            assert!(ok)
        }
    }
    /// Read-only routing hint. Admission looks up the prefix again under ownership.
    pub fn cached_tokens(&self, prompt: &[Token]) -> usize {
        self.cache.cached_tokens(prompt, self.limits.page_size)
    }
    pub fn clear_prefix(&mut self) {
        while self.cache.evict(&mut self.kv) {}
    }
    fn admit(&mut self) {
        if self.waiting.is_empty() {
            return;
        }
        let active = self
            .sequences
            .values()
            .filter(|s| s.state == RequestState::Active)
            .count();
        let mut slots = self.limits.active.saturating_sub(active);
        if slots == 0 {
            return;
        }
        let mut writers = coalesce::PendingPages::new(self);
        if writers.enabled() {
            for seq in self.sequences.values() {
                writers.register(seq)
            }
        }
        let mut delayed = Vec::new();
        // Leave the last slot available for the oldest delayed reader. Other
        // slots may admit independent prefixes while the writer makes progress.
        while slots > 0 && (delayed.is_empty() || slots > 1) {
            let Some(&id) = self.waiting.front() else {
                break;
            };
            let s = self.sequences.get_mut(&id).unwrap();
            let size = self.limits.page_size;
            let mut pages = self.cache.lookup(&s.request.prompt, size);
            if writers.should_wait(s, &pages) {
                self.waiting.pop_front();
                delayed.push(id);
                s.prefix_waits += 1;
                self.metrics.prefix_waits += 1;
                continue;
            }
            for h in &pages {
                assert!(self.kv.retain(*h, Reference::Owner))
            }
            let need = s.request.capacity().unwrap().div_ceil(size) - pages.len();
            while self.kv.free() < need && self.cache.evict(&mut self.kv) {}
            let Some(private) = self.kv.reserve(need) else {
                for h in pages {
                    assert!(self.kv.release(h, Reference::Owner))
                }
                break;
            };
            s.progress.reused = pages.len() * size;
            s.progress.computed = s.progress.reused;
            s.progress.kv_valid = s.progress.reused;
            s.prefix_cursor = pages.last().copied();
            pages.extend(private);
            self.waiting.pop_front();
            s.pages = pages;
            s.state = RequestState::Active;
            s.last_service = self.next_job.saturating_sub(1);
            slots -= 1;
            writers.register(s);
        }
        for id in delayed.into_iter().rev() {
            self.waiting.push_front(id);
        }
    }
    pub fn step(&mut self, now: Tick) {
        let expired: Vec<_> = self
            .sequences
            .values()
            .filter(|s| {
                !matches!(s.state, RequestState::Terminal(_))
                    && s.request.deadline.is_some_and(|d| d <= now)
            })
            .map(|s| s.request.id)
            .collect();
        for id in expired {
            self.finish(id, FinishReason::Timeout, now)
        }
        for c in self.backend.poll(now) {
            self.complete(c, now)
        }
        if self.flight.is_some() {
            return;
        }
        self.admit();
        self.metrics.peak_active = self.metrics.peak_active.max(
            self.sequences
                .values()
                .filter(|s| s.state == RequestState::Active)
                .count(),
        );
        let items = scheduler::select(&self.sequences, &self.limits, self.backend.capabilities());
        if items.is_empty() {
            return;
        }
        let plan = BatchPlan {
            job: self.next_job,
            page_size: self.limits.page_size,
            items,
        };
        self.next_job += 1;
        self.lease(&plan, true);
        self.metrics.peak_leases = self.metrics.peak_leases.max(self.kv.leases());
        match self.backend.submit(&plan, now) {
            SubmitOutcome::Rejected(e) => {
                self.lease(&plan, false);
                for i in &plan.items {
                    self.finish(i.id, FinishReason::Rejected(e.clone()), now)
                }
            }
            SubmitOutcome::Accepted | SubmitOutcome::Unknown => {
                self.metrics.peak_work = self
                    .metrics
                    .peak_work
                    .max(plan.items.iter().map(|i| i.tokens.len()).sum());
                for i in &plan.items {
                    let s = self.sequences.get_mut(&i.id).unwrap();
                    s.progress.scheduled += i.tokens.len();
                    s.last_service = plan.job;
                    self.event(i.id, now, EventKind::Submitted(plan.job, i.tokens.len()))
                }
                self.submitted_at = now;
                self.flight = Some(plan)
            }
        }
    }
}
