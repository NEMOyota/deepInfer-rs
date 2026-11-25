use crate::*;
use std::collections::{BTreeMap, VecDeque};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EventKind {
    Received,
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
}
pub struct Engine<B> {
    backend: B,
    sequences: BTreeMap<Id, Sequence>,
    flight: Option<BatchPlan>,
    next_job: Id,
    events: VecDeque<Event>,
}
impl<B: Backend> Engine<B> {
    pub fn new(backend: B) -> Self {
        Self {
            backend,
            sequences: BTreeMap::new(),
            flight: None,
            next_job: 1,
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
        self.events.push_back(Event { id, tick, kind });
    }
    pub fn enqueue(&mut self, request: Request, now: Tick) -> Result<(), String> {
        request.capacity()?;
        let id = request.id;
        if self.sequences.contains_key(&id) {
            return Err("duplicate request".into());
        }
        let zero = request.max_new_tokens == 0;
        self.sequences.insert(
            id,
            Sequence {
                request,
                state: RequestState::Active,
                progress: Progress::default(),
                output: VecDeque::new(),
                pending: None,
            },
        );
        self.event(id, now, EventKind::Received);
        if zero {
            self.finish(id, FinishReason::Length, now)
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
        s.state = RequestState::Terminal(reason.clone());
        self.event(id, now, EventKind::Finished(reason));
    }
    fn item(&self, id: Id) -> BatchItem {
        let s = &self.sequences[&id];
        let start = s.progress.computed;
        let (phase, tokens) = if start < s.request.prompt.len() {
            (Phase::Prefill, s.request.prompt[start..].to_vec())
        } else {
            (Phase::Decode, vec![s.pending.expect("decode input")])
        };
        BatchItem {
            id,
            start,
            phase,
            tokens,
            sample: true,
            generated: s.progress.generated,
            pages: Vec::new(),
        }
    }
    fn complete(&mut self, c: Completion, now: Tick) {
        if self.flight.as_ref().map(|p| p.job) != Some(c.job) {
            return;
        }
        let plan = self.flight.take().unwrap();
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
            if let Some(t) = tokens[&id] {
                s.pending = Some(t);
                s.progress.generated += 1;
                if Some(t) == s.request.eos {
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
    pub fn step(&mut self, now: Tick) {
        for c in self.backend.poll(now) {
            self.complete(c, now)
        }
        if self.flight.is_some() {
            return;
        }
        let Some((&id, _)) = self
            .sequences
            .iter()
            .find(|(_, s)| s.state == RequestState::Active)
        else {
            return;
        };
        let plan = BatchPlan {
            job: self.next_job,
            page_size: 1,
            items: vec![self.item(id)],
        };
        self.next_job += 1;
        match self.backend.submit(&plan, now) {
            SubmitOutcome::Rejected(e) => self.finish(id, FinishReason::Rejected(e), now),
            SubmitOutcome::Accepted | SubmitOutcome::Unknown => {
                for i in &plan.items {
                    self.sequences.get_mut(&i.id).unwrap().progress.scheduled += i.tokens.len();
                    self.event(i.id, now, EventKind::Submitted(plan.job, i.tokens.len()))
                }
                self.flight = Some(plan)
            }
        }
    }
}
