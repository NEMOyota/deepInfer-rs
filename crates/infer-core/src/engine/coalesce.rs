//! Tentative work in this scheduler turn. A claim delays admission but never
//! grants access to the writer's KV. Readers still use PrefixCache::lookup
//! after the backend receipt, exactly like requests arriving in a later turn.
use super::*;
use std::collections::BTreeSet;

type Writers = BTreeMap<Option<PageHandle>, BTreeSet<Box<[Token]>>>;

pub(super) struct PendingPages {
    writers: Writers,
    size: usize,
    capacity: usize,
    wait: usize,
    credits: Option<BTreeMap<Id, (usize, usize)>>,
}

impl PendingPages {
    pub fn new<B: Backend>(engine: &Engine<B>) -> Self {
        let limits = &engine.limits;
        let mut pending = Self {
            writers: BTreeMap::new(),
            size: limits.page_size,
            capacity: limits.prefix_pages,
            wait: limits.prefix_wait_steps,
            credits: None,
        };
        if pending.enabled() && limits.prefix_min_saved > 0 {
            pending.credits = Some(estimate_savings(engine));
        }
        pending
    }

    fn key_size(&self, s: &Sequence, start: usize) -> Option<usize> {
        match &self.credits {
            None => Some(self.size),
            Some(map) => map
                .get(&s.request.id)
                .and_then(|&(pos, n)| (pos == start).then_some(n)),
        }
    }

    pub fn enabled(&self) -> bool {
        self.capacity > 0 && self.wait > 0
    }

    pub fn register(&mut self, s: &Sequence) {
        if !self.enabled() || s.state != RequestState::Active {
            return;
        }
        let completed = s.progress.kv_valid / self.size;
        if completed >= self.capacity || (completed > 0 && s.prefix_cursor.is_none()) {
            return;
        }
        let prompt = &s.request.prompt;
        if completed >= prompt.len() / self.size {
            return;
        }
        let start = completed * self.size;
        let Some(n) = self.key_size(s, start) else {
            return;
        };
        self.writers
            .entry(s.prefix_cursor)
            .or_default()
            .insert(prompt[start..start + n].into());
    }

    pub fn should_wait(&self, s: &Sequence, pages: &[PageHandle]) -> bool {
        if s.prefix_waits >= self.wait || pages.len() >= self.capacity {
            return false;
        }
        let start = pages.len() * self.size;
        let Some(n) = self.key_size(s, start) else {
            return false;
        };
        let tail = &s.request.prompt[start..];
        // An exact hit must still execute a nonempty suffix for sampling.
        tail.len() > n
            && self
                .writers
                .get(&pages.last().copied())
                .is_some_and(|set| set.contains(&tail[..n]))
    }
}

/// Lower bound on the common, *unconfirmed* span needed to pay for a
/// deferred admission. The ledger only records opportunities. Actual
/// writers are checked again after admission, including the parent's
/// generation, in case capacity or eviction changed during this turn.
fn estimate_savings<B: Backend>(engine: &Engine<B>) -> BTreeMap<Id, (usize, usize)> {
    let limits = &engine.limits;
    let size = limits.page_size;
    let chunk = limits.chunk.min(limits.work_tokens);
    let bound = limits.prefix_pages.saturating_mul(size);
    let mut opportunities = Vec::new();
    for s in engine.sequences.values() {
        let prompt = &s.request.prompt;
        let (start, end, waiting) = match s.state {
            RequestState::Active if s.progress.computed < prompt.len() => {
                (s.progress.kv_valid / size * size, prompt.len(), false)
            }
            RequestState::Waiting if s.prefix_waits < limits.prefix_wait_steps => (
                engine.cache.cached_tokens(prompt, size),
                prompt.len() - 1,
                true,
            ),
            _ => continue,
        };
        let end = end.min(bound).min(start.saturating_add(chunk));
        if end.saturating_sub(start) >= size {
            opportunities.push((start, &prompt[..end], s.request.id, waiting));
        }
    }

    // Sorted prefixes form contiguous ranges. Whenever a group splits,
    // recompute the break-even length using only its remaining readers.
    // Unrelated arrivals cannot subsidize waiting for a one-page match.
    opportunities.sort_unstable();
    let mut credits = BTreeMap::new();
    for group in opportunities.chunk_by(|a, b| a.0 == b.0) {
        let mut ranges = vec![group];
        while let Some(range) = ranges.pop() {
            let start = range[0].0;
            let readers = range
                .iter()
                .filter(|t| t.3)
                .count()
                .min(range.len() - 1)
                .min(limits.active - 1);
            if readers == 0 {
                continue;
            }
            let needed = limits
                .prefix_min_saved
                .div_ceil(readers)
                .div_ceil(size)
                .saturating_mul(size);
            if needed > chunk {
                continue;
            }
            let end = start.saturating_add(needed);
            for sub in range
                .chunk_by(|a, b| a.1.len() >= end && b.1.len() >= end && a.1[..end] == b.1[..end])
            {
                if sub.len() < 2 {
                    continue;
                }
                if sub.len() == range.len() {
                    for &(_, _, id, _) in sub {
                        credits.insert(id, (start, needed));
                    }
                } else {
                    ranges.push(sub);
                }
            }
        }
    }
    credits
}
