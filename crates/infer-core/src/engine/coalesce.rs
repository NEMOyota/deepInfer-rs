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
}

impl PendingPages {
    pub fn new(limits: &Limits) -> Self {
        Self {
            writers: BTreeMap::new(),
            size: limits.page_size,
            capacity: limits.prefix_pages,
            wait: limits.prefix_wait_steps,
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
        self.writers
            .entry(s.prefix_cursor)
            .or_default()
            .insert(prompt[start..start + self.size].into());
    }

    pub fn should_wait(&self, s: &Sequence, pages: &[PageHandle]) -> bool {
        if s.prefix_waits >= self.wait || pages.len() >= self.capacity {
            return false;
        }
        let tail = &s.request.prompt[pages.len() * self.size..];
        // An exact hit must still execute a nonempty suffix for sampling.
        tail.len() > self.size
            && self
                .writers
                .get(&pages.last().copied())
                .is_some_and(|set| set.contains(&tail[..self.size]))
    }
}
