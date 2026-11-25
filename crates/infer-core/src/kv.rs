use crate::PageHandle;
#[derive(Default, Clone, Copy, Debug)]
struct Slot {
    generation: u64,
    owners: usize,
    cache: usize,
    leases: usize,
}
impl Slot {
    fn live(&self) -> bool {
        self.owners + self.cache + self.leases > 0
    }
}
#[derive(Clone, Copy)]
pub enum Reference {
    Owner,
    Cache,
    Lease,
}
pub struct KvManager {
    slots: Vec<Slot>,
    free: Vec<usize>,
    pub page_size: usize,
    pub peak: usize,
}
impl KvManager {
    pub fn new(count: usize, page_size: usize) -> Self {
        assert!(page_size > 0);
        Self {
            slots: vec![Slot::default(); count],
            free: (0..count).rev().collect(),
            page_size,
            peak: 0,
        }
    }
    pub fn free(&self) -> usize {
        self.free.len()
    }
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }
    pub fn leases(&self) -> usize {
        self.slots.iter().map(|s| s.leases).sum()
    }
    pub fn reserve(&mut self, count: usize) -> Option<Vec<PageHandle>> {
        if count > self.free.len() {
            return None;
        }
        let pages = (0..count)
            .map(|_| {
                let slot = self.free.pop().unwrap();
                let s = &mut self.slots[slot];
                s.generation = s
                    .generation
                    .checked_add(1)
                    .expect("page generation exhausted");
                s.owners = 1;
                PageHandle {
                    slot,
                    generation: s.generation,
                }
            })
            .collect();
        self.peak = self.peak.max(self.capacity() - self.free());
        Some(pages)
    }
    fn slot(&mut self, h: PageHandle) -> Option<&mut Slot> {
        self.slots
            .get_mut(h.slot)
            .filter(|s| s.generation == h.generation && s.live())
    }
    fn counter(s: &mut Slot, r: Reference) -> &mut usize {
        match r {
            Reference::Owner => &mut s.owners,
            Reference::Lease => &mut s.leases,
            Reference::Cache => &mut s.cache,
        }
    }
    pub fn retain(&mut self, h: PageHandle, r: Reference) -> bool {
        let Some(s) = self.slot(h) else { return false };
        *Self::counter(s, r) += 1;
        true
    }
    pub fn release(&mut self, h: PageHandle, r: Reference) -> bool {
        let Some(s) = self.slot(h) else { return false };
        let n = Self::counter(s, r);
        if *n == 0 {
            return false;
        }
        *n -= 1;
        if !s.live() {
            self.free.push(h.slot)
        }
        true
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn randomized_reserve_rollback_and_recycle() {
        let mut kv = KvManager::new(9, 4);
        let mut owned = Vec::new();
        let mut seed = 17u32;
        for _ in 0..500 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            if seed.is_multiple_of(3) && !owned.is_empty() {
                let old = owned.pop().unwrap();
                assert!(kv.release(old, Reference::Owner));
                assert!(!kv.retain(old, Reference::Owner))
            } else {
                let n = (seed % 5) as usize;
                let free = kv.free();
                if let Some(p) = kv.reserve(n) {
                    owned.extend(p)
                } else {
                    assert!(free < n);
                    assert_eq!(kv.free(), free)
                }
            }
            assert_eq!(kv.free() + owned.len(), 9)
        }
    }
}
