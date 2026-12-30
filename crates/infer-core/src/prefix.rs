//! A page trie for one immutable engine namespace. Each edge stores exactly
//! one page of token IDs. The cache reference pins the node's physical handle,
//! so an evicted cursor can never match a different generation of the slot.
use crate::{KvManager, PageHandle, Reference, Token};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

type Edges = BTreeMap<Arc<[Token]>, PageHandle>;

struct Node {
    parent: Option<PageHandle>,
    key: Arc<[Token]>,
    children: Edges,
    used: u64,
}

#[derive(Default)]
pub(crate) struct PrefixCache {
    root: Edges,
    nodes: BTreeMap<PageHandle, Node>,
    leaves: BTreeSet<(u64, PageHandle)>,
    clock: u64,
}

impl PrefixCache {
    fn edges(&self, parent: Option<PageHandle>) -> Option<&Edges> {
        match parent {
            None => Some(&self.root),
            Some(h) => Some(&self.nodes.get(&h)?.children),
        }
    }

    fn hit_pages<'a>(
        &'a self,
        prompt: &'a [Token],
        size: usize,
    ) -> impl Iterator<Item = PageHandle> + 'a {
        // Retain a nonempty suffix to produce logits, even for an exact hit.
        let n = prompt.len().saturating_sub(1) / size;
        prompt.chunks_exact(size).take(n).scan(None, |parent, key| {
            let h = *self.edges(*parent)?.get(key)?;
            *parent = Some(h);
            Some(h)
        })
    }

    pub fn cached_tokens(&self, prompt: &[Token], size: usize) -> usize {
        self.hit_pages(prompt, size).count() * size
    }

    fn stamp(&mut self) -> u64 {
        self.clock = self.clock.checked_add(1).expect("cache clock exhausted");
        self.clock
    }

    fn touch(&mut self, h: PageHandle, used: u64) {
        let node = self.nodes.get_mut(&h).unwrap();
        if node.children.is_empty() {
            self.leaves.remove(&(node.used, h));
            self.leaves.insert((used, h));
        }
        node.used = used;
    }

    pub fn lookup(&mut self, prompt: &[Token], size: usize) -> Vec<PageHandle> {
        let pages: Vec<_> = self.hit_pages(prompt, size).collect();
        if !pages.is_empty() {
            let used = self.stamp();
            for &h in &pages {
                self.touch(h, used);
            }
        }
        pages
    }

    pub fn evict(&mut self, kv: &mut KvManager) -> bool {
        self.evict_except(kv, None)
    }

    fn evict_except(&mut self, kv: &mut KvManager, protected: Option<PageHandle>) -> bool {
        let Some(&item) = self.leaves.iter().find(|(_, h)| Some(*h) != protected) else {
            return false;
        };
        self.leaves.remove(&item);
        let h = item.1;
        let victim = self.nodes.remove(&h).unwrap();
        debug_assert!(victim.children.is_empty());
        let child = if let Some(parent) = victim.parent {
            let node = self.nodes.get_mut(&parent).unwrap();
            let removed = node.children.remove(&victim.key);
            if node.children.is_empty() {
                self.leaves.insert((node.used, parent));
            }
            removed
        } else {
            self.root.remove(&victim.key)
        };
        debug_assert_eq!(child, Some(h));
        assert!(kv.release(h, Reference::Cache));
        true
    }

    /// Return the canonical handle for the next page, or stop extending if
    /// another request evicted this prefix while its owner was in flight.
    pub fn publish(
        &mut self,
        parent: Option<PageHandle>,
        tokens: &[Token],
        h: PageHandle,
        limit: usize,
        kv: &mut KvManager,
    ) -> Option<PageHandle> {
        if limit == 0 {
            return None;
        }
        if let Some(&existing) = self.edges(parent)?.get(tokens) {
            let used = self.stamp();
            self.touch(existing, used);
            return Some(existing);
        }
        if self.nodes.len() == limit && !self.evict_except(kv, parent) {
            return None;
        }
        assert!(kv.retain(h, Reference::Cache));
        let key: Arc<[Token]> = tokens.into();
        let used = self.stamp();
        let edges = if let Some(parent) = parent {
            let node = self.nodes.get_mut(&parent).unwrap();
            if node.children.is_empty() {
                self.leaves.remove(&(node.used, parent));
            }
            &mut node.children
        } else {
            &mut self.root
        };
        edges.insert(key.clone(), h);
        assert!(
            self.nodes
                .insert(
                    h,
                    Node {
                        parent,
                        key,
                        used,
                        children: Edges::new()
                    }
                )
                .is_none()
        );
        self.leaves.insert((used, h));
        Some(h)
    }
}
