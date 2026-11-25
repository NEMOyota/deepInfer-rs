use crate::*;
use std::collections::BTreeMap;
/// Each index entry owns one complete, immutable page. Its key includes all preceding tokens.
#[derive(Default)]
pub(crate) struct PrefixCache {
    pages: BTreeMap<(String, Vec<Token>), PageHandle>,
}
impl PrefixCache {
    pub fn lookup(&self, ns: &str, prompt: &[Token], size: usize) -> Vec<PageHandle> {
        (1..=(prompt.len() - 1) / size)
            .map_while(|n| {
                self.pages
                    .get(&(ns.to_owned(), prompt[..n * size].to_vec()))
                    .copied()
            })
            .collect()
    }
    pub fn evict(&mut self, kv: &mut KvManager) -> bool {
        let Some((_, page)) = self.pages.pop_last() else {
            return false;
        };
        assert!(kv.release(page, Reference::Cache));
        true
    }
    pub fn publish(
        &mut self,
        ns: &str,
        prefix: &[Token],
        h: PageHandle,
        limit: usize,
        kv: &mut KvManager,
    ) {
        if limit == 0 {
            return;
        }
        let key = (ns.to_owned(), prefix.to_vec());
        if self.pages.contains_key(&key) {
            return;
        }
        if self.pages.len() == limit {
            self.evict(kv);
        }
        assert!(kv.retain(h, Reference::Cache));
        self.pages.insert(key, h);
    }
}
