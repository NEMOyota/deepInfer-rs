//! Device-independent, single-owner inference control plane.
pub type Token = u32;
pub type Id = u64;
pub type Tick = u64;

#[derive(Clone, Debug)]
pub struct Request {
    pub id: Id,
    pub prompt: Vec<Token>,
    pub max_new_tokens: usize,
    pub eos: Option<Token>,
    pub deadline: Option<Tick>,
}
impl Request {
    pub fn capacity(&self) -> Result<usize, &'static str> {
        if self.prompt.is_empty() {
            return Err("empty prompt");
        }
        self.prompt
            .len()
            .checked_add(self.max_new_tokens)
            .ok_or("context overflow")
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FinishReason {
    Eos,
    Length,
    Cancelled,
    Timeout,
    Closed,
    Rejected(String),
    Failed(String),
    Protocol(String),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RequestState {
    Waiting,
    Active,
    Terminal(FinishReason),
}
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    pub scheduled: usize,
    pub computed: usize,
    pub kv_valid: usize,
    pub generated: usize,
    pub output: usize,
    pub reused: usize,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(feature = "wire", derive(serde::Serialize, serde::Deserialize))]
pub struct PageHandle {
    pub slot: usize,
    pub generation: u64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "wire", derive(serde::Serialize, serde::Deserialize))]
pub enum Phase {
    Prefill,
    Decode,
}
#[derive(Clone, Debug)]
#[cfg_attr(feature = "wire", derive(serde::Serialize, serde::Deserialize))]
pub struct BatchItem {
    pub id: Id,
    pub phase: Phase,
    pub start: usize,
    pub tokens: Vec<Token>,
    pub sample: bool,
    pub generated: usize,
    pub pages: Vec<PageHandle>,
}
#[derive(Clone, Debug)]
#[cfg_attr(feature = "wire", derive(serde::Serialize, serde::Deserialize))]
pub struct BatchPlan {
    pub job: Id,
    pub page_size: usize,
    pub items: Vec<BatchItem>,
}
#[derive(Clone, Copy, Debug)]
pub struct Capabilities {
    pub mixed: bool,
    pub paged_storage: bool,
    pub direct_paged_attention: bool,
    pub max_inflight: usize,
}
#[derive(Clone, Debug)]
pub enum SubmitOutcome {
    Accepted,
    Rejected(String),
    Unknown,
}
#[derive(Clone, Debug)]
pub struct ItemCompletion {
    pub id: Id,
    pub token: Option<Token>,
}
/// Both Ok and Err confirm the device has stopped accessing the entire job.
#[derive(Clone, Debug)]
pub struct Completion {
    pub job: Id,
    pub result: Result<Vec<ItemCompletion>, String>,
}
pub trait Backend {
    /// Permanent failures must stop new admissions. In-flight jobs still need polling.
    fn healthy(&self) -> bool {
        true
    }

    /// Models with several terminal IDs can recognize aliases without
    /// rewriting the sampled token or affecting requests that ignore EOS.
    fn is_eos(&self, expected: Token, sampled: Token) -> bool {
        expected == sampled
    }

    fn capabilities(&self) -> Capabilities;
    fn submit(&mut self, plan: &BatchPlan, now: Tick) -> SubmitOutcome;
    fn poll(&mut self, now: Tick) -> Vec<Completion>;
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn input_contract() {
        let mut r = Request {
            id: 1,
            prompt: vec![],
            max_new_tokens: 0,
            eos: None,
            deadline: None,
        };
        assert!(r.capacity().is_err());
        r.prompt.push(7);
        assert_eq!(r.capacity(), Ok(1));
        r.max_new_tokens = usize::MAX;
        assert!(r.capacity().is_err());
    }
}
mod engine;
pub use engine::*;
mod kv;
pub use kv::*;
mod cost;
mod prefix;
pub use cost::*;
/// Optional drain-only access to backend diagnostics through the engine.
pub trait TraceSource {
    type Entry;
    fn drain_trace(&mut self) -> impl Iterator<Item = Self::Entry>;
}

#[cfg(test)]
mod eos_tests;
