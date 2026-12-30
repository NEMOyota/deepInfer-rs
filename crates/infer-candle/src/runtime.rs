//! The host engine uses one interface for a local device or a supervised group.
use crate::{CandleBackend, ReplayStats};
use candle_core::Tensor;
use infer_core::{Backend, BatchPlan, Capabilities, Completion, SubmitOutcome, Tick};

pub enum Runtime {
    Local(Box<CandleBackend>),
    #[cfg(feature = "parallel")]
    Group(Box<crate::group::GroupBackend>),
}

macro_rules! dispatch {
    ($session:expr, $f:ident($($arg:expr),*)) => {
        match $session {
            Runtime::Local(inner)=>inner.$f($($arg),*),
            #[cfg(feature="parallel")]
            Runtime::Group(inner)=>inner.$f($($arg),*),
        }
    }
}

impl Runtime {
    pub fn eos(&self) -> Option<u32> {
        dispatch!(self, eos())
    }
    pub fn last_logits(&self) -> Option<&Tensor> {
        dispatch!(self, last_logits())
    }
    pub fn replay_stats(&self) -> ReplayStats {
        dispatch!(self, replay_stats())
    }
    pub fn fence_error(&self) -> Option<&str> {
        dispatch!(self, fence_error())
    }
}

impl Backend for Runtime {
    fn healthy(&self) -> bool {
        dispatch!(self, healthy())
    }

    fn capabilities(&self) -> Capabilities {
        dispatch!(self, capabilities())
    }
    fn submit(&mut self, plan: &BatchPlan, now: Tick) -> SubmitOutcome {
        dispatch!(self, submit(plan, now))
    }
    fn poll(&mut self, now: Tick) -> Vec<Completion> {
        dispatch!(self, poll(now))
    }
}
