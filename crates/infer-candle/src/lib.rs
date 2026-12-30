//! Synchronous dense Qwen2 and Qwen3 executor for the single-owner inference engine.
mod attention;
mod checkpoint;
#[cfg(feature = "flashinfer")]
mod flash;
#[cfg(feature = "parallel")]
pub mod group;
mod model;
mod runtime;
pub use runtime::Runtime;
#[cfg(feature = "flashinfer")]
mod replay;
mod shard;
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ReplayStats {
    pub primed: u64,
    pub captures: u64,
    pub launches: u64,
    pub eager: u64,
}
pub use attention::Attention;
use candle_core::{DType, Device, Result, Tensor};
use infer_core::*;
use model::Model;
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
};

/// Select the paged CUDA implementation explicitly. The reference mode is always
/// available for a same-binary A/B comparison.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Kernels {
    #[default]
    Reference,
    Scatter,
    Rotary,
    /// Use larger FlashInfer query tiles on packed prefill batches.
    Tiled(TileLimit),
    /// Keep GGUF Q8_0 transformer matrices compressed on SM80+.
    Q8(TileLimit),
    /// Keep the embedding and output tables in Q8_0 too.
    Q8All(TileLimit),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum TileLimit {
    Rows64,
    Rows128,
}

impl Kernels {
    #[cfg(feature = "flashinfer")]
    fn rotary(self) -> bool {
        matches!(
            self,
            Self::Rotary | Self::Tiled(_) | Self::Q8(_) | Self::Q8All(_)
        )
    }

    /// Average packed query length, as in FlashInfer's SM80+ FA2 scheduler.
    /// A pure decode frame uses a fixed tile, including single-token GQA.
    #[cfg(any(feature = "flashinfer", test))]
    fn query_tile(self, tokens: usize, sequences: usize, group: usize) -> usize {
        let (Self::Tiled(limit) | Self::Q8(limit) | Self::Q8All(limit)) = self else {
            return 16;
        };
        if tokens <= sequences || sequences == 0 {
            return 16;
        }
        let packed = tokens.saturating_mul(group) / sequences;
        match (packed, limit) {
            (..=16, _) => 16,
            (17..=64, _) | (_, TileLimit::Rows64) => 64,
            _ => 128,
        }
    }
}

#[test]
fn prefill_and_decode_tiles_are_shape_bounded() {
    let wide = Kernels::Tiled(TileLimit::Rows128);
    let small = Kernels::Tiled(TileLimit::Rows64);
    assert_eq!(wide.query_tile(128, 128, 32), 16);
    assert_eq!(wide.query_tile(32, 8, 4), 16);
    assert_eq!(wide.query_tile(34, 8, 4), 64);
    assert_eq!(wide.query_tile(128, 8, 4), 64);
    assert_eq!(wide.query_tile(130, 8, 4), 128);
    assert_eq!(small.query_tile(1024, 1, 7), 64);
    assert_eq!(Kernels::Rotary.query_tile(1024, 1, 7), 16);
}

/// Precision of the vocabulary projection, independent of graph selection.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Projection {
    #[default]
    Model,
    /// CUDA projection emits FP32 logits directly from FP16 operands.
    Float,
    /// Per-rank FP32 scores and a global (score, token) maximum for greedy TP.
    Sharded,
}

pub struct CandleBackend {
    #[cfg(feature = "flashinfer")]
    replay: Option<replay::Replay>,
    stats: ReplayStats,
    model: Model,
    page_size: usize,
    slots: Vec<(u64, usize)>,
    attention: Attention,
    pending: Option<Completion>,
    sync_pending: bool,
    logits: Option<Tensor>,
}
impl CandleBackend {
    /// Loads a single file or indexed Hugging Face safetensors shards.
    pub fn load(
        dir: &Path,
        device: Device,
        attention: Attention,
        pages: usize,
        page_size: usize,
    ) -> Result<Self> {
        Self::load_with_kernels(dir, device, attention, pages, page_size, Kernels::Reference)
    }
    pub fn load_with_kernels(
        dir: &Path,
        device: Device,
        attention: Attention,
        pages: usize,
        page_size: usize,
        kernels: Kernels,
    ) -> Result<Self> {
        Self::load_rank(
            dir,
            device,
            attention,
            pages,
            page_size,
            kernels,
            shard::Parallel::default(),
        )
    }

    fn load_rank(
        dir: &Path,
        device: Device,
        attention: Attention,
        pages: usize,
        page_size: usize,
        kernels: Kernels,
        parallel: shard::Parallel,
    ) -> Result<Self> {
        if kernels != Kernels::Reference && attention != Attention::FlashInfer {
            candle_core::bail!("device kernels require FlashInfer")
        }
        let dtype = if device.is_cuda() {
            DType::F16
        } else {
            DType::F32
        };
        let (config, weights) = checkpoint::Checkpoint::load(dir, dtype, &device)?;
        config.validate()?;
        if pages == 0
            || page_size == 0
            || pages
                .checked_mul(page_size)
                .is_none_or(|n| n > i32::MAX as usize)
        {
            candle_core::bail!("invalid KV capacity")
        }
        if attention == Attention::FlashInfer
            && (!device.is_cuda()
                || !cfg!(feature = "flashinfer")
                || !matches!(config.dim(), 64 | 128))
        {
            candle_core::bail!(
                "FlashInfer requires CUDA, the flashinfer feature and head_dim=64 or 128"
            )
        }
        #[cfg(feature = "flashinfer")]
        if attention == Attention::FlashInfer {
            let (major, minor) = device
                .as_cuda_device()?
                .cuda_stream()
                .context()
                .compute_capability()
                .map_err(candle_core::Error::wrap)?;
            let built_for = env!("INFER_FLASH_MIN_SM")
                .parse::<i32>()
                .map_err(candle_core::Error::wrap)?;
            if 10 * major + minor < built_for {
                candle_core::bail!(
                    "FlashInfer was compiled for SM{built_for}, device is SM{major}{minor}"
                )
            }
        }
        let model = Model::load(
            config,
            weights.root(),
            pages,
            page_size,
            attention,
            kernels,
            parallel,
        )?;
        Ok(Self {
            #[cfg(feature = "flashinfer")]
            replay: None,
            stats: ReplayStats::default(),
            model,
            page_size,
            slots: vec![(0, 0); pages],
            attention,
            pending: None,
            sync_pending: false,
            logits: None,
        })
    }
    /// Set before capture so eager execution and all replay frames agree.
    pub fn with_projection(self, policy: Projection) -> Result<Self> {
        if self.pending.is_some() || self.slots.iter().any(|s| s.0 != 0) {
            candle_core::bail!("set the projection before inference")
        }
        #[cfg(feature = "flashinfer")]
        {
            if self.replay.is_some() {
                candle_core::bail!("set the projection before graph setup")
            }
        }
        if policy == Projection::Sharded {
            candle_core::bail!("sharded vocabulary requires GroupConfig")
        }
        if policy == Projection::Float
            && (!cfg!(feature = "flashinfer") || self.attention != Attention::FlashInfer)
        {
            candle_core::bail!("float projection requires the FlashInfer CUDA backend")
        }
        let mut backend = self;
        backend.model.projection = policy;
        Ok(backend)
    }
    pub fn replay_stats(&self) -> ReplayStats {
        self.stats
    }

    /// Request exact-width decode capture on this backend. No graph is created
    /// for prefill, mixed work, or a width outside this explicit set.
    pub fn with_decode_graphs(self, widths: &[usize]) -> Result<Self> {
        #[cfg(feature = "flashinfer")]
        {
            let mut b = self;
            if b.model.device.is_cuda()
                && b.model
                    .device
                    .as_cuda_device()?
                    .cuda_stream()
                    .context()
                    .is_managing_stream_synchronization()
            {
                candle_core::bail!("decode graphs require a dedicated single-stream CUDA context")
            }
            if b.pending.is_some() || b.replay.is_some() || !b.model.kernel_mode().rotary() {
                candle_core::bail!("graphs need a fresh rotary backend")
            }
            b.replay = Some(replay::Replay::new(widths, b.slots.len())?);
            Ok(b)
        }
        #[cfg(not(feature = "flashinfer"))]
        {
            let _ = widths;
            candle_core::bail!("rebuild with --features flashinfer")
        }
    }
    pub fn fence_error(&self) -> Option<&str> {
        if self.sync_pending {
            self.pending
                .as_ref()?
                .result
                .as_ref()
                .err()
                .map(String::as_str)
        } else {
            None
        }
    }
    pub fn eos(&self) -> Option<Token> {
        self.model.config.eos_token_id
    }
    /// Rows correspond to sampling items, in plan order. Replaced on the next accepted job.
    pub fn last_logits(&self) -> Option<&Tensor> {
        self.logits.as_ref()
    }
    fn writes(&self, p: &BatchPlan) -> Result<BTreeMap<usize, (u64, usize)>> {
        if self.pending.is_some() || p.page_size != self.page_size || p.items.is_empty() {
            candle_core::bail!("busy backend, empty batch or incompatible page size")
        }
        let mut writes = BTreeMap::new();
        let mut ids = BTreeSet::new();
        let mut reads = BTreeSet::new();
        for i in &p.items {
            let end = i
                .start
                .checked_add(i.tokens.len())
                .ok_or_else(|| candle_core::Error::Msg("position overflow".into()))?;
            if !ids.insert(i.id)
                || i.tokens.is_empty()
                || end > self.model.config.max_position_embeddings
                || i.tokens
                    .iter()
                    .any(|t| *t as usize >= self.model.config.vocab_size)
                || i.pages.len() != end.div_ceil(p.page_size)
            {
                candle_core::bail!(
                    "invalid request, position, token or block table for {}",
                    i.id
                )
            }
            let mut distinct = BTreeSet::new();
            for (n, h) in i.pages.iter().enumerate() {
                let Some(&(old, valid)) = self.slots.get(h.slot) else {
                    candle_core::bail!("page outside physical pool")
                };
                if h.generation == 0 || h.generation < old || !distinct.insert(h.slot) {
                    candle_core::bail!("stale or aliased page")
                }
                let start = n * p.page_size;
                let prefix = i.start.saturating_sub(start).min(p.page_size);
                let stop = (end - start).min(p.page_size);
                let valid = if old == h.generation { valid } else { 0 };
                if valid != prefix {
                    candle_core::bail!("KV frontier mismatch in slot {}", h.slot)
                }
                if prefix == stop {
                    if writes.contains_key(&h.slot) {
                        candle_core::bail!("read/write page conflict")
                    }
                    reads.insert(h.slot);
                } else if reads.contains(&h.slot)
                    || writes.insert(h.slot, (h.generation, stop)).is_some()
                {
                    candle_core::bail!("multiple users of writable page")
                }
            }
        }
        Ok(writes)
    }
    fn forward(&mut self, p: &BatchPlan) -> Result<Option<Tensor>> {
        #[cfg(feature = "flashinfer")]
        if let Some(replay) = &mut self.replay
            && replay.eligible(p)
        {
            return replay.execute(&self.model, p, &mut self.stats).map(Some);
        }
        self.stats.eager += 1;
        self.model.forward(p)
    }
    fn execute(&mut self, p: &BatchPlan) -> Result<Vec<ItemCompletion>> {
        self.logits = self.forward(p)?;
        let sampled = match &self.logits {
            #[cfg(feature = "parallel")]
            Some(rows) if self.model.projection == Projection::Sharded => {
                let comm = self.model.parallel.comm.as_ref();
                let ids = flash::select::pick(rows, comm)?;
                if let Some(comm) = comm.filter(|_| self.model.parallel.collect_logits) {
                    self.logits = Some(flash::select::gather(rows, comm)?);
                }
                ids
            }
            Some(rows) => rows.argmax(1)?.to_vec1::<u32>()?,
            None => vec![],
        };
        let mut tokens = sampled.into_iter();
        Ok(p.items
            .iter()
            .map(|i| ItemCompletion {
                id: i.id,
                token: if i.sample { tokens.next() } else { None },
            })
            .collect())
    }
}
impl Backend for CandleBackend {
    fn healthy(&self) -> bool {
        !self.sync_pending
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            mixed: true,
            paged_storage: true,
            direct_paged_attention: self.attention == Attention::FlashInfer,
            max_inflight: 1,
        }
    }
    fn submit(&mut self, p: &BatchPlan, _: Tick) -> SubmitOutcome {
        let writes = match self.writes(p) {
            Ok(w) => w,
            Err(e) => return SubmitOutcome::Rejected(e.to_string()),
        };
        self.logits = None;
        let mut result = self.execute(p).map_err(|e| e.to_string());
        // A failed forward may already have issued writes. Fail closed until a fence succeeds.
        let outcome = match self.model.device.synchronize() {
            Ok(()) => SubmitOutcome::Accepted,
            Err(error) => {
                self.sync_pending = true;
                let prior = result.err().map(|e| format!("{e}; ")).unwrap_or_default();
                result = Err(format!("{prior}device synchronization failed: {error}"));
                SubmitOutcome::Unknown
            }
        };
        for (slot, (generation, end)) in writes {
            self.slots[slot] = (generation, if result.is_ok() { end } else { 0 });
        }
        self.pending = Some(Completion { job: p.job, result });
        outcome
    }
    fn poll(&mut self, _: Tick) -> Vec<Completion> {
        if self.sync_pending {
            if self.model.device.synchronize().is_err() {
                return vec![];
            }
            self.sync_pending = false
        }
        self.pending.take().into_iter().collect()
    }
}

#[cfg(all(test, feature = "flashinfer"))]
mod device_tests;
