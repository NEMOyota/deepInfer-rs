//! Text inference with contiguous layer partitions. Session runs one
//! sequence at a time. Pipeline shares weights and scratch across slots,
//! keeping their recurrent history and KV state separate.
use super::*;
use crate::qwen4::{
    HIDDEN, History, INPUT_BYTES, LAYERS, LayerSplit, MAX_CHUNK, MAX_CONTEXT, TextLayout,
};
use layer::{Head, Input, Layer, Scratch, Slots};
use std::ops::Range;
use storage::Loader;
#[cfg(test)]
mod attn_test;
mod ffi;
mod grouped;
mod layer;
mod link;
mod pipeline;
mod states;
mod storage;
pub use pipeline::{Pipeline, Ticket};
mod uploads;

// One (id, score) pair per CUDA block and one for the final reduction.
const OUTPUT_WORDS: usize = 2 * (256 + 1);
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Greedy {
    pub id: u32,
    pub logit: f32,
}
fn reduce_scores(
    rank: &Rank,
    logits: &storage::Buffer<f32>,
    work: &storage::Buffer<u32>,
) -> Result<()> {
    reduce_rows(rank, logits, work, logits.len(), 1)
}
fn reduce_rows(
    rank: &Rank,
    logits: &storage::Buffer<f32>,
    work: &storage::Buffer<u32>,
    n: usize,
    rows: usize,
) -> Result<()> {
    if n == 0
        || n > i32::MAX as usize - 65536
        || !(1..=32).contains(&rows)
        || work.len() < OUTPUT_WORDS * rows
        || logits.len() < n * rows
    {
        candle_core::bail!("bad vocabulary or greedy reduction storage")
    }
    // SAFETY: each row has its own n inputs and 257 pairs of scratch.
    check(unsafe {
        ffi::infer_four_best(
            logits.ptr(),
            n as _,
            work.ptr(),
            rank.stream.cu_stream().cast(),
            rows as _,
        )
    })?;
    Ok(())
}
fn argmax(
    rank: &Rank,
    logits: &storage::Buffer<f32>,
    work: &storage::Buffer<u32>,
) -> Result<Greedy> {
    reduce_scores(rank, logits, work)?;
    let words = work.read(rank, 2)?;
    choice(&words, logits.len())
}
fn choice(words: &[u32], n: usize) -> Result<Greedy> {
    let best = Greedy {
        id: words[0],
        logit: f32::from_bits(words[1]),
    };
    if !best.logit.is_finite() || best.id as usize >= n {
        candle_core::bail!("invalid Qwen4 scores")
    }
    Ok(best)
}

/// Which reduction order the model uses for a sequence. Choose before
/// creating the CUDA Graph. Switching order mid-sequence invalidates state.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ReductionOrder {
    /// Allow shape-dependent tiling for prompt throughput.
    #[default]
    Adaptive,
    /// Assign K fragments to the same warps in prefill and decode.
    /// Intended for testing chunk equivalence on a single hardware target.
    Fixed,
}

struct Stage<'r> {
    graphs: Vec<CudaGraph>,
    group: Option<grouped::GroupStage>,
    rank: &'r Rank,
    input: Option<Input>,
    layers: Vec<Layer<'r>>,
    head: Option<Head>,
    scratch: Scratch,
}
impl<'r> Stage<'r> {
    fn load(
        r: &'r Rank,
        db: &Checkpoint,
        range: Range<usize>,
        max_chunk: usize,
        vocab: usize,
        order: ReductionOrder,
        slots: usize,
    ) -> Result<Self> {
        let mut staging = staging::Staging::new(r)?;
        let mut l = Loader {
            staging: &mut staging,
            rank: r,
            db,
            prefix: String::new(),
        };
        let start = range.start == 0;
        let end = range.end == LAYERS;
        let input = start.then(|| Input::load(&mut l, vocab)).transpose()?;
        let layers = range
            .map(|i| Layer::load(r, db, i, l.staging, slots))
            .collect::<Result<Vec<_>>>()?;
        let head = end.then(|| Head::load(&mut l, vocab)).transpose()?;
        let scratch = Scratch::new(r, max_chunk, vocab, order)?;
        r.synchronize()?;
        Ok(Self {
            graphs: Vec::new(),
            group: None,
            rank: r,
            input,
            layers,
            head,
            scratch,
        })
    }
    fn enter(&self) -> Result<()> {
        self.rank
            .stream
            .context()
            .bind_to_thread()
            .map_err(Error::wrap)
    }
    fn submit(&mut self, m: usize, output: bool, slot: usize) -> Result<()> {
        self.layers_forward(m, Slots::Sequence(slot))?;
        if output && let Some(head) = &self.head {
            head.run(&mut self.scratch, m)?;
        }
        Ok(())
    }
    fn layers_forward(&mut self, m: usize, slot: Slots) -> Result<()> {
        let b = &mut self.scratch;
        if let Some(embedding) = &self.input {
            embedding.run(b, m)?;
        }
        for layer in &mut self.layers {
            layer.forward(b, m, slot)?;
        }
        Ok(())
    }
    fn forward(&mut self, m: usize, _start: usize, output: bool, slot: usize) -> Result<bool> {
        #[cfg(feature = "snapshots")]
        if let Some((_, pos)) = &mut self.scratch.snapshot {
            *pos = _start;
        }
        if m == 1
            && let Some(graph) = self.graphs.get(slot)
        {
            graph.launch().map_err(Error::wrap)?;
            Ok(true)
        } else {
            self.submit(m, output, slot)?;
            Ok(false)
        }
    }
}
impl Drop for Stage<'_> {
    fn drop(&mut self) {
        let _ = self.enter();
        let _ = self.rank.synchronize();
    }
}

fn load_stages<'r>(
    db: &Checkpoint,
    ranks: &'r [Rank],
    max_chunk: usize,
    order: ReductionOrder,
    slots: usize,
    split: &LayerSplit,
) -> Result<(TextLayout, Vec<Stage<'r>>)> {
    if ranks.len() != split.stages().len() || !(1..=MAX_CHUNK).contains(&max_chunk) {
        candle_core::bail!("invalid layer partition or chunk limit")
    }
    let layout = TextLayout::open(db)?;
    let full = db.shape()?.partition(1, 1, 0)?;
    let mut stages = vec![];
    for (r, range) in ranks.iter().zip(split.stages()) {
        if r.part != full {
            candle_core::bail!("this layer split needs full local experts")
        }
        r.stream.context().bind_to_thread().map_err(Error::wrap)?;
        stages.push(Stage::load(
            r,
            db,
            range.clone(),
            max_chunk,
            layout.vocabulary(),
            order,
            slots,
        )?);
    }
    Ok((layout, stages))
}

pub struct Session<'r> {
    layout: TextLayout,
    history: History,
    cursor: usize,
    max_chunk: usize,
    chunk_limit: usize,
    poisoned: bool,
    stages: Vec<Stage<'r>>,
    links: Vec<link::Link>,
    // Declared after stages so all streams drain before the host storage is released.
    uploads: Option<uploads::Uploads>,
}
impl<'r> Session<'r> {
    /// Supply independent ranks with complete local experts. Each stage
    /// includes a contiguous interval of layers and transfers four streams
    /// once at the stage boundary. No per-layer all-reduce is required.
    pub fn load(db: &Checkpoint, ranks: &'r [Rank], max_chunk: usize) -> Result<Self> {
        Self::load_with_order(db, ranks, max_chunk, ReductionOrder::Adaptive)
    }
    pub fn load_with_order(
        db: &Checkpoint,
        ranks: &'r [Rank],
        max_chunk: usize,
        order: ReductionOrder,
    ) -> Result<Self> {
        let (layout, stages) = load_stages(
            db,
            ranks,
            max_chunk,
            order,
            1,
            &LayerSplit::even(ranks.len())?,
        )?;
        Ok(Self {
            layout,
            history: History::default(),
            cursor: 0,
            max_chunk,
            poisoned: false,
            stages,
            links: Vec::new(),
            chunk_limit: max_chunk,
            uploads: None,
        })
    }
    /// Queue transfers between neighboring stages with cross-device
    /// CUDA events. Reserve one portable host slab per edge before inference.
    /// If pinning fails the original synchronous path remains available.
    pub fn enable_pipeline(&mut self) -> Result<()> {
        if self.poisoned || self.cursor != 0 || !self.links.is_empty() || self.stages.len() < 2 {
            candle_core::bail!("expected a fresh multi-stage session")
        }
        self.links = self
            .stages
            .windows(2)
            .map(|ab| link::Link::new(ab[0].rank, ab[1].rank, self.max_chunk))
            .collect::<Result<_>>()?;
        Ok(())
    }

    /// Limit prompt chunks without changing the allocated buffers or graphs.
    /// Only valid before the first token or after a reset.
    pub fn set_chunk_limit(&mut self, n: usize) -> Result<()> {
        if self.poisoned || self.cursor != 0 || n == 0 || n > self.max_chunk {
            candle_core::bail!("expected a fresh session and a valid prompt chunk limit")
        }
        self.chunk_limit = n;
        Ok(())
    }

    /// Pin inputs to enqueue an entire pipeline without pageable host copies.
    pub fn enable_staged_inputs(&mut self) -> Result<()> {
        if self.poisoned || self.cursor != 0 || self.links.is_empty() || self.uploads.is_some() {
            candle_core::bail!("expected a fresh pipelined session")
        }
        self.uploads = Some(uploads::Uploads::new(self.stages[0].rank)?);
        Ok(())
    }

    /// Save diagnostic activations to a fresh directory during an eager run.
    /// Enabling snapshots synchronizes GPU work at each layer boundary.
    #[cfg(feature = "snapshots")]
    pub fn enable_snapshots(&mut self, root: &std::path::Path) -> Result<()> {
        if self.cursor != 0 || self.stages.iter().any(|s| !s.graphs.is_empty()) {
            candle_core::bail!("a snapshot run requires a fresh eager session")
        }
        std::fs::create_dir(root)?;
        for stage in &mut self.stages {
            stage.scratch.snapshot = Some((root.into(), 0));
        }
        Ok(())
    }
    pub fn eos(&self) -> u32 {
        self.layout.eos()
    }
    pub fn position(&self) -> usize {
        self.cursor
    }
    pub fn reset(&mut self) -> Result<()> {
        self.poisoned = true;
        for stage in &mut self.stages {
            stage.enter()?;
            for layer in &mut stage.layers {
                layer.reset(stage.rank, 0)?;
            }
            stage.rank.synchronize()?;
        }
        self.cursor = 0;
        self.history = History::default();
        self.poisoned = false;
        Ok(())
    }
    /// Run one eager token, capture the identical enqueue path, then clear
    /// recurrent state. Only available at the beginning of a sequence.
    pub fn capture_decode(&mut self, seed: u32) -> Result<()> {
        if self.cursor != 0 || self.stages.iter().any(|s| !s.graphs.is_empty()) {
            candle_core::bail!("capture requires a new session")
        }
        #[cfg(feature = "snapshots")]
        if self.stages.iter().any(|s| s.scratch.snapshot.is_some()) {
            candle_core::bail!("cannot capture diagnostic copies")
        }
        self.forward(&[seed])?;
        self.poisoned = true;
        let mut graphs = Vec::new();
        for stage in &mut self.stages {
            stage.enter()?;
            graphs.push(stage.rank.capture(|| stage.submit(1, true, 0))?);
        }
        for (stage, graph) in self.stages.iter_mut().zip(graphs) {
            stage.graphs.push(graph);
        }
        self.reset()
    }
    /// Return full logits for the last supplied token. Invalid host input
    /// cannot change state. An asynchronous error requires a reset.
    /// Larger inputs split internally at the configured chunk size. Only the
    /// final chunk needs logits and synchronization with the application.
    pub fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        self.step(ids, |stage| {
            let logits = &stage.scratch.logits;
            let output = logits.read(stage.rank, logits.len())?;
            if !output.iter().all(|x| x.is_finite()) {
                candle_core::bail!("non-finite Qwen4 logits")
            }
            Ok(output)
        })
    }
    /// Reduce the full vocabulary on the last GPU. The two result words
    /// include a finite check over every logit and a stable token-ID tie break.
    pub fn greedy(&mut self, ids: &[u32]) -> Result<Greedy> {
        self.step(ids, |s| argmax(s.rank, &s.scratch.logits, &s.scratch.best))
    }
    fn step<T>(&mut self, ids: &[u32], read: impl FnOnce(&Stage<'r>) -> Result<T>) -> Result<T> {
        if self.poisoned || ids.is_empty() || ids.len() > MAX_CONTEXT - self.cursor {
            candle_core::bail!("invalid sequence or decoder state")
        }
        // Resolve and validate the entire prompt before touching recurrent state.
        let limit = self.chunk_limit;
        let mut owned = Vec::new();
        let features = if let Some(pinned) = self.uploads.as_mut() {
            pinned.prepare(ids)?
        } else {
            owned.resize(ids.len() * INPUT_BYTES, 0);
            owned.as_mut_slice()
        };
        let mut next = self.history;
        for (part, bytes) in ids
            .chunks(limit)
            .zip(features.chunks_mut(INPUT_BYTES * limit))
        {
            next = self.layout.lookup(next, part, bytes)?;
        }
        self.poisoned = true;
        for (i, part) in ids.chunks(limit).enumerate() {
            let offset = i * limit;
            let end = offset + part.len();
            let bytes = if owned.is_empty() {
                &[]
            } else {
                &owned[INPUT_BYTES * offset..INPUT_BYTES * end]
            };
            enqueue(
                &mut self.stages,
                &mut self.links,
                Chunk {
                    ids: part,
                    features: bytes,
                    staged: self.uploads.as_ref(),
                    cursor: self.cursor,
                    start: self.cursor + offset,
                    slot: 0,
                    output: end == ids.len(),
                },
            )?;
        }
        let output = read(self.stages.last().expect("checked nonempty ranks"))?;
        // A dependency orders copies but does not propagate remote device
        // errors. Check every producer before publishing new history.
        if !self.links.is_empty() {
            for stage in &self.stages[..self.stages.len() - 1] {
                stage.rank.synchronize()?;
            }
        }
        self.history = next;
        self.cursor += ids.len();
        self.poisoned = false;
        Ok(output)
    }
}
struct Chunk<'a> {
    ids: &'a [u32],
    features: &'a [u8],
    staged: Option<&'a uploads::Uploads>,
    cursor: usize,
    start: usize,
    slot: usize,
    output: bool,
}
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Dispatch {
    graph: u64,
    eager: u64,
}

fn enqueue(
    stages: &mut [Stage<'_>],
    links: &mut [link::Link],
    chunk: Chunk<'_>,
) -> Result<Dispatch> {
    let Chunk {
        ids,
        features,
        staged,
        cursor,
        start,
        slot,
        output,
    } = chunk;
    let m = ids.len();
    let mut stats = Dispatch::default();
    for i in 0..stages.len() {
        let (prev, rest) = stages.split_at_mut(i);
        let stage = &mut rest[0];
        stage.enter()?;
        if let Some(pinned) = staged {
            pinned.enqueue(stage, start, start - cursor, m)?;
        } else {
            stage.scratch.pos.upload(stage.rank, &[start as i32])?;
            if i == 0 {
                stage.scratch.id.upload(stage.rank, ids)?;
                stage.scratch.bytes.upload(stage.rank, features)?;
            }
        }
        if let Some(src) = prev.last() {
            if links.is_empty() {
                let host = src.scratch.hidden.read(src.rank, m * 4 * HIDDEN)?;
                stage.enter()?;
                stage.scratch.hidden.upload(stage.rank, &host)?;
            } else {
                links[i - 1].copy(&src.scratch.hidden, &mut stage.scratch.hidden, m)?;
            }
        }
        if stage.forward(m, start, output, slot)? {
            stats.graph += 1;
        } else {
            stats.eager += 1;
        }
    }
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExpertShape;
    use storage::Buffer;

    #[test]
    #[ignore = "requires an SM80+ GPU"]
    fn greedy_rejects_nonfinite_and_breaks_ties_by_token() -> Result<()> {
        let shape = ExpertShape {
            experts: 1,
            top: 1,
            hidden: 256,
            intermediate: 256,
        };
        let rank = Rank::new(0, shape.partition(1, 1, 0)?, None)?;
        let work = Buffer::zeros(&rank, OUTPUT_WORDS)?;
        for n in [1, 31, 257, 2048, 65537, 248320] {
            let mut host = vec![-3f32; n];
            let mut gpu = Buffer::new(&rank, &host)?;
            assert_eq!(argmax(&rank, &gpu, &work)?, Greedy { id: 0, logit: -3. });
            let last = n - 1;
            host[last] = 0.;
            gpu.upload(&rank, &host)?;
            assert_eq!(argmax(&rank, &gpu, &work)?.id, last as u32);
            host[last / 3] = -0.;
            gpu.upload(&rank, &host)?;
            let got = argmax(&rank, &gpu, &work)?;
            assert_eq!(got.id, (last / 3) as u32);
            assert!(got.logit.is_sign_negative());
            for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
                host[last] = bad;
                gpu.upload(&rank, &host)?;
                assert!(argmax(&rank, &gpu, &work).is_err());
            }
        }
        Ok(())
    }
}
