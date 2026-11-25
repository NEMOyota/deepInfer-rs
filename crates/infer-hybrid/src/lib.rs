//! Coordination for independent expert groups. Acknowledgements drive every transition.
use infer_core::{Id, Phase};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Mode {
    Cpu,
    Gpu,
    Hybrid,
}
#[derive(Clone, Debug)]
pub struct Config {
    pub mode: Mode,
    pub resident_bytes: usize,
    pub staging_bytes: usize,
    pub chunk_bytes: usize,
    pub prefetch_depth: usize,
    pub cpu_workers: usize,
    pub gpu_lanes: usize,
    pub copy_lanes: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            mode: Mode::Cpu,
            resident_bytes: 4 << 20,
            staging_bytes: 2 << 20,
            chunk_bytes: 1 << 20,
            prefetch_depth: 2,
            cpu_workers: 2,
            gpu_lanes: 1,
            copy_lanes: 1,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Work {
    pub expert: Id,
    pub phase: Phase,
    pub weight_bytes: usize,
    pub activation_bytes: usize,
    pub result_bytes: usize,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct WeightHandle {
    pub slot: usize,
    pub generation: Id,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Operation {
    WeightH2D,
    ActivationD2H,
    ResultH2D,
    Cpu,
    Gpu,
}
impl Operation {
    pub fn copy(self) -> bool {
        matches!(
            self,
            Self::WeightH2D | Self::ActivationD2H | Self::ResultH2D
        )
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Dispatch {
    pub op: Id,
    pub job: Id,
    pub group: usize,
    pub expert: Id,
    pub kind: Operation,
    pub offset: usize,
    pub bytes: usize,
    pub weight: Option<WeightHandle>,
}
#[derive(Clone, Debug, Default)]
pub struct Stats {
    pub weight_h2d: usize,
    pub activation_d2h: usize,
    pub result_h2d: usize,
    pub cpu: usize,
    pub gpu: usize,
    pub hits: usize,
    pub staging_peak: usize,
    pub evictions: usize,
    pub prefetched: usize,
}
#[derive(Clone, Debug)]
struct Slot {
    generation: Id,
    expert: Id,
    bytes: usize,
    ready: bool,
    pins: usize,
    last: Id,
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Stage {
    Route,
    Load,
    Input,
    Cpu,
    Gpu,
    Output,
    Done,
}
struct Group {
    work: Work,
    stage: Stage,
    weight: Option<WeightHandle>,
    offset: usize,
    busy: bool,
}
struct Job {
    id: Id,
    groups: Vec<Group>,
    error: Option<String>,
}
pub struct Coordinator {
    config: Config,
    slots: Vec<Slot>,
    job: Option<Job>,
    ops: BTreeMap<Id, Dispatch>,
    serial: Id,
    pub stats: Stats,
}
impl Coordinator {
    pub fn new(config: Config) -> Result<Self, String> {
        if config.cpu_workers == 0
            || config.gpu_lanes == 0
            || config.copy_lanes == 0
            || config.chunk_bytes == 0
            || config.staging_bytes == 0
        {
            return Err("worker, lane, chunk and staging limits must be positive".into());
        }
        Ok(Self {
            config,
            slots: vec![],
            job: None,
            ops: BTreeMap::new(),
            serial: 1,
            stats: Stats::default(),
        })
    }
    pub fn start(&mut self, id: Id, work: Vec<Work>) -> Result<(), String> {
        if self.job.is_some() {
            return Err("coordinator busy".into());
        }
        let mut sizes = BTreeMap::new();
        for w in &work {
            if w.weight_bytes == 0
                || self.config.mode == Mode::Gpu && w.weight_bytes > self.config.resident_bytes
            {
                return Err("expert exceeds GPU weight budget or has zero size".into());
            }
            if sizes
                .insert(w.expert, w.weight_bytes)
                .is_some_and(|n| n != w.weight_bytes)
                || self
                    .slots
                    .iter()
                    .any(|s| s.bytes != 0 && s.expert == w.expert && s.bytes != w.weight_bytes)
            {
                return Err("expert weight size changed".into());
            }
        }
        self.job = Some(Job {
            id,
            groups: work
                .into_iter()
                .map(|work| Group {
                    work,
                    stage: Stage::Route,
                    offset: 0,
                    busy: false,
                    weight: None,
                })
                .collect(),
            error: None,
        });
        Ok(())
    }
    fn resident(&self, expert: Id) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| s.expert == expert && s.bytes > 0 && s.ready)
    }
    fn allocate(&mut self, w: Work) -> Option<WeightHandle> {
        while self.config.resident_bytes - self.slots.iter().map(|s| s.bytes).sum::<usize>()
            < w.weight_bytes
        {
            let (index, _) = self
                .slots
                .iter()
                .enumerate()
                .filter(|(_, s)| s.bytes > 0 && s.ready && s.pins == 0)
                .min_by_key(|(_, s)| s.last)?;
            self.slots[index].bytes = 0;
            self.stats.evictions += 1;
        }
        let index = self
            .slots
            .iter()
            .position(|s| s.bytes == 0)
            .unwrap_or(self.slots.len());
        let generation = self
            .slots
            .get(index)
            .map_or(1, |s| s.generation.checked_add(1).unwrap());
        let s = Slot {
            generation,
            expert: w.expert,
            bytes: w.weight_bytes,
            ready: false,
            pins: 1,
            last: self.serial,
        };
        if index == self.slots.len() {
            self.slots.push(s)
        } else {
            self.slots[index] = s
        }
        Some(WeightHandle {
            slot: index,
            generation,
        })
    }
    fn route(&mut self, job: &mut Job, i: usize) {
        let w = job.groups[i].work;
        let hit = self.resident(w.expert);
        let cpu = self.config.mode == Mode::Cpu
            || self.config.mode == Mode::Hybrid
                && (w.weight_bytes > self.config.resident_bytes
                    || w.phase == Phase::Decode && hit.is_none());
        if cpu {
            job.groups[i].stage = if self.config.mode == Mode::Cpu || w.activation_bytes == 0 {
                Stage::Cpu
            } else {
                Stage::Input
            };
            return;
        }
        if let Some(slot) = hit {
            let s = &mut self.slots[slot];
            s.pins += 1;
            job.groups[i].weight = Some(WeightHandle {
                slot,
                generation: s.generation,
            });
            job.groups[i].stage = Stage::Gpu;
            self.stats.hits += 1;
            return;
        }
        if self
            .slots
            .iter()
            .any(|s| s.bytes > 0 && s.expert == w.expert && !s.ready)
        {
            return;
        }
        // Depth zero serializes demanded weight loads behind prior GPU work.
        let ahead = job.groups[..i]
            .iter()
            .filter(|g| matches!(g.stage, Stage::Load | Stage::Gpu | Stage::Route))
            .count();
        if ahead > self.config.prefetch_depth {
            return;
        }
        if let Some(h) = self.allocate(w) {
            job.groups[i].weight = Some(h);
            job.groups[i].stage = Stage::Load;
            if ahead > 0 {
                self.stats.prefetched += 1
            }
        }
    }
    fn dispatch_one(&mut self, job: &Job, i: usize) -> Option<Dispatch> {
        let g = &job.groups[i];
        let (kind, total) = match g.stage {
            Stage::Load => (Operation::WeightH2D, g.work.weight_bytes),
            Stage::Input => (Operation::ActivationD2H, g.work.activation_bytes),
            Stage::Output => (Operation::ResultH2D, g.work.result_bytes),
            Stage::Cpu => (Operation::Cpu, 0),
            Stage::Gpu => (Operation::Gpu, 0),
            _ => return None,
        };
        let bytes = if kind.copy() {
            let copies = self.ops.values().filter(|op| op.kind.copy());
            if copies.clone().count() >= self.config.copy_lanes {
                return None;
            }
            let used: usize = copies.map(|op| op.bytes).sum();
            let n = (total - g.offset)
                .min(self.config.chunk_bytes)
                .min(self.config.staging_bytes - used);
            if n == 0 {
                return None;
            }
            self.stats.staging_peak = self.stats.staging_peak.max(used + n);
            n
        } else {
            let lanes = if kind == Operation::Cpu {
                self.config.cpu_workers
            } else {
                self.config.gpu_lanes
            };
            if self.ops.values().filter(|o| o.kind == kind).count() >= lanes {
                return None;
            }
            0
        };
        let op = Dispatch {
            op: self.serial,
            job: job.id,
            group: i,
            expert: g.work.expert,
            kind,
            offset: g.offset,
            bytes,
            weight: g.weight,
        };
        self.serial = self.serial.checked_add(1).unwrap();
        self.ops.insert(op.op, op);
        Some(op)
    }
    pub fn dispatch(&mut self) -> Vec<Dispatch> {
        let Some(mut job) = self.job.take() else {
            return vec![];
        };
        let mut issued = Vec::new();
        if job.error.is_none() {
            for i in 0..job.groups.len() {
                if job.groups[i].busy {
                    continue;
                }
                if job.groups[i].stage == Stage::Route {
                    self.route(&mut job, i)
                }
                if let Some(op) = self.dispatch_one(&job, i) {
                    job.groups[i].busy = true;
                    issued.push(op)
                }
            }
        }
        self.job = Some(job);
        issued
    }
    pub fn acknowledge(&mut self, op: Id, result: Result<(), String>) {
        let Some(op) = self.ops.remove(&op) else {
            return;
        };
        let job = self.job.as_mut().unwrap();
        let g = &mut job.groups[op.group];
        g.busy = false;
        if let Err(e) = result {
            job.error.get_or_insert(e);
            return;
        }
        if let Some(h) = op.weight {
            assert_eq!(self.slots[h.slot].generation, h.generation)
        }
        g.offset += op.bytes;
        match op.kind {
            Operation::WeightH2D => {
                self.stats.weight_h2d += op.bytes;
                if g.offset == g.work.weight_bytes {
                    self.slots[g.weight.unwrap().slot].ready = true;
                    g.stage = Stage::Gpu;
                    g.offset = 0
                }
            }
            Operation::ActivationD2H => {
                self.stats.activation_d2h += op.bytes;
                if g.offset == g.work.activation_bytes {
                    g.stage = Stage::Cpu;
                    g.offset = 0
                }
            }
            Operation::ResultH2D => {
                self.stats.result_h2d += op.bytes;
                if g.offset == g.work.result_bytes {
                    g.stage = Stage::Done
                }
            }
            Operation::Cpu => {
                self.stats.cpu += 1;
                g.stage = if self.config.mode == Mode::Cpu || g.work.result_bytes == 0 {
                    Stage::Done
                } else {
                    Stage::Output
                }
            }
            Operation::Gpu => {
                self.stats.gpu += 1;
                let s = &mut self.slots[g.weight.take().unwrap().slot];
                s.pins -= 1;
                s.last = op.op;
                g.stage = Stage::Done
            }
        }
    }
    /// The caller must still finish the model forward and weighted merge before reporting logits.
    pub fn take_result(&mut self) -> Option<(Id, Result<(), String>)> {
        let job = self.job.as_ref()?;
        if !self.ops.is_empty()
            || job.error.is_none() && job.groups.iter().any(|g| g.stage != Stage::Done)
        {
            return None;
        }
        let job = self.job.take().unwrap();
        for h in job.groups.iter().filter_map(|g| g.weight) {
            let s = &mut self.slots[h.slot];
            s.pins -= 1;
            if !s.ready && s.pins == 0 {
                s.bytes = 0
            }
        }
        Some((job.id, job.error.map_or(Ok(()), Err)))
    }
    pub fn pinned_slots(&self) -> usize {
        self.slots.iter().filter(|s| s.pins > 0).count()
    }
}
