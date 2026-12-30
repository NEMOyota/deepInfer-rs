//! Independent diagnostic. Replay the baseline schedule, including the allocator's
//! warmup history, force the same output IDs, and export logits only at selected rows.
mod common;
#[path = "common/dispatch.rs"]
mod dispatch;
#[path = "common/prompt.rs"]
mod prompts;
use infer_core::{
    Backend, BatchPlan, Capabilities, Completion, Engine, FinishReason, ItemCompletion, Limits,
    Request, RequestState, SubmitOutcome,
};
use serde::Deserialize;
use serde_json::json;
use std::{
    cell::RefCell,
    env,
    error::Error,
    fs::File,
    io::{BufRead, BufReader, BufWriter, Write},
};

#[derive(Deserialize)]
struct Window {
    pages: Option<usize>,
    case: String,
    round: i32,
    prompts: Vec<usize>,
    tokens: Vec<Vec<u32>>,
    jobs: usize,
    dispatch: Option<Vec<Vec<(usize, usize)>>>,
    decode: usize,
    #[serde(default)]
    reused: Vec<usize>,
}
#[derive(Deserialize, Copy, Clone)]
#[serde(rename_all = "lowercase")]
enum PrivatePrefix {
    Fragment,
    Prompt,
}

#[derive(Deserialize)]
struct Case {
    pages: Option<usize>,
    name: String,
    chunk: usize,
    budget: usize,
    prompts: Vec<usize>,
    decode: usize,
    #[serde(default)]
    probes: Vec<(u64, usize)>,
    #[serde(default)]
    shared: usize,
    #[serde(default)]
    families: Vec<usize>,
    #[serde(default)]
    prefix_wait_steps: usize,
    #[serde(default)]
    prefix_min_saved: usize,
    #[serde(default)]
    private_prefix: Option<PrivatePrefix>,
}
impl Case {
    fn prompt(&self, idx: usize) -> Vec<u32> {
        let mut prefix = if self.shared > 0 {
            prompts::prompt(10_000 + self.families[idx], self.shared)
        } else {
            vec![]
        };
        prefix.extend(prompts::prompt(idx, self.prompts[idx] - self.shared));
        prefix
    }

    // Separate sharing from shape effects. Recompute each hit into disjoint
    // scratch pages, then replay the original suffix batches unchanged.
    fn privatize(
        &self,
        steps: &mut Vec<BatchPlan>,
        mode: PrivatePrefix,
    ) -> Result<(), Box<dyn Error>> {
        use std::collections::{BTreeMap, BTreeSet};
        let cap = self.pages.unwrap_or(2048);
        let mut free: BTreeSet<usize> = (0..cap).collect();
        for step in steps.iter() {
            for item in &step.items {
                for page in &item.pages {
                    free.remove(&page.slot);
                }
            }
        }
        let mut private = BTreeMap::new();
        let mut seen = BTreeSet::new();
        let mut writes = vec![];
        for step in steps.iter_mut() {
            let size = step.page_size;
            for item in &mut step.items {
                let pages = private.entry(item.id).or_insert_with(Vec::new);
                if seen.insert(item.id)
                    && item.start > 0
                    && item.phase == infer_core::Phase::Prefill
                    && item.generated == 0
                {
                    // Only the first appearance of an ID qualifies. No cached
                    // page can be partial, or be overwritten by the suffix.
                    if !item.start.is_multiple_of(size) || item.start > self.shared {
                        return Err("not a whole shared prefix".into());
                    }
                    let mut tokens = self.prompt(item.id as usize);
                    if let PrivatePrefix::Fragment = mode {
                        tokens.truncate(item.start);
                    }
                    let mut scratch = vec![];
                    for _ in 0..tokens.len().div_ceil(size) {
                        scratch.push(infer_core::PageHandle {
                            slot: free.pop_last().ok_or("not enough scratch pages")?,
                            generation: 1,
                        });
                    }
                    // The suffix may change the kernel tile geometry. Its KV
                    // stays in scratch space and is never visible to replay.
                    pages.extend_from_slice(&scratch[..item.start / size]);
                    let mut prefill = item.clone();
                    prefill.tokens = tokens;
                    prefill.start = 0;
                    prefill.pages = scratch;
                    prefill.sample = false;
                    writes.push(BatchPlan {
                        job: 0,
                        page_size: size,
                        items: vec![prefill],
                    });
                }
                if item.start < pages.len() * size {
                    return Err("would overwrite private KV".into());
                }
                item.pages[..pages.len()].copy_from_slice(pages);
            }
        }
        if writes.is_empty() {
            return Err("no shared pages to replace".into());
        }
        writes.append(steps);
        *steps = writes;
        Ok(())
    }
}

struct Teacher {
    tokens: RefCell<Vec<Vec<u32>>>,
    plans: RefCell<Vec<BatchPlan>>,
    pending: Option<Completion>,
}

impl Backend for Teacher {
    fn capabilities(&self) -> Capabilities {
        Capabilities {
            mixed: true,
            paged_storage: true,
            direct_paged_attention: true,
            max_inflight: 1,
        }
    }
    fn submit(&mut self, p: &BatchPlan, _: u64) -> SubmitOutcome {
        assert!(self.pending.is_none());
        let values = p
            .items
            .iter()
            .map(|i| ItemCompletion {
                id: i.id,
                token: i
                    .sample
                    .then(|| self.tokens.get_mut()[i.id as usize][i.generated]),
            })
            .collect();
        self.pending = Some(Completion {
            job: p.job,
            result: Ok(values),
        });
        self.plans.get_mut().push(p.clone());
        SubmitOutcome::Accepted
    }
    fn poll(&mut self, _: u64) -> Vec<Completion> {
        self.pending.take().into_iter().collect()
    }
}

fn schedule(
    raw: &[Window],
    config: &[Case],
    export: bool,
) -> Result<Vec<(String, BatchPlan)>, Box<dyn Error>> {
    let first = config.first().ok_or("empty plan")?;
    let limits = Limits {
        pages: first.pages.unwrap_or(2048),
        page_size: 16,
        active: 128,
        queue: 128,
        events: 4096,
        prefix_pages: if config.iter().any(|c| c.shared > 0) {
            first.pages.unwrap_or(2048) / 2
        } else {
            0
        },
        prefix_wait_steps: first.prefix_wait_steps,
        prefix_min_saved: first.prefix_min_saved,
        chunk: first.chunk,
        work_tokens: first.budget,
        output: config.iter().map(|c| c.decode).max().unwrap(),
        ..Limits::default()
    };
    let teacher = Teacher {
        tokens: RefCell::default(),
        plans: RefCell::default(),
        pending: None,
    };
    let mut selected = vec![];
    let mut tick = 0;
    let mut engine = Engine::with_limits(teacher, limits);
    let traced = raw.first().is_some_and(|w| w.dispatch.is_some());
    for (sequence, window) in raw.iter().enumerate() {
        if traced != window.dispatch.is_some() {
            return Err("cannot mix scheduler and independent trace allocators".into());
        }
        let c = config
            .iter()
            .find(|c| c.name == window.case)
            .ok_or("missing case")?;
        if c.pages != first.pages
            || c.pages.unwrap_or(2048) != window.pages.unwrap_or(2048)
            || c.chunk != first.chunk
            || c.budget != first.budget
            || c.prefix_wait_steps != first.prefix_wait_steps
            || c.prefix_min_saved != first.prefix_min_saved
            || (c.shared > 0
                && (c.families.len() != c.prompts.len()
                    || c.prompts.iter().any(|&n| n <= c.shared)))
            || (!window.reused.is_empty() && window.reused.len() != c.prompts.len())
            || c.prompts != window.prompts
            || c.decode != window.decode
            || window.tokens.len() != c.prompts.len()
            || window.tokens.iter().any(|t| t.len() != c.decode)
        {
            return Err("plan does not match baseline".into());
        }
        let mut steps = if let Some(rows) = &window.dispatch {
            dispatch::restore(sequence as u64 + 1, c, window, rows)?
        } else {
            engine.backend().tokens.replace(window.tokens.clone());
            engine.clear_prefix();
            for idx in 0..c.prompts.len() {
                engine.enqueue(
                    Request {
                        id: idx as u64,
                        prompt: c.prompt(idx),
                        max_new_tokens: c.decode,
                        eos: None,
                        deadline: None,
                    },
                    tick,
                )?;
            }
            for _ in 0..=window.jobs {
                tick += 1;
                engine.step(tick);
                engine.drain_events();
            }
            for id in 0..c.prompts.len() {
                let seq = engine
                    .take_terminal(id as u64)
                    .ok_or("teacher did not finish")?;
                assert_eq!(seq.state, RequestState::Terminal(FinishReason::Length));
                assert_eq!(seq.output, window.tokens[id]);
                if !window.reused.is_empty() {
                    assert_eq!(seq.progress.reused, window.reused[id]);
                }
            }
            engine.backend().plans.take()
        };
        assert_eq!(steps.len(), window.jobs);
        if export && window.round == 1 {
            selected.extend(steps.into_iter().map(|p| (c.name.clone(), p)));
            continue;
        }
        if window.round != 1 || c.probes.is_empty() {
            continue;
        }
        let end = steps
            .iter()
            .rposition(|p| {
                p.items
                    .iter()
                    .any(|i| i.sample && c.probes.contains(&(i.id, i.generated)))
            })
            .ok_or("missing probe")?;
        steps.truncate(end + 1);
        if let Some(mode) = c.private_prefix {
            c.privatize(&mut steps, mode)?;
        }
        selected.extend(steps.into_iter().map(|p| (c.name.clone(), p)));
    }
    Ok(selected)
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, weights, mode, baseline, plan, prefix] = args.as_slice() else {
        return Err(
            "usage: device_alignment WEIGHTS BACKEND BASELINE.jsonl PROBES.json OUTPUT_PREFIX\n       device_alignment --export geometry BASELINE.jsonl PLAN.json OUT.jsonl"
                .into(),
        );
    };
    let config: Vec<Case> = serde_json::from_reader(File::open(plan)?)?;
    let raw: Vec<Window> = BufReader::new(File::open(baseline)?)
        .lines()
        .map(|line| Ok(serde_json::from_str(&line?)?))
        .collect::<Result<_, Box<dyn Error>>>()?;
    let export = weights == "--export" && mode == "geometry";
    let steps = schedule(&raw, &config, export)?;
    if export {
        // Keep the batch geometry only. Independent backends must consume
        // their own greedy tokens, including requests that fork at step zero.
        let mut f = BufWriter::new(File::create_new(prefix)?);
        for (case, p) in steps {
            let rows = p
                .items
                .iter()
                .map(|i| (i.id, i.start, i.tokens.len(), i.sample))
                .collect::<Vec<_>>();
            writeln!(f, "{}", json!({"case":case,"rows":rows}))?;
        }
        f.flush()?;
        return Ok(());
    }
    let pages = config[0].pages.unwrap_or(2048);
    let mut model = common::load(weights, mode, pages, 16, true)?;
    let mut file = BufWriter::new(File::create_new(format!("{prefix}.f32"))?);
    let mut log = BufWriter::new(File::create_new(format!("{prefix}.jsonl"))?);
    let mut probes = 0;
    for (idx, (name, mut p)) in steps.into_iter().enumerate() {
        p.job = idx as u64 + 1;
        let c = config.iter().find(|c| c.name == name).unwrap();
        let status = model.submit(&p, p.job);
        if !matches!(status, SubmitOutcome::Accepted) {
            return Err(format!("submit {}: {status:?}", p.job).into());
        }
        let reply = loop {
            if let Some(reply) = model.poll(p.job).pop() {
                break reply;
            }
            if let Some(err) = model.fence_error() {
                return Err(err.to_owned().into());
            }
            std::thread::yield_now()
        };
        assert_eq!(p.job, reply.job);
        let values = reply.result?;
        assert_eq!(values.len(), p.items.len());
        let mut ordinal = 0;
        let mut samples = vec![];
        for (item, result) in p.items.iter().zip(&values) {
            assert_eq!(item.id, result.id);
            assert_eq!(item.sample, result.token.is_some());
            let Some(token) = result.token else { continue };
            let probe = if c.probes.contains(&(item.id, item.generated)) {
                let row = model
                    .last_logits()
                    .ok_or("missing logits")?
                    .get(ordinal)?
                    .to_vec1::<f32>()?;
                for val in &row {
                    if !val.is_finite() {
                        return Err("nonfinite logits".into());
                    }
                    file.write_all(&val.to_le_bytes())?;
                }
                probes += 1;
                Some((probes - 1, row.len()))
            } else {
                None
            };
            samples.push((item.id, item.generated, token, probe));
            ordinal += 1;
        }
        let geometry: Vec<_> = p
            .items
            .iter()
            .map(|i| {
                (
                    i.id,
                    i.start,
                    i.tokens.len(),
                    i.pages
                        .iter()
                        .map(|h| (h.slot, h.generation))
                        .collect::<Vec<_>>(),
                )
            })
            .collect();
        writeln!(
            log,
            "{}",
            json!({"case":name,"job":p.job,"geometry":geometry,"samples":samples,"replay":model.replay_stats()})
        )?;
    }
    assert_eq!(probes, config.iter().map(|c| c.probes.len()).sum::<usize>());
    log.flush()?;
    file.flush()?;
    println!("{probes} probed rows, {:?}", model.replay_stats());
    Ok(())
}
