//! Independent diagnostic. Replay the baseline schedule, including the allocator's
//! warmup history, force the same output IDs, and export logits only at selected rows.
mod common;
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
    decode: usize,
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
    for window in raw {
        let c = config
            .iter()
            .find(|c| c.name == window.case)
            .ok_or("missing case")?;
        if c.pages != first.pages
            || c.pages.unwrap_or(2048) != window.pages.unwrap_or(2048)
            || c.chunk != first.chunk
            || c.budget != first.budget
            || c.prompts != window.prompts
            || c.decode != window.decode
            || window.tokens.len() != c.prompts.len()
            || window.tokens.iter().any(|t| t.len() != c.decode)
        {
            return Err("plan does not match baseline".into());
        }
        engine.backend().tokens.replace(window.tokens.clone());
        for (idx, &len) in c.prompts.iter().enumerate() {
            engine.enqueue(
                Request {
                    id: idx as u64,
                    prompt: prompts::prompt(idx, len),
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
        }
        let mut steps = engine.backend().plans.take();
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
    for (name, p) in steps {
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
