//! Same simultaneous requests on TP and DP configurations, with per-replica
//! work and reuse evidence. Preload windows are never part of the timing set.
#[path = "common/prompt.rs"]
mod prompts;
use infer_candle::{
    Kernels, Projection, TileLimit,
    group::{GroupBackend, GroupConfig},
};
use infer_core::{EventKind, FinishReason, Limits, ReplicaSet, Request, RequestState, Routing};
use serde::Deserialize;
use serde_json::json;
use std::{
    env,
    error::Error,
    time::{Duration, Instant},
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    prompts: Vec<usize>,
    decode: usize,
    chunk: usize,
    budget: usize,
    #[serde(default)]
    pages: Option<usize>,
    #[serde(default)]
    families: Vec<usize>,
    #[serde(default)]
    shared: usize,
    #[serde(default)]
    seed_order: Vec<usize>,
}

impl Case {
    fn requests(&self, seed: bool) -> Vec<Request> {
        let family_prompt = |family: usize| prompts::prompt(10_000 + family, self.shared);
        if seed {
            return self
                .seed_order
                .iter()
                .enumerate()
                .map(|(i, &f)| Request {
                    id: i as u64,
                    prompt: family_prompt(f),
                    max_new_tokens: 1,
                    eos: None,
                    deadline: None,
                })
                .collect();
        }
        self.prompts
            .iter()
            .enumerate()
            .map(|(i, &len)| {
                let mut prompt = if self.shared == 0 {
                    vec![]
                } else {
                    family_prompt(self.families[i])
                };
                prompt.extend(prompts::prompt(i, len - self.shared));
                Request {
                    id: i as u64,
                    prompt,
                    max_new_tokens: self.decode,
                    eos: None,
                    deadline: None,
                }
            })
            .collect()
    }
}

fn window(
    pool: &mut ReplicaSet<GroupBackend>,
    case: &Case,
    mode: &str,
    round: i32,
    seed: bool,
    origin: Instant,
) -> Result<(), Box<dyn Error>> {
    let requests = case.requests(seed);
    if requests.is_empty() {
        return Ok(());
    }
    let sizes: Vec<_> = requests.iter().map(|r| r.prompt.len()).collect();
    let n = requests.len();
    let decode = requests[0].max_new_tokens;
    let mut outputs = vec![Vec::with_capacity(decode); n];
    let mut times = vec![Vec::with_capacity(decode); n];
    let mut routes = Vec::with_capacity(n);
    let mut assigned = Vec::with_capacity(n);
    let mut used = vec![0; n];
    let mut waits = vec![0; n];
    let mut finished = 0;
    let prior: Vec<_> = pool
        .engines()
        .iter()
        .map(|e| (e.metrics.jobs, e.metrics.work, e.backend().replay_stats()))
        .collect();
    let base = origin.elapsed().as_micros() as u64;
    let start = Instant::now();
    for request in requests {
        let route = pool.enqueue(request, base)?;
        assigned.push(route.replica);
        routes.push((
            route.replica,
            route.live_requests,
            route.pending_tokens,
            route.cached_tokens,
            route.projected_pages,
        ));
    }
    loop {
        let now = start.elapsed().as_micros() as u64;
        if now > 180_000_000 {
            return Err("timeout".into());
        }
        pool.step(base + now);
        for (idx, event) in pool.drain_events() {
            let id = event.id as usize;
            assert_eq!(assigned[id], idx);
            match event.kind {
                EventKind::Output(token) => {
                    outputs[id].push(token);
                    times[id].push(event.tick - base);
                }
                EventKind::Finished(FinishReason::Length) => {
                    finished += 1;
                }
                EventKind::Finished(reason) => {
                    return Err(format!("request {id}: {reason:?}").into());
                }
                _ => (),
            }
        }
        if finished == n && !pool.inflight() {
            break;
        }
        for e in pool.engines() {
            if let Some(err) = e.backend().failure() {
                return Err(err.to_owned().into());
            }
        }
        std::thread::yield_now();
    }
    let wall = start.elapsed().as_micros() as u64;
    for id in 0..n {
        let seq = pool.take_terminal(id as u64).ok_or("missing terminal")?;
        assert_eq!(seq.state, RequestState::Terminal(FinishReason::Length));
        assert_eq!(outputs[id].len(), decode);
        assert_eq!(seq.output, outputs[id]);
        used[id] = seq.progress.reused;
        waits[id] = seq.prefix_waits;
    }
    let mut late = false;
    let mut jobs = 0;
    let mut work = 0;
    let replicas:Vec<_>=pool.engines().iter().zip(prior).map(|(e,(j,w,s))|{
        let now=e.backend().replay_stats();
        late|=now.primed!=s.primed||now.captures!=s.captures;
        assert_eq!(e.metrics.events_dropped,0);
        assert_eq!(e.kv().leases(),0);
        jobs+=e.metrics.jobs-j;
        work+=e.metrics.work-w;
        json!({"jobs":e.metrics.jobs-j,"work":e.metrics.work-w,"free":e.kv().free(),"pages":e.kv().capacity(),"peak":e.kv().peak,
        "captures":now.captures-s.captures,"primed":now.primed-s.primed,"launches":now.launches-s.launches,"eager":now.eager-s.eager})
    }).collect();
    let expected = sizes.iter().sum::<usize>() + (decode - 1) * n;
    assert_eq!(work as usize + used.iter().sum::<usize>(), expected);
    println!(
        "{}",
        json!({
            "case":case.name,"backend":mode,"round":round,"preload":seed,"warmup":seed||round<=0,
            "prompts":sizes,"decode":decode,"wall_us":wall,"tokens":outputs,"at_us":times,"jobs":jobs,"work":work,
            "routes":routes,"reused":used,"prefix_waits":waits,"replicas":replicas,"late":late
        })
    );
    if !seed && round > 0 && late {
        return Err("graph preparation during timed window".into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, weights, tp, dp, plan, repeats, policies, extra @ ..] = args.as_slice() else {
        return Err(
            "usage: device_replicas WEIGHTS TP DP PLAN REPEATS rr,count,work,prefix,adaptive [rotary|tile64|q8|q8all [PREFIX_WAIT_STEPS[xMIN_SAVED]]]"
                .into(),
        );
    };
    let tp: usize = tp.parse()?;
    let dp: usize = dp.parse()?;
    let repeats: i32 = repeats.parse()?;
    if !(1..=128).contains(&tp) || !(1..=128).contains(&dp) || repeats < 1 {
        return Err("invalid topology or repetitions".into());
    }
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(plan)?)?;
    let mut options = Vec::new();
    for policy in policies.split(',') {
        options.push((
            policy,
            match policy {
                "rr" => Routing::RoundRobin,
                "count" => Routing::LeastRequests,
                "work" => Routing::LeastWork,
                "adaptive" => Routing::Adaptive,
                "unbounded" => Routing::Prefix {
                    max_skew: usize::MAX,
                },
                "prefix" => Routing::Prefix { max_skew: 2 },
                _ => return Err("unknown policy".into()),
            },
        ));
    }
    let first = cases.first().ok_or("no cases")?;
    let pages = first.pages.unwrap_or(2048);
    if pages == 0 || cases.iter().any(|c| c.pages.unwrap_or(2048) != pages) {
        return Err("choose a common nonzero KV capacity".into());
    }
    let (mode, prefix_wait_steps, prefix_min_saved) = match extra {
        [] => ("rotary", 0, 0),
        [x] => (x.as_str(), 0, 0),
        [x, w] => {
            let (wait, credit) = w.split_once('x').unwrap_or((w, "0"));
            (x.as_str(), wait.parse::<usize>()?, credit.parse::<usize>()?)
        }
        _ => return Err("expected a kernel and optional prefix wait limit".into()),
    };
    let kernels = match mode {
        "rotary" => Kernels::Rotary,
        "tile64" => Kernels::Tiled(TileLimit::Rows64),
        "q8" => Kernels::Q8(TileLimit::Rows64),
        "q8all" => Kernels::Q8All(TileLimit::Rows64),
        _ => return Err("unknown kernel selection".into()),
    };
    let projection = if extra.is_empty() {
        Projection::Model
    } else if tp == 1 {
        Projection::Float
    } else {
        Projection::Sharded
    };
    let size = 16;
    let start = Instant::now();
    let groups = GroupBackend::load_replicas(
        GroupConfig {
            worker: env::var_os("INFER_WORKER")
                .ok_or("set INFER_WORKER")?
                .into(),
            checkpoint: weights.into(),
            devices: (0..dp * tp).collect(),
            pages,
            page_size: size,
            kernels,
            projection,
            reduction: Default::default(),
            graphs: [1, 2, 4, 8, 16, 32, 64, 128]
                .into_iter()
                .filter(|w| *w <= pages)
                .collect(),
            collect_logits: false,
            timeout: Duration::from_secs(45),
        },
        tp,
    )?;
    eprintln!("loaded TP{tp} x DP{dp} in {:?}", start.elapsed());
    eprintln!("kernels {kernels:?} projection {projection:?} pages {pages}");
    let limits = Limits {
        pages,
        page_size: size,
        chunk: first.chunk,
        work_tokens: first.budget,
        queue: 128,
        active: 128,
        output: cases.iter().map(|c| c.decode).max().unwrap(),
        events: 8192,
        prefix_wait_steps,
        prefix_min_saved,
        prefix_pages: if cases.iter().any(|c| c.shared > 0) {
            pages / 2
        } else {
            0
        },
        ..Limits::default()
    };
    let mut pool = ReplicaSet::new(groups, limits, Routing::RoundRobin)?;
    for case in &cases {
        if case.prompts.is_empty()
            || case.prompts.len() > 128
            || case.decode == 0
            || case.chunk != first.chunk
            || case.budget != first.budget
            || (case.shared > 0
                && (case.families.len() != case.prompts.len()
                    || case.prompts.iter().any(|n| *n <= case.shared)))
        {
            return Err("invalid case".into());
        }
        for &(label, policy) in &options {
            let mode = if extra.is_empty() {
                format!("tp{tp}-dp{dp}-{label}")
            } else {
                format!("tp{tp}-dp{dp}-{mode}-{label}")
            };
            let mode = if extra.len() == 2 {
                format!("{mode}-wait{}", extra[1])
            } else {
                mode
            };
            for round in -2..=repeats {
                pool.clear_prefix();
                assert!(pool.engines().iter().all(|e| e.kv().free() == pages));
                pool.set_routing(Routing::RoundRobin)?;
                window(&mut pool, case, &mode, round, true, start)?;
                pool.set_routing(policy)?;
                window(&mut pool, case, &mode, round, false, start)?;
            }
        }
    }
    pool.clear_prefix();
    assert!(pool.engines().iter().all(|e| e.kv().free() == pages));
    Ok(())
}
