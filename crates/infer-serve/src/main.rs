//! Local serving process. One group per replica, one supervised process per GPU.
use infer_candle::{
    Kernels, Projection, TileLimit,
    group::{GroupBackend, GroupConfig, Reduction},
};
use infer_core::{Limits, ReplicaSet, Routing};
use infer_serve::{
    Model, Template,
    lane::{Broker, Options},
    router,
};
use serde::Deserialize;
use std::{
    env, fs,
    net::Ipv4Addr,
    path::PathBuf,
    time::{Duration, Instant},
};
use tokenizers::Tokenizer;
use tokio::net::TcpListener;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;
const PAGE_SIZE: usize = 16;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    model: String,
    checkpoint: PathBuf,
    tokenizer: Option<PathBuf>,
    template: Option<String>,
    port: Option<u16>,
    tp: usize,
    devices: Vec<usize>,
    kernel: Option<String>,
    routing: Option<String>,
    graphs: Option<Vec<usize>>,
    pages: usize,
    active: Option<usize>,
    chunk: Option<usize>,
    budget: Option<usize>,
    #[serde(default)]
    mixed_budget: usize,
    #[serde(default)]
    reserve_decode: bool,
    context: Option<usize>,
    #[serde(default)]
    prefix_pages: usize,
    #[serde(default)]
    prefix_wait_steps: usize,
    #[serde(default)]
    prefix_min_saved: usize,
    deadline_s: Option<u32>,
    #[serde(default)]
    prime_graphs: bool,
    notify: Option<bool>,
    step_trace: Option<PathBuf>,
}

impl Settings {
    fn config(&self) -> Result<(Limits, Routing, GroupConfig)> {
        let active = self.active.unwrap_or(self.pages.min(128));
        let budget = self.budget.unwrap_or(1024);
        let chunk = self.chunk.unwrap_or(512);
        if self.model.is_empty()
            || !(1..=128).contains(&active)
            || budget == 0
            || chunk == 0
            || self.pages < active
            || self.pages > i32::MAX as usize / PAGE_SIZE
            || self.prefix_pages > self.pages
            || self.tp == 0
            || self.devices.is_empty()
            || !self.devices.len().is_multiple_of(self.tp)
            || self.deadline_s == Some(0)
            || self.context.is_some_and(|c| c < 2)
        {
            return Err("invalid model, topology, deadline or engine limits".into());
        }
        if (self.prefix_wait_steps > 0 && self.prefix_pages == 0)
            || (self.prefix_min_saved > 0 && self.prefix_wait_steps == 0)
        {
            return Err("prefix waiting needs prefix_pages and a positive step budget".into());
        }
        let limits = Limits {
            page_size: PAGE_SIZE,
            pages: self.pages,
            active,
            chunk,
            work_tokens: budget,
            mixed_budget: self.mixed_budget,
            reserve_decode: self.reserve_decode,
            prefix_pages: self.prefix_pages,
            prefix_wait_steps: self.prefix_wait_steps,
            prefix_min_saved: self.prefix_min_saved,
            events: 4096,
            queue: 256,
            records: 256,
            output: 4,
            namespace: self.model.clone(),
            ..Default::default()
        };
        let routing = match self.routing.as_deref().unwrap_or("adaptive") {
            "adaptive" => Routing::Adaptive,
            "round-robin" => Routing::RoundRobin,
            "least-work" => Routing::LeastWork,
            _ => return Err("routing must be adaptive, round-robin or least-work".into()),
        };
        let kernels = match self.kernel.as_deref().unwrap_or("tile64") {
            "tile64" => Kernels::Tiled(TileLimit::Rows64),
            "q8all" => Kernels::Q8All(TileLimit::Rows64),
            _ => return Err("kernel must be tile64 or q8all".into()),
        };
        let graphs = self.graphs.clone().unwrap_or_else(|| {
            [1, 2, 4, 8, 16, 32, 64, 128]
                .into_iter()
                .filter(|&n| n <= active.min(budget))
                .collect()
        });
        if graphs.iter().any(|&n| n == 0 || n > active.min(budget))
            || graphs.windows(2).any(|ns| ns[0] >= ns[1])
        {
            return Err("graph widths must increase and fit the active and token limits".into());
        }
        let worker = match env::var_os("INFER_WORKER") {
            Some(p) => p.into(),
            None => env::current_exe()?.with_file_name("infer-worker"),
        };
        Ok((
            limits,
            routing,
            GroupConfig {
                worker,
                checkpoint: self.checkpoint.clone(),
                devices: self.devices.clone(),
                pages: self.pages,
                page_size: PAGE_SIZE,
                kernels,
                projection: if self.tp == 1 {
                    Projection::Float
                } else {
                    Projection::Sharded
                },
                reduction: Reduction::F16,
                graphs,
                collect_logits: false,
                timeout: Duration::from_secs(45),
            },
        ))
    }
    fn load(&self) -> Result<(Model, ReplicaSet<GroupBackend>)> {
        let (limits, routing, group) = self.config()?;
        let template = match self.template.as_deref().unwrap_or("completion") {
            "completion" => Template::CompletionOnly,
            "chatml" => Template::ChatML,
            "chatml-no-think" => Template::ChatMLNoThink,
            _ => return Err("choose completion, chatml or chatml-no-think".into()),
        };
        let path = self
            .tokenizer
            .clone()
            .unwrap_or_else(|| self.checkpoint.join("tokenizer.json"));
        let mut tokenizer = Tokenizer::from_file(path)?;
        tokenizer.with_truncation(None)?.with_padding(None);
        let widths = group.graphs.clone();
        let groups = GroupBackend::load_replicas(group, self.tp).map_err(|e| e.to_string())?;
        let lead = &groups[0];
        let eos = lead.eos();
        if tokenizer
            .get_vocab(true)
            .values()
            .any(|&id| id as usize >= lead.vocab_size())
            || eos.is_some_and(|id| tokenizer.id_to_token(id).is_none())
        {
            return Err("tokenizer IDs and model vocabulary disagree".into());
        }
        if !matches!(template, Template::CompletionOnly)
            && (tokenizer.token_to_id("<|im_start|>").is_none()
                || eos.is_none()
                || tokenizer.token_to_id("<|im_end|>") != eos)
        {
            return Err("ChatML needs matching start and EOS tokens".into());
        }
        let ceiling = lead.context_limit().min(self.pages * PAGE_SIZE);
        let context = self.context.unwrap_or(ceiling);
        if context > ceiling {
            return Err(format!("context exceeds model or KV limit {ceiling}").into());
        }
        let model = Model {
            id: self.model.clone(),
            tokenizer,
            eos,
            template,
            context,
        };
        let mut pool = ReplicaSet::new(groups, limits, routing)?;
        if self.prime_graphs {
            prime(&mut pool, &widths, routing)?;
        }
        Ok((model, pool))
    }
}

// Exercise each exact width on every replica. Keep generated data out
// of the prefix trie and fail startup if captures spill into serving.
fn prime(pool: &mut ReplicaSet<GroupBackend>, widths: &[usize], routing: Routing) -> Result<()> {
    use infer_core::{Backend, FinishReason, Request, RequestState};
    pool.set_routing(Routing::RoundRobin)?;
    let start = Instant::now();
    let replicas = pool.engines().len();
    let mut tick = 0;
    for &width in widths {
        let n = replicas * width;
        let before: Vec<_> = pool
            .engines()
            .iter()
            .map(|e| e.backend().replay_stats())
            .collect();
        for id in 0..n as u64 {
            pool.enqueue(
                Request {
                    id,
                    prompt: vec![1],
                    max_new_tokens: 4,
                    eos: None,
                    deadline: None,
                },
                tick,
            )?;
        }
        let mut live: Vec<_> = (0..n as u64).collect();
        let until = Instant::now() + Duration::from_secs(90);
        while !live.is_empty() {
            tick += 1;
            pool.step(tick);
            pool.drain_events().for_each(drop);
            if Instant::now() > until || pool.engines().iter().any(|e| !e.backend().healthy()) {
                return Err(format!("warmup failed for width {width}").into());
            }
            let mut failed = false;
            live.retain(|&id| {
                let Some(s) = pool.take_terminal(id) else {
                    return true;
                };
                failed |= s.state != RequestState::Terminal(FinishReason::Length);
                false
            });
            if failed {
                return Err("unexpected warmup completion".into());
            }
            std::thread::yield_now();
        }
        for (e, b) in pool.engines().iter().zip(before) {
            let a = e.backend().replay_stats();
            if e.inflight()
                || e.kv().leases() != 0
                || e.kv().free() != e.kv().capacity()
                || a.captures <= b.captures
                || a.launches <= b.launches
            {
                return Err(format!(
                    "graph {width} did not capture, replay and drain: {b:?} -> {a:?}"
                )
                .into());
            }
        }
    }
    pool.set_routing(routing)?;
    eprintln!("prepared {widths:?} per replica in {:?}", start.elapsed());
    Ok(())
}

async fn shutdown() {
    use tokio::signal::{
        ctrl_c,
        unix::{SignalKind, signal},
    };
    let mut term = signal(SignalKind::terminate()).expect("register SIGTERM");
    tokio::select! {
        _=ctrl_c()=>{},
        _=term.recv()=>{},
    }
}

#[tokio::main(worker_threads = 4)]
async fn main() -> Result<()> {
    let mut argv = env::args_os().skip(1);
    let config = argv.next().ok_or("usage: infer-serve CONFIG.json")?;
    if argv.next().is_some() {
        return Err("expected a single config file".into());
    }
    let args: Settings = serde_json::from_slice(&fs::read(config)?)?;
    let start = Instant::now();
    let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, args.port.unwrap_or(8080))).await?;
    let (model, pool) = args.load()?;
    let (broker, owner) = Broker::start_monitored(
        pool,
        Options {
            step_trace: args.step_trace.clone(),
            deadline: Duration::from_secs(args.deadline_s.unwrap_or(120).into()),
            ..Default::default()
        },
        infer_serve::lane::Monitor {
            attach: if args.notify.unwrap_or(true) {
                Some(GroupBackend::wake_on_receipt)
            } else {
                None
            },
            counters: GroupBackend::replay_stats,
        },
    )?;
    eprintln!(
        "ready http://{} {} TP{} DP{} context={} pages={} load_ms={}",
        listener.local_addr()?,
        model.id,
        args.tp,
        args.devices.len() / args.tp,
        model.context,
        args.pages,
        start.elapsed().as_millis()
    );
    let result = axum::serve(listener, router(broker, model))
        .with_graceful_shutdown(shutdown())
        .await;
    owner.shutdown()?;
    result?;
    Ok(())
}
