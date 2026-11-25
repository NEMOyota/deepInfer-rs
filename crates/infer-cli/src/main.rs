mod model;
use infer_core::*;
use infer_hybrid::{Config, Mode};
use infer_testkit::{Fault, HybridSimulator, Simulator};
use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::path::PathBuf;

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1)
    }
}
fn run() -> Result<(), String> {
    let mut args = std::env::args().skip(1);
    let scenario = args.next().unwrap_or_else(|| "mixed".into());
    if scenario == "model" {
        return model::run(args);
    }
    let mut out = None;
    let mut cfg = Config::default();
    let mut simulate_device = false;
    let mut rate = 1 << 20;
    while let Some(k) = args.next() {
        let mut numeric = |scale: usize| {
            args.next()
                .ok_or_else(|| format!("missing {k} value"))?
                .parse::<usize>()
                .ok()
                .and_then(|n| n.checked_mul(scale))
                .ok_or_else(|| format!("invalid {k} value"))
        };
        match k.as_str() {
            "--simulate" => simulate_device = true,
            "--execution" => {
                cfg.mode = match args.next().as_deref() {
                    Some("cpu") => Mode::Cpu,
                    Some("gpu") => Mode::Gpu,
                    Some("hybrid") => Mode::Hybrid,
                    _ => return Err("choose cpu, gpu or hybrid".into()),
                }
            }
            "--gpu-resident-mib" => cfg.resident_bytes = numeric(1 << 20)?,
            "--staging-mib" => cfg.staging_bytes = numeric(1 << 20)?,
            "--transfer-chunk-kib" => cfg.chunk_bytes = numeric(1 << 10)?,
            "--prefetch-depth" => cfg.prefetch_depth = numeric(1)?,
            "--cpu-workers" => cfg.cpu_workers = numeric(1)?,
            "--sim-transfer-mib-per-tick" => rate = numeric(1 << 20)?,
            "--out" => out = Some(PathBuf::from(args.next().ok_or("missing output path")?)),
            _ => return Err(format!("unknown option {k}")),
        }
    }
    if cfg.mode != Mode::Cpu && !simulate_device {
        return Err("GPU and hybrid modes require --simulate".into());
    }
    let mut sim = Simulator::default();
    let mut limits = Limits {
        output: 1,
        chunk: 3,
        work_tokens: 5,
        cost: Some(CostModel {
            profile: format!("{:?}/synthetic-experts/u32/paged/v1", cfg.mode),
            launch: 1,
            token: 1,
            attention: 1,
            target: 12,
        }),
        ..Limits::default()
    };
    let arrivals: &[(Tick, Id, usize, usize)] = match scenario.as_str() {
        "mixed" => &[(0, 1, 13, 5), (1, 2, 2, 4), (3, 3, 7, 2), (5, 4, 1, 0)],
        "overload" => {
            limits.pages = 4;
            limits.queue = 2;
            &[
                (0, 1, 9, 3),
                (0, 2, 7, 2),
                (0, 3, 1, 2),
                (1, 4, 40, 1),
                (2, 5, 4, 2),
            ]
        }
        "prefix" => {
            limits.prefix_pages = 8;
            &[(0, 1, 8, 3), (80, 2, 8, 3)]
        }
        "faults" => {
            sim.faults.extend([
                (1, Fault::Reject),
                (2, Fault::Unknown),
                (3, Fault::PartialWrite),
                (4, Fault::Duplicate),
            ]);
            &[
                (0, 1, 1, 1),
                (10, 2, 1, 1),
                (20, 3, 1, 1),
                (30, 4, 1, 1),
                (40, 5, 1, 8),
                (50, 6, 1, 8),
                (60, 7, 1, 8),
            ]
        }
        _ => return Err("choose mixed, overload, faults or prefix".into()),
    };
    simulate(
        scenario.as_str(),
        arrivals,
        Engine::with_limits(HybridSimulator::new(sim, cfg, rate)?, limits),
        out,
    )
}
#[derive(Default)]
struct Row {
    arrived: Tick,
    status: String,
    times: Vec<Tick>,
    tokens: Vec<Token>,
    reused: usize,
}
impl Row {
    fn json(&self, id: Id) -> String {
        let ttft = self
            .times
            .first()
            .map_or_else(|| "null".into(), |tick| (tick - self.arrived).to_string());
        let itl: Vec<_> = self
            .times
            .windows(2)
            .map(|pair| pair[1] - pair[0])
            .collect();
        format!(
            "{{\"id\":{id},\"status\":{},\"output\":{:?},\"ttft\":{ttft},\"itl\":{itl:?},\"reused_tokens\":{}}}",
            quote(&self.status),
            self.tokens,
            self.reused
        )
    }
}
fn quote(s: &str) -> String {
    let mut out = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            c if c.is_control() => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}
fn simulate(
    name: &str,
    arrivals: &[(Tick, Id, usize, usize)],
    mut e: Engine<HybridSimulator>,
    out: Option<PathBuf>,
) -> Result<(), String> {
    let mut operations =
        String::from("tick\tjob\top\tgroup\texpert\tkind\toffset\tbytes\tweight\tevent\n");
    let mut rows = BTreeMap::<Id, Row>::new();
    let mut trace = String::from("tick\tid\tevent\n");
    for t in 0..10_000 {
        for &(at, id, n, count) in arrivals.iter().filter(|a| a.0 == t) {
            let row = rows.entry(id).or_default();
            row.arrived = at;
            let request = Request {
                id,
                prompt: (0..n).map(|x| x as Token + 17).collect(),
                max_new_tokens: count,
                eos: None,
                deadline: (name == "faults" && id == 6).then_some(51),
            };
            if let Err(err) = e.enqueue(request, t) {
                row.status = format!("Rejected({err})");
                writeln!(trace, "{t}\t{id}\t{}", row.status).unwrap()
            }
        }
        if name == "faults" {
            if t == 41 {
                e.cancel(5, t)
            }
            if t == 61 {
                e.close(t)
            }
        }
        e.step(t);
        for (tick, op, ack) in e.drain_backend_trace() {
            writeln!(
                operations,
                "{tick}\t{}\t{}\t{}\t{}\t{:?}\t{}\t{}\t{:?}\t{}",
                op.job,
                op.op,
                op.group,
                op.expert,
                op.kind,
                op.offset,
                op.bytes,
                op.weight,
                if ack { "completed" } else { "dispatched" }
            )
            .unwrap()
        }
        for v in e.drain_events() {
            writeln!(trace, "{}\t{}\t{:?}", v.tick, v.id, v.kind).unwrap();
            let row = rows.get_mut(&v.id).unwrap();
            match v.kind {
                EventKind::Output(_) => row.times.push(t),
                EventKind::Finished(reason) => row.status = format!("{reason:?}"),
                _ => (),
            }
        }
        for (&id, r) in &mut rows {
            if id != 1 || t % 7 == 0 || !r.status.is_empty() {
                r.tokens.extend(e.drain_output(id))
            }
            if let Some(s) = e.take_terminal(id) {
                r.reused = s.progress.reused;
                r.tokens.extend(s.output);
            }
        }
        if rows.len() == arrivals.len()
            && rows.values().all(|r| !r.status.is_empty())
            && !e.inflight()
        {
            break;
        }
    }
    if rows.values().any(|r| r.status.is_empty()) || e.inflight() {
        return Err("scenario did not drain".into());
    }
    e.clear_prefix();
    if e.kv().free() != e.kv().capacity() {
        return Err("KV leak".into());
    }
    let requests = rows
        .iter()
        .map(|(id, row)| row.json(*id))
        .collect::<Vec<_>>()
        .join(",\n");
    let m = &e.metrics;
    let limits = e.limits();
    let budget = format!(
        "{{\"work_tokens_per_batch\":{},\"peak_work_tokens\":{},\"peak_active\":{},\"peak_waiting\":{},\"peak_leases\":{},\"profile\":{}}}",
        limits.work_tokens,
        m.peak_work,
        m.peak_active,
        m.peak_waiting,
        m.peak_leases,
        quote(limits.cost.as_ref().map_or("fixed", |m| m.profile.as_str()))
    );
    let h = e.backend().stats();
    let hybrid = format!(
        "{{\"mode\":\"{:?}\",\"simulated\":true,\"weight_h2d_bytes\":{},\"activation_d2h_bytes\":{},\"result_h2d_bytes\":{},\"cpu_tasks\":{},\"gpu_tasks\":{},\"cache_hits\":{},\"prefetched\":{},\"staging_peak_bytes\":{},\"evictions\":{},\"trace_dropped\":{}}}",
        e.backend().mode,
        h.weight_h2d,
        h.activation_d2h,
        h.result_h2d,
        h.cpu,
        h.gpu,
        h.hits,
        h.prefetched,
        h.staging_peak,
        h.evictions,
        e.backend().dropped_ops
    );
    let json = format!(
        "{{\"budget\":{budget},\"device\":{hybrid},\"scenario\":{},\"unit\":\"logical ticks\",\"requests\":[{}],\"work_tokens\":{},\"output_tokens\":{},\"jobs_completed\":{},\"observed_ticks\":{},\"predicted_ticks\":{},\"absolute_error_ticks\":{},\"over_target\":{},\"peak_pages\":{},\"final_used_pages\":{},\"final_leases\":{},\"events_dropped\":{}}}",
        quote(name),
        requests,
        m.work,
        m.output,
        m.jobs,
        m.observed_ticks,
        m.predicted_ticks,
        m.prediction_abs_error,
        m.over_target,
        e.kv().peak,
        e.kv().capacity() - e.kv().free(),
        e.kv().leases(),
        m.events_dropped
    );
    if let Some(dir) = out {
        std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
        for (file, data) in [
            ("events.tsv", trace.as_str()),
            ("operations.tsv", operations.as_str()),
            ("summary.json", json.as_str()),
        ] {
            std::fs::write(dir.join(file), data).map_err(|e| e.to_string())?
        }
    }
    println!("{json}");
    Ok(())
}
