//! Engine-visible timings. A case is one simultaneous burst, with EOS and prefix reuse off.
//! Encode prompts deterministically before starting the clock. Do no I/O inside a window.
use candle_core::Device;
use infer_candle::{Attention, CandleBackend};
use infer_core::{Engine, EventKind, FinishReason, Limits, Request, RequestState};
use serde::Deserialize;
use serde_json::json;
use std::{env, error::Error, path::Path, time::Instant};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    name: String,
    prompts: Vec<usize>,
    decode: usize,
    chunk: usize,
    budget: usize,
}

fn prompt(id: usize, size: usize) -> Vec<u32> {
    let mut seed = 0x9e37_79b9 ^ id as u32;
    (0..size)
        .map(|_| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            1 + seed % 30_000
        })
        .collect()
}

fn burst(
    e: &mut Engine<CandleBackend>,
    c: &Case,
    backend: &str,
    round: i32,
    base: u64,
) -> Result<(), Box<dyn Error>> {
    let count = c.prompts.len();
    let requests: Vec<_> = c
        .prompts
        .iter()
        .enumerate()
        .map(|(i, &len)| Request {
            id: i as u64,
            prompt: prompt(i, len),
            max_new_tokens: c.decode,
            eos: None,
            deadline: None,
        })
        .collect();
    let mut at = vec![Vec::with_capacity(c.decode); count];
    let mut outputs = vec![Vec::with_capacity(c.decode); count];
    let prior = e.backend().replay_stats();
    let before = (e.metrics.jobs, e.metrics.work);
    let start = Instant::now();
    for request in requests {
        e.enqueue(request, base)?;
    }
    let end;
    loop {
        let t = start.elapsed().as_micros() as u64;
        if t > 180_000_000 {
            return Err("timeout".into());
        }
        // step() retires the previous forward before submitting more work. Stamping
        // after step would incorrectly charge the next synchronous batch to this token.
        e.step(base + t);
        for ev in e.drain_events() {
            match ev.kind {
                EventKind::Output(token) => {
                    let i = ev.id as usize;
                    outputs[i].push(token);
                    at[i].push(ev.tick - base);
                }
                EventKind::Finished(reason) if reason != FinishReason::Length => {
                    return Err(format!("request {}: {reason:?}", ev.id).into());
                }
                _ => (),
            }
        }
        if !e.inflight() && at.iter().all(|row| row.len() == c.decode) {
            end = start.elapsed().as_micros() as u64;
            break;
        }
        if let Some(error) = e.backend().fence_error() {
            return Err(error.to_owned().into());
        }
    }
    if e.metrics.events_dropped != 0 || e.kv().free() != e.kv().capacity() {
        return Err("trace loss or page leak".into());
    }
    for (i, xs) in outputs.iter().enumerate() {
        let seq = e.take_terminal(i as u64).ok_or("missing terminal")?;
        assert_eq!(seq.state, RequestState::Terminal(FinishReason::Length));
        assert_eq!(seq.output, *xs);
    }
    println!(
        "{}",
        json!({
            "case": c.name, "backend": backend, "round":round, "warmup":round<=0,
            "prompts":c.prompts, "decode":c.decode, "wall_us":end, "tokens":outputs, "at_us":at,
            "jobs":e.metrics.jobs-before.0, "work":e.metrics.work-before.1,
            "peak_pages":e.kv().peak, "free_pages":e.kv().free(), "replay_total": e.backend().replay_stats(),
        })
    );
    let now = e.backend().replay_stats();
    if round > 0 && (prior.captures != now.captures || prior.primed != now.primed) {
        return Err(format!("late graph preparation during {} round {round}", c.name).into());
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, dir, backend, plan, repeats] = args.as_slice() else {
        return Err(
            "usage: device_bench WEIGHTS cpu|cuda|flash|scatter|rotary|graph PLAN.json REPEATS"
                .into(),
        );
    };
    let repeats: i32 = repeats.parse()?;
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(plan)?)?;
    let first = cases.first().ok_or("empty plan")?;
    let size = 16;
    let pages = 2048;
    let (device, attention) = match backend.as_str() {
        "cpu" => (Device::Cpu, Attention::Candle),
        "cuda" => (Device::new_cuda(0)?, Attention::Candle),
        "graph" => (Device::new_cuda(0)?, Attention::FlashInfer),
        "flash" | "scatter" | "rotary" => (Device::new_cuda(0)?, Attention::FlashInfer),
        _ => return Err("invalid backend".into()),
    };
    let model = CandleBackend::load_with_kernels(
        Path::new(dir),
        device,
        attention,
        pages,
        size,
        if backend == "rotary" || backend == "graph" {
            infer_candle::Kernels::Rotary
        } else if backend == "scatter" {
            infer_candle::Kernels::Scatter
        } else {
            infer_candle::Kernels::Reference
        },
    )?;
    let model = if backend == "graph" {
        model.with_decode_graphs(&[1, 2, 4, 8, 16, 32, 64, 128])?
    } else {
        model
    };
    let mut engine = Engine::with_limits(
        model,
        Limits {
            pages,
            page_size: size,
            active: 128,
            queue: 128,
            events: 4096,
            chunk: first.chunk,
            work_tokens: first.budget,
            output: cases.iter().map(|c| c.decode).max().unwrap().max(1),
            ..Limits::default()
        },
    );
    let origin = Instant::now();
    for c in &cases {
        let total = c
            .prompts
            .iter()
            .map(|&n| (n + c.decode).div_ceil(size))
            .sum::<usize>();
        if total > pages
            || c.prompts.len() > 128
            || c.prompts.is_empty()
            || c.decode == 0
            || c.chunk != first.chunk
            || c.budget != first.budget
            || repeats <= 0
        {
            return Err("invalid plan, fixed budget and chunk required".into());
        }
        for round in -2..=repeats {
            burst(
                &mut engine,
                c,
                backend,
                round,
                origin.elapsed().as_micros() as u64,
            )?;
        }
    }
    Ok(())
}
