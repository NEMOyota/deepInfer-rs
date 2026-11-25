use candle_core::Device;
use infer_candle::{Attention, CandleBackend};
use infer_core::{Engine, Limits, Request, Token};
use std::path::PathBuf;

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<(), String> {
    let mut dir = None;
    let mut gpu = None;
    let mut attention = Attention::Candle;
    let mut prompts = Vec::new();
    let mut count = 8;
    let mut limits = Limits::default();
    while let Some(option) = args.next() {
        let value = args
            .next()
            .ok_or_else(|| format!("missing value for {option}"))?;
        let number = || {
            value
                .parse::<usize>()
                .map_err(|_| format!("invalid number for {option}"))
        };
        match option.as_str() {
            "--weights" => dir = Some(PathBuf::from(value)),
            "--device" => {
                gpu = match value.as_str() {
                    "cpu" => None,
                    "cuda" => Some(0),
                    v if v.starts_with("cuda:") => {
                        Some(v[5..].parse().map_err(|_| "invalid CUDA ordinal")?)
                    }
                    _ => return Err("choose cpu or cuda[:ordinal]".into()),
                }
            }
            "--attention" => {
                attention = match value.as_str() {
                    "candle" => Attention::Candle,
                    "flashinfer" => Attention::FlashInfer,
                    _ => return Err("choose candle or flashinfer".into()),
                }
            }
            "--prompt" => prompts.push(
                value
                    .split(',')
                    .map(|s| {
                        s.trim()
                            .parse::<Token>()
                            .map_err(|_| format!("invalid token ID {s}"))
                    })
                    .collect::<Result<Vec<_>, _>>()?,
            ),
            "--max-new-tokens" => count = number()?,
            "--chunk" => limits.chunk = number()?,
            "--work-tokens" => limits.work_tokens = number()?,
            "--pages" => limits.pages = number()?,
            "--page-size" => limits.page_size = number()?,
            "--prefix-pages" => limits.prefix_pages = number()?,
            _ => return Err(format!("unknown model option {option}")),
        }
    }
    let dir = dir.ok_or("supply --weights DIR containing config.json and model.safetensors")?;
    if prompts.is_empty() {
        return Err("supply one or more --prompt ID,ID,... arguments".into());
    }
    if limits.chunk == 0 || limits.work_tokens == 0 {
        return Err("chunk and work-tokens must be positive".into());
    }
    let device = match gpu {
        None => Device::Cpu,
        Some(n) => Device::new_cuda(n).map_err(|e| format!("CUDA device {n}: {e}"))?,
    };
    let backend = CandleBackend::load(&dir, device, attention, limits.pages, limits.page_size)
        .map_err(|e| e.to_string())?;
    let eos = backend.eos();
    let mut engine = Engine::with_limits(backend, limits);
    let mut outputs = vec![Vec::new(); prompts.len()];
    let mut remaining = prompts.len();
    let mut done = vec![false; remaining];
    let mut failed = false;
    for (id, prompt) in prompts.into_iter().enumerate() {
        engine.enqueue(
            Request {
                id: id as u64,
                prompt,
                max_new_tokens: count,
                eos,
                deadline: None,
            },
            0,
        )?
    }
    let mut tick = 0;
    while remaining > 0 {
        engine.step(tick);
        tick += 1;
        if let Some(err) = engine.backend().fence_error() {
            return Err(format!("device did not confirm job completion: {err}"));
        }
        for (id, out) in outputs.iter_mut().enumerate() {
            if done[id] {
                continue;
            }
            out.extend(engine.drain_output(id as u64));
            if let Some(s) = engine.take_terminal(id as u64) {
                done[id] = true;
                remaining -= 1;
                failed |= !matches!(
                    s.state,
                    infer_core::RequestState::Terminal(
                        infer_core::FinishReason::Eos | infer_core::FinishReason::Length
                    )
                );
                println!(
                    "{}",
                    serde_json::json!({"id":id,"tokens":out,"state":format!("{:?}",s.state),"reused":s.progress.reused,"computed":s.progress.computed})
                );
            }
        }
    }
    if failed {
        Err("model execution failed (see per-request results)".into())
    } else {
        Ok(())
    }
}
