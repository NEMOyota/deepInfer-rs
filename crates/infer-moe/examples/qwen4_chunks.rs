//! Replay a list of (length, rows, action) triples in one process.
//! Compare whole prefill and one following decode vector in a separate
//! check phase. No device timing hooks are used in throughput measurements.
use candle_core::{Error, Result};
use infer_moe::{
    checkpoint::Checkpoint,
    cuda::{
        Rank,
        qwen::{ReductionOrder, Session},
    },
    qwen4::{ChunkCost, LayerSplit, MAX_CHUNK, MAX_CONTEXT},
};
use serde_json::json;
use std::{collections::HashMap, env, fs, time::Instant};
fn parse(v: &str) -> Result<usize> {
    v.parse().map_err(Error::wrap)
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() < 5 {
        candle_core::bail!("qwen4_chunks GPUS sync|pipeline|staged INPUT_IDS PLAN GGUF...")
    }
    let count = parse(&args[0])?;
    let mode = args[1].as_str();
    let ids = fs::read_to_string(&args[2])?
        .lines()
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .map(|s| s.parse().map_err(Error::wrap))
        .collect::<Result<Vec<u32>>>()?;
    let plan = fs::read_to_string(&args[3])?;
    if ids.is_empty()
        || !(2..=4).contains(&count)
        || !matches!(mode, "sync" | "pipeline" | "staged")
        || plan.trim().is_empty()
    {
        candle_core::bail!("bad input")
    }
    let split = LayerSplit::even(count)?;
    let db = Checkpoint::open(&args[4..])?;
    let part = db.shape()?.partition(1, 1, 0)?;
    let ranks = (0..count)
        .map(|i| Rank::new(i, part.clone(), None))
        .collect::<Result<Vec<_>>>()?;
    let mut model = Session::load_with_order(&db, &ranks, MAX_CHUNK, ReductionOrder::Fixed)?;
    if mode != "sync" {
        model.enable_pipeline()?;
    }
    if mode == "staged" {
        model.enable_staged_inputs()?;
    }
    model.capture_decode(ids[0])?;
    let mut refs: HashMap<usize, (Vec<f32>, Vec<f32>)> = HashMap::new();
    for (i, row) in plan.lines().enumerate() {
        let fields: Vec<_> = row.split_whitespace().collect();
        let &[length, chunk, action] = fields.as_slice() else {
            candle_core::bail!("invalid replay row {i}")
        };
        let n = parse(length)?;
        let auto = chunk.strip_prefix("auto/").map(parse).transpose()?;
        let limit = match auto {
            Some(rows) if mode != "sync" => {
                ChunkCost::from_rows(rows)?.width(n, MAX_CHUNK, &split)?
            }
            Some(_) => candle_core::bail!("adaptive widths require a pipeline"),
            None => parse(chunk)?,
        };
        if n == 0 || n > ids.len() || n >= MAX_CONTEXT {
            candle_core::bail!("invalid prompt length")
        }
        model.reset()?;
        model.set_chunk_limit(limit)?;
        let input = &ids[..n];
        let check = action == "check";
        let t = Instant::now();
        let (token, score) = if check {
            if model.set_chunk_limit(MAX_CHUNK + 1).is_ok() || model.set_chunk_limit(0).is_ok() {
                candle_core::bail!("accepted invalid chunk limit")
            }
            let pre = model.forward(input)?;
            if model.set_chunk_limit(1).is_ok() {
                candle_core::bail!("changed chunk limit in flight")
            }
            let decode = model.forward(&ids[..1])?;
            let (p, d) = refs
                .entry(n)
                .or_insert_with(|| (pre.clone(), decode.clone()));
            if pre
                .iter()
                .zip(p.iter())
                .chain(decode.iter().zip(d.iter()))
                .any(|(x, y)| x.to_bits() != y.to_bits())
            {
                candle_core::bail!("logits differed at length {n}, chunk {limit}")
            }
            let (tok, s) = pre
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap();
            (tok as u32, *s)
        } else {
            if !matches!(action, "warmup" | "time") {
                candle_core::bail!("unknown replay phase")
            }
            let choice = model.greedy(input)?;
            (choice.id, choice.logit)
        };
        let ms = t.elapsed().as_secs_f64() * 1000.;
        if model.position() != n + usize::from(check) {
            candle_core::bail!("wrong recurrent cursor")
        }
        println!(
            "{}",
            json!({"row":i,"mode":mode,"gpus":count,"length":n,"chunk":limit,"setup_rows":auto,"action":action,"ms":ms,"token":token,"logit":score})
        );
    }
    Ok(())
}
