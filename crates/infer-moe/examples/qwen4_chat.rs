//! Single-turn text chat for Qwen4-Exp. Read JSON strings from stdin.
//! This example uses a fresh history per line, greedy decoding, no tools.
use candle_core::{Error, Result};
use infer_moe::{
    checkpoint::Checkpoint,
    cuda::{
        Rank,
        qwen::{ReductionOrder, Session},
    },
    qwen4::{ChunkCost, LayerSplit, MAX_CHUNK, MAX_CONTEXT},
    tokenizer::TextCodec,
};
use serde_json::json;
use std::{
    env,
    io::{self, BufRead, Write},
    time::Instant,
};

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if args.len() < 3 {
        candle_core::bail!("qwen4_chat GPUS MAX_NEW_TOKENS [--setup-rows N] GGUF...")
    }
    let count = args[0].parse::<usize>().map_err(Error::wrap)?;
    let limit = args[1].parse::<usize>().map_err(Error::wrap)?;
    if !(1..=4).contains(&count) || !(1..=MAX_CONTEXT).contains(&limit) {
        candle_core::bail!("invalid GPU count or output limit")
    }
    let split = LayerSplit::even(count)?;
    let (policy, idx) = if args[2] == "--setup-rows" {
        if args.len() < 5 {
            candle_core::bail!("missing setup cost or weights")
        }
        (
            Some(ChunkCost::from_rows(args[3].parse().map_err(Error::wrap)?)?),
            4,
        )
    } else {
        (None, 2)
    };
    let db = Checkpoint::open(&args[idx..])?;
    let codec = TextCodec::from_gguf(&db)?;
    let part = db.shape()?.partition(1, 1, 0)?;
    let ranks = (0..count)
        .map(|i| Rank::new(i, part.clone(), None))
        .collect::<Result<Vec<_>>>()?;
    let mut model = Session::load_with_order(&db, &ranks, MAX_CHUNK, ReductionOrder::Fixed)?;
    if count > 1 {
        model.enable_pipeline()?;
    }
    let seed = codec.user_turn("")?[0];
    model.capture_decode(seed)?;
    let mut out = io::BufWriter::new(io::stdout().lock());
    for (row, line) in io::stdin().lock().lines().enumerate() {
        let text: String = serde_json::from_str(&line?).map_err(Error::wrap)?;
        let prompt = codec.user_turn(&text)?;
        if prompt.len() + limit - 1 > MAX_CONTEXT {
            writeln!(
                out,
                "{}",
                json!({"row":row,"error":"context overflow","prompt_tokens":prompt.len()})
            )?;
            out.flush()?;
            continue;
        }
        model.reset()?;
        let mut ids = Vec::with_capacity(limit);
        let mut reason = "length";
        let mut stop = -1;
        let clock = Instant::now();
        let width = if let Some(cost) = policy {
            let size = cost.width(prompt.len(), MAX_CHUNK, &split)?;
            model.set_chunk_limit(size)?;
            size
        } else {
            MAX_CHUNK
        };
        let mut first_ms = 0.;
        for i in 0..limit {
            let input = if i == 0 { &prompt[..] } else { &ids[i - 1..] };
            let best = model.greedy(input)?;
            if i == 0 {
                first_ms = clock.elapsed().as_secs_f64() * 1000.;
            }
            if !codec.is_text(best.id) {
                reason = if codec.is_stop(best.id) {
                    "stop"
                } else {
                    "control"
                };
                stop = best.id as i64;
                break;
            }
            ids.push(best.id);
        }
        let model_ms = clock.elapsed().as_secs_f64() * 1000.;
        writeln!(
            out,
            "{}",
            json!({"row":row,"prompt_tokens":prompt.len(),"chunk":width,"ids":ids,
            "reason":reason,"stop":stop,"text":codec.decode(&ids)?,
            "first_ms":first_ms,"model_ms":model_ms})
        )?;
        out.flush()?;
    }
    Ok(())
}
