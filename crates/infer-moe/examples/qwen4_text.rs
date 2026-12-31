//! Single sequence replay. The optional second line forces decode history.
//! Use independent processes for diagnostics and throughput comparisons.
use candle_core::{Error, Result};
use infer_moe::{
    checkpoint::Checkpoint,
    cuda::{
        Rank,
        qwen::{ReductionOrder, Session},
    },
    qwen4::{MAX_CHUNK, MAX_CONTEXT},
};
use serde_json::json;
use std::{
    env,
    fs::{self, File},
    io::{BufWriter, Write},
    path::Path,
    time::Instant,
};
fn parse(v: &str) -> Result<usize> {
    v.parse().map_err(Error::wrap)
}
fn tokens(text: &str) -> Result<Vec<u32>> {
    text.split_whitespace()
        .map(|id| id.parse().map_err(Error::wrap))
        .collect()
}
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() < 9 {
        candle_core::bail!(
            "qwen4_text INPUT_IDS OUT_DIR GPUS eager|graph|fixed|fixed-graph bench|logits|greedy REPEATS STEPS CHUNK [--pipeline] GGUF..."
        )
    }
    let dir = Path::new(&args[1]);
    let count = parse(&args[2])?;
    let (graph, order) = match args[3].as_str() {
        "eager" => (false, ReductionOrder::Adaptive),
        "graph" => (true, ReductionOrder::Adaptive),
        "fixed" => (false, ReductionOrder::Fixed),
        "fixed-graph" => (true, ReductionOrder::Fixed),
        _ => candle_core::bail!("bad execution mode"),
    };
    let dump = match args[4].as_str() {
        "logits" => true,
        #[cfg(feature = "snapshots")]
        "snapshots" if !graph => true,
        "bench" | "greedy" => false,
        _ => candle_core::bail!("bad output mode"),
    };
    let greedy = args[4] == "greedy";
    let repeats = parse(&args[5])?;
    let steps = parse(&args[6])?;
    let chunk = parse(&args[7])?;
    let input = fs::read_to_string(&args[0])?;
    let mut lines = input.lines();
    let prompt = tokens(lines.next().unwrap_or_default())?;
    let teacher = tokens(lines.next().unwrap_or_default())?;
    if prompt.is_empty()
        || steps == 0
        || steps > MAX_CONTEXT
        || prompt.len() + steps - 1 > MAX_CONTEXT
        || repeats == 0
        || !(1..=MAX_CHUNK).contains(&chunk)
        || !(1..=4).contains(&count)
        || (!teacher.is_empty() && teacher.len() != steps - 1)
        || lines.any(|s| !s.trim().is_empty())
    {
        candle_core::bail!("invalid sequence plan")
    }
    fs::create_dir(dir)?;
    let mut log = File::create(dir.join("result.jsonl"))?;
    let mut stream = if dump {
        Some(BufWriter::new(File::create(dir.join("logits.f32"))?))
    } else {
        None
    };
    let start = Instant::now();
    let pipeline = args[8] == "--pipeline";
    let db = Checkpoint::open(&args[8 + usize::from(pipeline)..])?;
    let part = db.shape()?.partition(1, 1, 0)?;
    let ranks = (0..count)
        .map(|i| Rank::new(i, part.clone(), None))
        .collect::<Result<Vec<_>>>()?;
    let mut model = Session::load_with_order(&db, &ranks, chunk, order)?;
    if pipeline {
        model.enable_pipeline()?;
    }
    let init = ms(start);
    let t = Instant::now();
    if graph {
        model.capture_decode(prompt[0])?;
    }
    writeln!(
        log,
        "{}",
        json!({"gpus":count,"init_ms":init,"capture_ms":ms(t),"eos":model.eos(),
        "pipeline":pipeline,"device_readout":greedy,"order":format!("{order:?}"),"teacher":!teacher.is_empty(),"graph":graph,"chunk":chunk,"prompt":prompt.len()})
    )?;
    for r in 0..repeats {
        model.reset()?;
        #[cfg(feature = "snapshots")]
        if args[4] == "snapshots" {
            model.enable_snapshots(&dir.join(format!("layers-{r}")))?;
        }
        if dump {
            assert!(model.forward(&[]).is_err());
            assert!(model.forward(&[u32::MAX]).is_err());
            let mut truncated = vec![prompt[0]; chunk + 1];
            truncated[chunk] = u32::MAX;
            assert!(model.forward(&truncated).is_err());
            assert!(model.forward(&vec![prompt[0]; MAX_CONTEXT + 1]).is_err());
            assert_eq!(model.position(), 0);
        }
        let mut rows = Vec::with_capacity(steps);
        let mut previous = 0;
        let t = Instant::now();
        for j in 0..steps {
            let tic = Instant::now();
            let token = if j > 0 && !teacher.is_empty() {
                teacher[j - 1]
            } else {
                previous
            };
            let ids = if j == 0 {
                prompt.as_slice()
            } else {
                std::slice::from_ref(&token)
            };
            let mut logits = Vec::new();
            let (mut top, mut score);
            if greedy {
                let choice = model.greedy(ids)?;
                top = choice.id;
                score = choice.logit;
            } else {
                logits = model.forward(ids)?;
                top = 0;
                score = logits[0];
                for (i, &x) in logits.iter().enumerate().skip(1) {
                    if x > score {
                        score = x;
                        top = i as u32;
                    }
                }
            }
            previous = top;
            let dt = ms(tic);
            rows.push((top, score, dt));
            if let Some(f) = stream.as_mut() {
                for val in &logits {
                    f.write_all(&val.to_le_bytes())?;
                }
            }
        }
        let wall = ms(t);
        if model.position() != prompt.len() + steps - 1 {
            candle_core::bail!("wrong token position")
        }
        for (step, (token, logit, ms)) in rows.into_iter().enumerate() {
            writeln!(
                log,
                "{}",
                json!({"round":r,"step":step,"token":token,"logit":logit,"ms":ms})
            )?;
        }
        writeln!(log, "{}", json!({"round":r,"wall_ms":wall}))?;
    }
    if let Some(f) = stream.as_mut() {
        f.flush()?;
    }
    Ok(())
}
