//! Replay a frozen teacher sequence. Store every vocabulary value in f32le row order.
mod common;
use infer_core::{Backend, BatchItem, BatchPlan, PageHandle, Phase, SubmitOutcome};
use serde::Deserialize;
use std::{
    env,
    error::Error,
    fs::File,
    io::{BufWriter, Write},
};

#[derive(Deserialize)]
struct Case {
    name: String,
    prompt: Vec<u32>,
    forced: Vec<u32>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = env::args().collect();
    let [_, weights, backend, plan, output] = args.as_slice() else {
        return Err("usage: device_logits WEIGHTS BACKEND CASES.json OUTPUT.f32".into());
    };
    let cases: Vec<Case> = serde_json::from_slice(&std::fs::read(plan)?)?;
    let size = 16;
    let pages = cases
        .iter()
        .map(|c| (c.prompt.len() + c.forced.len()).div_ceil(size))
        .max()
        .ok_or("empty cases")?;
    let mut model = common::load(weights, backend, pages.max(128), size, true)?;
    let mut file = BufWriter::with_capacity(1 << 20, File::create_new(output)?);
    let mut job = 0;
    for (i, case) in cases.iter().enumerate() {
        if case.prompt.is_empty() || case.forced.is_empty() {
            return Err("empty history".into());
        }
        let mut start = 0;
        let mut tokens = case.prompt.clone();
        let mut greedy = Vec::new();
        for &next in &case.forced {
            job += 1;
            let end = start + tokens.len();
            let item = BatchItem {
                id: i as u64,
                start,
                tokens,
                sample: true,
                generated: greedy.len(),
                phase: if start == 0 {
                    Phase::Prefill
                } else {
                    Phase::Decode
                },
                pages: (0..end.div_ceil(size))
                    .map(|n| PageHandle {
                        slot: pages - 1 - n,
                        generation: i as u64 + 1,
                    })
                    .collect(),
            };
            let plan = BatchPlan {
                job,
                items: vec![item],
                page_size: size,
            };
            let status = model.submit(&plan, job);
            if !matches!(status, SubmitOutcome::Accepted) {
                return Err(format!("submit {job}: {status:?}").into());
            }
            let receipt = loop {
                if let Some(receipt) = model.poll(job).pop() {
                    break receipt;
                }
                if let Some(error) = model.fence_error() {
                    return Err(error.to_owned().into());
                }
                std::thread::yield_now();
            };
            assert_eq!(job, receipt.job);
            let result = receipt.result?;
            greedy.push(result[0].token.ok_or("no token")?);
            for val in model
                .last_logits()
                .ok_or("no logits")?
                .flatten_all()?
                .to_vec1::<f32>()?
            {
                if !val.is_finite() {
                    return Err("nonfinite logits".into());
                }
                file.write_all(&val.to_le_bytes())?;
            }
            tokens = vec![next];
            start = end;
        }
        println!("{} greedy {greedy:?} target {:?}", case.name, case.forced);
    }
    file.flush()?;
    println!("{:?}", model.replay_stats());
    Ok(())
}
