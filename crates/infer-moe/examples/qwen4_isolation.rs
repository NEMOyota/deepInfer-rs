//! GPU check for recurrent-state isolation. Use a separate process from
//! timing runs. The reference executes one request at a time without graphs.
use candle_core::{Error, Result};
use infer_moe::{
    checkpoint::Checkpoint,
    cuda::{
        Rank,
        qwen::{Pipeline, ReductionOrder, Session},
    },
    qwen4::{LayerSplit, MAX_CHUNK, MAX_CONTEXT},
};
use std::{env, fs};

#[path = "isolation/grouped.rs"]
mod grouped;
fn main() -> Result<()> {
    let mut args = env::args().skip(1).collect::<Vec<_>>();
    let groups = args.first().is_some_and(|s| s == "--groups");
    if groups {
        args.remove(0);
    }
    if args.len() < 4 {
        candle_core::bail!(
            "qwen4_isolation [--groups] INPUT_IDS GPUS eager|graph [--layers L1,L2,...] GGUF..."
        )
    }
    let ids = fs::read_to_string(&args[0])?
        .lines()
        .next()
        .unwrap_or_default()
        .split_whitespace()
        .map(|s| s.parse::<u32>().map_err(Error::wrap))
        .collect::<Result<Vec<_>>>()?;
    let count = args[1].parse::<usize>().map_err(Error::wrap)?;
    if ids.len() < 2040 || !(2..=4).contains(&count) {
        candle_core::bail!("need at least 2040 prompt tokens and 2-4 GPUs")
    }
    let seed = match args[2].as_str() {
        "graph" => Some(ids[0]),
        "eager" => None,
        _ => candle_core::bail!("unknown mode"),
    };
    let (split, path) = if args[3] == "--layers" && args.len() >= 6 {
        (args[4].parse::<LayerSplit>()?, 5)
    } else {
        (LayerSplit::even(count)?, 3)
    };
    let db = Checkpoint::open(&args[path..])?;
    let part = db.shape()?.partition(1, 1, 0)?;
    let ranks = (0..count)
        .map(|i| Rank::new(i, part.clone(), None))
        .collect::<Result<Vec<_>>>()?;
    let prompts = [1, 17, 128, 257, 513, 2040];
    let steps = 9;
    let turns = prompts
        .iter()
        .enumerate()
        .map(|(r, n)| {
            let offset = r * 113;
            let mut row = vec![
                (0..*n)
                    .map(|k| ids[(offset + k) % ids.len()])
                    .collect::<Vec<_>>(),
            ];
            row.extend((1..steps).map(|j| vec![ids[offset + j]]));
            row
        })
        .collect::<Vec<_>>();
    let mut refs = vec![];
    {
        let mut single = Session::load_with_order(&db, &ranks, MAX_CHUNK, ReductionOrder::Fixed)?;
        for turn in &turns {
            single.reset()?;
            refs.push(
                turn.iter()
                    .map(|ids| single.forward(ids))
                    .collect::<Result<Vec<_>>>()?,
            );
        }
    }
    if groups {
        let mut model = Pipeline::load_split(&db, &ranks, 176, prompts.len(), seed, &split)?;
        return grouped::check(&mut model, &turns, &refs, count, seed);
    }
    let mut model = Pipeline::load_split(&db, &ranks, 176, 4, seed, &split)?;
    assert_eq!(model.graphs(), if seed.is_some() { count * 4 } else { 0 });
    model.enable_logit_copies()?;
    let mut checks = 0;
    let mut nonready = 0;
    for batch in [[0, 2, 5, 3], [5, 4, 1, 2], [4, 3, 0, 5], [2, 5, 4, 1]] {
        for slot in 0..4 {
            model.reset(slot)?;
            // Invalid input after a valid first chunk cannot mutate state.
            let mut invalid = ids[..177].to_vec();
            invalid[176] = u32::MAX;
            assert!(model.submit(slot, &invalid).is_err());
            assert!(model.submit(slot, &[]).is_err());
            assert_eq!(model.position(slot)?, 0);
        }
        assert!(model.submit(4, &[ids[0]]).is_err());
        let aborted = model.submit(0, &ids[..400])?;
        if !model.ready(aborted)? {
            nonready += 1;
        }
        let other = model.submit(1, &turns[batch[1]][0])?;
        assert!(model.submit(0, &ids[..1]).is_err());
        assert!(model.reset(0).is_err());
        assert!(model.enable_logit_copies().is_err());
        model.cancel(aborted)?;
        assert_eq!(model.position(0)?, 0);
        assert!(model.wait(aborted).is_err());
        for step in 0..steps {
            let mut pending = vec![];
            for (slot, &req) in batch.iter().enumerate() {
                let ticket = if step == 0 && slot == 1 {
                    other
                } else {
                    model.submit(slot, &turns[req][step])?
                };
                assert_eq!(ticket.slot(), slot);
                pending.push((ticket, req));
            }
            assert!(model.cancel(aborted).is_err());
            pending.rotate_left(step % 4);
            for (ticket, req) in pending.into_iter().rev() {
                let (choice, v) = model.wait_with_logits(ticket)?;
                assert!(model.ready(ticket).is_err());
                assert!(model.wait(ticket).is_err());
                let want = &refs[req][step];
                assert_eq!(v.len(), want.len());
                if let Some(k) = v
                    .iter()
                    .zip(want)
                    .position(|(x, y)| x.to_bits() != y.to_bits())
                {
                    candle_core::bail!(
                        "slot {} case {req} step {step} logit {k} differed: {} vs {}",
                        ticket.slot(),
                        v[k],
                        want[k]
                    )
                }
                let (top, score) = want
                    .iter()
                    .enumerate()
                    .max_by(|(i, x), (j, y)| x.total_cmp(y).then_with(|| j.cmp(i)))
                    .unwrap();
                assert_eq!(choice.id as usize, top);
                assert_eq!(choice.logit.to_bits(), score.to_bits());
                let written = prompts[req] + step;
                assert_eq!(model.position(ticket.slot())?, written);
                if written == MAX_CONTEXT {
                    assert!(model.submit(ticket.slot(), &ids[..1]).is_err());
                }
                checks += 1;
            }
        }
    }
    model.reset(3)?;
    let unfinished = model.submit(3, &ids[..512])?;
    assert_eq!(unfinished.slot(), 3);
    drop(model);
    for r in &ranks {
        r.synchronize()?;
    }
    println!(
        "{}",
        serde_json::json!({"full_vector_comparisons":checks,"cancelled":4,"observed_in_flight":nonready,"gpus":count,"slots":4,"capture":seed.is_some(),"layers":split.stages().iter().map(|s|s.len()).collect::<Vec<_>>()})
    );
    Ok(())
}
