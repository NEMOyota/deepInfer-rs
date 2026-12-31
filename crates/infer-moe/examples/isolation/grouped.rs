//! Verify joint decode against full logits from the single-sequence path.
//! No performance claims are made by this program.
use candle_core::Result;
use infer_moe::cuda::qwen::{Pipeline, Ticket};

fn compare(model: &mut Pipeline<'_>, ticket: Ticket, reference: &[f32]) -> Result<()> {
    let (token, got) = model.wait_with_logits(ticket)?;
    assert!(model.wait(ticket).is_err());
    assert_eq!(got.len(), reference.len());
    if let Some(i) = got
        .iter()
        .zip(reference)
        .position(|(x, y)| !x.is_finite() || x.to_bits() != y.to_bits())
    {
        candle_core::bail!(
            "slot {} at position {} logit {i} differed: {} vs {}",
            ticket.slot(),
            model.position(ticket.slot())?,
            got[i],
            reference[i]
        )
    }
    let (id, &score) = reference
        .iter()
        .enumerate()
        .max_by(|(i, x), (j, y)| x.partial_cmp(y).unwrap().then_with(|| j.cmp(i)))
        .unwrap();
    assert_eq!(
        (token.id as usize, token.logit.to_bits()),
        (id, score.to_bits())
    );
    Ok(())
}

pub(super) fn check(
    model: &mut Pipeline<'_>,
    turns: &[Vec<Vec<u32>>],
    refs: &[Vec<Vec<f32>>],
    gpus: usize,
    seed: Option<u32>,
) -> Result<()> {
    let count = turns.len();
    assert_eq!(count, 6);
    let captures: &[usize] = if seed.is_some() { &[2, 4, 6] } else { &[] };
    let token = turns[0][0][0];
    assert!(
        model
            .submit_decode_group(&[(0, token), (1, token)])
            .is_err()
    );
    assert!(model.enable_decode_groups(count, &[1, 2], token).is_err());
    model.enable_decode_groups(count, captures, token)?;
    assert!(model.enable_decode_groups(count, captures, token).is_err());
    assert_eq!(model.group_graphs(), captures.len() * gpus);
    model.enable_logit_copies()?;
    let mut compared = 0;
    let mut graph = 0;
    let mut eager = 0;
    let mut cancelled = 0;
    // Rotate request lifetimes across all physical positions. Mix queues
    // of width one, an exact graph hit, and an eager group with no graph.
    let widths: &[&[usize]] = &[
        &[6],
        &[2, 2, 2],
        &[3, 3],
        &[4, 2],
        &[5, 1],
        &[6],
        &[3, 2, 1],
        &[2, 4],
    ];
    for epoch in 0..count {
        let req = |slot: usize| (slot + epoch) % count;
        let mut init = vec![];
        for slot in 0..count {
            model.reset(slot)?;
            init.push(model.submit(slot, &turns[req(slot)][0])?);
        }
        assert!(
            model
                .submit_decode_group(&[(1, token), (4, token)])
                .is_err()
        );
        for t in init.into_iter().rev() {
            compare(model, t, &refs[req(t.slot())][0])?;
            compared += 1;
        }
        // The owner of the pinned input is cancelled before the sibling
        // retires. Reuse that slot while the sibling receipt is outstanding.
        let pair = [(0, turns[req(0)][1][0]), (1, turns[req(1)][1][0])];
        let tickets = model.submit_decode_group(&pair)?;
        assert!(model.reset(0).is_err());
        assert!(model.submit_decode_group(&pair).is_err());
        model.cancel(tickets[0])?;
        assert!(model.ready(tickets[0]).is_err());
        assert!(model.cancel(tickets[0]).is_err());
        let restart = model.submit(0, &turns[req(0)][0])?;
        compare(model, tickets[1], &refs[req(1)][1])?;
        compare(model, restart, &refs[req(0)][0])?;
        model.reset(1)?;
        let restart = model.submit(1, &turns[req(1)][0])?;
        compare(model, restart, &refs[req(1)][0])?;
        compared += 3;
        cancelled += 1;
        for invalid in [
            [(0, token), (0, token)],
            [(2, token), (0, u32::MAX)],
            [(0, token), (count, token)],
        ] {
            assert!(model.submit_decode_group(&invalid).is_err());
        }
        for (i, &groups) in widths.iter().enumerate() {
            let step = i + 1;
            let mut order = (0..count).collect::<Vec<_>>();
            order.rotate_left((i + epoch) % count);
            if step % 2 == 0 {
                order.reverse()
            }
            let mut pending = vec![];
            let mut off = 0;
            for &width in groups {
                let part = &order[off..off + width];
                let jobs = part
                    .iter()
                    .map(|&slot| (slot, turns[req(slot)][step][0]))
                    .collect::<Vec<_>>();
                off += width;
                if width == 1 {
                    pending.push(model.submit(jobs[0].0, &[jobs[0].1])?);
                } else {
                    let group = model.submit_decode_group(&jobs)?;
                    assert!(group.iter().map(Ticket::slot).eq(part.iter().copied()));
                    let hits = group.iter().map(Ticket::graph_launches).sum::<u64>();
                    let slow = group.iter().map(Ticket::eager_forwards).sum::<u64>();
                    assert_eq!(hits + slow, gpus as u64);
                    assert_eq!(hits > 0, captures.contains(&width));
                    graph += hits;
                    eager += slow;
                    pending.extend(group);
                }
            }
            assert_eq!(pending.len(), count);
            pending.rotate_right(step % count);
            for t in pending.into_iter().rev() {
                let j = req(t.slot());
                compare(model, t, &refs[j][step])?;
                assert_eq!(model.position(t.slot())?, turns[j][0].len() + step);
                compared += 1;
            }
        }
        let full = (0..count).find(|&s| req(s) == 5).unwrap();
        assert!(
            model
                .submit_decode_group(&[((full + 1) % count, token), (full, token)])
                .is_err()
        );
    }
    println!(
        "{}",
        serde_json::json!({"gpus":gpus,"widths":[2,3,4,5,6],"captured":captures,"group_stage_replays":graph,"group_stage_eager":eager,"cancelled":cancelled,"full_vector_comparisons":compared})
    );
    Ok(())
}
