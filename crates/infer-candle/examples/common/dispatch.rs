//! Replay one drained replica's observed dispatch stream on fresh, private KV.
//! Never infer rows from a wall clock. The caller supplies ordered (slot, width)
//! records and forces the actual prefix at every decode position.
use super::{BatchPlan, Case, Window};
use infer_core::{BatchItem, PageHandle, Phase};
use std::collections::BTreeSet;

pub fn restore(
    generation: u64,
    c: &Case,
    w: &Window,
    dispatch: &[Vec<(usize, usize)>],
) -> Result<Vec<BatchPlan>, &'static str> {
    if c.shared != 0
        || c.private_prefix.is_some()
        || dispatch.is_empty()
        || dispatch.len() != w.jobs
        || w.round != 1
    {
        return Err("expected an isolated trace without cached prefix");
    }
    let mut starts = vec![0; w.tokens.len()];
    let mut pages = vec![vec![]; starts.len()];
    let mut next = 0;
    let mut steps = Vec::new();
    for rows in dispatch {
        let mut seen = BTreeSet::new();
        let mut items = Vec::new();
        let mut budget = c.budget;
        for &(slot, width) in rows {
            if slot >= pages.len() || !seen.insert(slot) || width == 0 || width > budget {
                return Err("bad dispatch row");
            }
            budget -= width;
            let start = starts[slot];
            let end = start + width;
            let prompt = c.prompts[slot];
            let (phase, tokens, generated) = if start < prompt {
                if end > prompt || width > c.chunk {
                    return Err("overlong prefill row");
                }
                (Phase::Prefill, c.prompt(slot)[start..end].to_vec(), 0)
            } else {
                let generated = start - prompt + 1;
                if width != 1 || generated >= w.decode {
                    return Err("invalid decode row");
                }
                (
                    Phase::Decode,
                    vec![w.tokens[slot][generated - 1]],
                    generated,
                )
            };
            let table = &mut pages[slot];
            while table.len() < end.div_ceil(16) {
                if next >= c.pages.unwrap_or(2048) {
                    return Err("trace needs more scratch pages");
                }
                table.push(PageHandle {
                    slot: next,
                    generation,
                });
                next += 1;
            }
            items.push(BatchItem {
                id: slot as u64,
                start,
                phase,
                tokens,
                sample: end >= prompt,
                generated,
                pages: table.clone(),
            });
            starts[slot] = end;
        }
        if items.is_empty() {
            return Err("empty job");
        }
        steps.push(BatchPlan {
            job: steps.len() as u64 + 1,
            page_size: 16,
            items,
        });
    }
    for (i, n) in starts.into_iter().enumerate() {
        if n != 0 && n != w.prompts[i] + w.decode - 1 {
            return Err("incomplete trace");
        }
    }
    Ok(steps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn reconstruct_order_and_teacher_history_only_for_this_replica() {
        let c: Case = serde_json::from_value(json!({
            "name":"mixed","chunk":2,"budget":3,"pages":2,
            "decode":2,"prompts":[1,3,1]
        }))
        .unwrap();
        let w: Window = serde_json::from_value(json!({
            "case":"mixed","round":1,"jobs":3,"decode":2,"prompts":c.prompts,
            "tokens":[[107,108],[203,204],[9,10]]
        }))
        .unwrap();
        let rows = [vec![(1, 2), (0, 1)], vec![(0, 1), (1, 1)], vec![(1, 1)]];
        let jobs = restore(1, &c, &w, &rows).unwrap();
        let next = restore(2, &c, &w, &rows).unwrap();
        let a = jobs[0].items[0].pages[0];
        let b = next[0].items[0].pages[0];
        assert_eq!(a.slot, b.slot);
        assert!(b.generation > a.generation);
        assert!(!jobs[0].items[0].sample);
        assert_eq!(jobs[1].items[0].tokens, [107]);
        assert_eq!(jobs[1].items[1].tokens, c.prompt(1)[2..]);
        assert_eq!(jobs[2].items[0].tokens, [203]);
        assert_eq!(jobs[2].items[0].generated, 1);
        assert_eq!(jobs[0].items[0].pages, jobs[2].items[0].pages);
        assert_ne!(jobs[0].items[0].pages, jobs[0].items[1].pages);
        // Same item twice, prefill too wide, decode too wide, truncated last row.
        for bad in [vec![(1, 1), (1, 1)], vec![(1, 3)], vec![(0, 2)], vec![]] {
            let mut changed = rows.clone();
            changed[1] = bad;
            assert!(restore(1, &c, &w, &changed).is_err());
        }
        let mut changed = rows;
        changed[2] = vec![(2, 1)];
        assert!(restore(1, &c, &w, &changed).is_err());
    }
}
