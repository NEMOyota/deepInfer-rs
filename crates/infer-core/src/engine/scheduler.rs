//! Read-only planning against hard resource limits.
use super::*;
fn item(s: &Sequence, limit: usize, page_size: usize) -> BatchItem {
    let start = s.progress.computed;
    let (phase, tokens) = if start < s.request.prompt.len() {
        (
            Phase::Prefill,
            s.request.prompt[start..start + limit.min(s.request.prompt.len() - start)].to_vec(),
        )
    } else {
        (Phase::Decode, vec![s.pending.expect("decode input")])
    };
    let tokens_len = tokens.len();
    BatchItem {
        id: s.request.id,
        start,
        phase,
        tokens,
        sample: start + tokens_len >= s.request.prompt.len(),
        generated: s.progress.generated,
        pages: s.pages[..(start + tokens_len).div_ceil(page_size)].to_vec(),
    }
}
pub(super) fn select(
    sequences: &BTreeMap<Id, Sequence>,
    limits: &Limits,
    capabilities: Capabilities,
) -> Vec<BatchItem> {
    let mut remaining = limits.work_tokens;
    let mut items = Vec::new();
    let mut candidates: Vec<_> = sequences
        .values()
        .filter(|s| s.state == RequestState::Active)
        .collect();
    candidates.sort_by_key(|s| (s.last_service, s.request.id));
    for s in candidates {
        if s.output.len() >= limits.output {
            continue;
        }
        let i = item(s, remaining.min(limits.chunk), limits.page_size);
        if !capabilities.mixed
            && items
                .first()
                .is_some_and(|head: &BatchItem| head.phase != i.phase)
        {
            continue;
        }
        let mut i = if let Some(model) = &limits.cost {
            let Some(i) = model.fit(&items, i) else {
                continue;
            };
            i
        } else {
            i
        };
        i.pages
            .truncate((i.start + i.tokens.len()).div_ceil(limits.page_size));
        remaining -= i.tokens.len();
        items.push(i);
        if remaining == 0 {
            break;
        }
    }
    items
}
