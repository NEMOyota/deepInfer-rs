//! Validate the entire decode group on the host, before mutating GPU state.
//! A packed row always carries its own (slot, absolute position) pair.
use super::MAX_CONTEXT;
use candle_core::Result;

pub(crate) const MAX_SLOTS: usize = 32;

pub(crate) struct DecodeRows {
    width: usize,
    items: [i32; MAX_SLOTS * 2],
    ids: [u32; MAX_SLOTS],
}

impl DecodeRows {
    pub fn plan(
        tokens: &[(usize, u32)],
        cap: usize,
        mut position: impl FnMut(usize) -> Result<usize>,
    ) -> Result<Self> {
        let width = tokens.len();
        if width < 2 || width > cap || cap > MAX_SLOTS {
            candle_core::bail!("decode group width {width} outside 2..={cap}")
        }
        let mut plan = Self {
            width,
            items: [0; MAX_SLOTS * 2],
            ids: [0; MAX_SLOTS],
        };
        let mut seen = 0u32;
        for (i, &(slot, id)) in tokens.iter().enumerate() {
            if slot >= MAX_SLOTS || seen & (1 << slot) != 0 {
                candle_core::bail!("invalid or duplicate decode slot {slot}")
            }
            let cursor = position(slot)?;
            if cursor >= MAX_CONTEXT {
                candle_core::bail!("no room left for a token in slot {slot}")
            }
            seen |= 1 << slot;
            plan.ids[i] = id;
            plan.items[2 * i] = slot as i32;
            plan.items[2 * i + 1] = cursor as i32;
        }
        Ok(plan)
    }
    pub fn ids(&self) -> &[u32] {
        &self.ids[..self.width]
    }
    pub fn locations(&self) -> &[i32] {
        &self.items[..self.width * 2]
    }
}

pub(crate) fn check_buckets(width: usize, capacity: usize, capture: &[usize]) -> Result<()> {
    if !(2..=capacity.min(MAX_SLOTS)).contains(&width) {
        candle_core::bail!("invalid decode capacity {width}")
    }
    let mut seen = 0u64;
    for &n in capture {
        if !(2..=width).contains(&n) || seen & (1 << n) != 0 {
            candle_core::bail!("invalid or duplicate decode capture width {n}")
        }
        seen |= 1 << n;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preserves_reordered_slots_and_never_pads_a_missing_request() -> Result<()> {
        for width in 2..=MAX_SLOTS {
            let inputs = (0..width)
                .map(|i| ((31 + 17 * i) % 32, i as u32 * 37))
                .collect::<Vec<_>>();
            let group = DecodeRows::plan(&inputs, 32, |s| Ok(s * 66 + 1))?;
            assert_eq!(group.ids().len(), width);
            assert_eq!(group.locations().len(), width * 2);
            for (i, &(s, id)) in inputs.iter().enumerate() {
                assert_eq!(group.ids()[i], id);
                assert_eq!(
                    group.locations()[2 * i..2 * i + 2],
                    [s as i32, (s * 66 + 1) as i32]
                );
            }
        }
        Ok(())
    }
    #[test]
    fn checks_width_slot_aliasing_and_position_before_dispatch() {
        for tokens in [
            vec![],
            vec![(0, 7)],
            vec![(1, 0), (1, 7)],
            vec![(2, 7), (usize::MAX, 0)],
            vec![(32, 2), (0, 1)],
            vec![(0, 1), (1, 2), (2, 3)],
        ] {
            assert!(DecodeRows::plan(&tokens, 2, |_| Ok(0)).is_err());
        }
        let pair = [(1, 3), (2, 4)];
        assert!(DecodeRows::plan(&pair, 2, |_| Ok(MAX_CONTEXT - 1)).is_ok());
        assert!(DecodeRows::plan(&pair, 2, |s| Ok(if s == 1 { 0 } else { MAX_CONTEXT })).is_err());
        assert!(
            DecodeRows::plan(&pair, 2, |s| if s == 1 {
                Ok(0)
            } else {
                candle_core::bail!("busy slot")
            })
            .is_err()
        );
    }
    #[test]
    fn graphs_are_only_captured_for_real_widths() {
        for bad in [
            vec![1],
            vec![0],
            vec![4, 3, 4],
            vec![2, usize::MAX],
            vec![5],
        ] {
            assert!(check_buckets(4, 8, &bad).is_err());
        }
        assert!(check_buckets(32, 32, &[32, 8, 2]).is_ok());
        assert!(check_buckets(4, 8, &[]).is_ok());
        assert!(check_buckets(8, 3, &[]).is_err());
    }
}
