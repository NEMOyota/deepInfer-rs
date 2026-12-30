use candle_core::Result;
use std::ops::Range;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExpertShape {
    pub experts: usize,
    pub top: usize,
    pub hidden: usize,
    pub intermediate: usize,
}

/// Ranks in a TP group own the same experts and disjoint FFN channels.
/// Different EP groups own disjoint experts. The sum of their contributions
/// is the routed branch; a shared expert must be added exactly once.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Partition {
    pub(crate) shape: ExpertShape,
    experts: Range<usize>,
    channels: Range<usize>,
}

impl ExpertShape {
    pub fn partition(self, ep: usize, tp: usize, rank: usize) -> Result<Partition> {
        let world = ep.checked_mul(tp).filter(|&v| v > 0);
        if !world.is_some_and(|n| rank < n)
            || self.experts == 0
            || !self.experts.is_multiple_of(ep)
            || self.top == 0
            || self.top > self.experts
            || self.hidden == 0
            || !self.hidden.is_multiple_of(256)
            || self.intermediate == 0
            || !self.intermediate.is_multiple_of(256)
            || !self.intermediate.is_multiple_of(tp)
            || !(self.intermediate / tp).is_multiple_of(16)
        {
            candle_core::bail!("invalid Q6_K expert geometry {self:?} ep={ep} tp={tp} rank={rank}")
        }
        let n = self.experts / ep;
        let m = self.intermediate / tp;
        let start = (rank / tp) * n;
        let channel = (rank % tp) * m;
        let p = Partition {
            shape: self,
            experts: start..start + n,
            channels: channel..channel + m,
        };
        p.packed_bytes()?;
        Ok(p)
    }
}
impl Partition {
    pub fn experts(&self) -> Range<usize> {
        self.experts.clone()
    }
    pub fn channels(&self) -> Range<usize> {
        self.channels.clone()
    }
    pub fn shape(&self) -> ExpertShape {
        self.shape
    }

    /// Gate, up and down, 6 bits per weight and a half scale per 16 weights.
    pub fn packed_bytes(&self) -> Result<usize> {
        [
            self.experts.len(),
            self.channels.len(),
            self.shape.hidden / 8,
            7,
            3,
        ]
        .into_iter()
        .try_fold(1usize, usize::checked_mul)
        .ok_or_else(|| candle_core::Error::Msg("expert weight size overflow".into()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    const SHAPE: ExpertShape = ExpertShape {
        experts: 256,
        top: 8,
        hidden: 2048,
        intermediate: 512,
    };
    #[test]
    fn every_expert_channel_has_one_owner() -> Result<()> {
        let all = SHAPE.partition(1, 1, 0)?.packed_bytes()?;
        assert_eq!(all, 704_643_072);
        for (ep, tp) in [(4, 1), (1, 4), (2, 2), (2, 1), (1, 2)] {
            let mut mask = vec![0; 256 * 512];
            for rank in 0..ep * tp {
                let part = SHAPE.partition(ep, tp, rank)?;
                assert_eq!(all, part.packed_bytes()? * ep * tp);
                for e in part.experts() {
                    for j in part.channels() {
                        mask[e * 512 + j] += 1;
                    }
                }
            }
            assert!(mask.iter().all(|&x| x == 1));
        }
        Ok(())
    }
    #[test]
    fn reject_invalid_grid_and_quantization_boundaries() {
        for (ep, tp, r) in [
            (0, 1, 0),
            (1, 0, 0),
            (1, 1, 1),
            (3, 1, 0),
            (1, 64, 0),
            (1, 3, 0),
            (usize::MAX, 2, 0),
        ] {
            assert!(SHAPE.partition(ep, tp, r).is_err());
        }
        assert!(ExpertShape { top: 0, ..SHAPE }.partition(1, 1, 0).is_err());
        assert!(
            ExpertShape {
                experts: usize::MAX,
                ..SHAPE
            }
            .partition(1, 1, 0)
            .is_err()
        );
    }
}
