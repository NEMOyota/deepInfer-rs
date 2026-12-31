//! A layer map is fixed before allocation and graph capture. Moving the
//! boundary changes who owns a layer, never its input or reduction order.
use super::LAYERS;
use candle_core::{Error, Result};
use std::{ops::Range, str::FromStr};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSplit(Vec<Range<usize>>);

impl LayerSplit {
    pub fn even(stages: usize) -> Result<Self> {
        if !(1..=LAYERS / 2).contains(&stages) {
            candle_core::bail!("invalid stage count {stages}")
        }
        Ok(Self(
            (0..stages)
                .map(|i| i * LAYERS / stages..(i + 1) * LAYERS / stages)
                .collect(),
        ))
    }
    /// Counts in launch order. Input stays on stage zero and the vocabulary
    /// projection on the last stage, even with an uneven layer distribution.
    pub fn from_counts(counts: &[usize]) -> Result<Self> {
        if !(1..=LAYERS / 2).contains(&counts.len()) {
            candle_core::bail!("invalid stage count {}", counts.len())
        }
        let mut ranges = Vec::with_capacity(counts.len());
        let mut offset = 0;
        for &n in counts {
            if n == 0 || n > LAYERS - offset {
                candle_core::bail!("each stage needs a nonempty, in-bounds layer range")
            }
            ranges.push(offset..offset + n);
            offset += n;
        }
        if offset != LAYERS {
            candle_core::bail!("split covers {offset} layers, expected {LAYERS}")
        }
        Ok(Self(ranges))
    }
    pub fn stages(&self) -> &[Range<usize>] {
        &self.0
    }
}

impl FromStr for LayerSplit {
    type Err = Error;
    fn from_str(text: &str) -> Result<Self> {
        let counts = text
            .split(',')
            .map(|s| s.parse().map_err(Error::wrap))
            .collect::<Result<Vec<_>>>()?;
        Self::from_counts(&counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stages_cover_all_layers_once_in_order() -> Result<()> {
        for n in 1..=LAYERS / 2 {
            let map = LayerSplit::even(n)?;
            let sizes = map.stages().iter().map(|r| r.len()).collect::<Vec<_>>();
            assert_eq!(sizes.len(), n);
            assert_eq!(LayerSplit::from_counts(&sizes)?, map);
        }
        let map: LayerSplit = "11,11,10,8".parse()?;
        assert_eq!(map.stages(), [0..11, 11..22, 22..32, 32..40]);
        Ok(())
    }
    #[test]
    fn rejects_holes_and_overflow_before_allocating() {
        for s in ["", "40,0", "0,40", "1,38", "20,,20", "1,40", "20,-1,21"] {
            assert!(s.parse::<LayerSplit>().is_err());
        }
        assert!(LayerSplit::from_counts(&[1, usize::MAX]).is_err());
        assert!(LayerSplit::even(0).is_err());
        assert!(LayerSplit::even(usize::MAX).is_err());
    }
}
