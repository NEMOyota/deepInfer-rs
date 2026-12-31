//! Approximate the fill and drain time of a single, pipelined prompt.
//! Calibrate outside the measured window with two unsplit prompts.
use super::{LAYERS, LayerSplit, MAX_CHUNK, MAX_CONTEXT};
use candle_core::Result;
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ChunkCost {
    fixed_rows: usize,
}

impl ChunkCost {
    /// Fit t(n) = slope * (n + fixed_rows). Use two non-decode widths.
    pub fn fit(short: (usize, Duration), long: (usize, Duration)) -> Result<Self> {
        let ((n, a), (m, b)) = (short, long);
        if !(2..=MAX_CHUNK).contains(&n) || m <= n || m > MAX_CHUNK || b <= a {
            candle_core::bail!("calibration requires increasing prefill sizes and durations")
        }
        let (a, b) = (a.as_nanos(), b.as_nanos());
        let Some(intercept) = (a * m as u128).checked_sub(b * n as u128) else {
            candle_core::bail!("negative setup time, check calibration points")
        };
        let rows = (intercept + (b - a) / 2) / (b - a);
        Self::from_rows(rows.min(MAX_CONTEXT as u128) as usize)
    }
    pub fn from_rows(fixed_rows: usize) -> Result<Self> {
        if fixed_rows > MAX_CONTEXT {
            candle_core::bail!("setup cost exceeds context limit")
        }
        Ok(Self { fixed_rows })
    }
    pub fn fixed_rows(self) -> usize {
        self.fixed_rows
    }

    /// Target the shortest prefill for an otherwise empty pipeline. Sum the
    /// setup paid on the slowest stage over all chunks and one extra chunk
    /// of work on each other stage. Terms independent of width cancel out.
    /// Keep the real last row count: no fabricated positions or cache pages.
    pub fn width(self, n: usize, cap: usize, split: &LayerSplit) -> Result<usize> {
        if !(1..=MAX_CONTEXT).contains(&n) || !(1..=MAX_CHUNK).contains(&cap) {
            candle_core::bail!("invalid prefill length or chunk limit")
        }
        let max_layer_count = split.stages().iter().map(|r| r.len()).max().unwrap();
        let first = n.min(cap);
        if max_layer_count == LAYERS || first <= 16 {
            return Ok(first);
        }
        let score = |width| {
            let count = n.div_ceil(width);
            let critical = count * self.fixed_rows * max_layer_count;
            let fill = width * (LAYERS - max_layer_count);
            (critical + fill, count)
        };
        // The tensor cores process rows in tiles of 16. The cap is always
        // a legal choice, even when the user provided an irregular limit.
        Ok(std::iter::once(first)
            .chain((16..first).step_by(16))
            .min_by_key(|&m| score(m))
            .unwrap())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn recover_startup_cost_and_reject_noisy_curves() -> Result<()> {
        let t = |n| Duration::from_micros(n);
        let c = ChunkCost::fit((64, t(120)), (96, t(152)))?;
        assert_eq!(c.fixed_rows(), 56);
        for (n, m, a, b) in [
            (0, 8, 1, 3),
            (32, 32, 1, 2),
            (16, 32, 3, 1),
            (32, 64, 3, 3),
            (10, 20, 1, 5),
            (256, 513, 300, 500),
        ] {
            assert!(ChunkCost::fit((n, t(a)), (m, t(b))).is_err());
        }
        assert!(ChunkCost::from_rows(usize::MAX).is_err());
        Ok(())
    }
    #[test]
    fn more_stages_favor_smaller_chunks() -> Result<()> {
        let c = ChunkCost::from_rows(90)?;
        assert_eq!(c.width(512, 512, &LayerSplit::even(1)?)?, 512);
        assert_eq!(c.width(512, 512, &LayerSplit::even(2)?)?, 256);
        assert_eq!(c.width(512, 512, &LayerSplit::even(4)?)?, 128);
        let uneven = LayerSplit::from_counts(&[36, 4])?;
        assert_eq!(c.width(512, 512, &uneven)?, 512);
        Ok(())
    }
    #[test]
    fn handles_ragged_limits_and_one_row_tails() -> Result<()> {
        let c = ChunkCost::from_rows(64)?;
        let split = LayerSplit::even(4)?;
        for n in 1..=MAX_CONTEXT {
            for cap in [1, 17, 128, 163, 511, 512] {
                let m = c.width(n, cap, &split)?;
                assert!((1..=cap.min(n)).contains(&m));
                assert!(m == cap.min(n) || m % 16 == 0);
            }
        }
        assert!(c.width(0, 1, &split).is_err());
        assert!(c.width(2049, 1, &split).is_err());
        assert!(c.width(5, 0, &split).is_err());
        assert!(c.width(5, 513, &split).is_err());
        Ok(())
    }
}
