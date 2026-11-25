use crate::*;
/// Coefficients calibrated together for the supplied execution profile.
/// Nonnegative coefficients make predicted cost monotone in candidate chunk length.
#[derive(Debug, Clone)]
pub struct CostModel {
    pub profile: String,
    pub launch: Tick,
    pub token: Tick,
    pub attention: Tick,
    pub target: Tick,
}
impl CostModel {
    fn add_item(&self, base: Tick, start: usize, length: usize) -> Option<Tick> {
        let n = length as u64;
        let positions = (start as u64)
            .checked_mul(n)?
            .checked_add(n.checked_mul(n.checked_add(1)?)? / 2)?;
        base.checked_add(n.checked_mul(self.token)?)?
            .checked_add(positions.checked_mul(self.attention)?)
    }
    pub fn predict(&self, items: &[BatchItem]) -> Option<Tick> {
        items.iter().try_fold(self.launch, |base, i| {
            self.add_item(base, i.start, i.tokens.len())
        })
    }
    pub(crate) fn fit(&self, batch: &[BatchItem], mut result: BatchItem) -> Option<BatchItem> {
        let original = result.tokens.len();
        let base = self.predict(batch);
        let mut low = 0;
        let mut high = original;
        // The candidate owns its complete input. Evaluate shorter slices via a length argument.
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            let predicted = base.and_then(|b| self.add_item(b, result.start, middle));
            match predicted {
                None => {
                    low = original;
                    break;
                }
                Some(t) if t <= self.target => low = middle,
                _ => high = middle - 1,
            }
        }
        if batch.is_empty() {
            low = low.max(1)
        }
        if low == 0 {
            return None;
        }
        if low < original {
            result.tokens.truncate(low);
            result.sample = false;
        }
        Some(result)
    }
}
