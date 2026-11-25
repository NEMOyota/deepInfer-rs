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
    pub fn predict(&self, items: &[BatchItem]) -> Option<Tick> {
        items.iter().try_fold(self.launch, |sum, i| {
            let n = i.tokens.len() as u64;
            let positions = (i.start as u64)
                .checked_mul(n)?
                .checked_add(n.checked_mul(n.checked_add(1)?)? / 2)?;
            sum.checked_add(n.checked_mul(self.token)?)?
                .checked_add(positions.checked_mul(self.attention)?)
        })
    }
    pub(crate) fn fit(&self, batch: &mut Vec<BatchItem>, item: BatchItem) -> Option<BatchItem> {
        let original = item.tokens.len();
        batch.push(item);
        let mut low = 0;
        let mut high = original;
        // The candidate owns its complete input. Evaluate shorter slices via a length argument.
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            let last = batch.last().unwrap();
            let n = middle as u64;
            let predicted = self.predict(&batch[..batch.len() - 1]).and_then(|sum| {
                let positions = (last.start as u64)
                    .checked_mul(n)?
                    .checked_add(n.checked_mul(n.checked_add(1)?)? / 2)?;
                sum.checked_add(n.checked_mul(self.token)?)?
                    .checked_add(positions.checked_mul(self.attention)?)
            });
            match predicted {
                None => {
                    low = original;
                    break;
                }
                Some(t) if t <= self.target => low = middle,
                _ => high = middle - 1,
            }
        }
        let mut result = batch.pop().unwrap();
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
