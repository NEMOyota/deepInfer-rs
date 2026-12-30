//! Read only the bytes for this rank. In particular, opening a checkpoint
//! does not pull a multi-GiB token lookup table into the device allocator.
use super::{ExpertShape, Partition};
use candle_core::{
    Error, Result,
    quantized::{
        GgmlDType,
        gguf_file::{Content, Value},
    },
};
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::BufReader,
    ops::Range,
    os::unix::fs::FileExt,
    path::Path,
    sync::Arc,
};
#[derive(Clone, Debug)]
pub struct Weight {
    file: Arc<File>,
    shape: Vec<usize>,
    dtype: GgmlDType,
    offset: u64,
    bytes: usize,
}
impl Weight {
    pub fn dims(&self) -> &[usize] {
        &self.shape
    }
    pub fn dtype(&self) -> GgmlDType {
        self.dtype
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn range(&self, bytes: Range<usize>) -> Result<Vec<u8>> {
        if bytes.start > bytes.end || bytes.end > self.bytes {
            candle_core::bail!("weight read out of bounds")
        }
        let mut data = Vec::new();
        data.try_reserve_exact(bytes.len()).map_err(Error::wrap)?;
        data.resize(bytes.len(), 0);
        self.read_into(bytes.start, &mut data)?;
        Ok(data)
    }
    /// Positional read into reusable host staging storage.
    pub fn read_into(&self, start: usize, dst: &mut [u8]) -> Result<()> {
        if start > self.bytes || dst.len() > self.bytes - start {
            candle_core::bail!("weight read out of bounds")
        }
        self.file.read_exact_at(dst, self.offset + start as u64)?;
        Ok(())
    }
    pub fn read(&self) -> Result<Vec<u8>> {
        self.range(0..self.bytes)
    }
    pub fn read_row(&self, i: usize, out: &mut [u8]) -> Result<()> {
        if self.shape.len() != 2 || i >= self.shape[0] || out.len() != self.bytes / self.shape[0] {
            candle_core::bail!("invalid matrix row or destination size")
        }
        self.file
            .read_exact_at(out, self.offset + (i * out.len()) as u64)?;
        Ok(())
    }
    pub fn row(&self, i: usize) -> Result<Vec<u8>> {
        if self.shape.len() != 2 || i >= self.shape[0] {
            candle_core::bail!("invalid matrix row {i}")
        }
        let stride = self.bytes / self.shape[0];
        self.range(i * stride..(i + 1) * stride)
    }
}
pub struct Checkpoint {
    metadata: HashMap<String, Value>,
    weights: BTreeMap<String, Weight>,
}
fn num(m: &HashMap<String, Value>, key: &str) -> Result<usize> {
    let v = m
        .get(key)
        .ok_or_else(|| Error::Msg(format!("missing GGUF {key}")))?;
    match v {
        Value::I32(i) if *i >= 0 => Ok(*i as usize),
        _ => Ok(usize::try_from(v.to_u64()?).map_err(Error::wrap)?),
    }
}
fn bounds(shape: &[usize], dtype: GgmlDType, offset: u64, len: u64) -> Result<usize> {
    if shape.is_empty()
        || shape.contains(&0)
        || !shape[shape.len() - 1].is_multiple_of(dtype.block_size())
    {
        candle_core::bail!("invalid {dtype:?} shape {shape:?}")
    }
    let bytes = shape
        .iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .and_then(|v| (v / dtype.block_size()).checked_mul(dtype.type_size()))
        .filter(|&n| offset <= len && (n as u64) <= len - offset)
        .ok_or_else(|| Error::Msg(format!("invalid weight extent {offset} {shape:?}")))?;
    Ok(bytes)
}

impl Checkpoint {
    /// Paths must be in split order. A single-file GGUF need not have split keys.
    pub fn open(paths: &[impl AsRef<Path>]) -> Result<Self> {
        if paths.is_empty() {
            candle_core::bail!("no GGUF shards")
        }
        let mut weights = BTreeMap::new();
        let mut metadata = HashMap::new();
        for (part, path) in paths.iter().enumerate() {
            let f = Arc::new(File::open(path)?);
            let len = f.metadata()?.len();
            let c = Content::read(&mut BufReader::with_capacity(1 << 20, &*f))?;
            if (paths.len() > 1 || c.metadata.contains_key("split.count"))
                && (num(&c.metadata, "split.count")? != paths.len()
                    || num(&c.metadata, "split.no")? != part)
            {
                candle_core::bail!("missing or out-of-order GGUF shard {part}")
            }
            if part == 0 {
                metadata = c.metadata;
            } else if c.metadata.contains_key("split.tensors.count")
                && num(&c.metadata, "split.tensors.count")?
                    != num(&metadata, "split.tensors.count")?
            {
                candle_core::bail!("inconsistent tensor count in shard {part}")
            }
            let mut extents = Vec::new();
            for (name, t) in c.tensor_infos {
                let shape = t.shape.dims().to_vec();
                let offset = c
                    .tensor_data_offset
                    .checked_add(t.offset)
                    .ok_or_else(|| Error::Msg("offset overflow".into()))?;
                let bytes = bounds(&shape, t.ggml_dtype, offset, len)?;
                extents.push((offset, offset + bytes as u64));
                if weights
                    .insert(
                        name,
                        Weight {
                            file: f.clone(),
                            shape,
                            dtype: t.ggml_dtype,
                            offset,
                            bytes,
                        },
                    )
                    .is_some()
                {
                    candle_core::bail!("duplicate GGUF weight in shard {part}")
                }
            }
            extents.sort_unstable();
            if extents.windows(2).any(|w| w[0].1 > w[1].0) {
                candle_core::bail!("overlapping GGUF weights in shard {part}")
            }
        }
        if metadata.contains_key("split.tensors.count")
            && weights.len() != num(&metadata, "split.tensors.count")?
        {
            candle_core::bail!("incomplete GGUF weight index")
        }
        Ok(Self { metadata, weights })
    }
    pub fn value(&self, key: &str) -> Result<&Value> {
        self.metadata
            .get(key)
            .ok_or_else(|| Error::Msg(format!("missing GGUF {key}")))
    }
    pub fn number(&self, key: &str) -> Result<usize> {
        num(&self.metadata, key)
    }
    pub fn weight(&self, name: &str) -> Result<&Weight> {
        self.weights
            .get(name)
            .ok_or_else(|| Error::Msg(format!("missing GGUF tensor {name}")))
    }
    pub fn expect(&self, name: &str, dtype: GgmlDType, shape: &[usize]) -> Result<&Weight> {
        let w = self.weight(name)?;
        if w.dtype != dtype || w.shape != shape {
            candle_core::bail!(
                "bad shape or type for {name}, expected {dtype:?}{shape:?}, found {:?}{:?}",
                w.dtype,
                w.shape
            )
        }
        Ok(w)
    }
    pub fn shape(&self) -> Result<ExpertShape> {
        let arch = self.value("general.architecture")?.to_string()?;
        let field = |k: &str| self.number(&format!("{arch}.{k}"));
        Ok(ExpertShape {
            experts: field("expert_count")?,
            top: field("expert_used_count")?,
            hidden: field("embedding_length")?,
            intermediate: field("expert_feed_forward_length")?,
        })
    }
    pub fn layers(&self) -> Result<usize> {
        let arch = self.value("general.architecture")?.to_string()?;
        let mtp = format!("{arch}.nextn_predict_layers");
        let extra = if self.metadata.contains_key(&mtp) {
            self.number(&mtp)?
        } else {
            0
        };
        self.number(&format!("{arch}.block_count"))?
            .checked_sub(extra)
            .filter(|&n| n > 0)
            .ok_or_else(|| Error::Msg("invalid GGUF layer count".into()))
    }
    /// Each local expert is contiguous in storage. A TP rank selects only
    /// its FFN channels during packing, including partial Q6_K superblocks.
    pub fn experts(&self, layer: usize, proj: Projection, part: &Partition) -> Result<Vec<u8>> {
        self.expert_view(layer, proj, part)?.read()
    }
    pub(crate) fn expert_view(
        &self,
        layer: usize,
        proj: Projection,
        part: &Partition,
    ) -> Result<Weight> {
        let s = self.shape()?;
        if part.shape() != s || layer >= self.layers()? {
            candle_core::bail!("wrong partition or layer")
        }
        let (tag, dims) = match proj {
            Projection::Gate => ("gate", [s.experts, s.intermediate, s.hidden]),
            Projection::Up => ("up", [s.experts, s.intermediate, s.hidden]),
            Projection::Down => ("down", [s.experts, s.hidden, s.intermediate]),
        };
        let w = self.expect(
            &format!("blk.{layer}.ffn_{tag}_exps.weight"),
            GgmlDType::Q6K,
            &dims,
        )?;
        let e = part.experts();
        let stride = w.bytes() / s.experts;
        let mut local = w.clone();
        local.offset += (e.start * stride) as u64;
        local.shape[0] = e.len();
        local.bytes = e.len() * stride;
        Ok(local)
    }
}
#[derive(Clone, Copy, Debug)]
pub enum Projection {
    Gate,
    Up,
    Down,
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_core::{
        Device, Tensor,
        quantized::{QTensor, gguf_file::write},
    };
    use tempfile::NamedTempFile;
    fn shard(index: u16, name: &str) -> Result<NamedTempFile> {
        let mut file = NamedTempFile::new()?;
        let data = Tensor::arange(0f32, 64., &Device::Cpu)?.reshape((4, 16))?;
        let qt = QTensor::quantize(&data, GgmlDType::F32)?;
        write(
            file.as_file_mut(),
            &[
                ("split.no", &Value::U16(index)),
                ("split.count", &Value::U16(2)),
                ("split.tensors.count", &Value::I32(2)),
            ],
            &[(name, &qt)],
        )?;
        Ok(file)
    }
    #[test]
    fn read_splits_and_check_index() -> Result<()> {
        let f = shard(0, "a")?;
        let g = shard(1, "b")?;
        let p = Checkpoint::open(&[f.path(), g.path()])?;
        assert_eq!(p.weight("b")?.row(1)?[..4], 16f32.to_le_bytes());
        assert!(p.weight("a")?.row(4).is_err());
        assert!(p.weight("b")?.range(0..257).is_err());
        assert!(p.expect("a", GgmlDType::F16, &[4, 16]).is_err());
        assert!(Checkpoint::open(&[f.path()]).is_err());
        assert!(Checkpoint::open(&[g.path(), f.path()]).is_err());
        let dup = shard(1, "a")?;
        assert!(Checkpoint::open(&[f.path(), dup.path()]).is_err());
        g.as_file().set_len(g.as_file().metadata()?.len() - 45)?;
        assert!(Checkpoint::open(&[f.path(), g.path()]).is_err());
        Ok(())
    }
    #[test]
    fn reject_impossible_storage() {
        for dims in [&[0usize][..], &[usize::MAX, 256], &[12, 100]] {
            assert!(bounds(dims, GgmlDType::Q6K, 0, u64::MAX).is_err());
        }
        assert_eq!(bounds(&[4, 256], GgmlDType::Q6K, 0, 840).unwrap(), 840);
        assert!(bounds(&[1, 256], GgmlDType::Q6K, u64::MAX - 1, u64::MAX).is_err());
    }
}
