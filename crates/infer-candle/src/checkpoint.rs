//! Read dense HF weights into a single reusable host buffer. Only the local rank's
//! slice reaches the GPU. Keep the shard descriptors open to catch short reads
//! and avoid mapping a checkpoint that a different process could truncate.
use candle_core::safetensors::Load;
use candle_core::{DType, Device, Result, Tensor};
use safetensors::tensor::{Metadata, TensorView};
use serde::Deserialize;
use std::{
    cell::RefCell,
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::Path,
};

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

struct Source {
    file: RefCell<File>,
    header: Metadata,
    offset: u64,
}

impl Source {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path)?;
        let len = file.metadata()?.len();
        let mut bytes = [0u8; 8];
        file.read_exact(&mut bytes)?;
        let size = u64::from_le_bytes(bytes);
        if size > 100_000_000 || size > len.saturating_sub(8) {
            candle_core::bail!("invalid safetensors header length")
        }
        let mut raw = vec![0; size as usize];
        file.read_exact(&mut raw)?;
        // Deserializing Metadata validates the tensor intervals and size products.
        let header: Metadata = serde_json::from_slice(&raw).map_err(candle_core::Error::wrap)?;
        let offset = size + 8;
        if header.data_len() as u64 != len - offset {
            candle_core::bail!("safetensors payload does not match header")
        }
        Ok(Self {
            file: RefCell::new(file),
            header,
            offset,
        })
    }
}

/// The rank consumes one interval along an output or input dimension.
#[derive(Clone, Copy, Debug)]
pub(super) struct Slice {
    pub axis: usize,
    pub rank: usize,
    pub parts: usize,
}

pub(super) struct Checkpoint {
    index: Index,
    files: BTreeMap<String, Source>,
    buffer: RefCell<Vec<u8>>,
    dtype: DType,
    device: Device,
}

impl Checkpoint {
    pub fn open(dir: &Path, dtype: DType, device: &Device) -> Result<Self> {
        let index = dir.join("model.safetensors.index.json");
        let mut files = BTreeMap::new();
        let index: Index = if index.try_exists()? {
            serde_json::from_slice(&fs::read(index)?).map_err(candle_core::Error::wrap)?
        } else {
            let name = "model.safetensors";
            let file = Source::open(&dir.join(name))?;
            let weight_map = file
                .header
                .tensors()
                .into_keys()
                .map(|t| (t, name.to_owned()))
                .collect();
            files.insert(name.to_owned(), file);
            Index { weight_map }
        };
        if index.weight_map.is_empty() {
            candle_core::bail!("safetensors index has no weights")
        }
        for (tensor, name) in &index.weight_map {
            // Hub snapshots may be symlinks. Only accept sibling filenames in the index.
            if !name.ends_with(".safetensors") || name.contains(['/', '\\', ':']) {
                candle_core::bail!("invalid shard filename {name}")
            }
            if !files.contains_key(name) {
                files.insert(name.clone(), Source::open(&dir.join(name))?);
            }
            if files[name].header.info(tensor).is_none() {
                candle_core::bail!("index points to missing weight {tensor} in {name}")
            }
        }
        Ok(Self {
            index,
            files,
            buffer: RefCell::new(Vec::new()),
            dtype,
            device: device.clone(),
        })
    }

    pub fn root(&self) -> Weights<'_> {
        Weights {
            db: self,
            prefix: String::new(),
        }
    }

    fn tensor(&self, name: &str, shape: &[usize], slice: Option<Slice>) -> Result<Tensor> {
        let source = self
            .index
            .weight_map
            .get(name)
            .and_then(|file| self.files.get(file))
            .ok_or_else(|| candle_core::Error::Msg(format!("missing weight {name}")))?;
        let info = source.header.info(name).expect("validated weight map");
        if info.shape != shape || shape.contains(&0) {
            candle_core::bail!(
                "shape mismatch for {name}: expected {shape:?}, got {:?}",
                info.shape
            )
        }
        if !matches!(
            info.dtype,
            safetensors::Dtype::F16
                | safetensors::Dtype::BF16
                | safetensors::Dtype::F32
                | safetensors::Dtype::F64
        ) {
            candle_core::bail!("unsupported weight type for {name}: {:?}", info.dtype)
        }
        let (mut start, end) = info.data_offsets;
        let mut len = end - start;
        let mut local = shape.to_vec();
        let mut columns = None;
        if let Some(Slice { axis, rank, parts }) = slice {
            if axis >= shape.len()
                || axis > 1
                || rank >= parts
                || !shape[axis].is_multiple_of(parts)
            {
                candle_core::bail!("bad partition for {name} on axis {axis} rank {rank}/{parts}")
            }
            local[axis] /= parts;
            if axis == 0 {
                len /= parts;
                start += rank * len;
            } else if parts > 1 {
                let stride = len / shape[0];
                columns = Some((stride, rank, parts));
            }
        }
        let mut buf = self.buffer.borrow_mut();
        if buf.len() < len {
            buf.resize(len, 0);
        }
        let mut f = source.file.borrow_mut();
        f.seek(SeekFrom::Start(source.offset + start as u64))?;
        f.read_exact(&mut buf[..len])?;
        if let Some((stride, rank, parts)) = columns {
            // One sequential read per weight instead of a syscall per row. Compact
            // the needed columns in place before the dtype conversion on device.
            let width = stride / parts;
            for row in 0..shape[0] {
                let pos = row * stride + rank * width;
                buf.copy_within(pos..pos + width, row * width);
            }
            len /= parts;
        }
        let view =
            TensorView::new(info.dtype, local, &buf[..len]).map_err(candle_core::Error::wrap)?;
        view.load(&self.device)?.to_dtype(self.dtype)
    }
}

pub(super) struct Weights<'a> {
    db: &'a Checkpoint,
    prefix: String,
}
impl<'a> Weights<'a> {
    pub fn pp(&self, part: impl std::fmt::Display) -> Self {
        Self {
            db: self.db,
            prefix: format!("{}{part}.", self.prefix),
        }
    }

    pub fn device(&self) -> &Device {
        &self.db.device
    }
    pub fn dtype(&self) -> DType {
        self.db.dtype
    }

    pub fn get(&self, shape: &[usize], name: &str, slice: Option<Slice>) -> Result<Tensor> {
        self.db
            .tensor(&format!("{}{name}", self.prefix), shape, slice)
    }

    pub fn norm(&self, n: usize, eps: f64) -> Result<candle_nn::RmsNorm> {
        Ok(candle_nn::RmsNorm::new(
            self.get(&[n], "weight", None)?,
            eps,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn open(dir: &Path) -> Result<Checkpoint> {
        Checkpoint::open(dir, DType::F32, &Device::Cpu)
    }

    #[test]
    fn index_cannot_redirect_reads_to_other_directories() -> Result<()> {
        let dir = tempfile::tempdir()?;
        for file in [
            "/x.safetensors",
            "../x.safetensors",
            "dir/x.safetensors",
            "C:\\x.safetensors",
            "a.bin",
        ] {
            let index = serde_json::json!({"weight_map":{"weight":file}});
            fs::write(
                dir.path().join("model.safetensors.index.json"),
                index.to_string(),
            )?;
            let Some(error) = open(dir.path()).err() else {
                panic!()
            };
            assert!(error.to_string().contains("invalid shard filename"));
        }
        Ok(())
    }

    #[test]
    fn read_rank_slices_and_reuse_the_same_buffer_across_shards() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let m = Tensor::arange(0f32, 24f32, &Device::Cpu)?
            .to_dtype(DType::BF16)?
            .reshape((4, 6))?;
        let index = serde_json::json!({"weight_map":{"first.weight":"a.safetensors","second.weight":"b.safetensors"}});
        fs::write(
            dir.path().join("model.safetensors.index.json"),
            index.to_string(),
        )?;
        m.save_safetensors("first.weight", dir.path().join("a.safetensors"))?;
        m.save_safetensors("second.weight", dir.path().join("b.safetensors"))?;
        let db = open(dir.path())?;
        let take = |name: &str, axis: usize, rank: usize, parts: usize| {
            db.root()
                .pp(name)
                .get(&[4, 6], "weight", Some(Slice { axis, rank, parts }))
        };
        let first = take("first", 0, 1, 2)?;
        assert_eq!(db.buffer.borrow().len(), 24);
        let last = take("second", 1, 2, 3)?;
        assert_eq!(db.buffer.borrow().len(), 48);
        assert_eq!(
            first.flatten_all()?.to_vec1::<f32>()?,
            (12..24).map(|i| i as f32).collect::<Vec<_>>()
        );
        assert_eq!(
            last.flatten_all()?.to_vec1::<f32>()?,
            [4., 5., 10., 11., 16., 17., 22., 23.]
        );
        for (axis, rank, parts) in [(0, 0, 3), (0, 1, 1), (1, 0, 0), (2, 0, 2)] {
            assert!(take("first", axis, rank, parts).is_err());
        }
        assert!(db.tensor("first.weight", &[6, 4], None).is_err());
        assert!(db.tensor("missing", &[4, 6], None).is_err());
        // Validate the index against the shard headers even when a weight isn't requested.
        m.save_safetensors("misspelled.weight", dir.path().join("a.safetensors"))?;
        assert!(open(dir.path()).is_err());
        Ok(())
    }

    #[test]
    fn reject_invalid_or_truncated_files_even_after_open() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("model.safetensors");
        fs::write(&path, u64::MAX.to_le_bytes())?;
        assert!(open(dir.path()).is_err());
        Tensor::ones((2, 4), DType::F32, &Device::Cpu)?.save_safetensors("weight", &path)?;
        let db = open(dir.path())?;
        let size = path.metadata()?.len();
        fs::OpenOptions::new()
            .write(true)
            .open(&path)?
            .set_len(size - 1)?;
        assert!(db.tensor("weight", &[2, 4], None).is_err());
        assert!(open(dir.path()).is_err());
        Ok(())
    }
}
