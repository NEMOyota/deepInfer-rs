//! Load ordinary Hugging Face safetensors files without trusting paths in an index.
use candle_core::{DType, Device, Result, Shape, Tensor, safetensors::BufferedSafetensors};
use candle_nn::{Init, VarBuilder, var_builder::SimpleBackend};
use serde::Deserialize;
use std::{collections::BTreeMap, fs, path::Path};

#[derive(Deserialize)]
struct Index {
    weight_map: BTreeMap<String, String>,
}

struct Shards {
    index: Index,
    files: BTreeMap<String, BufferedSafetensors>,
}

impl Shards {
    fn open(dir: &Path, index: Index) -> Result<Self> {
        if index.weight_map.is_empty() {
            candle_core::bail!("safetensors index has no weights")
        }
        let mut files = BTreeMap::new();
        for (tensor, filename) in &index.weight_map {
            // Allow Hub snapshot symlinks. A filename in the index must still
            // name one sibling of config.json, never an arbitrary local path.
            if !filename.ends_with(".safetensors") || filename.contains(['/', '\\', ':']) {
                candle_core::bail!("invalid shard filename {filename}")
            }
            if !files.contains_key(filename) {
                let data = fs::read(dir.join(filename))?;
                files.insert(filename.clone(), BufferedSafetensors::new(data)?);
            }
            if !files[filename].contains_tensor(tensor) {
                candle_core::bail!("index points to missing weight {tensor} in {filename}")
            }
        }
        Ok(Self { index, files })
    }

    fn file(&self, name: &str) -> Result<&BufferedSafetensors> {
        self.index
            .weight_map
            .get(name)
            .and_then(|file| self.files.get(file))
            .ok_or_else(|| candle_core::Error::Msg(format!("missing weight {name}")))
    }
}

impl SimpleBackend for Shards {
    fn get(&self, s: Shape, name: &str, h: Init, dtype: DType, dev: &Device) -> Result<Tensor> {
        SimpleBackend::get(self.file(name)?, s, name, h, dtype, dev)
    }
    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        self.file(name)?.get_unchecked(name, dtype, dev)
    }
    fn contains_tensor(&self, name: &str) -> bool {
        self.index.weight_map.contains_key(name)
    }
}

pub(crate) fn weights(dir: &Path, dtype: DType, dev: &Device) -> Result<VarBuilder<'static>> {
    let index = dir.join("model.safetensors.index.json");
    if !index.try_exists()? {
        return VarBuilder::from_buffered_safetensors(
            fs::read(dir.join("model.safetensors"))?,
            dtype,
            dev,
        );
    }
    let index: Index =
        serde_json::from_slice(&fs::read(index)?).map_err(candle_core::Error::wrap)?;
    Ok(VarBuilder::from_backend(
        Box::new(Shards::open(dir, index)?),
        dtype,
        dev.clone(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn index_cannot_redirect_reads_to_other_directories() {
        for file in [
            "/x.safetensors",
            "../x.safetensors",
            "dir/x.safetensors",
            "C:\\x.safetensors",
            "a.bin",
        ] {
            let index = Index {
                weight_map: BTreeMap::from([("weight".into(), file.into())]),
            };
            let Some(error) = Shards::open(Path::new("."), index).err() else {
                panic!()
            };
            assert!(error.to_string().contains("invalid shard filename"));
        }
    }
}
