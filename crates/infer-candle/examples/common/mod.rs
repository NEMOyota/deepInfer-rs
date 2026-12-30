use candle_core::Device;
use infer_candle::{Attention, CandleBackend, Kernels, Runtime};
use std::{error::Error, path::Path};

pub fn load(
    dir: &str,
    backend: &str,
    pages: usize,
    size: usize,
    _collect_logits: bool,
) -> Result<Runtime, Box<dyn Error>> {
    let (width, mode) = match backend.split_once('-').filter(|(x, _)| x.starts_with("tp")) {
        Some((tp, mode)) => (
            Some(
                tp.strip_prefix("tp")
                    .ok_or("expected tpN")?
                    .parse::<usize>()?,
            ),
            mode,
        ),
        None => (None, backend),
    };
    let (_wide, mode) = match mode.strip_prefix("sum32-") {
        Some(mode) if width.is_some_and(|w| w >= 2) => (true, mode),
        Some(_) => return Err("sum32 requires at least two ranks".into()),
        None => (false, mode),
    };
    let (projection, mode) = match mode.strip_suffix("-f32") {
        Some(mode) => (infer_candle::Projection::Float, mode),
        None => match mode.strip_suffix("-shard") {
            Some(mode) => (infer_candle::Projection::Sharded, mode),
            None => (infer_candle::Projection::Model, mode),
        },
    };
    let (kernels, graphs) = match mode {
        "cpu" | "cuda" | "flash" => (Kernels::Reference, vec![]),
        "scatter" => (Kernels::Scatter, vec![]),
        "rotary" => (Kernels::Rotary, vec![]),
        "graph" | "tile64" | "tile128" | "q8" | "q8all" => (
            match mode {
                "q8all" => Kernels::Q8All(infer_candle::TileLimit::Rows64),
                "q8" => Kernels::Q8(infer_candle::TileLimit::Rows64),
                "tile64" => Kernels::Tiled(infer_candle::TileLimit::Rows64),
                "tile128" => Kernels::Tiled(infer_candle::TileLimit::Rows128),
                _ => Kernels::Rotary,
            },
            [1, 2, 4, 8, 16, 32, 64, 128]
                .into_iter()
                .filter(|w| *w <= pages)
                .collect(),
        ),
        _ => return Err("invalid backend".into()),
    };
    let attention = if matches!(mode, "cpu" | "cuda") {
        Attention::Candle
    } else {
        Attention::FlashInfer
    };
    if let Some(world) = width {
        if attention != Attention::FlashInfer || !(1..=128).contains(&world) {
            return Err("invalid parallel geometry or attention".into());
        }
        #[cfg(feature = "parallel")]
        {
            use infer_candle::group::{GroupBackend, GroupConfig, Reduction};
            let worker = std::env::var_os("INFER_WORKER")
                .ok_or("set INFER_WORKER to the rank binary")?
                .into();
            let backend = GroupBackend::load(GroupConfig {
                worker,
                checkpoint: dir.into(),
                devices: (0..world).collect(),
                pages,
                page_size: size,
                kernels,
                projection,
                reduction: if _wide {
                    Reduction::F32
                } else {
                    Reduction::F16
                },
                graphs,
                collect_logits: _collect_logits,
                timeout: std::time::Duration::from_secs(45),
            })?;
            return Ok(Runtime::Group(Box::new(backend)));
        }
        #[cfg(not(feature = "parallel"))]
        return Err("rebuild with --features parallel".into());
    }
    let device = if mode == "cpu" {
        Device::Cpu
    } else {
        Device::new_cuda(0)?
    };
    let mut model =
        CandleBackend::load_with_kernels(Path::new(dir), device, attention, pages, size, kernels)?
            .with_projection(projection)?;
    if !graphs.is_empty() {
        model = model.with_decode_graphs(&graphs)?;
    }
    Ok(Runtime::Local(Box::new(model)))
}
