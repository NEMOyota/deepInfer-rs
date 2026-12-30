use candle_core::Device;
use infer_candle::{Attention, CandleBackend};
use std::{error::Error, path::Path};

pub fn load(
    dir: &str,
    backend: &str,
    pages: usize,
    size: usize,
) -> Result<CandleBackend, Box<dyn Error>> {
    let (device, attention) = match backend {
        "cpu" => (Device::Cpu, Attention::Candle),
        "cuda" => (Device::new_cuda(0)?, Attention::Candle),
        "graph" | "flash" | "scatter" | "rotary" => (Device::new_cuda(0)?, Attention::FlashInfer),
        _ => return Err("invalid backend".into()),
    };
    let model = CandleBackend::load_with_kernels(
        Path::new(dir),
        device,
        attention,
        pages,
        size,
        if backend == "rotary" || backend == "graph" {
            infer_candle::Kernels::Rotary
        } else if backend == "scatter" {
            infer_candle::Kernels::Scatter
        } else {
            infer_candle::Kernels::Reference
        },
    )?;
    let model = if backend == "graph" {
        model.with_decode_graphs(&[1, 2, 4, 8, 16, 32, 64, 128])?
    } else {
        model
    };
    Ok(model)
}
