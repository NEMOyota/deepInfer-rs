//! Split GGUF storage and local expert ownership. All shapes in Rust are
//! outermost-first. The innermost dimension is the quantization axis.
pub mod checkpoint;
mod partition;
pub use partition::{ExpertShape, Partition};

#[cfg(feature = "cuda")]
pub mod cuda;
pub mod qwen4;

#[cfg(feature = "text")]
pub mod tokenizer;
