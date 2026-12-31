//! Bounded streaming inference on a single engine-owner thread.
mod http;
pub mod lane;
mod stream;
mod text;
mod trace;
#[cfg(feature = "qwen4-text")]
pub use http::qwen4_router;
pub use http::{Model, router};
pub use text::Template;

#[cfg(feature = "qwen4-text")]
pub mod qwen4;
