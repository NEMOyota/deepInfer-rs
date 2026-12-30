//! Bounded streaming inference on a single engine-owner thread.
mod http;
pub mod lane;
mod stream;
mod text;
mod trace;
pub use http::{Model, router};
pub use text::Template;
