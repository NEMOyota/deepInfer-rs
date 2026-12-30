//! Shared SM80+ Q8_0 kernels for the dense and routed model backends.
//! Each call enqueues onto the supplied CUDA stream and returns either
//! null or a static CUDA error string. Callers own all device storage.
#![cfg(feature = "cuda")]
use std::ffi::{c_char, c_void};

unsafe extern "C" {
    /// Read n by k GGUF Q8_0 weights and write a contiguous packed buffer. The buffer needs round_up(n,16) * k / 32 * 34 bytes.
    ///
    /// # Safety
    /// Sizes are positive and fit signed 32-bit kernel offsets. k is a
    /// multiple of 32. Inputs contain n unpadded rows.
    /// All non-null pointers refer to disjoint CUDA buffers on the stream's
    /// device with sufficient space and at least 16-byte alignment. The
    /// buffers and stream must remain valid until the operation completes.
    pub fn infer_q8_pack(raw: u64, dst: u64, n: i32, k: i32, stream: *mut c_void) -> *const c_char;
    /// Read m valid i32 row IDs and write m by k half embeddings.
    ///
    /// # Safety
    /// Sizes are positive and fit signed 32-bit kernel offsets. k is a
    /// multiple of 32. Padded weights contain n real rows.
    /// All non-null pointers refer to disjoint CUDA buffers on the stream's
    /// device with sufficient space and at least 16-byte alignment. The
    /// buffers and stream must remain valid until the operation completes.
    pub fn infer_q8_gather(
        w: u64,
        input: u64,
        dst: u64,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> *const c_char;
    /// Read m by k half inputs and write m by n FP32 logits.
    ///
    /// # Safety
    /// Sizes are positive and fit signed 32-bit kernel offsets. k is a
    /// multiple of 32. Padded weights contain n real rows.
    /// All non-null pointers refer to disjoint CUDA buffers on the stream's
    /// device with sufficient space and at least 16-byte alignment. The
    /// buffers and stream must remain valid until the operation completes.
    pub fn infer_q8_project(
        w: u64,
        input: u64,
        dst: u64,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> *const c_char;
    /// Read m by k half inputs and write m by n half outputs. If x is zero, unpack the weights into n by k half values instead.
    ///
    /// # Safety
    /// Sizes are positive and fit signed 32-bit kernel offsets. k is a
    /// multiple of 32. n is a multiple of 16 and the weights use the packed layout.
    /// All non-null pointers refer to disjoint CUDA buffers on the stream's
    /// device with sufficient space and at least 16-byte alignment. The
    /// buffers and stream must remain valid until the operation completes.
    pub fn infer_q8_linear(
        w: u64,
        x: u64,
        dst: u64,
        m: i32,
        n: i32,
        k: i32,
        stream: *mut c_void,
    ) -> *const c_char;
}
