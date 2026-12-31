//! SM86 Qwen4 kernels. All integer pointer arguments are device addresses.
//! The caller owns the buffers until the stream drains.
use std::ffi::c_void;
pub(super) type Stream = *mut c_void;
pub(super) type Handle = *mut c_void;
unsafe extern "C" {
    pub(super) fn infer_four_best(logits: u64, n: i32, scratch: u64, s: Stream, rows: i32) -> i32;
    pub(super) fn infer_four_attention(
        raw: u64,
        qnorm: u64,
        knorm: u64,
        query: u64,
        kv: u64,
        out: u64,
        offset: u64,
        m: i32,
        s: Stream,
        short_scores: u64,
        rows: u64,
    ) -> i32;
    pub(super) fn infer_four_handle(
        handle: *mut Handle,
        space: u64,
        bytes: usize,
        stream: Stream,
    ) -> i32;
    pub(super) fn infer_four_destroy(handle: Handle);
    pub(super) fn infer_four_mm(
        handle: Handle,
        w: u64,
        x: u64,
        y: u64,
        m: i32,
        n: i32,
        k: i32,
    ) -> i32;
    pub(super) fn infer_four_dequant(blocks: u64, out: u64, m: i32, s: Stream) -> i32;
    pub(super) fn infer_four_lookup(
        kv: u64,
        x: u64,
        wk: u64,
        wq: u64,
        wc: u64,
        filter: u64,
        normalized: u64,
        tail: u64,
        m: i32,
        s: Stream,
        rows: u64,
    ) -> i32;
    pub(super) fn infer_four_recurrent(
        qkvz: u64,
        ba: u64,
        weights: u64,
        bias: u64,
        neg_a: u64,
        norm: u64,
        tail: u64,
        state: u64,
        filtered: u64,
        gb: u64,
        pre: u64,
        out: u64,
        m: i32,
        stream: Stream,
        rows: u64,
    ) -> i32;
    pub(super) fn infer_four_init(x: u64, emb: u64, m: i32, s: Stream) -> i32;
    pub(super) fn infer_four_norm(x: u64, scale: u64, out: u64, m: i32, s: Stream) -> i32;
    pub(super) fn infer_four_split(
        x: u64,
        y: u64,
        coeff: u64,
        stride: i32,
        m: i32,
        s: Stream,
    ) -> i32;
    pub(super) fn infer_four_mix(x: u64, gate: u64, out: u64, m: i32, s: Stream) -> i32;
    pub(super) fn infer_four_combine(
        x: u64,
        coeff: u64,
        y: u64,
        routed: u64,
        gate: u64,
        m: i32,
        s: Stream,
    ) -> i32;
    pub(super) fn infer_four_select(
        scores: u64,
        ids: u64,
        prob: u64,
        gate: u64,
        m: i32,
        s: Stream,
    ) -> i32;
    pub(super) fn infer_four_shared(x: u64, out: u64, m: i32, s: Stream) -> i32;
}
