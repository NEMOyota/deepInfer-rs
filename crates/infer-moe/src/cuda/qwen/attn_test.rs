//! Check the causal and recurrent attention state across the decode and prefill grids.
use super::*;
use crate::ExpertShape;
use storage::Buffer;

#[test]
#[ignore = "requires an SM80+ GPU"]
fn attention_keeps_row_order_and_never_reads_past_the_prefix() -> Result<()> {
    let shape = ExpertShape {
        experts: 1,
        top: 1,
        hidden: 256,
        intermediate: 256,
    };
    let r = Rank::new(0, shape.partition(1, 1, 0)?, None)?;
    const M: usize = 69;
    const START: usize = MAX_CONTEXT - M;
    const S: usize = MAX_CONTEXT * 512;
    let sample =
        |i: usize| f16::from_f32((((i * 1234567 + 51613) % 65521) as f32 - 32760.) / 32768.);
    let x: Vec<_> = (0..9216 * M).map(sample).collect();
    let raw = Buffer::new(&r, &x)?;
    let norm = Buffer::new(&r, &[1f32; 256])?;
    let q: Buffer<f32> = Buffer::zeros(&r, M * 4096)?;
    let scores: Buffer<f32> = Buffer::zeros(&r, 4 * 16 * MAX_CONTEXT)?;
    let y: Buffer<f16> = Buffer::zeros(&r, M * 4096)?;
    let mut pos = Buffer::new(&r, &[0i32])?;
    let mut initial: Vec<_> = (0..2 * S).map(sample).collect();
    initial[START * 512..S].fill(f16::NAN);
    initial[S + START * 512..].fill(f16::NAN);
    let mut ref_bits = Vec::new();
    for chunk in [M, 24, 23, 5, 4, 1] {
        let kv = Buffer::new(&r, &initial)?;
        for lo in (0..M).step_by(chunk) {
            let m = chunk.min(M - lo);
            pos.upload(&r, &[(START + lo) as i32])?;
            // SAFETY: raw, query and output point at row lo of M, all partial
            // tiles remain inside the allocation. The norm is read-only.
            check(unsafe {
                ffi::infer_four_attention(
                    raw.ptr() + (lo * 9216 * 2) as u64,
                    norm.ptr(),
                    norm.ptr(),
                    q.ptr() + (lo * 4096 * 4) as u64,
                    kv.ptr(),
                    y.ptr() + (lo * 4096 * 2) as u64,
                    pos.ptr(),
                    m as _,
                    r.stream.cu_stream().cast(),
                    scores.ptr(),
                    0,
                )
            })?;
        }
        let got = y.read(&r, M * 4096)?;
        assert!(got.iter().all(|s| s.is_finite()));
        let bits: Vec<_> = got.iter().map(|v| v.to_bits()).collect();
        if !ref_bits.is_empty() {
            assert!(bits == ref_bits, "changed logits input at chunk {chunk}");
            continue;
        }
        ref_bits = bits;
        let keys = kv.read(&r, 2 * S)?;
        let queries = q.read(&r, M * 4096)?;
        for (row, h, j) in [(0, 0, 0), (2, 7, 124), (3, 8, 64), (M - 1, 15, 255)] {
            let qi = (row * 16 + h) * 256;
            let dot = |i: usize| {
                let k = i * 512 + (h / 8) * 256;
                let score: f64 = (0..256)
                    .map(|d| keys[k + d].to_f64() * f64::from(queries[qi + d]))
                    .sum();
                ((score / 16.).exp(), keys[S + k + j].to_f64())
            };
            let (sum, value) = (0..=START + row)
                .map(dot)
                .fold((0., 0.), |(a, b), (p, v)| (a + p, b + p * v));
            let gate = x[row * 9216 + h * 512 + 256 + j].to_f64();
            let want = value / sum / (1. + (-gate).exp());
            assert!((got[qi + j].to_f64() - want).abs() < 0.0001);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires an SM80+ GPU"]
fn recurrent_halves_match_scalar_columns_across_the_head_boundary() -> Result<()> {
    let shape = ExpertShape {
        experts: 1,
        top: 1,
        hidden: 256,
        intermediate: 256,
    };
    let r = Rank::new(0, shape.partition(1, 1, 0)?, None)?;
    const M: usize = 17;
    let data = |n: usize| -> Vec<f16> {
        (0..n)
            .map(|i| f16::from_f32((((i * 13717 + 13537) % 65521) as f32 - 32760.) / 32768.))
            .collect()
    };
    let qkvz = Buffer::new(&r, &data(M * 12288))?;
    let ba = Buffer::new(&r, &data(M * 64))?;
    let weights = Buffer::new(&r, &[0.25f32; 8192 * 4])?;
    let bias = Buffer::new(&r, &[0.15f32; 32])?;
    let a = Buffer::new(&r, &[-0.03f32; 32])?;
    let norm = Buffer::new(&r, &[1f32; 128])?;
    let filter: Buffer<f32> = Buffer::zeros(&r, M * 8192)?;
    let gb: Buffer<f32> = Buffer::zeros(&r, M * 64)?;
    let pre: Buffer<f32> = Buffer::zeros(&r, M * 4096)?;
    let out: Buffer<f16> = Buffer::zeros(&r, M * 4096)?;
    let mut reference = vec![];
    for chunk in [17, 3, 1] {
        let state: Buffer<f32> = Buffer::zeros(&r, 4096 * 128)?;
        let tail: Buffer<f16> = Buffer::zeros(&r, 3 * 8192)?;
        for lo in (0..M).step_by(chunk) {
            // SAFETY: positions count rows. Inputs and final outputs store two
            // bytes per element, intermediate activations use four.
            let row = lo as u64;
            check(unsafe {
                ffi::infer_four_recurrent(
                    qkvz.ptr() + row * 12288 * 2,
                    ba.ptr() + row * 64 * 2,
                    weights.ptr(),
                    bias.ptr(),
                    a.ptr(),
                    norm.ptr(),
                    tail.ptr(),
                    state.ptr(),
                    filter.ptr() + row * 8192 * 4,
                    gb.ptr() + row * 64 * 4,
                    pre.ptr() + row * 4096 * 4,
                    out.ptr() + row * 4096 * 2,
                    chunk.min(M - lo) as _,
                    r.stream.cu_stream().cast(),
                    0,
                )
            })?;
        }
        let recurrent = state.read(&r, 4096 * 128)?;
        let y = pre.read(&r, M * 4096)?;
        let bits: Vec<_> = recurrent.iter().chain(&y).map(|x| x.to_bits()).collect();
        assert!(recurrent.iter().chain(&y).all(|x| x.is_finite()));
        if !reference.is_empty() {
            assert!(
                bits == reference,
                "different state or output at chunk {chunk}"
            );
            continue;
        }
        reference = bits;
        let g = gb.read(&r, M * 64)?;
        let qkv = filter.read(&r, M * 8192)?;
        for col in [0, 1, 127, 128, 2047, 2048, 4094, 4095] {
            let h = col / 128;
            let mut s = [0f64; 128];
            for t in 0..M {
                let q = t * 8192 + (h % 16) * 128;
                let k = q + 2048;
                let val = qkv[t * 8192 + 4096 + col] as f64;
                let decay = g[t * 64 + 2 * h] as f64;
                let beta = g[t * 64 + 2 * h + 1] as f64;
                let pred: f64 = (0..128).map(|i| s[i] * decay * qkv[k + i] as f64).sum();
                for i in 0..128 {
                    s[i] = s[i] * decay + qkv[k + i] as f64 * (val - pred) * beta;
                }
                let expected: f64 =
                    (0..128).map(|i| s[i] * qkv[q + i] as f64).sum::<f64>() / 128f64.sqrt();
                assert!((expected - y[t * 4096 + col] as f64).abs() < 1e-5);
            }
            for i in 0..128 {
                assert!((s[i] - recurrent[col * 128 + i] as f64).abs() < 1e-5);
            }
        }
    }
    Ok(())
}
