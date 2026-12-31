use super::ffi::*;
use super::*;
use candle_core::quantized::GgmlDType;
use cudarc::driver::{DeviceRepr, ValidAsZeroBits};
use half::bf16;
use std::{
    ffi::{CStr, c_char},
    ptr,
};

// Every allocation belongs to the rank's sole stream. The pointer never
// escapes the stage. Nothing in a captured graph can resize a buffer.
pub(super) struct Buffer<T> {
    mem: CudaSlice<T>,
    ptr: u64,
}
impl<T: DeviceRepr + ValidAsZeroBits> Buffer<T> {
    fn from(mut mem: CudaSlice<T>, r: &Rank) -> Self {
        let ptr = mem.device_ptr_mut(&r.stream).0;
        Self { mem, ptr }
    }
    pub(super) fn zeros(r: &Rank, n: usize) -> Result<Self> {
        Ok(Self::from(r.stream.alloc_zeros(n).map_err(Error::wrap)?, r))
    }
    pub(super) fn new(r: &Rank, data: &[T]) -> Result<Self> {
        Ok(Self::from(
            r.stream.clone_htod(data).map_err(Error::wrap)?,
            r,
        ))
    }
    pub(super) fn len(&self) -> usize {
        self.mem.len()
    }
    pub(super) fn ptr(&self) -> u64 {
        self.ptr
    }
    pub(super) fn upload(&mut self, r: &Rank, data: &[T]) -> Result<()> {
        if data.len() > self.len() {
            candle_core::bail!("input exceeds allocation")
        }
        r.stream
            .memcpy_htod(data, &mut self.mem.slice_mut(..data.len()))
            .map_err(Error::wrap)
    }
    pub(super) fn read(&self, r: &Rank, n: usize) -> Result<Vec<T>> {
        if n > self.len() {
            candle_core::bail!("output exceeds allocation")
        }
        let v = r
            .stream
            .clone_dtoh(&self.mem.slice(..n))
            .map_err(Error::wrap)?;
        r.synchronize()?;
        Ok(v)
    }
}
fn qstatus(e: *const c_char) -> Result<()> {
    if !e.is_null() {
        // SAFETY: CUDA static string on error.
        candle_core::bail!("Q8_0: {}", unsafe { CStr::from_ptr(e) }.to_string_lossy())
    }
    Ok(())
}

pub(super) struct Matrix {
    data: Buffer<u8>,
    n: usize,
    k: usize,
}
impl Matrix {
    /// The HC projections have 260 logical output rows and 272 physical
    /// rows. Other projections use whole tiles.
    pub(super) fn product(
        &self,
        x: &Buffer<f16>,
        y: &Buffer<f16>,
        m: usize,
        order: ReductionOrder,
        s: Stream,
    ) -> Result<()> {
        let n = self.n.next_multiple_of(16);
        if x.len() < m * self.k || y.len() < m * n {
            candle_core::bail!("short Q8 buffer")
        }
        let launch = match order {
            ReductionOrder::Adaptive => infer_q8::infer_q8_linear,
            ReductionOrder::Fixed => infer_q8::infer_q8_ordered,
        };
        // SAFETY: pack duplicates the last row to complete a tile. Inputs and outputs
        // have the checked row stride and live in the stage workspace.
        qstatus(unsafe {
            launch(
                self.data.ptr(),
                x.ptr(),
                y.ptr(),
                m as _,
                n as _,
                self.k as _,
                s,
            )
        })
    }
    pub(super) fn embed(
        &self,
        ids: &Buffer<u32>,
        y: &Buffer<f16>,
        m: usize,
        s: Stream,
    ) -> Result<()> {
        if ids.len() < m || y.len() < m * self.k {
            candle_core::bail!("short embedding buffer")
        }
        // SAFETY: layout.lookup checked each token against this vocabulary.
        qstatus(unsafe {
            infer_q8::infer_q8_gather(
                self.data.ptr(),
                ids.ptr(),
                y.ptr(),
                m as _,
                self.n as _,
                self.k as _,
                s,
            )
        })
    }
    pub(super) fn last(
        &self,
        x: &Buffer<f16>,
        logits: &Buffer<f32>,
        row: usize,
        s: Stream,
    ) -> Result<()> {
        self.project_rows(x, logits, row..row + 1, s)
    }
    pub(super) fn project_rows(
        &self,
        x: &Buffer<f16>,
        logits: &Buffer<f32>,
        rows: std::ops::Range<usize>,
        s: Stream,
    ) -> Result<()> {
        if rows.is_empty() || x.len() < rows.end * self.k || logits.len() < self.n * rows.len() {
            candle_core::bail!("short logit buffer")
        }
        // SAFETY: every selected row produces n FP32 logits in row-major order.
        qstatus(unsafe {
            infer_q8::infer_q8_project(
                self.data.ptr(),
                x.ptr() + 2 * (self.k * rows.start) as u64,
                logits.ptr(),
                rows.len() as _,
                self.n as _,
                self.k as _,
                s,
            )
        })
    }
}

pub(super) struct Loader<'a> {
    pub rank: &'a Rank,
    pub staging: &'a mut staging::Staging,
    pub db: &'a Checkpoint,
    pub prefix: String,
}
impl Loader<'_> {
    pub(super) fn stream(&self) -> Stream {
        self.rank.stream.cu_stream().cast()
    }
    fn bytes(&self, key: &str, t: GgmlDType, dim: &[usize]) -> Result<Vec<u8>> {
        self.db
            .expect(&format!("{}{key}", self.prefix), t, dim)?
            .read()
    }
    pub(super) fn float(&self, key: &str, dim: &[usize]) -> Result<Buffer<f32>> {
        let raw = self.bytes(key, GgmlDType::F32, dim)?;
        let v: Vec<_> = raw
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&p| f32::from_le_bytes(p))
            .collect();
        Buffer::new(self.rank, &v)
    }
    pub(super) fn half(&self, key: &str, dim: &[usize]) -> Result<Buffer<f16>> {
        let raw = self.bytes(key, GgmlDType::F16, dim)?;
        let v: Vec<_> = raw
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&p| f16::from_le_bytes(p))
            .collect();
        Buffer::new(self.rank, &v)
    }
    pub(super) fn dense(&self, keys: &[(&str, &[usize])], ty: GgmlDType) -> Result<Buffer<f16>> {
        let mut values = vec![];
        for &(key, dims) in keys {
            let raw = self.bytes(key, ty, dims)?;
            match ty {
                GgmlDType::F32 => values.extend(
                    raw.as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&b| f16::from_f32(f32::from_le_bytes(b))),
                ),
                GgmlDType::BF16 => values.extend(
                    raw.as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&b| f16::from_f32(bf16::from_le_bytes(b).to_f32())),
                ),
                _ => candle_core::bail!("expected a dense floating-point matrix"),
            }
        }
        if !values.iter().all(|x| x.is_finite()) {
            candle_core::bail!("projection weights exceed finite FP16 range")
        }
        Buffer::new(self.rank, &values)
    }
    pub(super) fn matrix(&mut self, key: &str, n: usize, k: usize) -> Result<Matrix> {
        self.stack(&[(key, n)], k)
    }
    pub(super) fn stack(&mut self, keys: &[(&str, usize)], k: usize) -> Result<Matrix> {
        let n: usize = keys.iter().map(|x| x.1).sum();
        let weights = keys
            .iter()
            .map(|&(key, height)| {
                self.db.expect(
                    &format!("{}{key}", self.prefix),
                    GgmlDType::Q8_0,
                    &[height, k],
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let temp = Buffer::from(self.staging.upload(self.rank, &weights)?, self.rank);
        let data = Buffer::zeros(self.rank, n.next_multiple_of(16) * k / 32 * 34)?;
        // SAFETY: exact GGUF dimensions, new disjoint allocations, and the
        // physical destination includes the masked rows.
        qstatus(unsafe {
            infer_q8::infer_q8_pack(temp.ptr(), data.ptr(), n as _, k as _, self.stream())
        })?;
        Ok(Matrix { data, n, k })
    }
}
fn blas(code: i32) -> Result<()> {
    if code != 0 {
        candle_core::bail!("cuBLAS error {code}")
    }
    Ok(())
}
pub(super) enum Dense {
    Fixed(Stream),
    Blas {
        handle: Handle,
        workspace: Buffer<u8>,
    },
}
impl Dense {
    pub(super) fn new(r: &Rank, order: ReductionOrder) -> Result<Self> {
        if order == ReductionOrder::Fixed {
            return Ok(Self::Fixed(r.stream.cu_stream().cast()));
        }
        let scratch = Buffer::zeros(r, 8 * 1024 * 1024)?;
        let mut handle = ptr::null_mut();
        // SAFETY: cuBLAS owns a handle bound to this GPU. Workspace lives
        // until after Drop runs, including all graph replays.
        blas(unsafe {
            infer_four_handle(
                &mut handle,
                scratch.ptr(),
                scratch.len(),
                r.stream.cu_stream().cast(),
            )
        })?;
        Ok(Self::Blas {
            handle,
            workspace: scratch,
        })
    }
    pub(super) fn project(
        &self,
        w: &Buffer<f16>,
        x: &Buffer<f16>,
        y: &Buffer<f32>,
        m: usize,
    ) -> Result<()> {
        let n = w.len() / HIDDEN;
        if w.len() != n * HIDDEN || x.len() < m * HIDDEN || y.len() < m * n {
            candle_core::bail!("bad dense projection")
        }
        // SAFETY: row-major [m,H] and [n,H] inputs, [m,n] output.
        match self {
            Self::Fixed(s) => qstatus(unsafe {
                infer_q8::infer_f16_ordered(
                    w.ptr(),
                    x.ptr(),
                    y.ptr(),
                    m as _,
                    n as _,
                    HIDDEN as _,
                    *s,
                )
            }),
            Self::Blas { handle, .. } => blas(unsafe {
                infer_four_mm(
                    *handle,
                    w.ptr(),
                    x.ptr(),
                    y.ptr(),
                    m as _,
                    n as _,
                    HIDDEN as _,
                )
            }),
        }
    }
}
impl Drop for Dense {
    fn drop(&mut self) {
        if let Self::Blas { workspace, handle } = self {
            let _ = workspace.mem.stream().context().bind_to_thread();
            // SAFETY: handle was created once in new and the stage is drained.
            unsafe { infer_four_destroy(*handle) };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ExpertShape;

    #[test]
    #[ignore = "requires an SM80+ GPU"]
    fn fixed_products_keep_the_same_k_order_at_prompt_edges() -> Result<()> {
        let shape = ExpertShape {
            experts: 1,
            top: 1,
            hidden: 256,
            intermediate: 256,
        };
        let rank = Rank::new(0, shape.partition(1, 1, 0)?, None)?;
        let stream = rank.stream.cu_stream().cast();
        const M: usize = 97;
        const N: usize = 257;
        const STRIDE: usize = N.next_multiple_of(16);
        let mut raw = Vec::new();
        let mut dense = Vec::new();
        for i in 0..N * HIDDEN / 32 {
            let d = f16::from_f32(((i * 37 % 41) + 1) as f32 / 8192.);
            raw.extend(d.to_le_bytes());
            for j in 0..32 {
                let k = ((i * 193 + j * 31 + i * j) % 251) as i8;
                raw.push(k as u8);
                dense.push(f16::from_f32(d.to_f32() * k as f32));
            }
        }
        let tmp = Buffer::new(&rank, &raw)?;
        let w = Buffer::new(&rank, &dense)?;
        let data = Buffer::zeros(&rank, STRIDE * HIDDEN / 32 * 34)?;
        // SAFETY: packed output includes the padded tail for this 257-row input.
        qstatus(unsafe {
            infer_q8::infer_q8_pack(tmp.ptr(), data.ptr(), N as _, HIDDEN as _, stream)
        })?;
        let mat = Matrix {
            data,
            n: N,
            k: HIDDEN,
        };
        let d = Dense::new(&rank, ReductionOrder::Fixed)?;
        let src: Vec<_> = (0..M * HIDDEN)
            .map(|i| f16::from_f32(((i * 17 % 139) as f32 - 64.) / 128.))
            .collect();
        let mut x = Buffer::new(&rank, &src)?;
        let f = Buffer::zeros(&rank, M * N)?;
        let q = Buffer::zeros(&rank, M * STRIDE)?;
        let mut sequence = Vec::new();
        for width in [M, 33, 31, 17, 9, 7, 1] {
            for (part, ch) in src.chunks(width * HIDDEN).enumerate() {
                let rows = ch.len() / HIDDEN;
                x.upload(&rank, ch)?;
                d.project(&w, &x, &f, rows)?;
                mat.product(&x, &q, rows, ReductionOrder::Fixed, stream)?;
                let got = f.read(&rank, rows * N)?;
                let packed = q.read(&rank, rows * STRIDE)?;
                for (i, (a, b)) in got
                    .as_chunks::<N>()
                    .0
                    .iter()
                    .zip(packed.as_chunks::<STRIDE>().0)
                    .enumerate()
                {
                    let row = part * width + i;
                    assert!(b[N..].iter().all(|v| v.to_bits() == b[N - 1].to_bits()));
                    for (u, &v) in a.iter().zip(b) {
                        assert_eq!(f16::from_f32(*u).to_bits(), v.to_bits());
                    }
                    for col in [0, 128, 256] {
                        let reference = src[row * HIDDEN..][..HIDDEN]
                            .iter()
                            .zip(&dense[col * HIDDEN..])
                            .map(|(x, y)| x.to_f32() * y.to_f32())
                            .sum::<f32>();
                        assert!((a[col] - reference).abs() < 0.0002);
                    }
                }
                if width == M {
                    sequence = got;
                } else {
                    let lo = part * width * N;
                    assert_eq!(&sequence[lo..lo + rows * N], got.as_slice());
                }
            }
        }
        Ok(())
    }
}
