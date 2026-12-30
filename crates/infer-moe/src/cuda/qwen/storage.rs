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
    pub(super) fn clear(&mut self, r: &Rank) -> Result<()> {
        r.stream.memset_zeros(&mut self.mem).map_err(Error::wrap)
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
        s: Stream,
    ) -> Result<()> {
        let n = self.n.next_multiple_of(16);
        if x.len() < m * self.k || y.len() < m * n {
            candle_core::bail!("short Q8 buffer")
        }
        // SAFETY: pack inserts zeros in the last tile. Inputs and outputs
        // have the checked row stride and live in the stage workspace.
        qstatus(unsafe {
            infer_q8::infer_q8_linear(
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
        if x.len() < (row + 1) * self.k || logits.len() != self.n {
            candle_core::bail!("short logit buffer")
        }
        // SAFETY: read one complete selected row and write n FP32 logits.
        qstatus(unsafe {
            infer_q8::infer_q8_project(
                self.data.ptr(),
                x.ptr() + 2 * (self.k * row) as u64,
                logits.ptr(),
                1,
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
pub(super) struct Dense {
    handle: Handle,
    _workspace: Buffer<u8>,
}
impl Dense {
    pub(super) fn new(r: &Rank) -> Result<Self> {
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
        Ok(Self {
            handle,
            _workspace: scratch,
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
        blas(unsafe {
            infer_four_mm(
                self.handle,
                w.ptr(),
                x.ptr(),
                y.ptr(),
                m as _,
                n as _,
                HIDDEN as _,
            )
        })
    }
}
impl Drop for Dense {
    fn drop(&mut self) {
        let _ = self._workspace.mem.stream().context().bind_to_thread();
        // SAFETY: handle was created once in new and the stage is drained.
        unsafe { infer_four_destroy(self.handle) };
    }
}
