//! FP16, NHD, head dimension 64 or 128. Causal FA2 covers decode and chunked prefill.
use super::attention::Cache;
use candle_core::{
    Result, Storage, Tensor,
    cuda_backend::cudarc::driver::{DevicePtr, DevicePtrMut},
};
use half::f16;
use infer_core::BatchPlan;
use std::ffi::{CStr, c_char, c_void};

macro_rules! pointer {
    ($stream:expr,$name:ident,$tensor:expr,$ty:ty) => {
        let (storage, layout) = $tensor.storage_and_layout();
        if !layout.is_contiguous() {
            candle_core::bail!("non-contiguous FlashInfer buffer")
        }
        let Storage::Cuda(s) = &*storage else {
            candle_core::bail!("expected CUDA storage")
        };
        let (base, _guard) = s.as_cuda_slice::<$ty>()?.device_ptr(&$stream);
        let $name = base + (layout.start_offset() * size_of::<$ty>()) as u64;
    };
}

mod project;
mod q8;
pub(crate) use q8::{Q8, Q8Table};
#[cfg(feature = "parallel")]
pub(crate) mod select;
pub(crate) use project::project;
mod rotary;
mod swiglu;
pub(crate) use swiglu::swiglu;
unsafe extern "C" {
    fn infer_scatter(
        k: u64,
        v: u64,
        slots: u64,
        pool: u64,
        plane: usize,
        rows: i32,
        width: i32,
        stream: *mut c_void,
    ) -> *const c_char;
    fn infer_paged(
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        metadata: u64,
        batch: i32,
        indices: i32,
        tiles: i32,
        explicit_causal: i32,
        tile_q: i32,
        heads: i32,
        kv_heads: i32,
        dim: i32,
        page_size: i32,
        stream: *mut c_void,
        error: *mut c_char,
        capacity: usize,
    ) -> i32;
}
pub(super) struct FlashPlan {
    pub(crate) metadata: Tensor,
    slots: Option<Tensor>,
    batch: i32,
    indices: i32,
    tiles: i32,
    explicit_causal: bool,
    tile_q: i32,
    heads: i32,
    kv_heads: i32,
    page_size: i32,
}
impl FlashPlan {
    pub(super) fn new(
        plan: &BatchPlan,
        heads: usize,
        kv_heads: usize,
        device: &candle_core::Device,
        kernels: crate::Kernels,
        reserved: Option<usize>,
    ) -> Result<Self> {
        let to_i32 = |n: usize| i32::try_from(n).map_err(candle_core::Error::wrap);
        let tile_q = kernels.query_tile(
            plan.items.iter().map(|item| item.tokens.len()).sum(),
            plan.items.len(),
            heads / kv_heads,
        );
        let group = heads / kv_heads;
        // A packed query row crossing a CTA boundary can lose its last
        // visible key when the causal cutoff is rounded down. FA2 processes
        // KV in multiples of 16, so an aligned prefix and <=16 GQA lanes
        // cannot have a fractional row at such a cutoff. With more lanes
        // always mask by index, even at graph capture and subsequent decode.
        let explicit_causal = !tile_q.is_multiple_of(group)
            && (group > 16
                || plan
                    .items
                    .iter()
                    .any(|i| i.tokens.len() > 1 && !i.start.is_multiple_of(16)));
        let mut qo = vec![0];
        let mut kv = vec![0];
        let mut last = Vec::new();
        let mut pages = Vec::new();
        let mut requests = Vec::new();
        let mut tiles = Vec::new();
        for (r, i) in plan.items.iter().enumerate() {
            qo.push(to_i32(
                qo.last().copied().unwrap() as usize + i.tokens.len(),
            )?);
            for h in &i.pages {
                pages.push(to_i32(h.slot)?)
            }
            kv.push(to_i32(pages.len())?);
            last.push(to_i32((i.start + i.tokens.len() - 1) % plan.page_size + 1)?);
            let packed = i
                .tokens
                .len()
                .checked_mul(heads / kv_heads)
                .ok_or_else(|| candle_core::Error::Msg("packed queries overflow".into()))?;
            for tile in 0..packed.div_ceil(tile_q) {
                requests.push(to_i32(r)?);
                tiles.push(to_i32(tile)?)
            }
        }
        if let Some(limit) = reserved {
            if pages.len() > limit {
                candle_core::bail!("page indirection capacity exceeded")
            }
            // kv indptr carries the actual page count; reserve a stable offset for
            // the tile schedule and scatter destinations during graph replay.
            pages.resize(limit, 0);
        }
        let ni = to_i32(pages.len())?;
        let nt = to_i32(tiles.len())?;
        let zeros = vec![0; tiles.len()];
        let mut meta = [qo, kv, last, pages, requests, tiles, zeros, vec![1]].concat();
        let offset = meta.len();
        if kernels != crate::Kernels::Reference {
            // Validation checked write frontiers and the generations of all pages.
            for item in &plan.items {
                for pos in item.start..item.start + item.tokens.len() {
                    let page = item.pages[pos / plan.page_size].slot;
                    meta.push(to_i32(page * plan.page_size + pos % plan.page_size)?);
                }
            }
        }
        let n = meta.len();
        let metadata = Tensor::from_vec(meta, n, device)?;
        Ok(Self {
            slots: if n > offset {
                Some(metadata.narrow(0, offset, n - offset)?)
            } else {
                None
            },
            metadata,
            batch: to_i32(plan.items.len())?,
            indices: ni,
            tiles: nt,
            explicit_causal,
            tile_q: to_i32(tile_q)?,
            heads: to_i32(heads)?,
            kv_heads: to_i32(kv_heads)?,
            page_size: to_i32(plan.page_size)?,
        })
    }
    pub(super) fn scatter(&self, pool: &Tensor, k: &Tensor, v: &Tensor) -> Result<()> {
        let slots = self
            .slots
            .as_ref()
            .ok_or_else(|| candle_core::Error::Msg("missing slots".into()))?;
        let rows = slots.dim(0)?;
        let width = self.kv_heads as usize;
        let d = k.dim(2)?;
        if !matches!(d, 64 | 128)
            || k.dims() != [rows, width, d]
            || v.dims() != k.dims()
            || pool.dims4()?.0 != 2
            || pool.dims()[2..] != [width, d]
        {
            candle_core::bail!("invalid scatter shape")
        }
        pool.inplace_op1(&Scatter { slots, k, v })
    }
    pub(super) fn run(&self, cache: &Cache, q: &Tensor) -> Result<Tensor> {
        let (_, heads, d) = q.dims3()?;
        if !matches!(d, 64 | 128)
            || heads != self.heads as usize
            || cache.k.dims()[1..] != [self.kv_heads as usize, d]
            || cache.v.dims() != cache.k.dims()
        {
            candle_core::bail!("paged attention layout mismatch")
        }
        let meta = &self.metadata;
        let out = Tensor::zeros(q.shape(), q.dtype(), q.device())?;
        let stream = q.device().as_cuda_device()?.cuda_stream();
        // Each storage guard and cudarc event guard outlives the launch. All buffers use Candle's
        // stream, and only the new, private output is written by the kernel.
        pointer!(stream, qp, q, f16);
        pointer!(stream, kp, cache.k, f16);
        pointer!(stream, vp, cache.v, f16);
        pointer!(stream, op, out, f16);
        pointer!(stream, mp, meta, i32);
        let mut message = [0 as c_char; 512];
        // SAFETY: validated page indices, query lengths and contiguous FP16 buffers agree with
        // the native specialization. The metadata segments match native/paged.cu in order.
        let status = unsafe {
            infer_paged(
                qp,
                kp,
                vp,
                op,
                mp,
                self.batch,
                self.indices,
                self.tiles,
                i32::from(self.explicit_causal),
                self.tile_q,
                self.heads,
                self.kv_heads,
                d as i32,
                self.page_size,
                stream.cu_stream().cast(),
                message.as_mut_ptr(),
                message.len(),
            )
        };
        if status != 0 {
            let text = unsafe { CStr::from_ptr(message.as_ptr()) };
            candle_core::bail!("FlashInfer: {}", text.to_string_lossy())
        }
        Ok(out.clone())
    }
}

struct Scatter<'a> {
    slots: &'a Tensor,
    k: &'a Tensor,
    v: &'a Tensor,
}

impl candle_core::InplaceOp1 for Scatter<'_> {
    fn name(&self) -> &'static str {
        "infer-scatter"
    }
    fn cpu_fwd(&self, _: &mut candle_core::CpuStorage, _: &candle_core::Layout) -> Result<()> {
        candle_core::bail!("CUDA only")
    }
    fn cuda_fwd(
        &self,
        pool: &mut candle_core::CudaStorage,
        layout: &candle_core::Layout,
    ) -> Result<()> {
        if !layout.is_contiguous() || layout.start_offset() != 0 {
            candle_core::bail!("expected full contiguous pool")
        }
        let stream = self.k.device().as_cuda_device()?.cuda_stream();
        pointer!(stream, k, self.k, f16);
        pointer!(stream, v, self.v, f16);
        pointer!(stream, slots, self.slots, i32);
        let (ptr, _write) = pool.as_cuda_slice_mut::<f16>()?.device_ptr_mut(&stream);
        let rows = i32::try_from(self.slots.dim(0)?).map_err(candle_core::Error::wrap)?;
        let width =
            i32::try_from(self.k.dim(1)? * self.k.dim(2)?).map_err(candle_core::Error::wrap)?;
        // SAFETY: the private NHD pool is exclusively borrowed, slot ids were
        // validated on admission, and every slice lives through the stream launch.
        let err = unsafe {
            infer_scatter(
                k,
                v,
                slots,
                ptr,
                layout.shape().elem_count() / 2,
                rows,
                width,
                stream.cu_stream().cast(),
            )
        };
        if !err.is_null() {
            // SAFETY: cudaGetErrorString returns a static NUL-terminated message.
            candle_core::bail!(
                "KV scatter: {}",
                unsafe { CStr::from_ptr(err) }.to_string_lossy()
            )
        }
        Ok(())
    }
}
