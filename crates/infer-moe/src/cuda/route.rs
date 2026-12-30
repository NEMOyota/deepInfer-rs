use super::*;

unsafe extern "C" {
    fn infer_six_pack(
        raw: u64,
        dst: u64,
        experts: i32,
        n: i32,
        k: i32,
        src_n: i32,
        src_k: i32,
        first_n: i32,
        first_k: i32,
        stream: *mut c_void,
    ) -> i32;
    pub(super) fn infer_six_run(
        g: u64,
        u: u64,
        d: u64,
        x: u64,
        ids: u64,
        prob: u64,
        work: u64,
        mid: u64,
        outputs: u64,
        y: u64,
        m: i32,
        h: i32,
        dims: i32,
        top: i32,
        experts: i32,
        base: i32,
        grouped: i32,
        fixed_order: i32,
        scale: f32,
        stream: *mut c_void,
    ) -> i32;
    fn infer_six_expand(x: u64, y: u64, count: i32, gain: f32, stream: *mut c_void) -> i32;
}

#[derive(Debug, Default, Copy, Clone, PartialEq, Eq)]
pub enum Reduction {
    /// Preserve the local FP32 sum through the collective.
    #[default]
    F32,
    /// Reduce FP16 partial sums. Opt-in because the addition order and
    /// precision can affect the next router decision.
    ScaledF16,
}

struct Packet {
    buffer: CudaSlice<f16>,
    gain: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dispatch {
    /// One task per selected expert, even when several rows use that expert.
    Direct,
    /// Group routes by expert before both matrix products.
    Grouped,
    /// One row bypasses the grouping kernels.
    Auto,
}

/// Routed part of one layer only. The shared expert and router are independent.
pub struct Experts<'r> {
    pub(super) rank: &'r Rank,
    pub(super) gate: CudaSlice<u32>,
    pub(super) up: CudaSlice<u32>,
    pub(super) down: CudaSlice<u32>,
}
fn product(dims: &[usize]) -> Result<usize> {
    dims.iter()
        .copied()
        .try_fold(1usize, usize::checked_mul)
        .filter(|&n| n > 0 && n <= i32::MAX as usize)
        .ok_or_else(|| Error::Msg("invalid or oversized expert geometry".into()))
}

impl<'r> Experts<'r> {
    pub fn load(rank: &'r Rank, checkpoint: &Checkpoint, layer: usize) -> Result<Self> {
        Self::load_with_staging(rank, checkpoint, layer, &mut staging::Staging::default())
    }
    pub(super) fn load_with_staging(
        rank: &'r Rank,
        checkpoint: &Checkpoint,
        layer: usize,
        upload: &mut staging::Staging,
    ) -> Result<Self> {
        let part = &rank.part;
        let s = part.shape();
        let e = part.experts().len();
        let local = part.channels().len();
        let start = part.channels().start;
        product(&[s.experts, s.hidden, s.intermediate])?;
        let elems = product(&[e, s.hidden, local])?;
        let stream = &rank.stream;
        let mut load = |projection| -> Result<CudaSlice<u32>> {
            let raw = checkpoint.expert_view(layer, projection, part)?;
            let (n, k, src_n, src_k, row, col) = match projection {
                Projection::Down => (s.hidden, local, s.hidden, s.intermediate, 0, start),
                _ => (local, s.hidden, s.intermediate, s.hidden, start, 0),
            };
            if raw.bytes() != e * src_n * src_k / 256 * 210 {
                candle_core::bail!("bad Q6_K input length")
            }
            let raw = upload.upload(rank, &[&raw])?;
            let mut packed = stream.alloc_zeros(elems / 32 * 7).map_err(Error::wrap)?;
            {
                let (r, _read) = raw.device_ptr(stream);
                let (p, _write) = packed.device_ptr_mut(stream);
                // SAFETY: contiguous full expert matrices, a validated 16-channel
                // aligned submatrix, and one packed 224-byte tile per 256 values.
                check(unsafe {
                    infer_six_pack(
                        r,
                        p,
                        e as _,
                        n as _,
                        k as _,
                        src_n as _,
                        src_k as _,
                        row as _,
                        col as _,
                        stream.cu_stream().cast(),
                    )
                })?;
            }
            Ok(packed)
        };
        Ok(Self {
            rank,
            gate: load(Projection::Gate)?,
            up: load(Projection::Up)?,
            down: load(Projection::Down)?,
        })
    }
    pub fn frame(&self, rows: usize, dispatch: Dispatch) -> Result<Frame<'_, 'r>> {
        self.frame_with_reduction(rows, dispatch, Reduction::F32)
    }
    pub fn frame_with_reduction(
        &self,
        rows: usize,
        dispatch: Dispatch,
        reduction: Reduction,
    ) -> Result<Frame<'_, 'r>> {
        let p = &self.rank.part;
        let s = p.shape();
        let count = product(&[rows, s.top])?;
        if count > 4096 {
            candle_core::bail!("grouped dispatch supports up to 4096 selected routes")
        }
        let grouped = match dispatch {
            Dispatch::Direct => false,
            Dispatch::Grouped => true,
            Dispatch::Auto => rows > 1,
        };
        let stream = &self.rank.stream;
        let h = s.hidden;
        let d = p.channels().len();
        let dest = product(&[rows, h])?;
        Ok(Frame {
            graph: None,
            layer: self,
            grouped,
            rows,
            state: State::Empty,
            x: stream.alloc_zeros(dest).map_err(Error::wrap)?,
            ids: stream.alloc_zeros(count).map_err(Error::wrap)?,
            p: stream.alloc_zeros(count).map_err(Error::wrap)?,
            work: stream.alloc_zeros(1 + 9 * count).map_err(Error::wrap)?,
            mid: stream
                .alloc_zeros(product(&[count, d])?)
                .map_err(Error::wrap)?,
            outputs: stream
                .alloc_zeros(product(&[count, h])?)
                .map_err(Error::wrap)?,
            packet: match reduction {
                Reduction::F32 => None,
                Reduction::ScaledF16 => {
                    let tp = s.intermediate / d;
                    let world = tp * (s.experts / p.experts().len());
                    if !(2..=16).contains(&world) {
                        candle_core::bail!("FP16 reduction requires 2 to 16 ranks")
                    }
                    // Each expert contributes on tp ranks. With nonnegative
                    // normalized weights, the sum of finite half outputs
                    // is bounded by tp * HALF_MAX. Leave a factor of two
                    // for rounding and avoid scaling down for EP partitions.
                    Some(Packet {
                        buffer: stream.alloc_zeros(dest).map_err(Error::wrap)?,
                        gain: (2 * tp.next_power_of_two()) as f32,
                    })
                }
            },
            y: stream.alloc_zeros(dest).map_err(Error::wrap)?,
        })
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum State {
    Empty,
    Uploaded,
    Submitted,
}

/// A graph can accept new routes at the same row count. It borrows its
/// weights and owns all mutable buffers, including task indices and output.
pub struct Frame<'a, 'r> {
    graph: Option<CudaGraph>,
    layer: &'a Experts<'r>,
    grouped: bool,
    rows: usize,
    state: State,
    x: CudaSlice<f16>,
    ids: CudaSlice<i32>,
    p: CudaSlice<f32>,
    work: CudaSlice<i32>,
    mid: CudaSlice<f16>,
    outputs: CudaSlice<f16>,
    packet: Option<Packet>,
    y: CudaSlice<f32>,
}
impl Frame<'_, '_> {
    pub fn upload(&mut self, input: &[f16], ids: &[i32], prob: &[f32]) -> Result<()> {
        self.state = State::Empty;
        let rank = self.layer.rank;
        let s = rank.part.shape();
        if input.len() != self.x.len()
            || ids.len() != self.ids.len()
            || prob.len() != ids.len()
            || ids.iter().any(|&i| (i as usize) >= s.experts)
            || input.iter().any(|x| !x.is_finite())
            || prob.iter().any(|v| !v.is_finite() || *v < 0.)
            || (self.packet.is_some()
                && prob
                    .chunks_exact(s.top)
                    .any(|v| v.iter().sum::<f32>() > 1.001))
        {
            candle_core::bail!("invalid input or route")
        }
        let st = &rank.stream;
        st.memcpy_htod(input, &mut self.x).map_err(Error::wrap)?;
        st.memcpy_htod(ids, &mut self.ids).map_err(Error::wrap)?;
        st.memcpy_htod(prob, &mut self.p).map_err(Error::wrap)?;
        self.state = State::Uploaded;
        Ok(())
    }
    fn enqueue(&mut self) -> Result<()> {
        let l = self.layer;
        let rank = l.rank;
        let part = &rank.part;
        let s = part.shape();
        let st = &rank.stream;
        {
            let (g, _a) = l.gate.device_ptr(st);
            let (u, _b) = l.up.device_ptr(st);
            let (d, _c) = l.down.device_ptr(st);
            let (x, _x) = self.x.device_ptr(st);
            let (ids, _i) = self.ids.device_ptr(st);
            let (prob, _p) = self.p.device_ptr(st);
            let (work, _w) = self.work.device_ptr_mut(st);
            let (mid, _m) = self.mid.device_ptr_mut(st);
            let (outputs, _o) = self.outputs.device_ptr_mut(st);
            let (dest, scale) = match &mut self.packet {
                Some(p) => (p.buffer.device_ptr_mut(st), p.gain.recip()),
                None => (self.y.device_ptr_mut(st), 0.),
            };
            let (y, _y) = dest;
            // SAFETY: the frame allocates a task and both scratch rows per
            // route, the grid is checked at construction and offsets are local.
            check(unsafe {
                infer_six_run(
                    g,
                    u,
                    d,
                    x,
                    ids,
                    prob,
                    work,
                    mid,
                    outputs,
                    y,
                    self.rows as _,
                    s.hidden as _,
                    part.channels().len() as _,
                    s.top as _,
                    part.experts().len() as _,
                    part.experts().start as _,
                    self.grouped as _,
                    0,
                    scale,
                    st.cu_stream().cast(),
                )
            })?;
        }
        let Some(packet) = &mut self.packet else {
            return rank.sum(&mut self.y);
        };
        rank.sum(&mut packet.buffer)?;
        let n = self.y.len();
        let (wire, _read) = packet.buffer.device_ptr(st);
        let (out, _write) = self.y.device_ptr_mut(st);
        // SAFETY: buffers have the same checked length, and hidden is a multiple of 256.
        check(unsafe { infer_six_expand(wire, out, n as _, packet.gain, st.cu_stream().cast()) })
    }
    pub fn run(&mut self) -> Result<()> {
        if self.state == State::Empty {
            candle_core::bail!("upload the inputs before running the frame")
        }
        self.state = State::Empty;
        self.layer
            .rank
            .stream
            .context()
            .bind_to_thread()
            .map_err(Error::wrap)?;
        match &self.graph {
            Some(graph) => graph.launch().map_err(Error::wrap),
            None => self.enqueue(),
        }?;
        self.state = State::Submitted;
        Ok(())
    }
    pub fn capture(&mut self) -> Result<()> {
        if self.graph.is_some() || self.state != State::Submitted {
            candle_core::bail!("frame not ready for capture")
        }
        self.state = State::Empty;
        self.graph = Some(self.layer.rank.capture(|| self.enqueue())?);
        self.state = State::Uploaded;
        Ok(())
    }
    pub fn download(&self) -> Result<Vec<f32>> {
        if self.state != State::Submitted {
            candle_core::bail!("no current output on this frame")
        }
        let st = &self.layer.rank.stream;
        let output = st.clone_dtoh(&self.y).map_err(Error::wrap)?;
        self.layer.rank.synchronize()?;
        Ok(output)
    }
}
