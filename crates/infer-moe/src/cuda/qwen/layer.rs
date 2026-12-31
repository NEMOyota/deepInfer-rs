use super::super::route::infer_six_run;
use super::states::Bank;
use super::{ffi::*, storage::*, *};
use crate::qwen4::{INPUT_BYTES, MAX_CONTEXT};
use candle_core::quantized::GgmlDType;

// Scratch storage has one owner per GPU. None of these buffers depend on
// the layer count. State retained across steps belongs to each layer below.
macro_rules! scratch {
    ($($field:ident : $ty:ty = $width:expr),* $(,)?) => {
        pub(super) struct Scratch {
            #[cfg(feature="snapshots")]
            pub snapshot:Option<(std::path::PathBuf,usize)>,
            pub id:Buffer<u32>,
            pub pos:Buffer<i32>,
            pub bytes:Buffer<u8>,
            pub hidden:Buffer<f32>,
            pub logits:Buffer<f32>,
            pub best:Buffer<u32>,
            short_scores:Buffer<f32>,
            dense:Dense,
            order:ReductionOrder,
            stream:Stream,
            $( $field: Buffer<$ty>, )*
        }
        impl Scratch {
            pub(super) fn new(r:&Rank,rows:usize,vocab:usize,order:ReductionOrder)->Result<Self>{
                Ok(Self {
                    #[cfg(feature="snapshots")]
                    snapshot:None,
                    id:Buffer::zeros(r,rows)?,pos:Buffer::zeros(r,rows*2)?,
                    bytes:Buffer::zeros(r,rows*INPUT_BYTES)?,
                    hidden:Buffer::zeros(r,rows*8192)?,
                    logits:Buffer::zeros(r,vocab)?,best:Buffer::zeros(r,OUTPUT_WORDS)?,
                    // Reused across layers, bounded independently of the prefill chunk size.
                    short_scores:Buffer::zeros(r,rows.min(4)*16*MAX_CONTEXT)?,
                    dense:Dense::new(r,order)?,order,
                    stream:r.stream.cu_stream().cast(),
                    $( $field:Buffer::zeros(r,rows*($width))?, )*
                })
            }
        }
    }
}
scratch! {
    xn:f16=8192,proj:f16=272,low:f16=256,coeff:f32=4,up:f16=8192,
    mix:f16=2048,output:f16=2048,
    qkv:f16=12288,ba:f16=64,filtered:f32=8192,gb:f32=64,
    core:f32=4096,attended:f16=4096,
    scores:f32=257,gate:f32=1,probs:f32=8,ids:i32=8,work:i32=73,
    mid:f16=8*512,partials:f16=8*2048,routed:f32=2048,
    pair:f16=1024,shared:f16=512,
    kv:f32=10240,
}
struct Mix {
    norm: Buffer<f32>,
    down: Matrix,
    up: Matrix,
    stride: i32,
}
impl Mix {
    fn load(l: &mut Loader<'_>, tag: &str, inject: bool) -> Result<Self> {
        let (suffix, channels) = if inject {
            ("down_inject", 260)
        } else {
            ("down", 256)
        };
        Ok(Self {
            norm: l.float(&format!("{tag}_norm.weight"), &[8192])?,
            down: l.matrix(&format!("{tag}_{suffix}.weight"), channels, 8192)?,
            up: l.matrix(&format!("{tag}_up.weight"), 8192, 256)?,
            stride: if inject { 272 } else { 256 },
        })
    }
    fn prepare(&self, b: &mut Scratch, m: usize) -> Result<()> {
        let s = b.stream;
        // SAFETY: the projections read one normalized 4x2048 vector per
        // input. The 260-row variant has 12 padded rows after the four gates.
        unsafe {
            check(infer_four_norm(
                b.hidden.ptr(),
                self.norm.ptr(),
                b.xn.ptr(),
                m as _,
                s,
            ))?;
            self.down.product(&b.xn, &b.proj, m, b.order, s)?;
            check(infer_four_split(
                b.proj.ptr(),
                b.low.ptr(),
                b.coeff.ptr(),
                self.stride,
                m as _,
                s,
            ))?;
            self.up.product(&b.low, &b.up, m, b.order, s)?;
            check(infer_four_mix(
                b.xn.ptr(),
                b.up.ptr(),
                b.mix.ptr(),
                m as _,
                s,
            ))
        }
    }
}
pub(super) struct Input {
    embedding: Matrix,
}
impl Input {
    pub(super) fn load(l: &mut Loader<'_>, vocab: usize) -> Result<Self> {
        Ok(Self {
            embedding: l.matrix("token_embd.weight", vocab, HIDDEN)?,
        })
    }
    pub(super) fn run(&self, b: &mut Scratch, m: usize) -> Result<()> {
        self.embedding.embed(&b.id, &b.mix, m, b.stream)?;
        // SAFETY: initialize exactly four FP32 streams from each embedding.
        check(unsafe { infer_four_init(b.hidden.ptr(), b.mix.ptr(), m as _, b.stream) })
    }
}
pub(super) struct Head {
    mix: Mix,
    lm: Matrix,
}
impl Head {
    pub(super) fn load(l: &mut Loader<'_>, vocab: usize) -> Result<Self> {
        Ok(Self {
            mix: Mix::load(l, "output_hc", false)?,
            lm: l.matrix("output.weight", vocab, HIDDEN)?,
        })
    }
    pub(super) fn run(&self, b: &mut Scratch, m: usize) -> Result<()> {
        self.mix.prepare(b, m)?;
        self.lm.last(&b.mix, &b.logits, m - 1, b.stream)
    }
    pub(super) fn decode_rows(
        &self,
        b: &mut Scratch,
        m: usize,
        logits: &Buffer<f32>,
    ) -> Result<()> {
        self.mix.prepare(b, m)?;
        self.lm.project_rows(&b.mix, logits, 0..m, b.stream)
    }
}
// A sequence uses one bank offset throughout the prompt. A decode
// group starts at the bank base and loads a different index for each row.
#[derive(Clone, Copy)]
pub(super) enum Slots {
    Sequence(usize),
    Independent,
}
impl Slots {
    fn base(self) -> usize {
        match self {
            Self::Sequence(slot) => slot,
            Self::Independent => 0,
        }
    }
    fn map(self, b: &Scratch) -> u64 {
        match self {
            Self::Sequence(_) => 0,
            Self::Independent => b.pos.ptr(),
        }
    }
}
struct Lookup {
    kv: Buffer<f16>,
    wk: Buffer<f32>,
    wq: Buffer<f32>,
    wc: Buffer<f32>,
    conv: Buffer<f16>,
    tail: Bank<f32>,
}
impl Lookup {
    fn load(l: &mut Loader<'_>, slots: usize) -> Result<Self> {
        Ok(Self {
            kv: l.dense(
                &[
                    ("ple_key.weight", &[8192, 2048]),
                    ("ple_value.weight", &[2048, 2048]),
                ],
                GgmlDType::BF16,
            )?,
            wk: l.float("ple_norm_key.weight", &[8192])?,
            wq: l.float("ple_norm_query.weight", &[8192])?,
            wc: l.float("ple_norm_conv.weight", &[8192])?,
            conv: l.half("ple_conv1d.weight", &[8192, 4])?,
            tail: Bank::new(l.rank, 9 * 8192, slots)?,
        })
    }
    fn run(&mut self, b: &mut Scratch, m: usize, slot: Slots) -> Result<()> {
        // SAFETY: every row has 16 groups of 128 Q8 values. The projection
        // returns four key vectors and one value vector, each of length 2048.
        unsafe {
            check(infer_four_dequant(
                b.bytes.ptr(),
                b.mix.ptr(),
                m as _,
                b.stream,
            ))?;
            b.dense.project(&self.kv, &b.mix, &b.kv, m)?;
            check(infer_four_lookup(
                b.kv.ptr(),
                b.hidden.ptr(),
                self.wk.ptr(),
                self.wq.ptr(),
                self.wc.ptr(),
                self.conv.ptr(),
                b.filtered.ptr(),
                self.tail.ptr(slot.base()),
                m as _,
                b.stream,
                slot.map(b),
            ))
        }
    }
}
struct Delta {
    qkvz: Matrix,
    ba: Matrix,
    conv: Buffer<f32>,
    bias: Buffer<f32>,
    a: Buffer<f32>,
    norm: Buffer<f32>,
    tail: Bank<f16>,
    state: Bank<f32>,
}
struct Causal {
    qkv: Matrix,
    q: Buffer<f32>,
    k: Buffer<f32>,
    cache: Bank<f16>,
}
enum Attention {
    Delta(Box<Delta>),
    Causal(Box<Causal>),
}
impl Attention {
    fn load(l: &mut Loader<'_>, i: usize, slots: usize) -> Result<Self> {
        if i % 4 == 3 {
            Ok(Self::Causal(Box::new(Causal {
                qkv: l.stack(
                    &[
                        ("attn_q.weight", 8192),
                        ("attn_k.weight", 512),
                        ("attn_v.weight", 512),
                    ],
                    2048,
                )?,
                q: l.float("attn_q_norm.weight", &[256])?,
                k: l.float("attn_k_norm.weight", &[256])?,
                cache: Bank::new(l.rank, MAX_CONTEXT * 2 * 512, slots)?,
            })))
        } else {
            Ok(Self::Delta(Box::new(Delta {
                qkvz: l.matrix("attn_qkv_gate.weight", 12288, 2048)?,
                ba: l.matrix("ssm_beta_alpha.weight", 64, 2048)?,
                conv: l.float("ssm_conv1d.weight", &[8192, 4])?,
                bias: l.float("ssm_dt.bias", &[32])?,
                a: l.float("ssm_a", &[32])?,
                norm: l.float("ssm_norm.weight", &[128])?,
                tail: Bank::new(l.rank, 3 * 8192, slots)?,
                state: Bank::new(l.rank, 32 * 128 * 128, slots)?,
            })))
        }
    }
    fn forward(&mut self, b: &mut Scratch, m: usize, slot: Slots) -> Result<()> {
        let s = b.stream;
        match self {
            Self::Delta(d) => {
                d.qkvz.product(&b.mix, &b.qkv, m, b.order, s)?;
                d.ba.product(&b.mix, &b.ba, m, b.order, s)?;
                // SAFETY: validated 16 Q/K and 32 V heads of 128 channels,
                // three past convolution rows and one FP32 state per V head.
                check(unsafe {
                    infer_four_recurrent(
                        b.qkv.ptr(),
                        b.ba.ptr(),
                        d.conv.ptr(),
                        d.bias.ptr(),
                        d.a.ptr(),
                        d.norm.ptr(),
                        d.tail.ptr(slot.base()),
                        d.state.ptr(slot.base()),
                        b.filtered.ptr(),
                        b.gb.ptr(),
                        b.core.ptr(),
                        b.attended.ptr(),
                        m as _,
                        s,
                        slot.map(b),
                    )
                })
            }
            Self::Causal(a) => {
                a.qkv.product(&b.mix, &b.qkv, m, b.order, s)?;
                // SAFETY: the host checks pos + m <= 2048 for a prompt,
                // or distinct slots at positions < 2048 in independent rows.
                // Only m <= 4 touches the [min(rows,4),16,2048] score buffer.
                check(unsafe {
                    infer_four_attention(
                        b.qkv.ptr(),
                        a.q.ptr(),
                        a.k.ptr(),
                        b.core.ptr(),
                        a.cache.ptr(slot.base()),
                        b.attended.ptr(),
                        b.pos.ptr(),
                        m as _,
                        s,
                        b.short_scores.ptr(),
                        slot.map(b),
                    )
                })
            }
        }
    }
    fn reset(&mut self, r: &Rank, slot: usize) -> Result<()> {
        if let Self::Delta(d) = self {
            d.tail.clear(r, slot)?;
            d.state.clear(r, slot)?;
        }
        // The causal path overwrites all visible positions before reading.
        Ok(())
    }
}

// Compiled out of normal builds. Files are named by the absolute token
// offset and layer. Each record has m rows in little-endian order.
macro_rules! snapshot {
    ($l:expr,$b:expr,$m:expr,$($name:literal=>$buf:ident:$cols:expr),+ )=>{
        #[cfg(feature="snapshots")]
        if let Some((dir,pos))=&$b.snapshot {
            $(
                let bytes:Vec<u8>=$b.$buf.read($l.experts.rank,$m*($cols))?.iter().flat_map(|v|v.to_le_bytes()).collect();
                let name=format!("p{pos}-l{}-{}",$l.number,$name);
                let mut file=std::fs::File::create_new(dir.join(name))?;
                std::io::Write::write_all(&mut file,&bytes)?;
            )+
        }
    };
}
pub(super) struct Layer<'r> {
    #[cfg(feature = "snapshots")]
    number: usize,
    lookup: Option<Lookup>,
    input: Mix,
    attention: Attention,
    projection: Matrix,
    post: Mix,
    router: Buffer<f16>,
    experts: Experts<'r>,
    pair: Matrix,
    down: Matrix,
}
impl<'r> Layer<'r> {
    pub(super) fn load(
        r: &'r Rank,
        db: &Checkpoint,
        i: usize,
        staging: &mut staging::Staging,
        slots: usize,
    ) -> Result<Self> {
        let mut l = Loader {
            staging,
            rank: r,
            db,
            prefix: format!("blk.{i}."),
        };
        let proj = if i % 4 == 3 {
            "attn_output.weight"
        } else {
            "ssm_out.weight"
        };
        Ok(Self {
            #[cfg(feature = "snapshots")]
            number: i,
            lookup: (i == 1).then(|| Lookup::load(&mut l, slots)).transpose()?,
            input: Mix::load(&mut l, "hc_attn", true)?,
            attention: Attention::load(&mut l, i, slots)?,
            projection: l.matrix(proj, 2048, 4096)?,
            post: Mix::load(&mut l, "hc_ffn", true)?,
            router: l.dense(
                &[
                    ("ffn_gate_inp.weight", &[256, 2048]),
                    ("ffn_gate_inp_shexp.weight", &[2048]),
                ],
                GgmlDType::F32,
            )?,
            experts: Experts::load_with_staging(r, db, i, l.staging)?,
            pair: l.stack(
                &[("ffn_gate_shexp.weight", 512), ("ffn_up_shexp.weight", 512)],
                2048,
            )?,
            down: l.matrix("ffn_down_shexp.weight", 2048, 512)?,
        })
    }
    pub(super) fn reset(&mut self, r: &Rank, slot: usize) -> Result<()> {
        self.attention.reset(r, slot)?;
        if let Some(t) = self.lookup.as_mut() {
            t.tail.clear(r, slot)?;
        }
        Ok(())
    }
    pub(super) fn forward(&mut self, b: &mut Scratch, m: usize, slot: Slots) -> Result<()> {
        if let Some(t) = self.lookup.as_mut() {
            t.run(b, m, slot)?;
        }
        let s = b.stream;
        self.input.prepare(b, m)?;
        snapshot!(self,b,m,"input.f32"=>hidden:8192,"amix.f16"=>mix:2048);
        self.attention.forward(b, m, slot)?;
        self.projection
            .product(&b.attended, &b.output, m, b.order, s)?;
        // SAFETY: no routed branch for attention. Coefficients were
        // produced by the preceding HC projection on this stream.
        check(unsafe {
            infer_four_combine(
                b.hidden.ptr(),
                b.coeff.ptr(),
                b.output.ptr(),
                0,
                0,
                m as _,
                s,
            )
        })?;
        self.post.prepare(b, m)?;
        snapshot!(self,b,m,"attention.f16"=>attended:4096,"post.f32"=>hidden:8192,"fmix.f16"=>mix:2048);
        b.dense.project(&self.router, &b.mix, &b.scores, m)?;
        let e = &self.experts;
        let st = &e.rank.stream;
        let (g, _g) = e.gate.device_ptr(st);
        let (u, _u) = e.up.device_ptr(st);
        let (d, _d) = e.down.device_ptr(st);
        // SAFETY: a stage owns the entire expert set. Top-8 produces at most
        // 4096 routes. Scratch includes 1 + 9 words per task list and two
        // temporary matrices large enough for every selection.
        unsafe {
            check(infer_four_select(
                b.scores.ptr(),
                b.ids.ptr(),
                b.probs.ptr(),
                b.gate.ptr(),
                m as _,
                s,
            ))?;
            check(infer_six_run(
                g,
                u,
                d,
                b.mix.ptr(),
                b.ids.ptr(),
                b.probs.ptr(),
                b.work.ptr(),
                b.mid.ptr(),
                b.partials.ptr(),
                b.routed.ptr(),
                m as _,
                2048,
                512,
                8,
                256,
                0,
                i32::from(m > 1),
                i32::from(b.order == ReductionOrder::Fixed),
                0.,
                s,
            ))?;
            self.pair.product(&b.mix, &b.pair, m, b.order, s)?;
            check(infer_four_shared(b.pair.ptr(), b.shared.ptr(), m as _, s))?;
            self.down.product(&b.shared, &b.output, m, b.order, s)?;
            check(infer_four_combine(
                b.hidden.ptr(),
                b.coeff.ptr(),
                b.output.ptr(),
                b.routed.ptr(),
                b.gate.ptr(),
                m as _,
                s,
            ))?;
        }
        snapshot!(self,b,m,"scores.f32"=>scores:257,"ids.i32"=>ids:8,"prob.f32"=>probs:8,"routed.f32"=>routed:2048,"shared.f16"=>output:2048,"output.f32"=>hidden:8192);
        Ok(())
    }
}
