//! Replay one real MoE layer at a time. Compare CUDA Graph with eager
//! execution and independent FP32, then time only the warmed device work.
use candle_core::{self as cc, Result};
use half::f16;
use infer_moe::{
    Partition,
    checkpoint::Checkpoint,
    cuda::{Dispatch, Experts, Id, Rank, Reduction},
};
use serde_json::json;
use std::{
    collections::BTreeMap,
    env,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::Barrier,
    thread,
    time::Instant,
};

type Plan = BTreeMap<usize, Vec<usize>>;

struct Samples {
    x: Vec<f16>,
    ids: Vec<i32>,
    prob: Vec<f32>,
    gold: Vec<f32>,
}
fn read<const N: usize, T>(
    dir: &Path,
    layer: usize,
    name: &str,
    decode: impl Fn([u8; N]) -> T,
) -> Result<Vec<T>> {
    let bytes = fs::read(dir.join(format!("layer-{layer}-{name}")))?;
    if !bytes.len().is_multiple_of(N) {
        cc::bail!("partial value in {name}")
    }
    Ok(bytes
        .as_chunks::<N>()
        .0
        .iter()
        .copied()
        .map(decode)
        .collect())
}
impl Samples {
    fn open(dir: &Path, layer: usize, h: usize, top: usize, count: usize) -> Result<Self> {
        let s = Self {
            x: read(dir, layer, "input.f16", f16::from_le_bytes)?,
            ids: read(dir, layer, "ids.i32", i32::from_le_bytes)?,
            prob: read(dir, layer, "prob.f32", f32::from_le_bytes)?,
            gold: read(dir, layer, "fp32.f32", f32::from_le_bytes)?,
        };
        let rows = s.ids.len() / top;
        if rows <= count
            || s.ids.len() != s.prob.len()
            || s.ids.len() != rows * top
            || s.x.len() != s.gold.len()
            || s.x.len() != rows * h
        {
            cc::bail!("bad layer {layer} samples")
        }
        Ok(s)
    }
}
fn differences(x: &[f32], y: &[f32]) -> Result<(f64, f64, usize)> {
    let (mut delta, mut denom, mut peak, mut count) = (0., 0., 0f64, 0);
    if x.len() != y.len() {
        cc::bail!("mismatched output sizes")
    }
    for (&a, &b) in x.iter().zip(y) {
        if !a.is_finite() || !b.is_finite() {
            cc::bail!("non-finite result")
        }
        let err = (a as f64) - (b as f64);
        delta += err * err;
        denom += f64::from(b).powi(2);
        peak = peak.max(err.abs());
        count += usize::from(a.to_bits() != b.to_bits());
    }
    Ok(((delta / denom.max(1e-20)).sqrt(), peak, count))
}

struct Session<'a> {
    db: &'a Checkpoint,
    input: PathBuf,
    output: PathBuf,
    plan: Plan,
    dispatch: Dispatch,
    reduction: Reduction,
    id: Option<Id>,
    barrier: Barrier,
}
impl Session<'_> {
    fn shard(&self, device: usize, part: Partition) -> Result<()> {
        let start = Instant::now();
        let mut log = File::create(self.output.join(format!("rank-{device}.jsonl")))?;
        let gpu = Rank::new(device, part.clone(), self.id)?;
        let shape = part.shape();
        let (h, k) = (shape.hidden, shape.top);
        writeln!(
            log,
            "{}",
            json!({"device":device,"rank_init_ms":start.elapsed().as_secs_f64()*1e3,"experts":part.experts(),"channels":part.channels(),"reduction":format!("{:?}", self.reduction),"dispatch":format!("{:?}",self.dispatch),"weight_bytes":part.packed_bytes()?})
        )?;
        for (&layer, widths) in &self.plan {
            let samples = Samples::open(&self.input, layer, h, k, *widths.iter().max().unwrap())?;
            let start = Instant::now();
            let op = Experts::load(&gpu, self.db, layer)?;
            gpu.synchronize()?;
            let load_ms = start.elapsed().as_secs_f64() * 1e3;
            for &m in widths {
                let mut batch = op.frame_with_reduction(m, self.dispatch, self.reduction)?;
                let a = usize::from(m != 1);
                let xs = &samples.x[h * a..h * (a + m)];
                let prob = &samples.prob[k * a..k * (a + m)];
                let ids = &samples.ids[k * a..k * (a + m)];
                let gold = &samples.gold[h * a..h * (a + m)];
                let mut counts = vec![0usize; shape.experts];
                for &id in ids {
                    counts[id as usize] += 1;
                }
                let local = &counts[part.experts()];
                let jobs: usize = local.iter().map(|x| x.div_ceil(8)).sum();
                // Relocate all selections to exercise a captured graph with different
                // experts and a different number of tasks. No stale route may survive.
                let changed: Vec<_> = ids
                    .iter()
                    .enumerate()
                    .map(|(i, _)| (i % k + shape.experts - k) as i32)
                    .collect();
                let read = |batch: &mut infer_moe::cuda::Frame<'_, '_>,
                            route: &[i32]|
                 -> Result<Vec<f32>> {
                    batch.upload(xs, route, prob)?;
                    batch.run()?;
                    batch.download()
                };
                let original = read(&mut batch, ids)?;
                let other = read(&mut batch, &changed)?;
                batch.capture()?;
                let ob = read(&mut batch, ids)?;
                let ob2 = read(&mut batch, &changed)?;
                let ob3 = read(&mut batch, ids)?;
                for (x, y) in [(&original, &ob), (&other, &ob2), (&original, &ob3)] {
                    if differences(x, y)?.2 != 0 {
                        cc::bail!("graph replay diverged for layer {layer}, m={m}")
                    }
                }
                let (relative_l2, max_abs, _) = differences(&ob3, gold)?;
                if device == 0 {
                    let mut f = File::create(self.output.join(format!("l{layer}-m{m}.f32")))?;
                    let data: Vec<_> = ob3.iter().flat_map(|x| x.to_le_bytes()).collect();
                    f.write_all(&data)?;
                }
                let iterations = (180usize.div_ceil(m)).clamp(5, 80);
                let mut windows = vec![];
                self.barrier.wait();
                for _ in 0..4 {
                    batch.run()?;
                }
                gpu.synchronize()?;
                for _ in 0..5 {
                    self.barrier.wait();
                    let elapsed = gpu.elapsed_us(|| {
                        for _ in 0..iterations {
                            batch.run()?;
                        }
                        Ok(())
                    })?;
                    windows.push(elapsed / iterations as f32);
                }
                writeln!(
                    log,
                    "{}",
                    json!({"layer":layer,"m":m,"rank":device,"load_ms":load_ms,"active":local.iter().sum::<usize>(),
                "selected_experts":local.iter().filter(|n|**n!=0).count(),"grouped_tasks":jobs,"relative_l2":relative_l2,"max_abs":max_abs,
                "graph_checks":3,"iterations":iterations,"us":windows})
                )?;
                if relative_l2 > 0.005 {
                    cc::bail!("large relative error {relative_l2} for layer {layer} m={m}")
                }
            }
            if device == 0 {
                println!(
                    "layer={layer} widths={} loaded_ms={load_ms:.1}",
                    widths.len()
                );
            }
        }
        gpu.synchronize()
    }
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    if args.len() < 6 {
        cc::bail!("usage: moe_replay INPUT_DIR OUT_DIR EP TP direct|grouped|auto|half GGUF...")
    }
    let input = PathBuf::from(&args[0]);
    let plan: Plan =
        serde_json::from_reader(File::open(input.join("plan.json"))?).map_err(cc::Error::wrap)?;
    if plan.is_empty() || plan.values().any(|v| v.is_empty() || v.contains(&0)) {
        cc::bail!("invalid plan")
    }
    let output = PathBuf::from(&args[1]);
    let ep: usize = args[2].parse().map_err(cc::Error::wrap)?;
    let tp: usize = args[3].parse().map_err(cc::Error::wrap)?;
    let dispatch = match args[4].as_str() {
        "direct" => Dispatch::Direct,
        "grouped" => Dispatch::Grouped,
        "auto" | "half" => Dispatch::Auto,
        _ => cc::bail!("bad dispatch"),
    };
    let db = Checkpoint::open(&args[5..])?;
    let shape = db.shape()?;
    let world = ep
        .checked_mul(tp)
        .filter(|&n| n > 0 && n <= 16)
        .ok_or_else(|| cc::Error::Msg("invalid rank count".into()))?;
    let parts: Vec<_> = (0..world)
        .map(|r| shape.partition(ep, tp, r))
        .collect::<Result<_>>()?;
    let id = if world > 1 { Some(Rank::id()?) } else { None };
    fs::create_dir(&output)?;
    let sess = Session {
        db: &db,
        input,
        output,
        plan,
        dispatch,
        reduction: if args[4] == "half" {
            Reduction::ScaledF16
        } else {
            Reduction::F32
        },
        id,
        barrier: Barrier::new(world),
    };
    // This executable owns all ranks. A rank failure must not leave a peer
    // waiting in NCCL or at a host barrier.
    let hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |info| {
        hook(info);
        std::process::abort();
    }));
    thread::scope(|s| {
        let sess = &sess;
        for (device, part) in parts.into_iter().enumerate() {
            s.spawn(move || {
                if let Err(e) = sess.shard(device, part) {
                    eprintln!("rank {device}: {e}");
                    std::process::exit(1);
                }
            });
        }
    });
    Ok(())
}
