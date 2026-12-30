//! Multi-process NCCL probe for the same row-reduction sizes as dense TP.
//! One communicator per invocation. Vary NCCL settings outside the program.
use candle_core::Device;
use cudarc::{
    driver::sys::CUevent_flags,
    nccl::{Comm, Id, ReduceOp, result::NcclStatus},
};
use half::f16;
use std::{
    env,
    error::Error,
    fs::{self, File},
    io::{self, Write},
    path::Path,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};

type AnyResult = Result<(), Box<dyn Error>>;

fn run_rank(rank: usize, world: usize, width: usize, output: &Path) -> AnyResult {
    let raw: Vec<std::ffi::c_char> = serde_json::from_reader(io::stdin().lock())?;
    let id = Id::uninit(raw.try_into().map_err(|_| "invalid communicator id")?);
    let device = Device::new_cuda(rank)?;
    let stream = device.as_cuda_device()?.cuda_stream();
    stream.context().bind_to_thread()?;
    let comm = Comm::from_rank(stream.clone(), rank, world, id)
        .map_err(|e| format!("rank {rank} init: {:?}", e.0))?;
    let mut log = File::create_new(output.join(format!("rank-{rank}.csv")))?;
    writeln!(log, "rank,world,rows,width,bytes,round,calls,us_call")?;
    for rows in [1, 4, 8, 16, 32, 64, 128, 256, 512, 1024] {
        let size = rows * width;
        let input = vec![f16::from_f32((rank + 1) as f32); size];
        let mut buf = stream.clone_htod(&input)?;
        let reduce = |buf: &mut cudarc::driver::CudaSlice<f16>| -> AnyResult {
            let code = comm
                .all_reduce_in_place(buf, &ReduceOp::Sum)
                .map_err(|e| format!("rank {rank} sum: {:?}", e.0))?;
            if code != NcclStatus::Success {
                return Err("expected a blocking communicator".into());
            }
            Ok(())
        };
        // Check the full buffer before timing, then use a stable fixed point
        // for repeated in-place reductions to avoid overflowing FP16.
        reduce(&mut buf)?;
        let expected = f16::from_f32((world * (world + 1) / 2) as f32);
        if stream.clone_dtoh(&buf)?.iter().any(|&x| x != expected) {
            return Err(format!("rank {rank}, incorrect reduction at {rows}x{width}").into());
        }
        stream.memcpy_htod(&vec![f16::ZERO; size], &mut buf)?;
        const CALLS: usize = 64;
        let flags = Some(CUevent_flags::CU_EVENT_DEFAULT);
        for round in 0..=5 {
            // All workers queue the same number of calls before each event.
            for _ in 0..8 {
                reduce(&mut buf)?;
            }
            let start = stream.record_event(flags)?;
            for _ in 0..CALLS {
                reduce(&mut buf)?;
            }
            let stop = stream.record_event(flags)?;
            let us = start.elapsed_ms(&stop)? * 1000. / CALLS as f32;
            if !us.is_finite() || us <= 0. {
                return Err("invalid CUDA event time".into());
            }
            writeln!(
                log,
                "{rank},{world},{rows},{width},{},{round},{CALLS},{us:.5}",
                size * 2
            )?;
        }
        if stream.clone_dtoh(&buf)?.iter().any(|&x| x != f16::ZERO) {
            return Err("invalid reduction after warmup".into());
        }
    }
    Ok(())
}

#[derive(Default)]
struct Workers(Vec<Child>);

impl Drop for Workers {
    fn drop(&mut self) {
        for c in &mut self.0 {
            let _ = c.kill();
        }
        for c in &mut self.0 {
            let _ = c.wait();
        }
    }
}
fn main() -> AnyResult {
    let args = env::args().skip(1).collect::<Vec<_>>();
    if !(3..=4).contains(&args.len()) {
        return Err("usage: collective_bench WORLD HIDDEN NEW_DIR".into());
    }
    let world = args[0].parse()?;
    let width = args[1].parse()?;
    let dir = Path::new(&args[2]);
    if !(2..=16).contains(&world) || !(1..=32768).contains(&width) {
        return Err("invalid group or hidden size".into());
    }
    if let Some(text) = args.get(3) {
        let rank: usize = text.parse()?;
        if rank >= world {
            return Err("invalid local rank".into());
        }
        return run_rank(rank, world, width, dir);
    }
    fs::create_dir(dir)?;
    let id = Id::new().map_err(|e| format!("bootstrap: {:?}", e.0))?;
    let mut workers = Workers::default();
    for rank in 0..world {
        let child = Command::new(env::current_exe()?)
            .args(&args)
            .arg(rank.to_string())
            .stdin(Stdio::piped())
            .spawn()?;
        workers.0.push(child);
        let pipe = workers
            .0
            .last_mut()
            .unwrap()
            .stdin
            .take()
            .ok_or("missing control pipe")?;
        serde_json::to_writer(pipe, id.internal().as_slice())?;
    }
    let start = Instant::now();
    loop {
        let mut done = 0;
        for (r, worker) in workers.0.iter_mut().enumerate() {
            if let Some(status) = worker.try_wait()? {
                if !status.success() {
                    return Err(format!("rank {r}: {status}").into());
                }
                done += 1;
            }
        }
        if done == world {
            break;
        }
        if start.elapsed() > Duration::from_secs(120) {
            return Err("collective timeout".into());
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    Ok(())
}
