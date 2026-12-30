use super::wire::{self, Init, Response};
use crate::{Attention, CandleBackend, shard::Parallel};
use candle_core::Device;
use infer_core::{Backend, BatchPlan, SubmitOutcome};
use std::{
    error::Error,
    io::Write,
    os::{fd::AsFd, unix::net::UnixStream},
};

fn run(socket: &mut UnixStream) -> Result<(), Box<dyn Error>> {
    let init = wire::read_frame::<Init>(socket)?.ok_or("missing rank configuration")?;
    #[cfg(target_os = "linux")]
    {
        // SAFETY: PR_SET_PDEATHSIG accepts a single signal number. Check the
        // parent after installing it to cover death during worker startup.
        if unsafe { libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        if unsafe { libc::getppid() } as u32 != init.parent {
            return Err("parent disappeared before startup".into());
        }
    }
    if init.rank >= init.world {
        return Err("invalid rank".into());
    }
    let device = Device::new_cuda(init.device)?;
    let comm = if init.world > 1 {
        let id = init.id.try_into().map_err(|_| "invalid NCCL ID")?;
        let stream = device.as_cuda_device()?.cuda_stream();
        stream.context().bind_to_thread()?;
        Some(
            cudarc::nccl::Comm::from_rank(
                stream,
                init.rank,
                init.world,
                cudarc::nccl::Id::uninit(id),
            )
            .map_err(|e| format!("NCCL init failed: {:?}", e.0))?,
        )
    } else {
        None
    };
    let mut backend = CandleBackend::load_rank(
        &init.dir,
        device,
        Attention::FlashInfer,
        init.pages,
        init.page_size,
        init.kernels,
        Parallel {
            comm,
            projection: init.projection,
            reduction: init.reduction,
            collect_logits: init.collect_logits,
        },
    )?;
    if !init.graphs.is_empty() {
        backend = backend.with_decode_graphs(&init.graphs)?;
    }
    let vocab = backend.model.config.vocab_size;
    backend.model.device.synchronize()?;
    socket.write_all(&wire::encode(&Response::Ready {
        eos: backend.eos(),
        vocab,
    })?)?;
    while let Some(plan) = wire::read_frame::<BatchPlan>(socket)? {
        let status = backend.submit(&plan, 0);
        if !matches!(status, SubmitOutcome::Accepted) {
            return Err(format!(
                "rank {} rejected {}: {status:?} {:?}",
                init.rank,
                plan.job,
                backend.fence_error()
            )
            .into());
        }
        let done = backend.poll(0).pop().ok_or("missing rank completion")?;
        let result = done.result?;
        if done.job != plan.job
            || result.len() != plan.items.len()
            || result
                .iter()
                .zip(&plan.items)
                .any(|(r, i)| r.id != i.id || r.token.is_some() != i.sample)
        {
            return Err("malformed rank result".into());
        }
        let samples: Vec<_> = result.into_iter().filter_map(|r| r.token).collect();
        let logit_rows = if init.collect_logits && init.rank == 0 {
            samples.len()
        } else {
            0
        };
        let bytes = wire::logit_bytes(logit_rows, vocab)?;
        let mut reply = wire::encode(&Response::Done {
            job: plan.job,
            samples,
            replay: backend.replay_stats(),
            logit_rows,
        })?;
        if logit_rows > 0 {
            let logits = backend.last_logits().ok_or("missing rank logits")?;
            if logits.dims() != [logit_rows, vocab] {
                return Err("unexpected logits shape".into());
            }
            reply.reserve(bytes);
            for value in logits.flatten_all()?.to_vec1::<f32>()? {
                reply.extend_from_slice(&value.to_le_bytes());
            }
        }
        socket.write_all(&reply)?;
    }
    Ok(())
}

/// Entrypoint for the child binary. File descriptor zero is a private Unix
/// socketpair. NCCL or driver log messages on stdout cannot corrupt replies.
#[doc(hidden)]
pub fn rank_main() -> Result<(), Box<dyn Error>> {
    let mut socket = UnixStream::from(std::io::stdin().as_fd().try_clone_to_owned()?);
    if let Err(e) = run(&mut socket) {
        let _ = socket.write_all(&wire::encode(&Response::Error(e.to_string()))?);
        return Err(e);
    }
    Ok(())
}
