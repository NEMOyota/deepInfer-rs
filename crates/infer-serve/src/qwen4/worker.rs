//! GPU ownership is local to one child. Independent slots may overlap on
//! different stages, but a slot never gets a second in-flight submission.
use super::{
    Result,
    wire::{self, Command, Response, Start, Step},
};
use infer_moe::{
    checkpoint::Checkpoint,
    cuda::{
        Rank,
        qwen::{Pipeline, Ticket},
    },
    qwen4::{ChunkCost, LayerSplit},
};
use std::{
    collections::VecDeque,
    io,
    os::{fd::AsFd, unix::net::UnixStream},
    sync::mpsc::{self, Receiver, RecvTimeoutError},
    thread,
    time::Duration,
};

pub fn worker_main() -> Result<()> {
    let mut stream = UnixStream::from(io::stdin().as_fd().try_clone_to_owned()?);
    let Command::Start(init) = wire::recv(&mut stream)? else {
        return Err("missing pipeline config".into());
    };
    let split = LayerSplit::from_counts(&init.layers)?;
    let db = Checkpoint::open(&init.shards)?;
    let full = db.shape()?.partition(1, 1, 0)?;
    let ranks = init
        .devices
        .iter()
        .map(|&gpu| Rank::new(gpu, full.clone(), None))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut model = Pipeline::load_split(
        &db,
        &ranks,
        init.chunk,
        init.slots,
        init.graphs.then_some(init.seed),
        &split,
    )?;
    let graphs = model.graphs();
    let (tx, rx) = mpsc::sync_channel(init.slots + 1);
    let mut input = stream.try_clone()?;
    let reader = thread::Builder::new()
        .name("pipeline-input".into())
        .spawn(move || {
            while let Ok(job) = wire::recv::<Command>(&mut input) {
                let last = matches!(job, Command::Finish);
                if tx.send(job).is_err() || last {
                    break;
                }
            }
        })?;
    wire::send(&mut stream, &Response::Online { graphs })?;
    run(&init, &split, &mut model, &mut stream, rx)?;
    reader.join().map_err(|_| "pipeline input failed")?;
    drop(model);
    for rank in ranks {
        rank.synchronize()?;
    }
    wire::send(&mut stream, &Response::Drained)?;
    Ok(())
}

struct Pending {
    ticket: Ticket,
    job: u64,
    id: u64,
    generation: u64,
    sample: bool,
}

fn run(
    init: &Start,
    split: &LayerSplit,
    model: &mut Pipeline<'_>,
    out: &mut UnixStream,
    input: Receiver<Command>,
) -> Result<()> {
    let mut owners = vec![None; init.slots];
    let policy = init.setup_rows.map(ChunkCost::from_rows).transpose()?;
    let mut queue = VecDeque::<Pending>::new();
    let mut closing = false;
    loop {
        // All stages execute in FIFO order, so poll only the oldest ticket.
        // When all slots are in flight the host can block on its CUDA event.
        let next = if let Some(first) = queue.front() {
            if closing || queue.len() == init.slots || model.ready(first.ticket)? {
                None
            } else {
                match input.recv_timeout(Duration::from_micros(30)) {
                    Ok(x) => Some(x),
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(e) => return Err(e.into()),
                }
            }
        } else if closing {
            return Ok(());
        } else {
            Some(input.recv()?)
        };
        match next {
            Some(Command::Step(Step {
                slot,
                job,
                id,
                generation,
                start,
                tokens,
                sample,
            })) => {
                let owner = owners.get_mut(slot).ok_or("invalid slot")?;
                if start == 0 {
                    if owner.is_some_and(|(_, prev)| generation <= prev) {
                        return Err("slot generation reused".into());
                    }
                    model.reset(slot)?;
                    *owner = Some((id, generation));
                }
                if *owner != Some((id, generation)) || model.position(slot)? != start {
                    return Err("request position or slot owner changed".into());
                }
                let width = match policy {
                    Some(c) if tokens.len() > 1 => c.width(tokens.len(), init.chunk, split)?,
                    _ => init.chunk,
                };
                let ticket = model.submit_chunked(slot, &tokens, width)?;
                queue.push_back(Pending {
                    ticket,
                    job,
                    id,
                    generation,
                    sample,
                });
            }
            Some(Command::Finish) => closing = true,
            Some(Command::Start(_)) => return Err("unexpected reconfiguration".into()),
            None => {
                let Pending {
                    ticket,
                    job,
                    id,
                    generation,
                    sample,
                } = queue.pop_front().unwrap();
                let result = model.wait(ticket)?;
                wire::send(
                    out,
                    &Response::Done {
                        slot: ticket.slot(),
                        job,
                        id,
                        generation,
                        token: sample.then_some(result.id),
                        graph_launches: ticket.graph_launches(),
                        eager: ticket.eager_forwards(),
                    },
                )?;
            }
        }
    }
}
