//! Compare physical replicas and layer partitions on fixed-history requests.
//! Each worker loads one model replica and dispatches independently. A common
//! timer starts only after every replica has prepared the window in host RAM.
use candle_core::{Error, Result};
use infer_moe::{
    checkpoint::Checkpoint,
    cuda::{Rank, qwen::Pipeline},
    qwen4::{LayerSplit, MAX_CHUNK, MAX_CONTEXT},
};
use serde_json::json;
use std::{collections::VecDeque, env, fs, sync::mpsc, thread, time::Instant};

#[derive(Debug)]
struct Case {
    label: String,
    c: usize,
    p: usize,
    o: usize,
    n: usize,
    width: usize,
}
fn number(s: &str) -> Result<usize> {
    s.parse().map_err(Error::wrap)
}
impl Case {
    fn parse(line: &str, slots: usize, copies: usize) -> Result<Self> {
        let fields: Vec<_> = line.split_whitespace().collect();
        let (label, c, p, o, n, width) = match *fields.as_slice() {
            [label, c, p, o, n] => (label, c, p, o, n, 1),
            [label, c, p, o, n, width] => (label, c, p, o, n, number(width)?),
            _ => candle_core::bail!("expected LABEL C PROMPT OUTPUT COUNT [DECODE_GROUP]"),
        };
        let (c, p, o, n) = (number(c)?, number(p)?, number(o)?, number(n)?);
        if !(1..=slots).contains(&c)
            || n < c
            || width == 0
            || width > 32
            || (width > 1
                && (!c.is_multiple_of(width * copies) || !n.is_multiple_of(width * copies)))
            || n > 4096
            || !(1..=MAX_CONTEXT).contains(&p)
            || !(1..=MAX_CONTEXT + 1 - p).contains(&o)
            || (c > 1 && (!c.is_multiple_of(copies) || !n.is_multiple_of(copies)))
        {
            candle_core::bail!("invalid window geometry")
        }
        Ok(Self {
            label: label.into(),
            c,
            p,
            o,
            n,
            width,
        })
    }
    fn select(&self, replica: usize, dp: usize, window: usize) -> (usize, Vec<usize>) {
        if self.c == 1 {
            if window % dp == replica {
                (1, (0..self.n).collect())
            } else {
                (0, vec![])
            }
        } else {
            (self.c / dp, (replica..self.n).step_by(dp).collect())
        }
    }
}
struct Plan {
    split: LayerSplit,
    pp: usize,
    dp: usize,
    slots: usize,
    chunk: usize,
    ids: Vec<u32>,
    paths: Vec<String>,
    cases: Vec<Case>,
}
impl Plan {
    fn parse(args: &[String]) -> Result<Self> {
        if args.len() < 6 {
            candle_core::bail!(
                "qwen4_lanes GPUS TOTAL_SLOTS CHUNK INPUT_IDS PLAN [--replicas N] [--layers L1,L2,...] GGUF..."
            )
        }
        let count = number(&args[0])?;
        let slots = number(&args[1])?;
        let chunk = number(&args[2])?;
        let (dp, idx) = if args[5] == "--replicas" && args.len() > 7 {
            (number(&args[6])?, 7)
        } else {
            (1, 5)
        };
        let ids = fs::read_to_string(&args[3])?
            .lines()
            .next()
            .unwrap_or_default()
            .split_whitespace()
            .map(|s| s.parse::<u32>().map_err(Error::wrap))
            .collect::<Result<Vec<_>>>()?;
        let source = fs::read_to_string(&args[4])?;
        if source.trim().is_empty()
            || ids.is_empty()
            || !(2..=4).contains(&count)
            || dp == 0
            || !count.is_multiple_of(dp)
            || count / dp < 2
            || !(1..=MAX_CHUNK).contains(&chunk)
            || !slots.is_multiple_of(dp)
            || !(1..=32).contains(&(slots / dp))
        {
            candle_core::bail!("invalid replay geometry")
        }
        let (split, idx) = if args.get(idx).is_some_and(|s| s == "--layers") && args.len() > idx + 2
        {
            (args[idx + 1].parse::<LayerSplit>()?, idx + 2)
        } else {
            (LayerSplit::even(count / dp)?, idx)
        };
        if split.stages().len() != count / dp {
            candle_core::bail!("layer counts must match GPUs per replica")
        }
        let cases: Vec<Case> = source
            .lines()
            .map(|v| Case::parse(v, slots, dp))
            .collect::<Result<_>>()?;
        if cases.iter().any(|x| x.width > chunk) {
            candle_core::bail!("group size exceeds scratch geometry")
        }
        Ok(Self {
            split,
            pp: count / dp,
            dp,
            slots,
            chunk,
            ids,
            paths: args[idx..].to_vec(),
            cases,
        })
    }
}
struct Row {
    j: usize,
    slot: usize,
    input: Vec<u32>,
    admitted: u128,
    done: Vec<u128>,
    choices: Vec<(u32, f32)>,
}
struct Window {
    rows: Vec<Row>,
    elapsed: u128,
    decode_graphs: u64,
}
impl Window {
    fn new(plan: &Plan, req: &Case, items: Vec<usize>) -> Self {
        let rows = items
            .into_iter()
            .map(|j| Row {
                j,
                slot: 0,
                input: (0..req.p + req.o - 1)
                    .map(|k| plan.ids[(k + j * 137) % plan.ids.len()])
                    .collect(),
                admitted: 0,
                done: Vec::with_capacity(req.o),
                choices: Vec::with_capacity(req.o),
            })
            .collect();
        Self {
            rows,
            elapsed: 0,
            decode_graphs: 0,
        }
    }
    fn run(&mut self, model: &mut Pipeline<'_>, req: &Case, c: usize, t: Instant) -> Result<()> {
        if c == 0 {
            return Ok(());
        }
        let mut pending = VecDeque::with_capacity(c);
        let mut next = c;
        for (j, row) in self.rows.iter_mut().take(c).enumerate() {
            row.slot = j;
            model.reset(j)?;
            pending.push_back((model.submit(j, &row.input[..req.p])?, j));
        }
        // Cohorts are only for offline fixed-length tests. All requests in
        // a cohort reach the same step. No timer or padding fills a group.
        let mut inputs = Vec::with_capacity(req.width);
        let mut batch = Vec::with_capacity(req.width);
        while !pending.is_empty() {
            inputs.clear();
            batch.clear();
            for _ in 0..req.width {
                let (ticket, j) = pending.pop_front().unwrap();
                let slot = ticket.slot();
                let token = model.wait(ticket)?;
                let now = t.elapsed().as_nanos();
                let row = &mut self.rows[j];
                row.choices.push((token.id, token.logit));
                row.done.push(now);
                if row.done.len() < req.o {
                    let k = req.p + row.done.len() - 1;
                    inputs.push((slot, row.input[k]));
                    batch.push(j);
                } else if let Some(incoming) = self.rows.get_mut(next) {
                    incoming.admitted = now;
                    incoming.slot = slot;
                    model.reset(slot)?;
                    pending.push_back((model.submit(slot, &incoming.input[..req.p])?, next));
                    next += 1;
                }
            }
            if inputs.is_empty() {
                continue;
            }
            assert_eq!(inputs.len(), req.width);
            if req.width == 1 {
                let (slot, id) = inputs[0];
                let t = model.submit(slot, &[id])?;
                self.decode_graphs += t.graph_launches();
                pending.push_back((t, batch[0]));
            } else {
                for (t, &j) in model.submit_decode_group(&inputs)?.into_iter().zip(&batch) {
                    self.decode_graphs += t.graph_launches();
                    pending.push_back((t, j));
                }
            }
        }
        self.elapsed = t.elapsed().as_nanos();
        Ok(())
    }
}
enum Signal {
    Loaded(usize, usize),
    Prepared,
    Measured(Window),
}
type Reply = Result<Signal>;
type Replica = (mpsc::Sender<Instant>, mpsc::Receiver<Reply>);
fn stopped<T>(_: T) -> Error {
    Error::Msg("replica channel closed".into())
}
fn worker(
    plan: &Plan,
    r: usize,
    start: mpsc::Receiver<Instant>,
    tx: &mpsc::Sender<Reply>,
) -> Result<()> {
    let db = Checkpoint::open(&plan.paths)?;
    let part = db.shape()?.partition(1, 1, 0)?;
    let ranks = (0..plan.pp)
        .map(|i| Rank::new(r * plan.pp + i, part.clone(), None))
        .collect::<Result<Vec<_>>>()?;
    let mut model = Pipeline::load_split(
        &db,
        &ranks,
        plan.chunk,
        plan.slots / plan.dp,
        Some(plan.ids[0]),
        &plan.split,
    )?;
    let mut widths = plan
        .cases
        .iter()
        .map(|r| r.width)
        .filter(|&n| n > 1)
        .collect::<Vec<_>>();
    widths.sort_unstable();
    widths.dedup();
    if let Some(&max) = widths.last() {
        model.enable_decode_groups(max, &widths, plan.ids[0])?;
    }
    tx.send(Ok(Signal::Loaded(model.graphs(), model.group_graphs())))
        .map_err(stopped)?;
    for (i, req) in plan.cases.iter().enumerate() {
        let (active, items) = req.select(r, plan.dp, i);
        let mut window = Window::new(plan, req, items);
        tx.send(Ok(Signal::Prepared)).map_err(stopped)?;
        let t = start.recv().map_err(stopped)?;
        window.run(&mut model, req, active, t)?;
        tx.send(Ok(Signal::Measured(window))).map_err(stopped)?;
    }
    // Keep the allocation alive until the coordinator has received every
    // final reply. A replica with no requests can otherwise tear down its
    // CUDA context while the other is still measuring the first token.
    if start.recv().is_ok() {
        candle_core::bail!("more windows than planned")
    }
    Ok(())
}

fn measure(plan: &Plan, workers: Vec<Replica>, init: Instant) -> Result<()> {
    let mut graphs = 0;
    let mut groups = 0;
    for (_, rx) in &workers {
        let Signal::Loaded(n, g) = rx.recv().map_err(stopped)?? else {
            candle_core::bail!("missing startup receipt")
        };
        graphs += n;
        groups += g;
    }
    println!(
        "{}",
        json!({"layers":plan.split.stages().iter().map(|s|s.len()).collect::<Vec<_>>(),"gpus":plan.dp*plan.pp,"dp":plan.dp,"pp":plan.pp,"slots":plan.slots,"graphs":graphs,"group_graphs":groups,"chunk":plan.chunk,"load_ms":init.elapsed().as_secs_f64()*1000.})
    );
    let per = plan.slots / plan.dp;
    for (i, c) in plan.cases.iter().enumerate() {
        for (_, rx) in &workers {
            let Signal::Prepared = rx.recv().map_err(stopped)?? else {
                candle_core::bail!("missing ready receipt")
            };
        }
        let begin = Instant::now();
        for (tx, _) in &workers {
            tx.send(begin).map_err(stopped)?;
        }
        let mut elapsed = 0;
        let mut decode_graphs = 0;
        let mut duration = vec![];
        let mut rows = Vec::with_capacity(c.n);
        for (r, (_, rx)) in workers.iter().enumerate() {
            let Signal::Measured(mut w) = rx.recv().map_err(stopped)?? else {
                candle_core::bail!("missing completion")
            };
            elapsed = elapsed.max(w.elapsed);
            decode_graphs += w.decode_graphs;
            duration.push(w.elapsed);
            for row in &mut w.rows {
                row.slot += r * per;
            }
            rows.extend(w.rows);
        }
        rows.sort_by_key(|v| v.j);
        if rows.len() != c.n
            || rows
                .iter()
                .enumerate()
                .any(|(j, r)| r.j != j || r.done.len() != c.o)
        {
            candle_core::bail!("incomplete window")
        }
        if decode_graphs as usize != c.n / c.width * (c.o - 1) * plan.pp {
            candle_core::bail!("decode replay count disagrees with submitted groups")
        }
        let tokens = c.n * c.o;
        println!(
            "{}",
            json!({"window":i,"label":c.label,"n":c.n,"c":c.c,"prompt":c.p,"output":c.o,"ns":elapsed,
            "width":c.width,"decode_graphs":decode_graphs,"replica_ns":duration,"tokens":tokens,"tok_s":tokens as f64*1e9/elapsed as f64})
        );
        for v in rows {
            println!(
                "{}",
                json!({"window":i,"j":v.j,"slot":v.slot,"replica":v.slot/per,"admitted_ns":v.admitted,"done_ns":v.done,"choices":v.choices})
            );
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let config = Plan::parse(&env::args().skip(1).collect::<Vec<_>>())?;
    let plan = &config;
    let init = Instant::now();
    thread::scope(|scope| {
        let workers = (0..plan.dp)
            .map(|r| {
                let (tx, start) = mpsc::channel();
                let (reply, rx) = mpsc::channel();
                scope.spawn(move || {
                    if let Err(e) = worker(plan, r, start, &reply) {
                        let _ = reply.send(Err(e));
                    }
                });
                (tx, rx)
            })
            .collect();
        measure(plan, workers, init)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn split_traffic_without_duplicating_prompts() -> Result<()> {
        let c = Case::parse("test 4 128 48 10", 8, 2)?;
        assert_eq!(c.select(0, 2, 0), (2, vec![0, 2, 4, 6, 8]));
        assert_eq!(c.select(1, 2, 0), (2, vec![1, 3, 5, 7, 9]));
        let one = Case::parse("test 1 128 48 2", 8, 2)?;
        assert_eq!(one.select(0, 2, 1), (0, vec![]));
        assert_eq!(one.select(1, 2, 1), (1, vec![0, 1]));
        assert!(Case::parse("x 3 1 8 9", 8, 2).is_err());
        assert!(Case::parse("x 4 2048 2 4", 8, 2).is_err());
        assert_eq!(Case::parse("x 8 128 2 16 4", 8, 2)?.width, 4);
        for line in [
            "x 1 128 2 4 2",
            "x 8 128 4 8 8",
            "x 8 128 4 12 4",
            "x 8 64 4 8 0",
        ] {
            assert!(Case::parse(line, 8, 2).is_err());
        }
        Ok(())
    }
}
