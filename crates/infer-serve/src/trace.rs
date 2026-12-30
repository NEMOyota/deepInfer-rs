//! Optional, bounded engine event recorder. No tokens, no HTTP access to
//! traces, and no writes on the scheduling thread until shutdown.
use infer_candle::ReplayStats;
use infer_core::{Event, EventKind};
use std::{
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
};

struct Row {
    replica: usize,
    request: u64,
    at: u64,
    kind: &'static str,
    job: u64,
    value: u64,
}

const MAX_ROWS: usize = 1 << 20;

pub(crate) struct StepTrace {
    handle: File,
    rows: Vec<Row>,
    dropped: usize,
}

impl StepTrace {
    pub fn create(path: &Path) -> io::Result<Self> {
        Ok(Self {
            handle: File::create_new(path)?,
            rows: Vec::with_capacity(16 * 1024),
            dropped: 0,
        })
    }

    pub fn record(
        &mut self,
        replica: usize,
        event: Event,
        counters: impl FnOnce() -> (ReplayStats, ReplayStats),
    ) {
        if self.rows.len() == MAX_ROWS {
            self.dropped += 1;
            return;
        }
        let (kind, job, value) = match event.kind {
            EventKind::Received => ("enqueue", 0, 0),
            EventKind::Submitted(job, n) => ("submit", job, n as u64),
            EventKind::Timing { job, observed, .. } => {
                let (start, end) = counters();
                let kind = match (end.launches > start.launches, end.eager > start.eager) {
                    (true, false) => "graph",
                    (false, true) => "eager",
                    _ => "receipt",
                };
                (kind, job, observed)
            }
            EventKind::Output(_) => ("emit", 0, 0),
            EventKind::Finished(_) => ("finish", 0, 0),
        };
        self.rows.push(Row {
            replica,
            request: event.id,
            at: event.tick,
            kind,
            job,
            value,
        });
    }

    pub fn flush(self) -> io::Result<()> {
        let mut file = BufWriter::new(self.handle);
        writeln!(file, "replica,request,at_us,event,job,tokens_or_elapsed_us")?;
        for Row {
            replica,
            request,
            at,
            kind,
            job,
            value,
        } in self.rows
        {
            writeln!(file, "{replica},{request},{at},{kind},{job},{value}")?;
        }
        file.flush()?;
        if self.dropped > 0 {
            return Err(io::Error::other(format!(
                "partial engine trace, dropped {} events",
                self.dropped
            )));
        }
        Ok(())
    }
}
