//! Bounded, length-prefixed frames on a private socket pair. Model tensors
//! and recurrent state never leave the worker.
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{
    io::{self, Read, Write},
    path::PathBuf,
};

const MAX_FRAME: usize = 128 * 1024;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Start {
    pub shards: Vec<PathBuf>,
    pub devices: Vec<usize>,
    pub layers: Vec<usize>,
    pub slots: usize,
    pub chunk: usize,
    pub graphs: bool,
    pub seed: u32,
    pub setup_rows: Option<usize>,
}

#[derive(Debug, Serialize, Deserialize)]
pub enum Command {
    Start(Start),
    Step(Step),
    Finish,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Step {
    pub slot: usize,
    pub job: u64,
    pub id: u64,
    pub generation: u64,
    pub start: usize,
    pub tokens: Vec<u32>,
    pub sample: bool,
}

#[derive(Debug, Serialize, Deserialize)]
pub enum Response {
    Online {
        graphs: usize,
    },
    Done {
        slot: usize,
        job: u64,
        id: u64,
        generation: u64,
        token: Option<u32>,
        graph_launches: u64,
        eager: u64,
    },
    Drained,
}

pub fn send<T: Serialize>(stream: &mut impl Write, value: &T) -> io::Result<()> {
    let mut frame = vec![0; 4];
    serde_json::to_writer(&mut frame, value)?;
    let bytes = frame.len() - 4;
    if bytes > MAX_FRAME {
        return Err(io::Error::other("pipeline frame exceeds limit"));
    }
    frame[..4].copy_from_slice(&(bytes as u32).to_le_bytes());
    stream.write_all(&frame)
}

pub fn recv<T: DeserializeOwned>(stream: &mut impl Read) -> io::Result<T> {
    let mut header = [0; 4];
    stream.read_exact(&mut header)?;
    let n = u32::from_le_bytes(header) as usize;
    if !(1..=MAX_FRAME).contains(&n) {
        return Err(io::Error::other("invalid frame length"));
    }
    let mut buf = vec![0; n];
    stream.read_exact(&mut buf)?;
    Ok(serde_json::from_slice(&buf)?)
}
