//! Private socketpair, one writer per direction. Never bind a network listener.
use crate::{Kernels, ReplayStats};
use serde::{Deserialize, Serialize};
use std::{
    ffi::c_char,
    io::{self, ErrorKind, Read},
    path::PathBuf,
};

const MAX_FRAME: usize = 64 << 20;

#[derive(Serialize, Deserialize)]
pub(super) struct Init {
    pub device: usize,
    pub rank: usize,
    pub world: usize,
    pub id: Vec<c_char>,
    pub parent: u32,
    pub dir: PathBuf,
    pub pages: usize,
    pub page_size: usize,
    pub kernels: Kernels,
    pub projection: crate::Projection,
    pub reduction: super::Reduction,
    pub graphs: Vec<usize>,
    pub collect_logits: bool,
}

#[derive(Serialize, Deserialize, Debug)]
pub(super) enum Response {
    Ready {
        eos: Option<u32>,
        vocab: usize,
    },
    Done {
        job: u64,
        samples: Vec<u32>,
        replay: ReplayStats,
        logit_rows: usize,
    },
    Error(String),
}

pub(super) fn encode<T: Serialize>(msg: &T) -> io::Result<Vec<u8>> {
    let mut frame = vec![0; 4];
    serde_json::to_writer(&mut frame, msg)?;
    let n = frame.len() - 4;
    if n > MAX_FRAME {
        return Err(io::Error::new(
            ErrorKind::InvalidInput,
            "IPC message too large",
        ));
    }
    frame[..4].copy_from_slice(&(n as u32).to_le_bytes());
    Ok(frame)
}

pub(super) fn read_frame<T: serde::de::DeserializeOwned>(
    stream: &mut impl Read,
) -> io::Result<Option<T>> {
    let mut len = [0; 4];
    stream.read_exact(&mut len)?;
    let n = u32::from_le_bytes(len) as usize;
    if n == 0 {
        return Ok(None);
    }
    if n > MAX_FRAME {
        return Err(io::Error::new(
            ErrorKind::InvalidData,
            "invalid IPC frame length",
        ));
    }
    let mut data = vec![0; n];
    stream.read_exact(&mut data)?;
    Ok(Some(serde_json::from_slice(&data)?))
}

pub(super) fn logit_bytes(rows: usize, vocab: usize) -> io::Result<usize> {
    rows.checked_mul(vocab)
        .and_then(|n| n.checked_mul(4))
        .filter(|n| *n <= MAX_FRAME)
        .ok_or_else(|| io::Error::new(ErrorKind::InvalidInput, "oversized logit snapshot"))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn rejects_oversized_or_truncated_payloads() {
        assert!(read_frame::<Response>(&mut &u32::MAX.to_le_bytes()[..]).is_err());
        assert!(read_frame::<Response>(&mut &[4, 0, 0, 0, 1][..]).is_err());
        assert!(
            read_frame::<Response>(&mut &[0, 0, 0, 0][..])
                .unwrap()
                .is_none()
        );
        assert!(logit_bytes(usize::MAX, 2).is_err());
        let msg = Response::Done {
            job: 3,
            samples: vec![17],
            replay: ReplayStats::default(),
            logit_rows: 0,
        };
        assert!(matches!(
            read_frame::<Response>(&mut &encode(&msg).unwrap()[..]).unwrap(),
            Some(Response::Done { job: 3, .. })
        ));
    }
}
