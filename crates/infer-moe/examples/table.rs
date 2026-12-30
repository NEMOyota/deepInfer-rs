//! Supply one or more GGUF shards. Read space-separated token IDs on stdin.
use candle_core::Result;
use infer_moe::{
    checkpoint::Checkpoint,
    qwen4::{History, INPUT_BYTES, TextLayout},
};
use std::io::{Read, Write};
fn main() -> Result<()> {
    let db = Checkpoint::open(&std::env::args_os().skip(1).collect::<Vec<_>>())?;
    let model = TextLayout::open(&db)?;
    let mut text = String::new();
    std::io::stdin().read_to_string(&mut text)?;
    let ids: Vec<_> = text
        .split_whitespace()
        .map(|i| i.parse::<u32>().map_err(candle_core::Error::wrap))
        .collect::<Result<_>>()?;
    let mut out = vec![0; ids.len() * INPUT_BYTES];
    let end = model.lookup(History::default(), &ids, &mut out)?;
    for n in [1, 7, 53] {
        let mut reference = vec![0; out.len()];
        let mut step = History::default();
        for (tokens, rows) in ids.chunks(n).zip(reference.chunks_mut(n * INPUT_BYTES)) {
            step = model.lookup(step, tokens, rows)?;
        }
        assert_eq!(end, step);
        assert!(reference == out);
    }
    std::io::stdout().write_all(&out)?;
    Ok(())
}
