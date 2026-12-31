//! Accept one JSON string per line and emit the literal and chat token IDs.
use candle_core::{Error, Result};
use infer_moe::{checkpoint::Checkpoint, tokenizer::TextCodec};
use std::{
    env,
    io::{self, BufRead, Write},
};
fn main() -> Result<()> {
    let db = Checkpoint::open(&env::args().skip(1).collect::<Vec<_>>())?;
    let codec = TextCodec::from_gguf(&db)?;
    let mut output = io::BufWriter::new(io::stdout().lock());
    for row in io::stdin().lock().lines() {
        let text: String = serde_json::from_str(&row?).map_err(Error::wrap)?;
        let ids = codec.encode(&text)?;
        let chat = codec.user_turn(&text)?;
        writeln!(
            output,
            "{}",
            serde_json::json!({"tokens":ids,"turn":chat,"roundtrip":codec.decode(&ids)?})
        )?;
    }
    output.flush()?;
    Ok(())
}
