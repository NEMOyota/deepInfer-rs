use candle_core::Result;
use infer_moe::checkpoint::{Checkpoint, Projection};
fn main() -> Result<()> {
    let files: Vec<_> = std::env::args_os().skip(1).collect();
    let db = Checkpoint::open(&files)?;
    let shape = db.shape()?;
    let layers = db.layers()?;
    println!("{shape:?} layers={layers}");
    for (ep, tp) in [(1, 1), (2, 1), (1, 2), (4, 1), (2, 2), (1, 4)] {
        let p = shape.partition(ep, tp, ep * tp - 1)?;
        let bytes = p.packed_bytes()?;
        let v = db.experts(layers - 1, Projection::Down, &p)?;
        println!(
            "ep={ep} tp={tp} last_rank={:?}:{:?} loaded_down={} resident_per_rank={}",
            p.experts(),
            p.channels(),
            v.len(),
            bytes * layers
        );
    }
    Ok(())
}
