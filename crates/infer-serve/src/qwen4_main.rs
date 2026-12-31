//! Local HTTP server. Only the child processes own CUDA contexts.
use infer_serve::qwen4::{self, Settings};
use std::{env, fs, net::Ipv4Addr, time::Instant};
use tokio::net::TcpListener;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error + Send + Sync>>;

async fn shutdown() {
    use tokio::signal::{
        ctrl_c,
        unix::{SignalKind, signal},
    };
    let mut term = signal(SignalKind::terminate()).expect("register SIGTERM");
    tokio::select! {_=ctrl_c()=>{},_=term.recv()=>{}}
}

fn main() -> Result<()> {
    let mut args = env::args_os().skip(1);
    let path = args.next().ok_or("usage: infer-serve-qwen4 CONFIG.json")?;
    if args.next().is_some() {
        return Err("expected one config file".into());
    }
    if path == "--pipeline-worker" {
        return qwen4::worker_main();
    }
    let config: Settings = serde_json::from_slice(&fs::read(path)?)?;
    tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()?
        .block_on(async {
            let start = Instant::now();
            let listener =
                TcpListener::bind((Ipv4Addr::LOCALHOST, config.port.unwrap_or(8080))).await?;
            let (app, owner) = config.start()?;
            eprintln!(
                "ready http://{} {} load_ms={}",
                listener.local_addr()?,
                config.model,
                start.elapsed().as_millis()
            );
            let done = axum::serve(listener, app)
                .with_graceful_shutdown(shutdown())
                .await;
            owner.shutdown()?;
            done?;
            Ok(())
        })
}
