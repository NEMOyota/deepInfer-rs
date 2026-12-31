use std::{env, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=native/qwen");
    println!("cargo:rerun-if-changed=native/routed.cu");
    for key in ["CUDA_HOME", "CUDA_COMPUTE_CAP"] {
        println!("cargo:rerun-if-env-changed={key}");
    }
    if env::var_os("CARGO_FEATURE_CUDA").is_none() {
        return;
    }
    let root = PathBuf::from(env::var_os("CUDA_HOME").expect("set CUDA_HOME"));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let arch = env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| "80".into());
    assert!(
        arch.parse::<u32>().is_ok_and(|v| v >= 80),
        "Q6_K kernels require SM80 or newer"
    );
    assert!(
        Command::new(root.join("bin/nvcc"))
            .args(["--lib", "-O3", "-std=c++17", "-Xcompiler=-fPIC"])
            .arg(format!(
                "-gencode=arch=compute_{arch},code=[sm_{arch},compute_{arch}]"
            ))
            .args([
                "native/routed.cu",
                "native/qwen/recurrent.cu",
                "native/qwen/attention.cu",
                "native/qwen/streams.cu",
                "native/qwen/lookup.cu",
                "native/qwen/blas.cu",
                "native/qwen/greedy.cu",
                "-o"
            ])
            .arg(out.join("librouted.a"))
            .status()
            .expect("start nvcc")
            .success(),
        "CUDA compilation failed"
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    for path in ["lib64", "lib", "targets/x86_64-linux/lib"] {
        println!(
            "cargo:rustc-link-search=native={}",
            root.join(path).display()
        );
    }
    println!("cargo:rustc-link-lib=static=routed");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
