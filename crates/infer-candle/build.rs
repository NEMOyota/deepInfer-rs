use std::{env, path::PathBuf, process::Command};
fn main() {
    println!("cargo:rerun-if-changed=native/paged.cu");
    println!("cargo:rerun-if-changed=native/packed.cu");
    println!("cargo:rerun-if-changed=native/q8.cu");
    for key in ["FLASHINFER_ROOT", "CUDA_HOME", "CUDA_COMPUTE_CAP"] {
        println!("cargo:rerun-if-env-changed={key}")
    }
    if env::var_os("CARGO_FEATURE_FLASHINFER").is_none() {
        return;
    }
    let root = PathBuf::from(
        env::var_os("FLASHINFER_ROOT")
            .expect("set FLASHINFER_ROOT to the FlashInfer v0.2.5 checkout"),
    );
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").expect("set CUDA_HOME to the CUDA toolkit"));
    let arch = env::var("CUDA_COMPUTE_CAP").unwrap_or_else(|_| "80".into());
    assert!(
        arch.parse::<u32>().is_ok_and(|sm| sm >= 80),
        "FlashInfer requires SM80 or newer"
    );
    println!("cargo:rustc-env=INFER_FLASH_MIN_SM={arch}");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let lib = out.join("libinfer_paged.a");
    println!(
        "cargo:rerun-if-changed={}",
        root.join("include/flashinfer").display()
    );
    assert!(
        Command::new(cuda.join("bin/nvcc"))
            .args([
                "--lib",
                "-std=c++17",
                "-O2",
                "--expt-relaxed-constexpr",
                "-Xcompiler=-fPIC"
            ])
            .arg(format!(
                "-gencode=arch=compute_{arch},code=[sm_{arch},compute_{arch}]"
            ))
            .arg("-I")
            .arg(root.join("include"))
            .arg("-I")
            .arg(root.join("3rdparty/cutlass/include"))
            .args(["native/paged.cu", "native/packed.cu", "native/q8.cu"])
            .arg("-o")
            .arg(lib)
            .status()
            .expect("start nvcc")
            .success(),
        "FlashInfer compilation failed"
    );
    println!("cargo:rustc-link-search=native={}", out.display());
    for dir in ["lib64", "lib", "targets/x86_64-linux/lib"] {
        println!(
            "cargo:rustc-link-search=native={}",
            cuda.join(dir).display()
        )
    }
    println!("cargo:rustc-link-lib=static=infer_paged");
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=stdc++");
}
