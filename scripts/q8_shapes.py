"""Isolate CUDA device time for GGUF linears. No profiling in engine windows.

Compile crates/infer-q8/native/q8.cu as a shared library with -arch=sm_86 -O3 -Xcompiler -fPIC.
Dense and weight-only calls read the same FP16 values. Measure unpack separately.
"""

import argparse
import ctypes
import csv
from pathlib import Path
import statistics

import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("lib", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--batches", default="1,8,16,32,64,128,512")
    parser.add_argument("--windows", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=16)
    parser.add_argument("--all-shapes", action="store_true")
    args = parser.parse_args()
    api = ctypes.CDLL(str(args.lib.absolute()))
    p, i = ctypes.c_void_p, ctypes.c_int
    for fn, signature in [
        (api.infer_q8_pack, [p, p, i, i, p]),
        (api.infer_q8_linear, [p, p, p, i, i, i, p]),
    ]:
        fn.argtypes = signature
        fn.restype = ctypes.c_char_p
    stream = torch.cuda.current_stream()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
    torch.manual_seed(681)

    def time(fn):
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        for _ in range(8):
            fn()
        end.record()
        end.synchronize()
        samples = []
        for _ in range(args.windows):
            start.record()
            for _ in range(args.iterations):
                fn()
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end) * 1000 / args.iterations)
        return samples

    def check(fn, *args):
        error = fn(*args, stream.cuda_stream)
        if error:
            raise RuntimeError(error.decode())

    def alloc(shape, dtype=torch.half):
        return torch.empty(shape, dtype=dtype, device="cuda")

    shapes = [(4096, 4096), (1024, 4096), (12288, 4096), (4096, 12288)]
    if args.all_shapes:
        shapes.extend(
            [
                (256, 4096),
                (3072, 4096),
                (4096, 1024),
                (4096, 3072),
                (6144, 4096),
                (4096, 6144),
            ]
        )
    with args.out.open("x") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(
            [
                "rows",
                "out",
                "width",
                "max_scaled",
                "mode",
                "median_us",
                "min_us",
                "max_us",
                *[f"r{i}" for i in range(args.windows)],
            ]
        )
        for n, k in shapes:
            raw = alloc((n * k // 32, 34), torch.uint8).random_(0, 256)
            raw[:, :2].view(torch.half).uniform_(0, 0.001)
            packed = alloc(raw.shape, torch.uint8)
            check(api.infer_q8_pack, raw.data_ptr(), packed.data_ptr(), n, k)
            w = alloc((n, k))

            def unpack():
                check(api.infer_q8_linear, packed.data_ptr(), 0, w.data_ptr(), 0, n, k)

            unpack()
            assert torch.equal(
                w,
                (raw[:, 2:].view(torch.int8).half() * raw[:, :2].view(torch.half)).view(
                    n, k
                ),
            )

            def save(m, err, name, fn):
                samples = time(fn)
                mid = statistics.median(samples)
                writer.writerow(
                    [m, n, k, err, name, mid, min(samples), max(samples), *samples]
                )
                file.flush()
                return mid

            cost = save(0, 0, "unpack", unpack)
            for m in map(int, args.batches.split(",")):
                x = alloc((m, k)).uniform_(-0.25, 0.25)
                ref = torch.mm(x.float(), w.float().t())
                y = alloc((m, n))

                def linear():
                    check(
                        api.infer_q8_linear,
                        packed.data_ptr(),
                        x.data_ptr(),
                        y.data_ptr(),
                        m,
                        n,
                        k,
                    )

                def dense():
                    torch.mm(x, w.t(), out=y)

                def err(fn):
                    fn()
                    return ((y.float() - ref).abs() / (1 + ref.abs())).max().item()

                error = err(linear)
                fast = save(m, error, "mma", linear)
                plain = save(m, err(dense), "cublas", dense)
                print(
                    f"{m:3} {n}x{k} {fast:.1f}us vs {plain:.1f}+{cost:.1f}us, max scaled {error:.5f}",
                    flush=True,
                )
                if not error < 0.002:
                    raise ArithmeticError(f"m={m} n={n} k={k} error={error}")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
