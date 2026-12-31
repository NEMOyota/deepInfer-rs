// Q8_0 weight-only linear for SM80+. One tile covers 16 output rows and 32
// input columns. Each lane owns two rows (r, r+8) and eight adjacent columns.
// Adjacent columns are permuted identically on both operands of mma.sync.
// No int8 activation quantization or global dequant buffer on the small-M path.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace {
using u32 = uint32_t;
using u16 = uint16_t;

__device__ __forceinline__ uint2 load_bytes(const u16* src) {
  return make_uint2(src[0] | (u32(src[1]) << 16), src[2] | (u32(src[3]) << 16));
}

__global__ void pack(const u16* __restrict__ src, uint4* __restrict__ w, u16* __restrict__ scale,
                     int n, int kt) {
  const int nt = (n + 15) / 16;
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (t >= nt * kt) return;
  const int g = (threadIdx.x & 31) >> 2, lane = threadIdx.x & 3;
  // A vocabulary shard may end in a partial tile. Repeat its final row
  // inside the tile and mask the excess stores in the score projection.
  const int row = t / kt * 16 + g;
  const u16* a = src + size_t(min(row, n - 1) * kt + t % kt) * 17;
  const u16* b = src + size_t(min(row + 8, n - 1) * kt + t % kt) * 17;
  uint2 lo = load_bytes(a + 1 + lane * 4);
  uint2 hi = load_bytes(b + 1 + lane * 4);
  w[t * 32 + 4 * g + lane] = make_uint4(lo.x, hi.x, lo.y, hi.y);
  if (!lane) {
    scale[t * 16 + 2 * g] = a[0];
    scale[t * 16 + 2 * g + 1] = b[0];
  }
}

// Map signed bytes to half(1024 + (byte ^ 128)), then remove the bias.
// Every integer is exactly representable. Only multiplication by d rounds.
__device__ __forceinline__ u32 scaled_pair(u32 pair, half d) {
  const __half2 v = __halves2half2(__ushort_as_half(pair), __ushort_as_half(pair >> 16));
  const __half2 h = __hmul2(__hsub2(v, __float2half2_rn(1152.f)), __half2half2(d));
  return __half_as_ushort(h.x) | (u32(__half_as_ushort(h.y)) << 16);
}
__device__ __forceinline__ uint2 expand4(u32 v, half d) {
  v ^= 0x80808080u;
  return make_uint2(scaled_pair(__byte_perm(v, 0x64646464, 0x4140), d),
                    scaled_pair(__byte_perm(v, 0x64646464, 0x4342), d));
}

__global__ void unpack(const uint4* __restrict__ w, const half2* __restrict__ scale,
                       uint4* __restrict__ dense, int nt, int kt) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const int t = i >> 5;
  if (t >= nt * kt) return;
  const int g = (threadIdx.x & 31) >> 2;
  const uint4 v = w[i];
  const half2 d = scale[i >> 2];
  const uint2 a = expand4(v.x, d.x), b = expand4(v.y, d.y);
  const uint2 c = expand4(v.z, d.x), e = expand4(v.w, d.y);
  const int offset = (((t / kt) * 16 + g) * kt + t % kt) * 4 + (i & 3);
  dense[offset] = make_uint4(a.x, a.y, c.x, c.y);
  dense[offset + 8 * kt * 4] = make_uint4(b.x, b.y, e.x, e.y);
}

// Gather just the input token rows. The scale and weight planes can be
// shared with the score projection for models with tied embeddings.
__global__ void gather(const uint4* __restrict__ w, const half2* __restrict__ scale,
                       const u32* __restrict__ ids, uint4* __restrict__ out, int rows, int n,
                       int kt) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= rows * kt * 4) return;
  int block = i / 4;
  const u32 id = ids[block / kt];
  // The engine validates ids on the host before entering a graph.
  if (id >= static_cast<u32>(n)) {
    out[i] = make_uint4(0, 0, 0, 0);
    return;
  }
  const int g = (id / 16 * kt + block % kt) * 8 + (id & 7);
  const uint4 v = w[g * 4 + (i & 3)];
  const half2 scales = scale[g];
  const half d = id & 8 ? scales.y : scales.x;
  const uint2 a = expand4(id & 8 ? v.y : v.x, d);
  const uint2 b = expand4(id & 8 ? v.w : v.z, d);
  out[i] = make_uint4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ void mma(float4& sum, uint2 a, uint2 b, u32 x, u32 y) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(sum.x), "+f"(sum.y), "+f"(sum.z), "+f"(sum.w)
      : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(x), "r"(y));
}

// Both layouts assign the same K fragments to each warp regardless of
// the number of rows. The FP16 case handles unquantized router weights.
template <int Tiles, int Warps = 8, typename Out = half, bool Dense = false>
__global__ void small_mm(const uint4* __restrict__ w, const half2* __restrict__ scale,
                         const uint4* __restrict__ x, Out* __restrict__ y, int tokens, int width,
                         int kt) {
  const int lane = threadIdx.x & 31, g = lane >> 2;
  const int warp = threadIdx.x >> 5;
  const int m = blockIdx.y * 8 * Tiles;
  const int n = blockIdx.x * 16;
  float4 sum[Tiles] = {};
  for (int k = warp; k < kt; k += Warps) {
    const int t = blockIdx.x * kt + k;
    uint2 a0, a1, a2, a3;
    if constexpr (Dense) {
      const auto* row = w + (k * 4) + (lane & 3);
      uint4 p = row[min(n + g, width - 1) * kt * 4];
      uint4 q = row[min(n + 8 + g, width - 1) * kt * 4];
      a0 = make_uint2(p.x, p.y);
      a1 = make_uint2(q.x, q.y);
      a2 = make_uint2(p.z, p.w);
      a3 = make_uint2(q.z, q.w);
    } else {
      const uint4 v = w[t * 32 + lane];
      const half2 d = scale[t * 8 + g];
      a0 = expand4(v.x, d.x);
      a1 = expand4(v.y, d.y);
      a2 = expand4(v.z, d.x);
      a3 = expand4(v.w, d.y);
    }
    uint4 b[Tiles];
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
      const int src_row = min(m + g + 8 * j, tokens - 1);
      b[j] = x[(src_row * kt + k) * 4 + (lane & 3)];
    }
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
      mma(sum[j], a0, a1, b[j].x, b[j].y);
      mma(sum[j], a2, a3, b[j].z, b[j].w);
    }
  }
  __shared__ float buf[Tiles][4][Warps][32];
#pragma unroll
  for (int j = 0; j < Tiles; ++j) {
    buf[j][0][warp][lane] = sum[j].x;
    buf[j][1][warp][lane] = sum[j].y;
    buf[j][2][warp][lane] = sum[j].z;
    buf[j][3][warp][lane] = sum[j].w;
  }
  __syncthreads();
  // Assign one thread per valid result. Half-warps write contiguous channels.
  for (int off = threadIdx.x; off < 128 * Tiles; off += 32 * Warps) {
    const int r = off / 16, c = off % 16;
    if (m + r < tokens && n + c < width) {
      const int j = (c / 8) * 2 + r % 2;
      const int i = (c % 8) * 4 + (r % 8) / 2;
      float total = 0;
#pragma unroll
      for (int p = 0; p < Warps; ++p) total += buf[r / 8][j][p][i];
      y[(m + r) * width + n + c] = Out(total);
    }
  }
}

__device__ __forceinline__ void copy16(uint4* smem, const uint4* source) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
               :
               : "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))), "l"(source)
               : "memory");
}

// Predicating the copy with ignore-src zero-fills inactive rows. Reading
// the final valid row for every unused lane instead creates an expensive
// duplicate load in a partial CTA. Keep a valid address for all lanes.
__device__ __forceinline__ void copy_row(uint4* smem, const uint4* src, bool valid) {
  asm volatile(
      "{ .reg .pred pad; setp.eq.b32 pad, %2, 0; "
      "cp.async.cg.shared.global [%0], [%1], 16, pad; }"
      :
      : "r"(static_cast<unsigned>(__cvta_generic_to_shared(smem))), "l"(src), "r"(int(valid))
      : "memory");
}

template <int Tiles, int Cols, int Parts, int Stages>
__global__ void prefill_mm(const uint4* __restrict__ w, const half2* __restrict__ scale,
                           const uint4* __restrict__ x, half* __restrict__ y, int tokens, int width,
                           int kt) {
  static_assert(Tiles % Cols == 0 && Stages >= 2);
  constexpr int Warps = Cols * Parts;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2;
  const int part = warp / Cols, c = warp % Cols;
  const int m = blockIdx.y * Tiles * 8;
  const int tile = blockIdx.x * Cols + c;
  constexpr int S = Stages;
  struct Loads {
    uint4 weights[Warps][32];
    uint4 scales[Warps][2];
    uint4 act[Parts][Tiles][32];
  };
  __shared__ union {
    Loads loads[S];
    float partial[Parts == 1 ? 1 : Warps][Tiles][4][32];
    half2 permute[Parts == 1 ? Warps : 1][Tiles][2][32];
  } sm;
  // One warp streams each 16x32 weight tile once. The Cols warps
  // cooperate on the activation tile and read it back in 16-byte vectors.
  auto fetch = [&](int pos, int stage) {
    const int k = pos * Parts + part;
    if (k < kt) {
      Loads& l = sm.loads[stage];
      const int t = tile * kt + k;
      copy16(l.weights[warp] + lane, w + t * 32 + lane);
      if (lane < 2)
        copy16(l.scales[warp] + lane, reinterpret_cast<const uint4*>(scale) + t * 2 + lane);
#pragma unroll
      for (int i = 0; i < Tiles; i += Cols) {
        const int j = i + c;
        const int row = m + 8 * j + g;
        const int src = min(row, tokens - 1);
        copy_row(l.act[part][j] + lane, x + (src * kt + k) * 4 + (lane & 3), row < tokens);
      }
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
#pragma unroll
  for (int i = 0; i < S - 1; i++) fetch(i, i);
  float4 sum[Tiles] = {};
  for (int pos = 0; pos < kt / Parts; pos++) {
    asm volatile("cp.async.wait_group %0;" ::"n"(S - 2) : "memory");
    __syncthreads();
    fetch(pos + S - 1, (pos + S - 1) % S);
    const Loads& l = sm.loads[pos % S];
    const uint4 v = l.weights[warp][lane];
    const half2 d = reinterpret_cast<const half2*>(l.scales[warp])[g];
    const uint2 a0 = expand4(v.x, d.x), a1 = expand4(v.y, d.y);
    const uint2 a2 = expand4(v.z, d.x), a3 = expand4(v.w, d.y);
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
      const uint4 b = l.act[part][j][lane];
      mma(sum[j], a0, a1, b.x, b.y);
      mma(sum[j], a2, a3, b.z, b.w);
    }
  }
  // The ring is empty before we alias it as reduction storage.
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  if constexpr (Parts == 1) {
// No split-K reduction. Convert before the warp-local transpose.
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
      sm.permute[warp][j][0][lane] = __floats2half2_rn(sum[j].x, sum[j].y);
      sm.permute[warp][j][1][lane] = __floats2half2_rn(sum[j].z, sum[j].w);
    }

    __syncwarp();
    const int col = lane & 15;
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const int row = m + 8 * j + 2 * u + (lane / 16);
        half2 pair = sm.permute[warp][j][col / 8][(col % 8) * 4 + u];
        if (row < tokens) y[row * width + tile * 16 + col] = lane / 16 ? pair.y : pair.x;
      }
    }
  } else {
// Accumulate all partial products in FP32 before rounding once.
#pragma unroll
    for (int j = 0; j < Tiles; ++j) {
      sm.partial[warp][j][0][lane] = sum[j].x;
      sm.partial[warp][j][1][lane] = sum[j].y;
      sm.partial[warp][j][2][lane] = sum[j].z;
      sm.partial[warp][j][3][lane] = sum[j].w;
    }
    __syncthreads();
    for (int off = threadIdx.x; off < 128 * Tiles * Cols; off += Warps * 32) {
      const int r = off / (16 * Cols), col = off % (16 * Cols);
      if (m + r < tokens) {
        const int j = ((col / 8) % 2) * 2 + r % 2;
        const int i = (col % 8) * 4 + (r % 8) / 2;
        float total = 0;
#pragma unroll
        for (int p = 0; p < Parts; ++p) total += sm.partial[col / 16 + p * Cols][r / 8][j][i];
        y[(m + r) * width + blockIdx.x * 16 * Cols + col] = __float2half_rn(total);
      }
    }
  }
}

const char* status() {
  const auto s = cudaGetLastError();
  return s == cudaSuccess ? nullptr : cudaGetErrorString(s);
}
}  // namespace

extern "C" const char* infer_q8_pack(uint64_t raw, uint64_t dst, int n, int k,
                                     cudaStream_t stream) {
  const int tiles = (n + 15) / 16;
  auto* scales = reinterpret_cast<u16*>(dst + size_t(tiles) * 16 * k);
  pack<<<(tiles * (k / 32) + 7) / 8, 256, 0, stream>>>(
      reinterpret_cast<const u16*>(raw), reinterpret_cast<uint4*>(dst), scales, n, k / 32);
  return status();
}

extern "C" const char* infer_q8_linear(uint64_t weights, uint64_t x, uint64_t dst, int m, int n,
                                       int k, cudaStream_t stream) {
  auto* w = reinterpret_cast<const uint4*>(weights);
  auto* scales = reinterpret_cast<const half2*>(weights + size_t(n) * k);
  if (x == 0) {
    unpack<<<(n / 16 * (k / 32) + 7) / 8, 256, 0, stream>>>(
        w, scales, reinterpret_cast<uint4*>(dst), n / 16, k / 32);
  } else {
    auto* act = reinterpret_cast<const uint4*>(x);
    auto* out = reinterpret_cast<half*>(dst);
    if (m <= 8)
      small_mm<1><<<n / 16, 256, 0, stream>>>(w, scales, act, out, m, n, k / 32);
    else if (m <= 16)
      small_mm<2><<<n / 16, 256, 0, stream>>>(w, scales, act, out, m, n, k / 32);
    else if (m <= 32 || n % 64 != 0) {
      small_mm<4>
          <<<dim3(n / 16, (m + 31) / 32), 256, 0, stream>>>(w, scales, act, out, m, n, k / 32);
    } else if (n <= 1024 && k % 128 == 0 && m <= 256) {
      prefill_mm<4, 2, 4, 2>
          <<<dim3(n / 32, (m + 31) / 32), 256, 0, stream>>>(w, scales, act, out, m, n, k / 32);
    } else if (n > 1024 && m > 64 && (m + 95) / 96 <= (m + 127) / 128) {
      // Fit 96 rows when this needs no more blocks than the 128-row
      // kernel. Use the same K order and fewer inactive rows per block.
      prefill_mm<12, 4, 1, 3>
          <<<dim3(n / 64, (m + 95) / 96), 128, 0, stream>>>(w, scales, act, out, m, n, k / 32);
    } else if (m <= 128 || n <= 1024) {
      prefill_mm<8, 4, 1, 4>
          <<<dim3(n / 64, (m + 63) / 64), 128, 0, stream>>>(w, scales, act, out, m, n, k / 32);
    } else {
      prefill_mm<16, 4, 1, 4>
          <<<dim3(n / 64, (m + 127) / 128), 128, 0, stream>>>(w, scales, act, out, m, n, k / 32);
    }
  }
  return status();
}

extern "C" const char* infer_q8_gather(uint64_t weights, uint64_t ids, uint64_t dst, int m, int n,
                                       int k, cudaStream_t stream) {
  const int tiles = (n + 15) / 16;
  gather<<<(m * k / 8 + 255) / 256, 256, 0, stream>>>(
      reinterpret_cast<const uint4*>(weights),
      reinterpret_cast<const half2*>(weights + size_t(tiles) * 16 * k),
      reinterpret_cast<const u32*>(ids), reinterpret_cast<uint4*>(dst), m, n, k / 32);
  return status();
}

extern "C" const char* infer_q8_project(uint64_t weights, uint64_t x, uint64_t dst, int m, int n,
                                        int k, cudaStream_t stream) {
  const int tiles = (n + 15) / 16;
  auto* w = reinterpret_cast<const uint4*>(weights);
  auto* scales = reinterpret_cast<const half2*>(weights + size_t(tiles) * 16 * k);
  auto* act = reinterpret_cast<const uint4*>(x);
  auto* out = reinterpret_cast<float*>(dst);
  // Keep the same two-way K reduction across all vocabulary batch widths.
  if (m <= 8)
    small_mm<1, 2><<<tiles, 64, 0, stream>>>(w, scales, act, out, m, n, k / 32);
  else if (m <= 16)
    small_mm<2, 2><<<tiles, 64, 0, stream>>>(w, scales, act, out, m, n, k / 32);
  else
    small_mm<4, 2>
        <<<dim3(tiles, (m + 31) / 32), 64, 0, stream>>>(w, scales, act, out, m, n, k / 32);
  return status();
}

namespace {
// Keep the K partition count a property of the weight matrix. Changing
// the row tile, column tile, or staging depth cannot reorder the sums.
template <int Parts>
void ordered_mm(const uint4* w, const half2* d, const uint4* x, half* y, int m, int n, int kt,
                cudaStream_t stream) {
  constexpr int threads = Parts * 32;
  if (m <= 8) {
    small_mm<1, Parts><<<n / 16, threads, 0, stream>>>(w, d, x, y, m, n, kt);
    return;
  }
  if constexpr (Parts == 1 || Parts == 2) {
    // The selector guarantees n % 64 == 0 and an even split of kt.
    if (m > 16) {
      if constexpr (Parts == 1) {
        if ((m + 63) / 64 == 2 * ((m + 127) / 128)) {
          prefill_mm<16, 4, 1, 4>
              <<<dim3(n / 64, (m + 127) / 128), 128, 0, stream>>>(w, d, x, y, m, n, kt);
          return;
        }
      }
      prefill_mm<8, 4, Parts, 4 / Parts>
          <<<dim3(n / 64, (m + 63) / 64), 128 * Parts, 0, stream>>>(w, d, x, y, m, n, kt);
      return;
    }
  }
  if constexpr (Parts == 4) {
    if (m > 32) {
      prefill_mm<8, 2, 4, 2><<<dim3(n / 32, (m + 63) / 64), 256, 0, stream>>>(w, d, x, y, m, n, kt);
      return;
    }
  }
  if constexpr (Parts == 32) {
    small_mm<2, Parts><<<dim3(n / 16, (m + 15) / 16), threads, 0, stream>>>(w, d, x, y, m, n, kt);
  } else {
    small_mm<4, Parts><<<dim3(n / 16, (m + 31) / 32), threads, 0, stream>>>(w, d, x, y, m, n, kt);
  }
}
}  // namespace

extern "C" const char* infer_q8_ordered(uint64_t weights, uint64_t x, uint64_t dst, int m, int n,
                                        int k, cudaStream_t stream) {
  if (!x) return infer_q8_linear(weights, x, dst, m, n, k, stream);
  auto* w = reinterpret_cast<const uint4*>(weights);
  auto* d = reinterpret_cast<const half2*>(weights + size_t(n) * k);
  auto* src = reinterpret_cast<const uint4*>(x);
  auto* out = reinterpret_cast<half*>(dst);
  // Narrow outputs underfill the GPU. Wide projections supply enough
  // column parallelism to favor reuse of the activation tile instead.
  if (n <= 512 && k >= 4096)
    ordered_mm<32>(w, d, src, out, m, n, k / 32, stream);
  else if (n <= 128 && k >= 1024)
    ordered_mm<16>(w, d, src, out, m, n, k / 32, stream);
  else if (n >= 4096 && n % 64 == 0 && k <= 512)
    ordered_mm<1>(w, d, src, out, m, n, k / 32, stream);
  else if (n >= 4096 && n % 64 == 0 && k % 64 == 0)
    ordered_mm<2>(w, d, src, out, m, n, k / 32, stream);
  else if (n >= 1024 && n % 32 == 0 && k % 128 == 0)
    ordered_mm<4>(w, d, src, out, m, n, k / 32, stream);
  else
    ordered_mm<8>(w, d, src, out, m, n, k / 32, stream);
  return status();
}

extern "C" const char* infer_f16_ordered(uint64_t weights, uint64_t x, uint64_t dst, int m, int n,
                                         int k, cudaStream_t stream) {
  auto* w = reinterpret_cast<const uint4*>(weights);
  auto* src = reinterpret_cast<const uint4*>(x);
  auto* out = reinterpret_cast<float*>(dst);
  // No padding required for the 257th row of the Qwen4 router.
  if (m <= 8)
    small_mm<1, 8, float, true>
        <<<(n + 15) / 16, 256, 0, stream>>>(w, nullptr, src, out, m, n, k / 32);
  else
    small_mm<4, 8, float, true><<<dim3((n + 15) / 16, (m + 31) / 32), 256, 0, stream>>>(
        w, nullptr, src, out, m, n, k / 32);
  return status();
}
