// Routed Q6_K SwiGLU on SM80+. Pack once from GGUF, including a TP slice
// whose K range starts in the middle of a 256-value superblock. The runtime
// representation uses 7 bytes per 8 weights. Activations stay in FP16 and
// both the split-K and routed reductions accumulate in FP32.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
#include <type_traits>
namespace {
using u8 = uint8_t;
using u32 = uint32_t;
using u16 = uint16_t;

__device__ __forceinline__ u32 word4(const u8* p) {
  const u16* q = reinterpret_cast<const u16*>(p);
  return u32(q[0]) | (u32(q[1]) << 16);
}
struct Six {
  u32 lo, hi;
  half scale;
};
__device__ __forceinline__ Six read4(const u8* w, int row, int k, int kt, int sub) {
  const u8* b = w + (size_t(row) * (kt / 16) + (k / 16)) * 210;
  const int off = (k & 15) * 16 + sub * 4;
  u32 l = word4(b + (off / 128) * 64 + (off & 63));
  u32 h = word4(b + 128 + (off / 128) * 32 + (off & 31));
  half d = __ushort_as_half(*reinterpret_cast<const u16*>(b + 208));
  float scale = __half2float(d) * reinterpret_cast<const int8_t*>(b + 192)[k & 15];
  return {(l >> ((off & 64) / 16)) & 0x0f0f0f0fu, (h >> ((off & 96) / 16)) & 0x03030303u,
          __float2half_rn(scale)};
}
// 16x16 transposed A tile. Six bits for each weight and one half per 16 weights.
__global__ void pack6(const u8* __restrict__ w, u32* __restrict__ lo, u32* __restrict__ hi,
                      half2* __restrict__ scale, int tiles, int n, int kt, int src_n, int src_kt,
                      int first_n, int first_k) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x, t = i / 32, g = (i % 32) / 4;
  if (t >= tiles) return;
  const int local_row = (t / kt) * 16;
  const int row = local_row / n * src_n + local_row % n + first_n + g;
  const int k = first_k + t % kt;
  const Six x = read4(w, row, k, src_kt, i & 3), y = read4(w, row + 8, k, src_kt, i & 3);
  lo[i] = x.lo | (y.lo << 4);
  u32 bits = x.hi | (y.hi << 2);
  const u32 neighbor = __shfl_xor_sync(0xffffffff, bits, 1);
  if (!(i & 1)) hi[i / 2] = bits | (neighbor << 4);
  if (!(i & 3)) scale[i / 4] = __halves2half2(x.scale, y.scale);
}
__device__ __forceinline__ u32 pair6(u32 pair, half d) {
  half2 v = __halves2half2(__ushort_as_half(pair), __ushort_as_half(pair >> 16));
  half2 w = __hmul2(__hsub2(v, __float2half2_rn(1056.f)), __half2half2(d));
  return __half_as_ushort(w.x) | (u32(__half_as_ushort(w.y)) << 16);
}
__device__ __forceinline__ uint2 restore(u32 v, half d) {
  return make_uint2(pair6(__byte_perm(v, 0x64646464u, 0x4140), d),
                    pair6(__byte_perm(v, 0x64646464u, 0x4342), d));
}
struct Matrix {
  const u32* lo;
  const u32* hi;
  const half2* scale;
  __device__ __forceinline__ uint4 at(int t, int lane) const {
    const int i = t * 32 + lane;
    u32 l = lo[i], h = hi[i / 2] >> ((i & 1) * 4);
    half2 s = scale[i / 4];
    uint2 a = restore((l & 0x0f0f0f0fu) | ((h & 0x03030303u) << 4), s.x);
    uint2 b = restore(((l >> 4) & 0x0f0f0f0fu) | ((h & 0x0c0c0c0cu) << 2), s.y);
    return make_uint4(a.x, b.x, a.y, b.y);
  }
};
__device__ __forceinline__ void mma(float4& sum, const uint4& a, const uint2& b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(sum.x), "+f"(sum.y), "+f"(sum.z), "+f"(sum.w)
      : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// Two 8-row MMA tiles share one decoded expert weight. A 16-bit
// signed offset covers every route of the 4096-slot batch and the -1
// padding sentinel. The task still fits in nine 32-bit workspace words.
constexpr int routes = 16;
struct Task {
  int expert;
  int16_t slot[routes];
};
// A CTA owns one expert. Keep the ordered list for the whole microbatch
// before emitting tiles. Each tile only stores flattened (token, rank) IDs.
__global__ void group(const int* ids, int* size, Task* list, int total, int base) {
  const int e = blockIdx.x, t = threadIdx.x;
  __shared__ int offsets[8], n, head;
  __shared__ u16 matched[4096];
  if (t == 0) n = 0;
  __syncthreads();
  for (int first = 0; first < total; first += 256) {
    int idx = first + t;
    bool selected = idx < total && ids[idx] == e + base;
    u32 bits = __ballot_sync(0xffffffff, selected);
    if (!(t & 31)) offsets[t / 32] = __popc(bits);
    __syncthreads();
    if (t == 0) {
      int pos = n;
#pragma unroll
      for (int k = 0; k < 8; k++) {
        int num = offsets[k];
        offsets[k] = pos;
        pos += num;
      }
      n = pos;
    }
    __syncthreads();
    if (selected) matched[offsets[t / 32] + __popc(bits & ((1u << (t & 31)) - 1u))] = idx;
    __syncthreads();
  }
  if (!n) return;
  const int jobs = (n + routes - 1) / routes;
  if (t == 0) head = atomicAdd(size, jobs);
  __syncthreads();
  for (int g = t; g < jobs; g += 256) list[head + g].expert = e;
  for (int i = t; i < jobs * routes; i += 256)
    list[head + i / routes].slot[i % routes] = i < n ? int(matched[i]) : -1;
}
// Task issue order may change between captures. Scatter by the original
// flat (token, selection) index so the output reduction order never changes.
template <int Warps, bool Fuse, bool Grouped>
__global__ void grouped6(Matrix W, Matrix U, const uint2* __restrict__ x, half* y, int kt, int n,
                         int stride, int experts, int base, const int* count, const Task* jobs,
                         const int* ids) {
  constexpr int T = Grouped ? routes / 8 : 1;
  int idx = blockIdx.y;
  if (Grouped && idx >= *count) return;
  int e = Grouped ? jobs[idx].expert : ids[idx] - base;
  if (e < 0 || e >= experts) return;
  int lane = threadIdx.x & 31, g = lane / 4, warp = threadIdx.x / 32;
  int tile = (e * (n / 16) + blockIdx.x) * kt;
  int rows[T];
#pragma unroll
  for (int j = 0; j < T; j++) {
    int src = Grouped ? jobs[idx].slot[8 * j + g] : idx;
    // A padded lane can safely load the task's first real route. The
    // global slot zero may belong to another expert-parallel rank.
    if (Grouped && src < 0) src = jobs[idx].slot[0];
    rows[j] = (src / stride) * kt * 4 + (lane & 3);
  }
  float4 p[T] = {}, q[T] = {};
  for (int k = warp; k < kt; k += Warps) {
    auto a = W.at(tile + k, lane);
    uint4 b;
    if constexpr (Fuse) b = U.at(tile + k, lane);
#pragma unroll
    for (int j = 0; j < T; j++) {
      uint2 in = x[rows[j] + k * 4];
      if constexpr (Fuse) mma(q[j], b, in);
      mma(p[j], a, in);
    }
  }
  __shared__ float buf[T][Fuse ? 2 : 1][4][Warps][32];
#pragma unroll
  for (int j = 0; j < T; j++) {
    buf[j][0][0][warp][lane] = p[j].x;
    buf[j][0][1][warp][lane] = p[j].y;
    buf[j][0][2][warp][lane] = p[j].z;
    buf[j][0][3][warp][lane] = p[j].w;
    if constexpr (Fuse) {
      buf[j][1][0][warp][lane] = q[j].x;
      buf[j][1][1][warp][lane] = q[j].y;
      buf[j][1][2][warp][lane] = q[j].z;
      buf[j][1][3][warp][lane] = q[j].w;
    }
  }
  __syncthreads();
  for (int pos = threadIdx.x; pos < (Grouped ? 128 * T : 16); pos += Warps * 32) {
    int dest = Grouped ? jobs[idx].slot[pos / 16] : idx;
    if (dest >= 0) {
      int c = pos % 16, j = pos / 128;
      int a = (c / 8) * 2 + ((pos / 16) & 1), b = (c % 8) * 4 + (pos / 32) % 4;
      float gate = 0, up = 0;
#pragma unroll
      for (int s = 0; s < Warps; s++) {
        gate += buf[j][0][a][s][b];
        if constexpr (Fuse) up += buf[j][1][a][s][b];
      }
      if constexpr (Fuse) gate = gate / (1.f + expf(-gate)) * up;
      y[dest * n + blockIdx.x * 16 + c] = __float2half_rn(gate);
    }
  }
}

// The local sum stays in FP32. Optionally convert it in the final store,
// avoiding a separate read+convert launch before NCCL.
__global__ void reduce(const int* ids, const float* weight, const half2* data, void* out, int top,
                       int pairs, int experts, int base, float scale) {
  const int col = threadIdx.x + blockIdx.x * blockDim.x;
  if (col >= pairs) return;
  int row = blockIdx.y;
  float2 total = {};
  for (int a = row * top; a < row * top + top; a++) {
    if (u32(ids[a] - base) < experts) {
      float2 v = __half22float2(data[a * pairs + col]);
      total.x += v.x * weight[a];
      total.y += v.y * weight[a];
    }
  }
  int j = row * pairs + col;
  if (scale == 0.f)
    static_cast<float2*>(out)[j] = total;
  else
    static_cast<half2*>(out)[j] = __floats2half2_rn(total.x * scale, total.y * scale);
}
__global__ void expand6(const half2* x, float2* out, int pairs, float gain) {
  int j = threadIdx.x + blockIdx.x * blockDim.x;
  if (j < pairs) {
    float2 v = __half22float2(x[j]);
    out[j] = make_float2(v.x * gain, v.y * gain);
  }
}
Matrix matrix(const u32* data, int size) {
  return {data, data + size / 8, reinterpret_cast<const half2*>(data + size / 8 + size / 16)};
}
}  // namespace

// The source already excludes remote experts. first_n and first_k refer
// to the local TP rank within each complete source matrix.
extern "C" int infer_six_pack(const u8* src, u32* dst, int experts, int n, int k, int src_n,
                              int src_k, int first_n, int first_k, cudaStream_t stream) {
  const int elems = experts * n * k, tiles = elems / 256;
  pack6<<<(tiles + 7) / 8, 256, 0, stream>>>(
      src, dst, dst + elems / 8, reinterpret_cast<half2*>(dst + elems / 8 + elems / 16), tiles, n,
      k / 16, src_n, src_k / 16, first_n, first_k / 16);
  return cudaGetLastError();
}
extern "C" int infer_six_run(const u32* gate, const u32* up, const u32* down, const half* x,
                             const int* ids, const float* prob, int* work, half* mid, half* outputs,
                             void* y, int m, int h, int d, int top, int experts, int base,
                             int grouped, int fixed_order, float scale, cudaStream_t stream) {
  const int total = m * top, weights = experts * h * d;
  Task* tasks = reinterpret_cast<Task*>(work + 1);
  static_assert(sizeof(Task) == 9 * sizeof(int));
  const int* count = nullptr;
  int cap = total;
  if (grouped) {
    if (total > 4096) return cudaErrorInvalidValue;
    // A new expert can consume one slot alone. Each additional
    // task for that expert requires a full previous task.
    cap = min(total, experts) + max(total - experts, 0) / routes;
    auto err = cudaMemsetAsync(work, 0, sizeof(int), stream);
    if (err) return err;
    group<<<experts, 256, 0, stream>>>(ids, work, tasks, total, base);
    count = work;
  }
  Matrix a = matrix(gate, weights), b = matrix(up, weights), c = matrix(down, weights);
  auto input = reinterpret_cast<const uint2*>(x);
  auto project = [&](auto mode) {
    constexpr bool Grouped = decltype(mode)::value;
    grouped6<8, true, Grouped><<<dim3(d / 16, cap), 256, 0, stream>>>(
        a, b, input, mid, h / 16, d, top, experts, base, count, tasks, ids);
    auto tmp = reinterpret_cast<const uint2*>(mid);
    if ((fixed_order || total <= 8) && d >= 512) {
      grouped6<8, false, Grouped><<<dim3(h / 16, cap), 256, 0, stream>>>(
          c, c, tmp, outputs, d / 16, h, 1, experts, base, count, tasks, ids);
    } else {
      grouped6<4, false, Grouped><<<dim3(h / 16, cap), 128, 0, stream>>>(
          c, c, tmp, outputs, d / 16, h, 1, experts, base, count, tasks, ids);
    }
  };
  if (grouped)
    project(std::true_type{});
  else
    project(std::false_type{});
  reduce<<<dim3((h / 2 + 255) / 256, m), 256, 0, stream>>>(
      ids, prob, reinterpret_cast<const half2*>(outputs), y, top, h / 2, experts, base, scale);
  return cudaGetLastError();
}

extern "C" int infer_six_expand(const half2* x, float2* y, int count, float gain,
                                cudaStream_t stream) {
  expand6<<<(count / 2 + 255) / 256, 256, 0, stream>>>(x, y, count / 2, gain);
  return cudaGetLastError();
}
