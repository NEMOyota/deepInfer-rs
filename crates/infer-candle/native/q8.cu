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

__global__ void pack(const u16* __restrict__ src, uint4* __restrict__ w,
                     u16* __restrict__ scale, int nt, int kt) {
  const int t = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
  if (t >= nt * kt) return;
  const int g = (threadIdx.x & 31) >> 2, lane = threadIdx.x & 3;
  const u16* a = src + (size_t(((t / kt) * 16 + g) * kt + t % kt) * 17);
  const u16* b = a + 8 * kt * 17;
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

__device__ __forceinline__ void mma(float4& sum, uint2 a, uint2 b, u32 x, u32 y) {
  asm volatile(
    "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
    : "+f"(sum.x), "+f"(sum.y), "+f"(sum.z), "+f"(sum.w)
    : "r"(a.x), "r"(b.x), "r"(a.y), "r"(b.y), "r"(x), "r"(y));
}

template<int Warps>
__global__ void small_mm(const uint4* __restrict__ w, const half2* __restrict__ scale,
                         const uint4* __restrict__ x, half* __restrict__ y,
                         int tokens, int width, int kt) {
  const int lane = threadIdx.x & 31, g = lane >> 2;
  const int warp = threadIdx.x >> 5;
  const int m = blockIdx.y * 8;
  const int n = blockIdx.x * 16;
  const int src_row = min(m + g, tokens-1);
  float4 sum = make_float4(0,0,0,0);
  for (int k = warp; k < kt; k += Warps) {
    const int t = blockIdx.x * kt + k;
    const uint4 v = w[t*32 + lane];
    const half2 d = scale[t*8 + g];
    const uint4 b = x[(src_row*kt + k)*4 + (lane & 3)];
    mma(sum, expand4(v.x,d.x), expand4(v.y,d.y), b.x, b.y);
    mma(sum, expand4(v.z,d.x), expand4(v.w,d.y), b.z, b.w);
  }
  __shared__ float buf[4][Warps][32];
  buf[0][warp][lane] = sum.x;
  buf[1][warp][lane] = sum.y;
  buf[2][warp][lane] = sum.z;
  buf[3][warp][lane] = sum.w;
  __syncthreads();
  // Assign one thread per valid result. Half-warps write contiguous channels.
  if (threadIdx.x < 128) {
    const int r=threadIdx.x/16, c=threadIdx.x%16;
    if (m+r<tokens) {
      const int j=(c/8)*2 + r%2;
      const int i=(c%8)*4 + r/2;
      float total=0;
      #pragma unroll
      for(int p=0;p<Warps;++p) total+=buf[j][p][i];
      y[(m+r)*width + n+c]=__float2half_rn(total);
    }
  }
}

const char* status() {
  const auto s=cudaGetLastError();
  return s==cudaSuccess? nullptr:cudaGetErrorString(s);
}
}  // namespace

extern "C" const char* infer_q8_pack(uint64_t raw, uint64_t dst, int n, int k,
                                     cudaStream_t stream) {
  auto* scales=reinterpret_cast<u16*>(dst+size_t(n)*k);
  pack<<<(n/16*(k/32)+7)/8,256,0,stream>>>(reinterpret_cast<const u16*>(raw),
          reinterpret_cast<uint4*>(dst),scales,n/16,k/32);
  return status();
}

extern "C" const char* infer_q8_linear(uint64_t weights, uint64_t x, uint64_t dst,
                                       int m, int n, int k, cudaStream_t stream) {
  auto* w=reinterpret_cast<const uint4*>(weights);
  auto* scales=reinterpret_cast<const half2*>(weights+size_t(n)*k);
  if (x == 0) {
    unpack<<<(n/16*(k/32)+7)/8,256,0,stream>>>(
      w,scales,reinterpret_cast<uint4*>(dst),n/16,k/32);
  } else {
    small_mm<8><<<dim3(n/16,(m+7)/8),256,0,stream>>>(
      w,scales,reinterpret_cast<const uint4*>(x),reinterpret_cast<half*>(dst),m,n,k/32);
  }
  return status();
}
