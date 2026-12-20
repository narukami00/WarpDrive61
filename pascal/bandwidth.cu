// Standalone large-buffer read test. Each thread consumes eight coalesced
// 16-byte reads. Save one checksum per warp to keep all loads live.
extern "C" __global__ void stream_read(const uint4* __restrict__ src,
                                       unsigned* __restrict__ out) {
    unsigned base = blockIdx.x * 8 * blockDim.x + threadIdx.x;
    unsigned checksum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint4 a = src[base + i * blockDim.x];
        checksum ^= a.x ^ a.y ^ a.z ^ a.w;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1)
        checksum ^= __shfl_down_sync(0xffffffffu, checksum, offset);
    if (threadIdx.x % 32 == 0)
        out[(blockIdx.x * blockDim.x + threadIdx.x) / 32] = checksum;
}

