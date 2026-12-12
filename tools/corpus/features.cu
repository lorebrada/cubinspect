// Kernels that exercise newer attributes: clusters, mbarriers, tensor cores,
// cooperative groups and texture-free bindless handles stay out (no GPU here).
#include <cstdint>
#include <cooperative_groups.h>
#include <mma.h>
namespace cg = cooperative_groups;

// A grid-wide sync needs cooperative launch.
extern "C" __global__ void grid_sync(int *flag) {
    cg::grid_group g = cg::this_grid();
    flag[threadIdx.x] = 1;
    g.sync();
    flag[threadIdx.x] += 1;
}

// Warp matrix multiply-accumulate (tensor cores).
extern "C" __global__ void wmma_tile(const __half *a, const __half *b, float *c) {
    using namespace nvcuda;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc;
    wmma::fill_fragment(fc, 0.0f);
    wmma::load_matrix_sync(fa, a, 16);
    wmma::load_matrix_sync(fb, b, 16);
    wmma::mma_sync(fc, fa, fb, fc);
    wmma::store_matrix_sync(c, fc, 16, wmma::mem_row_major);
}

// A kernel that is pure warp-level intrinsics.
extern "C" __global__ void shuffles(int *x) {
    int v = x[threadIdx.x];
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    if ((threadIdx.x & 31) == 0) x[threadIdx.x] = __popc(__ballot_sync(0xffffffffu, v > 0));
}

// Local memory that cannot be promoted to registers.
extern "C" __global__ void local_memory(int *out, const int *idx) {
    int buf[64];
    for (int i = 0; i < 64; i++) buf[i] = out[i * blockDim.x + threadIdx.x];
    out[threadIdx.x] = buf[idx[threadIdx.x] & 63];
}

#if __CUDA_ARCH__ >= 900
// Thread block clusters and an mbarrier in shared memory (Hopper and later).
extern "C" __global__ void __cluster_dims__(2, 1, 1) clustered(float *x) {
    __shared__ unsigned long long bar;
    if (threadIdx.x == 0) {
        asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"((unsigned)__cvta_generic_to_shared(&bar)), "r"(blockDim.x));
    }
    __syncthreads();
    unsigned long long state;
    asm volatile("mbarrier.arrive.shared.b64 %0, [%1];" : "=l"(state) : "r"((unsigned)__cvta_generic_to_shared(&bar)));
    cg::cluster_group cl = cg::this_cluster();
    cl.sync();
    x[blockIdx.x * blockDim.x + threadIdx.x] *= (float)cl.block_rank();
}
#endif
