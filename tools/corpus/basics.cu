// Kernels that exercise the common resource attributes.
#include <cstdint>

extern "C" __global__ void vector_add(const float *a, const float *b, float *c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

// Static shared memory and a barrier.
extern "C" __global__ void reverse_tile(float *x, int n) {
    __shared__ float tile[512];
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    tile[threadIdx.x] = i < n ? x[i] : 0.0f;
    __syncthreads();
    if (i < n) x[i] = tile[blockDim.x - 1 - threadIdx.x];
}

// Dynamic shared memory, two named barriers through bar.sync ids, and blockIdx.z.
extern "C" __global__ void dyn_shared(float *x) {
    extern __shared__ float buf[];
    buf[threadIdx.x] = x[threadIdx.x + blockIdx.z * blockDim.x];
    __syncthreads();
    asm volatile("bar.sync 1, 64;");
    x[threadIdx.x] = buf[(threadIdx.x + 1) % blockDim.x];
}

// Launch bounds: at most 128 threads, at least 4 blocks per SM.
extern "C" __global__ void __launch_bounds__(128, 4) bounded(float *x) {
    x[threadIdx.x] *= 2.0f;
}

// A local array indexed at run time lives in local memory: a stack frame.
extern "C" __global__ void local_array(int *out, int k) {
    int buf[64];
    for (int i = 0; i < 64; i++) buf[i] = i * k;
    out[threadIdx.x] = buf[(threadIdx.x * 7 + k) & 63];
}

// A call that is not inlined: a callgraph edge and a stack.
__device__ __noinline__ float helper(float x, int depth) {
    return depth == 0 ? x : helper(x * 0.5f, depth - 1) + 1.0f;
}
extern "C" __global__ void calls(float *x, int d) {
    x[threadIdx.x] = helper(x[threadIdx.x], d);
}

// Atomics on a global variable, and constant memory.
__device__ unsigned int counter;
__constant__ float coeffs[16];
extern "C" __global__ void atomics(float *x) {
    atomicAdd(&counter, 1u);
    x[threadIdx.x] = coeffs[threadIdx.x & 15];
}

// Many live values: pushes the register count up.
extern "C" __global__ void many_registers(const float *in, float *out) {
    float acc[32];
#pragma unroll
    for (int i = 0; i < 32; i++) acc[i] = in[threadIdx.x * 32 + i];
#pragma unroll
    for (int r = 0; r < 8; r++)
#pragma unroll
        for (int i = 0; i < 32; i++) acc[i] = acc[i] * acc[(i + r) & 31] + 1.0f;
    float s = 0;
#pragma unroll
    for (int i = 0; i < 32; i++) s += acc[i];
    out[threadIdx.x] = s;
}

// A register cap that forces spills.
extern "C" __global__ void __maxnreg__(32) spills(const float *in, float *out) {
    float acc[48];
#pragma unroll
    for (int i = 0; i < 48; i++) acc[i] = in[threadIdx.x * 48 + i];
#pragma unroll
    for (int r = 0; r < 4; r++)
#pragma unroll
        for (int i = 0; i < 48; i++) acc[i] = acc[i] * acc[(i + 5 * r) % 48] + 0.5f;
    float s = 0;
#pragma unroll
    for (int i = 0; i < 48; i++) s += acc[i] * (float)i;
    out[threadIdx.x] = s;
}
