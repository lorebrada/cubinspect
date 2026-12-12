// Reads one case per line and prints what NVIDIA's cuda_occupancy.h computes:
//   major minor threads_per_sm smem_per_sm smem_optin regs static_smem block dynamic_smem barriers opt_in
#include <cstdio>
#include "cuda_occupancy.h"

int main() {
    int major, minor, threads, smem_sm, optin, regs, smem, block, dyn, bars, opt;
    while (std::scanf("%d %d %d %d %d %d %d %d %d %d %d", &major, &minor, &threads, &smem_sm, &optin, &regs,
                      &smem, &block, &dyn, &bars, &opt) == 11) {
        cudaOccDeviceProp p;
        p.computeMajor = major;
        p.computeMinor = minor;
        p.maxThreadsPerBlock = 1024;
        p.maxThreadsPerMultiprocessor = threads;
        p.regsPerBlock = 65536;
        p.regsPerMultiprocessor = 65536;
        p.warpSize = 32;
        p.sharedMemPerBlock = 48 * 1024;
        p.sharedMemPerMultiprocessor = smem_sm;
        p.numSms = 1;
        p.sharedMemPerBlockOptin = optin;
        p.reservedSharedMemPerBlock = major >= 8 ? 1024 : 0;
        cudaOccFuncAttributes a;
        a.maxThreadsPerBlock = 1024;
        a.numRegs = regs;
        a.sharedSizeBytes = smem;
        a.shmemLimitConfig = opt ? FUNC_SHMEM_LIMIT_OPTIN : FUNC_SHMEM_LIMIT_DEFAULT;
        long maxdyn = (opt ? optin : 48 * 1024) - smem;
        a.maxDynamicSharedSizeBytes = maxdyn > 0 ? maxdyn : 0;
        a.numBlockBarriers = bars;
        cudaOccDeviceState s;
        cudaOccResult r;
        cudaOccError e = cudaOccMaxActiveBlocksPerMultiprocessor(&r, &p, &a, &s, block, dyn);
        std::printf("%d\n", e == CUDA_OCC_SUCCESS ? r.activeBlocksPerMultiprocessor : -1);
    }
    return 0;
}
