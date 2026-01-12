#include "cuda_runtime.h"
#include <stdio.h>
#include "../include/cuda_utils.h" // 引入刚才写的宏

void queryDevice() {
    int deviceCount = 0;
    CHECK(cudaGetDeviceCount(&deviceCount));

    if (deviceCount == 0) {
        printf("No CUDA capable devices found.\n");
        return;
    }

    printf("Detected %d CUDA Capable device(s)\n", deviceCount);

    for (int dev = 0; dev < deviceCount; ++dev) {
        cudaSetDevice(dev);
        cudaDeviceProp deviceProp;
        CHECK(cudaGetDeviceProperties(&deviceProp, dev));

        printf("\n------------------------------------------------------\n");
        printf("Device %d: \"%s\"\n", dev, deviceProp.name);
        
        // 1. 计算能力 (Compute Capability)
        // 决定了显卡支持哪些新特性 (如 Tensor Core, Atomic Add on Half precision 等)
        printf("  Compute Capability:              %d.%d\n", deviceProp.major, deviceProp.minor);
        
        // 2. 核心架构参数 (SMs)
        // MultiProcessor (SM) 是 GPU 的核心计算单元，类似 CPU 的核
        printf("  Multiprocessors (SMs):           %d\n", deviceProp.multiProcessorCount);
        
        // 3. 显存带宽与容量
        printf("  Total Global Memory:             %.2f GB\n", 
               (float)deviceProp.totalGlobalMem / (1024.0f * 1024.0f * 1024.0f));
        printf("  Memory Bus Width:                %d-bit\n", deviceProp.memoryBusWidth);
        printf("  L2 Cache Size:                   %d KB\n", deviceProp.l2CacheSize / 1024);

        // 4. 线程层次限制 (非常重要，决定了 <<<...>>> 怎么写)
        printf("  Max Threads per Block:           %d\n", deviceProp.maxThreadsPerBlock);
        printf("  Max Threads per SM:              %d\n", deviceProp.maxThreadsPerMultiProcessor);
        printf("  Warp Size:                       %d\n", deviceProp.warpSize);
        
        // 5. Shared Memory (性能优化的关键)
        printf("  Total Shared Mem per Block:      %lu KB\n", deviceProp.sharedMemPerBlock / 1024);
        printf("  Total Shared Mem per SM:         %lu KB\n", deviceProp.sharedMemPerMultiprocessor / 1024);
        
        printf("------------------------------------------------------\n");
    }
}