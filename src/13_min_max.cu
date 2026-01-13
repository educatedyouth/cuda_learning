#include "cuda_runtime.h"
#include <stdio.h>
#include <vector>
#include <cfloat> // for FLT_MAX
#include <cmath>  // for fmaxf, fminf
#include "../include/cuda_utils.h"
#include "../include/13_min_max.h"
#include "device_launch_parameters.h"
#define BLOCK_SIZE 256
#define WARP_SIZE 32

// =========================================================
// 工具函数：手写浮点数原子操作 (CAS Loop)
// =========================================================

// 浮点数原子最大值
__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    int* addr_as_int = (int*)addr;
    int old = *addr_as_int, assumed; // 1. 先偷看一眼，old = 10.0 (的int位表示)
    do {
        assumed = old; // 2. 拍个快照：我认为现在的内存值应该是 10.0
        // 3. 逻辑检查：我要更新的值(20.0) 真的比 内存里的值(10.0) 大吗？
        // 注意：比较大小必须把比特位转回 float 才能比！
        if (__int_as_float(assumed) >= val) {
            break; // 如果内存里已经是 30.0 了，那我这 20.0 就不需要更新了，直接退出
        }
        // 4. 尝试提交 (关键一步！)
        // 意思是：如果内存里还是 10.0 (assumed)，就把它改成 20.0。
        // 如果内存里不是 10.0 了（比如被线程 B 瞬间改成了 15.0），那就别改，把 15.0 返回给我。
        old = atomicCAS(addr_as_int, assumed, __float_as_int(val));
        // 5. 循环判断
        // 如果 old == assumed，说明 atomicCAS 成功修改了，循环结束。
        // 如果 old != assumed，说明被人抢先了！
        // 此时 old 已经被更新成了 15.0（最新值）。
        // 带着这个 15.0，回到 do 开头，再次尝试比较 20.0 >= 15.0 ...
    } while (assumed != old);
}

// 浮点数原子最小值
__device__ __forceinline__ void atomicMinFloat(float* addr, float val) {
    int* addr_as_int = (int*)addr;
    int old = *addr_as_int, assumed;
    do {
        assumed = old;
        // 只有当 val 比当前值小时，才尝试交换
        if (__int_as_float(assumed) <= val) break;
        old = atomicCAS(addr_as_int, assumed, __float_as_int(val));
    } while (assumed != old);
}

// =========================================================
// Warp 级规约 (Shuffle)
// =========================================================

__inline__ __device__ float warpReduceMax(float val) {
    // 这里的逻辑和 Sum 一模一样，只是把 + 换成了 fmaxf
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 16));
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 8));
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 4));
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 2));
    val = fmaxf(val, __shfl_down_sync(0xffffffff, val, 1));
    return val;
}

__inline__ __device__ float warpReduceMin(float val) {
    val = fminf(val, __shfl_down_sync(0xffffffff, val, 16));
    val = fminf(val, __shfl_down_sync(0xffffffff, val, 8));
    val = fminf(val, __shfl_down_sync(0xffffffff, val, 4));
    val = fminf(val, __shfl_down_sync(0xffffffff, val, 2));
    val = fminf(val, __shfl_down_sync(0xffffffff, val, 1));
    return val;
}

// =========================================================
// Kernel: Reduce Max
// =========================================================
__global__ void reduceMaxKernel(const float* in, float* out, int n) {
    static __shared__ float shared[WARP_SIZE];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    // 【关键点 1】初始值必须是负无穷
    float val = -FLT_MAX;

    // Grid-Stride Loop
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        val = fmaxf(val, in[i]);
    }

    // Warp Reduce
    val = warpReduceMax(val);

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    // Block Reduce
    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : -FLT_MAX;
    if (wid == 0) val = warpReduceMax(val);

    // 【关键点 2】使用手写的 Atomic Max
    if (threadIdx.x == 0) {
        atomicMaxFloat(out, val);
    }
}

// =========================================================
// Kernel: Reduce Min
// =========================================================
__global__ void reduceMinKernel(const float* in, float* out, int n) {
    static __shared__ float shared[WARP_SIZE];
    int lane = threadIdx.x % WARP_SIZE;
    int wid = threadIdx.x / WARP_SIZE;

    // 【关键点 1】初始值必须是正无穷
    float val = FLT_MAX;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        val = fminf(val, in[i]);
    }

    val = warpReduceMin(val);

    if (lane == 0) shared[wid] = val;
    __syncthreads();

    val = (threadIdx.x < blockDim.x / WARP_SIZE) ? shared[lane] : FLT_MAX;
    if (wid == 0) val = warpReduceMin(val);

    // 【关键点 2】使用手写的 Atomic Min
    if (threadIdx.x == 0) {
        atomicMinFloat(out, val);
    }
}

// =========================================================
// Host 调用代码
// =========================================================
void minMaxDemo() {
    printf("\n[Min/Max Reduction] Starting...\n");
    int N = 10000000;
    size_t bytes = N * sizeof(float);

    // 1. 数据准备
    // 我们可以特意埋几个极大极小值进去验证
    std::vector<float> h_in(N);
    for (int i = 0; i < N; i++) h_in[i] = (float)(i % 1000); // 0~999

    // 埋雷 (答案)
    h_in[1234] = 99999.0f;  // Max
    h_in[5678] = -99999.0f; // Min

    float* d_in, * d_out_max, * d_out_min;
    CHECK(cudaMalloc((void**)&d_in, bytes));
    CHECK(cudaMalloc((void**)&d_out_max, sizeof(float)));
    CHECK(cudaMalloc((void**)&d_out_min, sizeof(float)));

    CHECK(cudaMemcpy(d_in, h_in.data(), bytes, cudaMemcpyHostToDevice));

    // 2. 初始化输出内存
    // Max 的结果初值要设为 -INF，Min 的结果初值要设为 +INF
    // 这样 Global Atomic 才能正确工作
    float init_max = -FLT_MAX;
    float init_min = FLT_MAX;
    CHECK(cudaMemcpy(d_out_max, &init_max, sizeof(float), cudaMemcpyHostToDevice));
    CHECK(cudaMemcpy(d_out_min, &init_min, sizeof(float), cudaMemcpyHostToDevice));

    dim3 block(BLOCK_SIZE);
    dim3 grid(1024); // 足够填满 GPU

    // 3. 运行 Max Kernel
    reduceMaxKernel << <grid, block >> > (d_in, d_out_max, N);

    // 4. 运行 Min Kernel
    reduceMinKernel << <grid, block >> > (d_in, d_out_min, N);

    CHECK(cudaDeviceSynchronize());

    // 5. 验证
    float h_max, h_min;
    CHECK(cudaMemcpy(&h_max, d_out_max, sizeof(float), cudaMemcpyDeviceToHost));
    CHECK(cudaMemcpy(&h_min, d_out_min, sizeof(float), cudaMemcpyDeviceToHost));

    printf("Found Max: %.2f (Expected: 99999.00)\n", h_max);
    printf("Found Min: %.2f (Expected: -99999.00)\n", h_min);

    if (h_max == 99999.0f && h_min == -99999.0f) {
        printf("SUCCESS! Min/Max reduction correct.\n");
    }
    else {
        printf("FAILED.\n");
    }

    CHECK(cudaFree(d_in)); CHECK(cudaFree(d_out_max)); CHECK(cudaFree(d_out_min));
}