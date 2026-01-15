#include <cuda_runtime.h>
#include <cufft.h>
#include <stdio.h>
#include <vector>
#include <cmath>
#include <algorithm> // for std::max
#include "../include/cuda_utils.h"
#include "../include/20_cufft_radar.h"
#include "device_launch_parameters.h"
// 简化的 Complex 乘法 Kernel (用于频域滤波)
// data *= scale (用于归一化)
// data *= filter (用于滤波，这里简化为只做 scale)
__global__ void frequencyDomainProcess(cufftComplex* data, float scale, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        // cuFFT 默认不做 1/N 归一化，我们需要手动做
        // 或者是做匹配滤波 H(f) * X(f)
        float s = scale;
        data[idx].x *= s;
        data[idx].y *= s;
    }
}

void cufftDemo() {
    printf("\n[cuFFT] Radar Pulse Processing Demo (R2C -> C2R)...\n");

    // =============================================================
    // 1. 定义参数
    // =============================================================
    int N = 8;              // 每个信号的长度 (采样点数)
    int BATCH = 3;          // 信号数量 (通道数/脉冲数)

    // R2C 变换后，复数频点的数量是 N/2 + 1
    int N_complex = N / 2 + 1;

    // =============================================================
    // 2. 内存分配
    // =============================================================
    // 注意：如果是 In-Place 变换，实数数组必须由 complex 的大小决定
    // 也就是 stride 要按复数对齐。但为了清晰，本例使用 Out-of-Place (输入输出分开)。

    size_t bytes_input = BATCH * N * sizeof(cufftReal);         // 实数输入
    size_t bytes_freq = BATCH * N_complex * sizeof(cufftComplex); // 复数频域

    std::vector<float> h_signal(BATCH * N);
    // 初始化：生成简单的正弦波 + 直流分量
    for (int b = 0; b < BATCH; b++) {
        for (int i = 0; i < N; i++) {
            // Batch 0: 频率 1; Batch 1: 频率 2; Batch 2: 直流
            float freq = (float)(b + 1);
            if (b == 2) freq = 0;
            h_signal[b * N + i] = cosf(2 * 3.14159f * freq * i / N);
        }
    }

    cufftReal* d_signal;     // 时域 (实数)
    cufftComplex* d_freq;    // 频域 (复数)
    cufftReal* d_output;     // 逆变换后的时域 (实数)

    CHECK(cudaMalloc(&d_signal, bytes_input));
    CHECK(cudaMalloc(&d_freq, bytes_freq));
    CHECK(cudaMalloc(&d_output, bytes_input));

    // H2D
    CHECK(cudaMemcpy(d_signal, h_signal.data(), bytes_input, cudaMemcpyHostToDevice));

    // =============================================================
    // 3. 创建 Plan (Batched R2C & C2R)
    // =============================================================
    cufftHandle plan_fwd, plan_inv;

    // ----------------- Forward Plan (R2C) -----------------
    // 我们使用 cufftPlanMany 来精确控制
    int rank = 1;                           // 1D FFT
    int n[] = { N };                        // 信号长度

    // 怎么读输入 (实数)?
    // 紧密排列: istride=1, idist=N
    int istride = 1;
    int idist = N;

    // 怎么写输出 (复数)?
    // 紧密排列: ostride=1, odist=N_complex (注意这里距离变成了复数长度)
    int ostride = 1;
    int odist = N_complex;

    // inembed/onembed 传 NULL 表示数据是连续压缩的 (Basic layout)
    CHECK_CUFFT(cufftPlanMany(
        &plan_fwd, rank, n,
        NULL, istride, idist, // Input layout
        NULL, ostride, odist, // Output layout
        CUFFT_R2C, BATCH
    ));

    // ----------------- Inverse Plan (C2R) -----------------
    // 注意：C2R 的输入是复数，输出是实数
    // 输入布局要匹配 Forward 的输出
    // 输出布局要匹配 Forward 的输入
    CHECK_CUFFT(cufftPlanMany(
        &plan_inv, rank, n,
        NULL, ostride, odist, // Input (Complex)
        NULL, istride, idist, // Output (Real)
        CUFFT_C2R, BATCH
    ));

    // =============================================================
    // 4. 执行流水线
    // =============================================================

    // Step A: Forward FFT (R2C)
    // ExecR2C: 输入是 Real 指针，输出是 Complex 指针
    CHECK_CUFFT(cufftExecR2C(plan_fwd, d_signal, d_freq));

    // Step B: 频域处理 (卷积/滤波/归一化)
    // 必做事项：cuFFT 的逆变换结果是放大 N 倍的。
    // 我们通常在这里乘 1/N。或者放在最后。
    // 这里我们对所有频点乘 1/N。
    int total_complex_elements = BATCH * N_complex;
    frequencyDomainProcess << <(total_complex_elements + 255) / 256, 256 >> > (
        d_freq, 1.0f / N, total_complex_elements
        );

    // Step C: Inverse FFT (C2R)
    // ExecC2R: 输入是 Complex 指针，输出是 Real 指针
    CHECK_CUFFT(cufftExecC2R(plan_inv, d_freq, d_output));

    CHECK(cudaDeviceSynchronize());

    // =============================================================
    // 5. 验证结果
    // =============================================================
    std::vector<float> h_output(BATCH * N);
    CHECK(cudaMemcpy(h_output.data(), d_output, bytes_input, cudaMemcpyDeviceToHost));

    printf("\nResults (First 4 samples of each batch):\n");
    for (int b = 0; b < BATCH; b++) {
        printf("Batch %d Input:  ", b);
        for (int i = 0; i < 4; i++) printf("%6.2f ", h_signal[b * N + i]);
        printf("\n");

        printf("Batch %d Output: ", b);
        for (int i = 0; i < 4; i++) printf("%6.2f ", h_output[b * N + i]);
        printf("\n");
        printf("------------------------\n");
    }

    // 清理
    cufftDestroy(plan_fwd);
    cufftDestroy(plan_inv);
    cudaFree(d_signal); cudaFree(d_freq); cudaFree(d_output);
}