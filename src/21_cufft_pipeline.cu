#include <cuda_runtime.h>
#include <cufft.h>
#include <stdio.h>
#include <vector>
#include <cmath>
#include "../include/cuda_utils.h" // 假设你之前的宏都在这里
#include "device_launch_parameters.h"
// 简单的归一化 Kernel：乘以 1/N
__global__ void normalizeKernel(float* data, int size, float scale) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        data[idx] *= scale;
    }
}

void cufftPipelineDemo() {
    printf("\n[Pipeline FFT] Processing 16 Frames with 4 Streams...\n");

    // ==========================================
    // 1. 参数定义
    // ==========================================
    int n_frames = 16;       // 总帧数
    int n_points = 8;        // 每帧 8 个点
    int n_streams = 4;       // 使用 4 个流
    int complex_size = n_points / 2 + 1; // R2C 输出的复数个数 (5)

    size_t bytes_in = n_frames * n_points * sizeof(float);
    size_t bytes_complex = n_frames * complex_size * sizeof(cufftComplex);

    // ==========================================
    // 2. 资源分配 (必须使用 Pinned Memory)
    // ==========================================
    float* h_input, * h_output;
    float* d_input, * d_output;
    cufftComplex* d_freq;

    // Host Pinned Memory (关键！否则无法异步)
    CHECK(cudaMallocHost((void**)&h_input, bytes_in));
    CHECK(cudaMallocHost((void**)&h_output, bytes_in));

    // Device Memory
    CHECK(cudaMalloc(&d_input, bytes_in));
    CHECK(cudaMalloc(&d_output, bytes_in));
    CHECK(cudaMalloc(&d_freq, bytes_complex));

    // 初始化数据：简单的 Cos 波
    printf("Initializing Data...\n");
    for (int i = 0; i < n_frames * n_points; ++i) {
        // 模拟一个简单的信号：所有帧都是 cos 波，方便肉眼看
        h_input[i] = cosf(2 * 3.14159f * i / n_points);
        // 也可以让每一帧不一样： h_input[i] = (float)i;
    }
    // 清空输出
    memset(h_output, 0, bytes_in);

    // ==========================================
    // 3. 创建流与 Plan
    // ==========================================
    cudaStream_t streams[4];
    for (int i = 0; i < n_streams; ++i) {
        CHECK(cudaStreamCreate(&streams[i]));
    }

    cufftHandle plan_fwd, plan_inv;
    // 创建一个处理 "1帧" 的 Plan
    // 为什么 Batch=1？因为我们要在循环里把每一帧分发给不同的流
    CHECK_CUFFT(cufftPlan1d(&plan_fwd, n_points, CUFFT_R2C, 1));
    CHECK_CUFFT(cufftPlan1d(&plan_inv, n_points, CUFFT_C2R, 1));

    // ==========================================
    // 4. 核心流水线 (Depth-First Loop)
    // ==========================================
    printf("Launching Pipeline...\n");

    for (int i = 0; i < n_frames; ++i) {
        // 轮询选择流：0, 1, 2, 3, 0, 1 ...
        int stream_idx = i % n_streams;
        cudaStream_t current_stream = streams[stream_idx];

        // 计算当前帧在显存中的偏移量
        int offset_in = i * n_points;           // float 偏移
        int offset_freq = i * complex_size;     // complex 偏移

        // -----------------------------------------------------------
        // Step 1: H2D (异步拷贝) -> 放入 current_stream
        // -----------------------------------------------------------
        CHECK(cudaMemcpyAsync(
            &d_input[offset_in], // 目标：第 i 帧的显存位置
            &h_input[offset_in], // 源头：第 i 帧的内存位置
            n_points * sizeof(float),
            cudaMemcpyHostToDevice,
            current_stream       // 关键！
        ));

        // -----------------------------------------------------------
        // Step 2: Forward FFT (R2C)
        // -----------------------------------------------------------
        // 必须先告诉 Plan：“接下来的 Exec 属于 current_stream”
        CHECK_CUFFT(cufftSetStream(plan_fwd, current_stream));

        CHECK_CUFFT(cufftExecR2C(
            plan_fwd,
            &d_input[offset_in],
            &d_freq[offset_freq]
        ));

        // -----------------------------------------------------------
        // Step 3: Inverse FFT (C2R)
        // -----------------------------------------------------------
        // 模拟处理：这里直接逆变换回去，不做滤波
        CHECK_CUFFT(cufftSetStream(plan_inv, current_stream));

        CHECK_CUFFT(cufftExecC2R(
            plan_inv,
            &d_freq[offset_freq],
            &d_output[offset_in] // 结果写到 output 数组
        ));

        // -----------------------------------------------------------
        // Step 4: Normalization (归一化)
        // -----------------------------------------------------------
        // cuFFT 逆变换后幅值会放大 N 倍，必须乘 1/N
        // 这个 Kernel 也会排进 current_stream
        normalizeKernel << < (n_points + 31) / 32, 32, 0, current_stream >> > (
            &d_output[offset_in],
            n_points,
            1.0f / n_points
            );

        // -----------------------------------------------------------
        // Step 5: D2H (异步拷贝)
        // -----------------------------------------------------------
        CHECK(cudaMemcpyAsync(
            &h_output[offset_in],
            &d_output[offset_in],
            n_points * sizeof(float),
            cudaMemcpyDeviceToHost,
            current_stream
        ));
    }

    // ==========================================
    // 5. 同步与清理
    // ==========================================
    // 此时 CPU早已跑完循环，GPU正在疯狂并行处理
    CHECK(cudaDeviceSynchronize());
    printf("Pipeline Finished.\n");

    // ==========================================
    // 6. 结果对比验证
    // ==========================================
    printf("\nVerifying Data (Sample Check)...\n");
    float max_error = 0.0f;
    for (int i = 0; i < n_frames * n_points; ++i) {
        float diff = fabs(h_input[i] - h_output[i]);
        if (diff > max_error) max_error = diff;
    }

    printf("Max Error: %e\n", max_error);
    if (max_error < 1e-5) {
        printf("SUCCESS! Input and Output match.\n");
    }
    else {
        printf("FAILED! Error is too large.\n");
    }

    // 打印第一帧对比看看
    printf("\nFrame 0 Data Check:\n");
    printf("Index | Original | Processed\n");
    printf("------+----------+----------\n");
    for (int j = 0; j < 8; ++j) {
        printf("  %d   |  %6.3f  |  %6.3f\n",
            j, h_input[j], h_output[j]);
    }

    // 资源释放
    cufftDestroy(plan_fwd);
    cufftDestroy(plan_inv);
    for (int i = 0; i < n_streams; i++) cudaStreamDestroy(streams[i]);
    cudaFreeHost(h_input); cudaFreeHost(h_output);
    cudaFree(d_input); cudaFree(d_output); cudaFree(d_freq);
}