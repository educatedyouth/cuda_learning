#include "cuda_runtime.h"
#include <stdio.h>
#include <vector> // 使用 vector 管理 Host 内存更现代、更安全
#include "../include/cuda_utils.h"      // 必须包含 CHECK 宏
#include "../include/02_memory_transfer.h"

void memoryTransferDemo() {
    // 1. 定义数据大小
    const int N = 256;
    const int bytes = N * sizeof(int);

    printf("[Memory Transfer] Starting...\n");

    // 2. 准备 Host 数据 (CPU)
    // 使用 std::vector 自动管理 CPU 内存，避免手动 new/delete
    std::vector<int> h_input(N);
    std::vector<int> h_output(N);

    // 初始化输入数据 (例如：0, 1, 2, ..., 255)
    for (int i = 0; i < N; ++i) {
        h_input[i] = i;
    }

    // 3. 分配 Device 内存 (GPU)
    // 注意：Device 指针必须手动管理
    int* d_data = nullptr;

    // 【关键点 1】为什么要用 (void**)&d_data？
    // d_data 本身是一个存储在 CPU 栈上的指针变量。
    // 我们需要 GPU 驱动去修改这个变量的值，把它指向 GPU 显存的一个地址。
    // 所以我们需要把 d_data 的地址 (&d_data) 传进去。
    CHECK(cudaMalloc((void**)&d_data, bytes));

    // 4. 数据传输：Host -> Device
    // 【关键点 2】cudaMemcpyKind 枚举值必须正确
    printf("Transferring data from Host to Device...\n");
    CHECK(cudaMemcpy(d_data, h_input.data(), bytes, cudaMemcpyHostToDevice));

    // --- 此时数据已经在显存里了，虽然我们没做计算，但它在那儿 ---

    // 5. 数据传输：Device -> Host
    // 我们把显存里的数据拷回 h_output，看看是不是还是那些数
    printf("Transferring data from Device to Host...\n");
    CHECK(cudaMemcpy(h_output.data(), d_data, bytes, cudaMemcpyDeviceToHost));

    // 6. 验证结果
    bool success = true;
    for (int i = 0; i < N; ++i) {
        if (h_output[i] != h_input[i]) {
            printf("Error at index %d: Expected %d, Got %d\n", i, h_input[i], h_output[i]);
            success = false;
            break; // 发现错误立即停止
        }
    }

    if (success) {
        printf("SUCCESS! Data verification passed.\n");
    }

    // 7. 释放 Device 内存
    // 永远记住：cudaMalloc 对应 cudaFree，没有垃圾回收器！
    CHECK(cudaFree(d_data));
}