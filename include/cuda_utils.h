#pragma once
#include <stdio.h>
#include <cstdlib> // for exit()

// 宏定义：CHECK_CUDA_ERROR
// 作用：包裹 CUDA API 调用。如果出错，打印文件名、行号、错误代码、错误原因，并强制退出程序。
#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) \
    { \
        printf("Error: %s:%d, ", __FILE__, __LINE__); \
        printf("code:%d, reason: %s\n", error, cudaGetErrorString(error)); \
        exit(1); \
    } \
}
