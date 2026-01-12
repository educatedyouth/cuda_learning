#pragma once

// 这是一个封装函数，用于在 .cu 文件中启动 GPU 核函数
// main.cpp 只需要调用这个普通函数，不需要了解 GPU 细节
void launchVectorAdd(const int* a, const int* b, int* c, int size);