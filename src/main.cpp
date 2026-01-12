#include <iostream>
#include <vector>
#include "../include/CudaKernels.h" 
#include "../include/cuda_utils.h"     
#include "../include/01_device_query.h" 
#include "../include/02_memory_transfer.h"
#include "../include/03_grid_stride.h"
#include "../include/04_2d_indexing.h"
#include "../include/05_matrix_mul.h"
void change(int** a) {
    *a = (int*)malloc(sizeof(int) * 5);
    for (int i = 0; i < 5; i++) {
        (*a)[i] = i;
    }
}
int main() {
    std::cout << "[Main] Starting Device Query..." << std::endl;
    int* a = nullptr;
    int n = 4;
    a = (int *)malloc(sizeof(int) * n);
    for (int i = 0; i < 4; i++) {
        a[i] = i;
    }
    change(&a);
    
    // µ÷ÓÃ²éÑ¯Âß¼­
    queryDevice();

    std::cout << "[Main] Query finished." << std::endl;

    std::cout << "---------------------------------" << std::endl;

    // Level 1.2: Memory Transfer
    memoryTransferDemo();
    // Level 1.3
    gridStrideDemo();
    // Level 2.1
    matrixAdd2DDemo();
    matrixAdd2DGridStrideDemo();
    matrixMulDemo();
    matrixMulGeneralDemo();
    return 0;
}