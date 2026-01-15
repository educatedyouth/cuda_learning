#include <iostream>
#include <vector>
#include "../include/CudaKernels.h" 
#include "../include/cuda_utils.h"     
#include "../include/01_device_query.h" 
#include "../include/02_memory_transfer.h"
#include "../include/03_grid_stride.h"
#include "../include/04_2d_indexing.h"
#include "../include/05_matrix_mul.h"
#include "../include/06_warp_divergence.h"
#include "../include/07_aos_soa.h"
#include "../include/08_shared_memory.h"
#include "../include/09_grid_stride_shared.h"
#include "../include/10_constant_memory.h"
#include "../include/11_histogram.h"
#include "../include/12_reduce_shuffle.h"
#include "../include/13_min_max.h"
#include "../include/14_streams.h"
#include "../include/15_stream_order.h"
#include "../include/16_unified_vs_zerocopy.h"	
#include "../include/17_cublas_levels.h"
#include "../include/18_batched_gemm.h"
#include "../include/19_covariance.h"  
#include "../include/20_cufft_radar.h"
#include "../include/21_cufft_pipeline.h"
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
	// Level 2.2
	warpDivergenceDemo();
    // Level 3.1
    aosVsSoaDemo();
	// Level 3.2
	// sharedMemoryMatMulDemo();
	// Level 3.3
    run1DStencilDemo();
    constantMemoryDemo();
    // Level 4.2
	histogramDemo();
    // Level 4.3
    reduceDemo();
    // Level 4.3
	minMaxDemo();
	// Level 5.1
	streamDemo(); 
	streamOrderDemo();  
	// Level 5.2
	runMemoryTest();
    // Level 6.1
    cublasLevelsDemo();
    // Level 6.2
    batchedGemmDemo();
    // Level 6.3
    covarianceDemo();
	// Level 6.4
	cufftDemo();    
	// Level 6.5
	cufftPipelineDemo();    
    return 0;
}