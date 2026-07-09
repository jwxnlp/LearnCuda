#include <cuda_runtime_api.h>
#include <memory.h>
#include <cstdlib>
#include <ctime>
#include <stdio.h>
#include <iostream>
#include <chrono>


__global__ void vecAdd(float *A, float *B, float *C, int vectorLength) {
    // calculate which element this thread is responsible for computing
    int workIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if(workIdx < vectorLength) {
        C[workIdx] = A[workIdx] + B[workIdx];
    }
}

void serialVecAdd(float *A, float *B, float *C, int vectorLength) {
    for(int i = 0; i < vectorLength; i++) {
        C[i] = A[i] + B[i];
    }
}

bool vectorApproximatelyEqual(float *A, float *B, int length, float epsilon=0.00001) {
    for(int i = 0; i < length; i++) {
        if(fabs(A[i] - B[i]) > epsilon) {
            printf("Index %d mismatch: %f != %f", i, A[i], B[i]);
            return false;
        }
    }
    return true;
}

void initArray(float *A, int length) {
    std::srand(std::time({}));
    for(int i = 0; i < length; i++) {
        A[i] = rand() / (float)RAND_MAX;
    }
}

void explicitMemExample(int vectorLength) {
    // pointers to memory vectors
    float *A = nullptr;
    float *B = nullptr;
    float *C = nullptr;
    float *comparisonResult = (float*)malloc(vectorLength*sizeof(float));

    // use unified memory to allocate buffers
    cudaMallocHost(&A, vectorLength*sizeof(float));
    cudaMallocHost(&B, vectorLength*sizeof(float));
    cudaMallocHost(&C, vectorLength*sizeof(float));

    // initialize vectorts on the host
    initArray(A, vectorLength);
    initArray(B, vectorLength);

    float *devA = nullptr;
    float *devB = nullptr;
    float *devC = nullptr;

    cudaMalloc(&devA, vectorLength*sizeof(float));
    cudaMalloc(&devB, vectorLength*sizeof(float));
    cudaMalloc(&devC, vectorLength*sizeof(float));

    // GPU Execution
    //+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    auto start = std::chrono::high_resolution_clock::now();

    // copy from host to device
    cudaMemcpy(devA, A, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemcpy(devB, B, vectorLength*sizeof(float), cudaMemcpyDefault);
    cudaMemset(devC, 0, vectorLength*sizeof(float));

    // Launch the kernel. Unified memory will make sure A, B, C are
    // accessible to the GPU
    int threads = 256*2;
    int blocks = (vectorLength + threads - 1) / threads;
    
    vecAdd<<<blocks, threads>>>(devA, devB, devC, vectorLength);
    // wait for the kernel to complete execution
    cudaDeviceSynchronize();

    cudaMemcpy(C, devC, vectorLength*sizeof(float), cudaMemcpyDefault);


    auto end = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "Kernel execution time: " << elapsed << " ms" << std::endl;

    // CPU Execution
    //++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
    start = std::chrono::high_resolution_clock::now();

    // perform computation serially on cpu for comparison
    serialVecAdd(A, B, comparisonResult, vectorLength);

    end = std::chrono::high_resolution_clock::now();
    elapsed = std::chrono::duration<double, std::milli>(end - start).count();
    std::cout << "cpu execution time: " << elapsed << " ms" << std::endl;

    // confirm that cpu and gpu got the same answer
    if(vectorApproximatelyEqual(C, comparisonResult, vectorLength)) {
        printf("Unified Memory: CPU and GPU answers match\n");
    } else {
        printf("Unified Memory: Error - CPU and GPU answers do not match\n");
    }

    // clean up
    cudaFreeHost(A);
    cudaFreeHost(B);
    cudaFreeHost(C);
    cudaFree(devA);
    cudaFree(devC);
    cudaFree(devC);
    free(comparisonResult);

}

int main(int argc, char **argv) {
    int vectorLength = 1024;
    if(argc >= 2) {
        vectorLength = std::atoi(argv[1]);
    }
    explicitMemExample(vectorLength);
    std::cout << "--- length of vector: " << vectorLength << std::endl;
    return 0;
}