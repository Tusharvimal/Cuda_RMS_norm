#include <torch/extension.h>

__global__ void rms_norm_kernel(float *arr,int n, float* d_v_r, float* rms_acc){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    int val;
    if (tid < n){
        val = arr[tid]  * arr[tid];
        atomicAdd(&rms_acc[blockIdx.x], val);
    }
    __syncthreads()

    if(threadIdx.x == 0){
        rms_acc[blockIdx.x] = rms_acc[blockIdx.x] / n;
        rms_acc[blockIdx.x] = rms_acc[blockIdx.x] + 1e-6;
        rms_acc[blockIdx.x] = sqrt(rms_acc[blockIdx.x]);
    }

    __syncthreads();

    d_v_r[tid] = arr[tid] / rms_acc[blockIdx.x];
}

torch::Tensor rms_norm(float *arr, int dim1, int dim2, int dim3){
    auto output = torch::empty_like(arr);

    int n = dim1 * dim2 * dim3;
    int threads = dim3;
    int blocks = (n + threads - 1) / threads;
    float *rms_acc;

    cudaMalloc(&rms_acc, dim1 * dim2 * sizeof(float));
    cudaMemset(rms_acc, 0, dim1 * dim2 * sizeof(float));

    rms_norm_kernel<<<blocks, threads>>>(
        arr.data_ptr<float>(),
        n,
        output.data_ptr<float>(),
        rms_acc.data_ptr<float>()
    );

    return output;
}