#include <torch/extension.h>

__global__ void rms_norm_kernel(float *arr,int dim3, float* d_v_r){
    extern __shared__ float arr_cpy[];
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    if (threadIdx.x < dim3){
        arr_cpy[threadIdx.x] = arr[tid];
    }
    __syncthreads();

    if (threadIdx.x < dim3){
        arr_cpy[threadIdx.x] = arr_cpy[threadIdx.x]  * arr_cpy[threadIdx.x];
        // atomicAdd(&rms_acc, val);
    }
    __syncthreads();

    for(int i = dim3/2; i >= 32; i/= 2){
        if (threadIdx.x < i){
            arr_cpy[threadIdx.x] += arr_cpy[threadIdx.x + i];
        }
        __syncthreads();
    }

    if (threadIdx.x < 32){

        float val = arr_cpy[threadIdx.x];
        for(int offset = 16; offset > 0; offset/=2){
            val += __shfl_down_sync(0xffffffff, val ,offset);
        }
        if(threadIdx.x == 0){
            arr_cpy[0] = val;
        }
    }
    __syncthreads();

    if(threadIdx.x == 0){
        arr_cpy[0] = arr_cpy[0] / dim3;
        arr_cpy[0] = arr_cpy[0] + 1e-6;
        arr_cpy[0] = sqrt(arr_cpy[0]);
    }

    __syncthreads();

    d_v_r[tid] = arr[tid] / arr_cpy[0];
}

torch::Tensor rms_norm(torch::Tensor arr, int dim1, int dim2, int dim3){
    auto output = torch::empty_like(arr);

    int n = dim1 * dim2 * dim3;
    int threads = dim3;
    int blocks = (n + threads - 1) / threads;

    rms_norm_kernel<<<blocks, threads, dim3 * sizeof(float)>>>(
        arr.data_ptr<float>(),
        dim3,
        output.data_ptr<float>()
    );


    return output;
}