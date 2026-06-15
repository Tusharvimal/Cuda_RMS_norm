#include<iostream>
#include<assert.h>
#include<cmath>
#include<stdlib.h>

using namespace std;

__global__ void rmsnorm(float *arr, int dim1, int dim2, int dim3,int n, float* d_v_r, float* rms_acc){
    int tid = blockIdx.x * blockDim.x + threadIdx.x;

    float val;
    if (tid < n){
        val = arr[tid]*arr[tid];
        atomicAdd(&rms_acc[blockIdx.x], val);
    }
    __syncthreads();
    if(threadIdx.x == 0){
        rms_acc[blockIdx.x] /= dim3;
        rms_acc[blockIdx.x] += 1e-6f;
        rms_acc[blockIdx.x] = sqrt(rms_acc[blockIdx.x]);
    }

    __syncthreads();

    d_v_r[tid] = arr[tid] / rms_acc[blockIdx.x];
}

void initialize_vector(float *arr, int dim1, int dim2, int dim3){
    float data[2][2][3] = {
        {{-0.1588f,  0.1681f, -0.9555f}, {0.7445f,  1.1955f, 0.4380f}},
        {{ 0.3749f, 0.1891f,  -0.6792f}, { -0.6229f,  -1.0483f,  -0.9795f}}
    };

    for(int i = 0; i < dim1; i++){
        for(int j = 0; j < dim2; j++){
            for(int k = 0;k < dim3; k++){
                arr[i*(dim2*dim3) + j*(dim3) + k] = data[i][j][k];
            }
        }
    }
}

int main(){

    int dim1 = 2, dim2 = 2, dim3 = 3;
    int total_elements = dim1 * dim2 * dim3;
    size_t bytes = total_elements * sizeof(float);

    float *h_v, *h_v_r;
    float *d_v, *d_v_r;
    float *rms_acc;

    h_v = (float*)malloc(bytes);
    h_v_r = (float*)malloc(bytes);

    cudaMalloc(&d_v, bytes);
    cudaMalloc(&d_v_r, bytes);
    cudaMalloc(&rms_acc, dim1*dim2*sizeof(float));
    cudaMemset(rms_acc, 0, dim1*dim2*sizeof(float));

    initialize_vector(h_v, dim1, dim2, dim3);

    cudaMemcpy(d_v, h_v, bytes, cudaMemcpyHostToDevice);

    // kernel initialization 
    int TB_SIZE = 3;
    int GRID_SIZE = (int)ceil((float)total_elements / TB_SIZE);

    rmsnorm<<<GRID_SIZE, TB_SIZE>>>(d_v, dim1, dim2, dim3, total_elements, d_v_r, rms_acc);
    
    cudaMemcpy(h_v_r, d_v_r, bytes, cudaMemcpyDeviceToHost);

    for(int i = 0; i< dim1; i++){
        for(int j = 0; j< dim2; j++){
            for(int k = 0; k < dim3; k++){
                cout << h_v_r[i*(dim2*dim3) + j*(dim3) + k] << " ";
            }
            cout<< endl;
        }
        cout<< endl;
    }

    cudaFree(d_v);
    cudaFree(d_v_r);

    free(h_v);
    free(h_v_r);
    cout <<"This is working"<< endl;
    return 0;
}