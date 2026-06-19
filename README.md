# Fused RMSNorm CUDA Kernel

A custom CUDA kernel implementing RMSNorm, optimized through iterative GPU optimization techniques. Used in modern LLMs like LLaMA and Mistral, RMSNorm normalizes activations by their root mean square instead of mean and variance (as in LayerNorm), making it simpler and faster.

## What is RMSNorm?

Given an input vector x of size d, RMSNorm computes:

RMS(x) = sqrt(mean(x^2) + eps)
output = x / RMS(x)

## Optimizations Applied

Starting from a naive implementation using atomicAdd into global memory, three iterative optimizations were applied:

1. **Shared Memory** — moved per-row accumulation from global memory into shared memory, eliminating cross-block atomic contention
2. **Parallel Tree Reduction** — replaced serialized atomicAdd with a log2(dim3)-step tree reduction in shared memory, threads halve each round until 32 elements remain
3. **Warp Shuffle** — replaced the final 32-to-1 reduction steps with __shfl_down_sync, eliminating shared memory reads/writes and __syncthreads() barriers for the last 5 steps

## Benchmark Results

Tested on tensor shape (512, 32, 256) on NVIDIA GPU:

| Implementation | Time |
|---|---|
| Naive (atomicAdd, global memory) | ~714 us |
| After shared memory + tree reduction | ~76 us |
| After warp shuffle (this kernel) | ~59 us |
| PyTorch unfused reference | ~82 us |
| torch.nn.RMSNorm (PyTorch built-in) | ~50 us |

The custom kernel beats PyTorch's unfused reference and is within 18% of PyTorch's production fused implementation.

## Limitations

- Input tensor must be exactly 3-dimensional (dim1, dim2, dim3)
- Last dimension (dim3) must be a power of 2
- dim3 >= 64 required for the warp-shuffle reduction stage to work correctly
- Input tensor must be on CUDA (float32 only)

## Project Structure

- rms_norm_kernel.cu — PyTorch extension kernel (optimized, with shared memory + tree reduction + warp shuffle)
- binding.cpp — pybind11 bindings exposing the kernel to Python
- setup.py — build script using CUDAExtension
- test.py — correctness check and benchmark against unfused PyTorch reference and torch.nn.RMSNorm
- rmsnorm.cu — original standalone CUDA implementation (naive, atomicAdd into global memory)

## Build and Run

Build the extension:
pip setup.py install

Run correctness check and benchmark:
python test.py
