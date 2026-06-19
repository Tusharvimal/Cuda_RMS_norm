#include <torch/extension.h>

torch::Tensor rms_norm(torch::Tensor arr, int dim1, int dim2, int dim3);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m){
    m.def("rms_norm", &rms_norm,"RMS cuda implementation");
}