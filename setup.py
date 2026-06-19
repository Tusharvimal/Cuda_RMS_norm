from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name = 'rms_norm',
    ext_modules = [
        CUDAExtension(
            name = 'rms_norm', 
            sources = ['rms_norm_kernel.cu', 'binding.cpp']
        )
    ],
    cmdclass= {'build_ext': BuildExtension}
)