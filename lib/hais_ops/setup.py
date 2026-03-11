# lib/hais_ops/setup.py
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension
import torch, os

# ------ 1. Build flags ------ #
cxx_flags = ['-std=c++17', '-O2']      # C++ sources
nvcc_flags = ['-std=c++17', '-O2']     # CUDA sources

# Optional: specify the GPU architecture explicitly to avoid extra PTX.
# 3080/3090/4090 = 8.6 | A100 = 8.0 | V100 = 7.0
arch = os.getenv("TORCH_CUDA_ARCH_LIST")
if not arch:                           # Only add a default when the user did not export one.
    nvcc_flags += ['-gencode=arch=compute_86,code=sm_86']

# ------ 2. Match the current PyTorch ABI ------ #
# Torch >= 1.12 typically uses _GLIBCXX_USE_CXX11_ABI=1 (GCC 5+).
abi_flag = "-D_GLIBCXX_USE_CXX11_ABI=1"
cxx_flags.append(abi_flag)
nvcc_flags.append(abi_flag)            # Apply the same ABI macro to CUDA compilation.

# ------ 3. Define the extension ------ #
ext_modules = [
    CUDAExtension(
        'HAIS_OP',
        [
            'src/hais_ops_api.cpp',
            'src/hais_ops.cpp',
            'src/cuda.cu'
        ],
        extra_compile_args={
            'cxx': cxx_flags,
            'nvcc': nvcc_flags
        }
    )
]

setup(
    name='HAIS_OP',
    ext_modules=ext_modules,
    cmdclass={'build_ext': BuildExtension}
)
