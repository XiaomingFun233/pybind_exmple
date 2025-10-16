# setup.py
from setuptools import setup
from torch.utils.cpp_extension import CUDAExtension, BuildExtension

setup(
    name='moe_kernels',
    ext_modules=[
        CUDAExtension(
            name='moe_kernels',  # 编译后 import 的模块名
            sources=['moe_kernels.cu'],
            extra_compile_args={'cxx': ['-O3'], 'nvcc': ['-O3']}
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)