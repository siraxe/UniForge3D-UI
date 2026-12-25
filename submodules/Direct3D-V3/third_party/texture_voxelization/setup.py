from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="direct3d_texture_voxelization",
    ext_modules=[
        CUDAExtension(
            "direct3d_texture_voxelization",
            ["src/surface_cover.cu"],
            extra_compile_args={"nvcc": ["-O3", "--fmad=false"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
