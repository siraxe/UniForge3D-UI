"""Build the four inference modules against the active PyTorch and CUDA installation."""

import os
import re
from pathlib import Path

import torch
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

ROOT = Path(__file__).resolve().parent
if "TORCH_CUDA_ARCH_LIST" not in os.environ and torch.cuda.is_available():
    major, minor = torch.cuda.get_device_capability()
    os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
arch = os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0")
# Keep wheels built for different Torch, CUDA or GPU versions distinct.
torch_version = torch.__version__.split("+")[0].replace(".", "")
cuda_version = torch.version.cuda.replace(".", "")
abi = int(torch._C._GLIBCXX_USE_CXX11_ABI)
sm = re.sub("[^a-z0-9]", "", arch.lower())


def extension(name, folder, files, *, includes=(), flags=None):
    return CUDAExtension(
        name,
        sources=[os.path.normpath(f"{folder}/{file}") for file in files],
        include_dirs=[str(ROOT / path) for path in (folder, *includes)],
        extra_compile_args=flags or {},
    )


setup(
    name="kandinsky3d-ops",
    license="Apache-2.0",
    version=f"0.1.5+torch{torch_version}.cu{cuda_version}.abi{abi}.sm{sm}",
    install_requires=[f"torch=={torch.__version__}"],
    packages=[],
    ext_modules=[
        extension("libmesh", "libmesh", ["fmc.cu", "simplify.cu", "geo.cu", "fps.cu", "libmesh.cpp"]),
        extension(
            "libsparse",
            "libsparse",
            ["../libmesh/bvh.cu", "pcd_attn.cu", "lattice_field.cu", "libsparse.cpp"],
            includes=("libmesh",),
        ),
        extension("librope", "curope", ["rope.cu"]),
        extension(
            "librepair_ops",
            "librepair_ops",
            ["bvh.cu", "intersect.cu", "repair.cu", "cell_background.cu", "cell_bk.cpp"],
            flags={"cxx": ["-O2"], "nvcc": ["-O1"]},
        ),
    ],
    cmdclass={"build_ext": BuildExtension},
)
