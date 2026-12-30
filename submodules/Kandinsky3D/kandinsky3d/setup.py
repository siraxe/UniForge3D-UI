"""Install the inference package from a checkout containing only kandinsky3d/."""

from setuptools import find_packages, setup

setup(
    name="kandinsky3d",
    version="0.1.1",
    license="Apache-2.0",
    packages=["kandinsky3d", *(f"kandinsky3d.{name}" for name in find_packages())],
    package_dir={"kandinsky3d": "."},
    package_data={"kandinsky3d.ops": ["*/*.cu", "*/*.cpp", "*/*.h", "*/*.cuh"]},
)
