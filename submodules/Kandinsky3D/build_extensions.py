"""Build the inference extensions for the first visible GPU with the active Python."""
import os
from pathlib import Path
import subprocess
import sys
import sysconfig

import torch
from torch.utils.cpp_extension import CUDA_HOME
from kandinsky3d.build_config import configure_torch_arch_list

ROOT = Path(__file__).resolve().parent
if not CUDA_HOME:
    sys.exit("Set CUDA_HOME to the CUDA toolkit directory or put nvcc on PATH.")
os.environ["PATH"] = str(Path(CUDA_HOME) / "bin") + os.pathsep + os.environ["PATH"]

major, minor = torch.cuda.get_device_capability()
if major < 8:
    sys.exit("The geometry kernels require SM80 or later.")
detected_arch = f"{major}.{minor}"
arch_list = configure_torch_arch_list(os.environ, detected_arch)
os.environ.setdefault("MAX_JOBS", "2")
print(f"Building Kandinsky3D for detected SM {detected_arch} with TORCH_CUDA_ARCH_LIST={arch_list} using {CUDA_HOME}", flush=True)

pip = [sys.executable, "-m", "pip"]
install = [*pip, "install", "--no-build-isolation", "--no-deps", "--force-reinstall"]
if sys.platform == "win32":
    # Use the compiler already selected by the VS Native Tools prompt.
    os.environ.setdefault("DISTUTILS_USE_SDK", "1")
else:
    # Conda's toolkit and PyTorch's pip dependencies split the CUDA headers.
    headers = [Path(CUDA_HOME) / "targets/x86_64-linux/include",
               *Path(sysconfig.get_path("purelib")).glob("nvidia/*/include")]
    if os.environ.get("CPATH"):
        headers.append(os.environ["CPATH"])
    os.environ["CPATH"] = os.pathsep.join(map(str, headers))
    if detected_arch == "9.0" and os.getenv("KANDINSKY3D_BUILD_FA3", "1") == "1":
        if os.getenv("FA3_WHEEL"):
            subprocess.check_call([*install, os.environ["FA3_WHEEL"]])
        else:
            disabled = ("BACKWARD", "SM80", "FP8", "PAGEDKV", "APPENDKV", "SOFTCAP", "HDIM256", "PACKGQA")
            flags = {f"FLASH_ATTENTION_DISABLE_{name}": "TRUE" for name in disabled}
            subprocess.check_call([
                *install, "--no-cache-dir", "flash_attn_3 @ git+https://github.com/Dao-AILab/"
                "flash-attention.git@060c9188beec3a8b62b33a3bfa6d5d2d44975fab#subdirectory=hopper",
            ], env=dict(os.environ, **flags, FLASH_ATTENTION_FORCE_BUILD="TRUE", NVCC_THREADS="1"))
    elif detected_arch != "12.0":
        # FA2's installer selects the wheel for this Python, Torch and C++ ABI.
        subprocess.check_call([*install, "--no-cache-dir", "flash-attn==2.8.3"])

# FlexGEMM writes its bundled tuning cache to ~/.flex_gemm during setup.
subprocess.check_call([
    *install, "--no-cache-dir",
    "flex_gemm @ git+https://github.com/JeffreyXiang/FlexGEMM.git@b1965ad0ae4bc8488d13b5280afb54439ce27359",
], env=dict(os.environ, HOME=sys.prefix, USERPROFILE=sys.prefix))
subprocess.check_call([*install, ROOT / "kandinsky3d/ops", ROOT / "kandinsky3d"])
subprocess.check_call([*pip, "check"])
