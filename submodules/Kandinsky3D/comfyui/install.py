"""Run with ComfyUI's Python from the directory containing main.py."""
import argparse
from importlib.metadata import distributions
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--nodes-only", action="store_true", help="Use an existing Kandinsky3D installation")
args = parser.parse_args()

here = Path(__file__).resolve().parent
setup = here.parent
target = Path("custom_nodes") / "ComfyUI-Kandinsky3D"
if not Path("main.py").is_file() or not target.parent.is_dir():
    sys.exit("Run this command from the ComfyUI directory containing main.py and custom_nodes.")
if find_spec("torch") is None:
    sys.exit("Use the ComfyUI interpreter with CUDA PyTorch installed.")

python = sys.executable
if not args.nodes_only:
    # Refuse dependency conflicts before changing a shared ComfyUI environment.
    with tempfile.TemporaryDirectory() as tmp:
        constraints = Path(tmp) / "installed.txt"
        constraints.write_text("".join(f"{d.name}=={d.version}\n" for d in distributions()))
        if subprocess.call([python, "-m", "pip", "install", "-c", constraints,
                            "-r", setup / "requirements.txt"]):
            sys.exit("Dependency installation failed. For version conflicts see comfyui/README.md.")
    subprocess.check_call([python, setup / "build_extensions.py"])

subprocess.check_call([python, setup / "check_environment.py"])
target.mkdir(exist_ok=True)
shutil.copy2(here / "__init__.py", target)
shutil.copytree(here / "example_workflows", target / "example_workflows", dirs_exist_ok=True)
print(f"Installed {target}. Restart ComfyUI and open the Kandinsky3D workflow.")
