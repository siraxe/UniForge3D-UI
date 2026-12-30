"""Compare installed FP16 attention backends without weights or a pipeline run."""
import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
from importlib.util import find_spec

import kandinsky3d  # Load venv defaults before Torch selects its allocator.
import torch


def measure(fn, *args):
    fn(*args)
    torch.cuda.synchronize()
    samples = []
    for _ in range(5):
        start = time.perf_counter()
        fn(*args)
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples)


@torch.inference_mode()
def benchmark():
    from kandinsky3d.nn.dit import inference_stack as dit
    from kandinsky3d.nn.vae import inference_stack as vae
    from kandinsky3d.runtime.flash_attn_backend import sdpa_context

    torch.manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.float16)

    dit_ms = vae_ms = 0
    # Representative coarse/detail shapes. Image and active voxel counts vary by input.
    for n, d, image, steps, voxels, radius, chunks in (
        (7471, 96, 2309, 50, 17753, 2048, 1),
        (32768, 144, 1951, 30, 81921, 8192, 8),
    ):
        q, k, v, cross = rand(4, n, 12, d)
        for tokens, weight in ((image, steps), (5, round(steps * 0.75))):
            kc, vc = rand(2, tokens, 12, d)
            layout = dit.BranchLayout.build(q[None], [kc])
            dit_ms += weight * measure(dit.paired_attention, q, k, v, cross, kc, vc, layout)
        del q, k, v, cross
        order = torch.randperm(voxels, device="cuda")
        with sdpa_context(order.device, dense=True):
            vae_ms += 16 * measure(vae.flash_self, rand(1, n, 3, 24, 48))
            # QK normalization packs K. V remains a slice of the KV projection.
            k, v = rand(1, n, 24, 48), rand(1, n, 48, 48)[:, :, 24:]
            vae_ms += chunks * measure(vae.occupancy_attention, rand(1, 262144, 24, 48), k, v)
            vae_ms += 2 * measure(vae.flash_cross, rand(1, voxels, 24, 48), k, v)
        cu = torch.tensor([0, voxels], device="cuda", dtype=torch.int32)
        with sdpa_context(order.device):
            vae_ms += 8 * measure(vae.sp.sparse_windowed_sdp, rand(voxels, 3, 16, 48),
                                  order, order.argsort(), cu, voxels, radius)
    print(dit_ms, vae_ms)


def choose_backends(env):
    # Each worker imports the pipeline after selecting its backend.
    backends = ["kandi", "sdpa"]
    if find_spec("flash_attn") is not None:
        backends.append("fa2")
    if torch.cuda.get_device_capability() == (9, 0) and find_spec("flash_attn_interface") is not None:
        backends.append("fa3")
    print(torch.cuda.get_device_name(), "- weighted attention times in ms (lower is better)")
    scores = {}
    for name in backends:
        worker = dict(env, KANDINSKY3D_DIT_FLASH_BACKEND=name, KANDINSKY3D_VAE_FLASH_BACKEND=name)
        result = subprocess.run([sys.executable, __file__, "--worker"], env=worker, stdout=subprocess.PIPE, text=True)
        if result.returncode:
            print(name, "failed, excluded")
            continue
        scores[name] = tuple(map(float, result.stdout.splitlines()[-1].split()))
        print(f"{name:6}  DiT {scores[name][0]:.1f}  VAE {scores[name][1]:.1f}", flush=True)
    if not scores:
        sys.exit("No working attention backend")
    return [min(scores, key=lambda name: scores[name][i]) for i in range(2)]


def save_defaults(defaults):
    # Validate in a fresh process before replacing a working configuration.
    check = Path(__file__).with_name("check_environment.py")
    subprocess.check_call([sys.executable, check], cwd=sys.prefix, env={**os.environ, **defaults})
    if (Path(sys.prefix) / "conda-meta").is_dir():
        subprocess.check_call([
            os.getenv("CONDA_EXE", "conda"), "env", "config", "vars", "set", "--prefix", sys.prefix,
            *(f"{key}={value}" for key, value in defaults.items()),
        ])
        return
    if sys.prefix == sys.base_prefix:
        sys.exit("Saving defaults requires a venv or Conda environment.")
    path = Path(sys.prefix) / "kandinsky3d.json"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(defaults, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    print(f"Saved Kandinsky3D defaults in {path}")


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        benchmark()
        sys.exit()
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--save", action="store_true", help="Test and save the benchmark winners")
    mode.add_argument("--set", nargs=2, metavar=("DIT", "VAE"), choices=("kandi", "fa2", "fa3", "sdpa", "auto"),
                      help="Test and save two named backends without benchmarking")
    args = parser.parse_args()
    defaults = {}
    if sys.prefix != sys.base_prefix:
        defaults = {
            "PYTORCH_CUDA_ALLOC_CONF": "backend:cudaMallocAsync" if sys.platform == "win32" else "expandable_segments:True",
            "FLEX_GEMM_AUTOTUNE_CACHE_PATH": str(Path(sys.prefix) / ".flex_gemm/autotune_cache.json"),
        }
    # Pass allocator settings to new processes before Torch is imported.
    dit, vae = args.set or choose_backends({**os.environ, **defaults} if args.save else os.environ)
    for stage, name in (("DIT", dit), ("VAE", vae)):
        key = f"KANDINSKY3D_{stage}_FLASH_BACKEND"
        defaults[key] = name
        print(f"{key}={name}", flush=True)
    if args.save or args.set:
        save_defaults(defaults)
