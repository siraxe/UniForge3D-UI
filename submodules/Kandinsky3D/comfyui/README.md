# Kandinsky3D for ComfyUI

Generate a mesh from a single image, save a GLB and inspect it in ComfyUI's
3D viewer. This extension uses the installed Kandinsky3D pipeline and ComfyUI's
[V3 node API](https://docs.comfy.org/custom-nodes/v3_migration).

## Install

Stop ComfyUI. From the directory containing its `main.py`, use **the Python
that runs ComfyUI**. Replace `../Kandinsky3D` with the path to this checkout.

```sh
python ../Kandinsky3D/comfyui/install.py
```

You need CUDA PyTorch, Git, Python development headers, the CUDA toolkit
with `nvcc` and a compatible C++ compiler. On Windows run the command in
the **x64 Native Tools Command Prompt for VS 2022**. See the
[build prerequisites](../README.md#python-venv).

The installer constrains dependency resolution to your installed versions,
builds the native extensions for the first visible GPU, tests them and copies
the nodes and example into `custom_nodes/ComfyUI-Kandinsky3D`. The build reinstalls
Kandinsky3D, FlexGEMM and any GPU-specific FlashAttention package it needs.
If Kandinsky3D already works in this Python, add `--nodes-only` to skip dependencies
and compilation. Run it again to refresh the nodes after an update.

### If the dependencies conflict

Keep your existing environment intact. In a clean ComfyUI checkout, create
and activate a Python 3.12 venv. On Linux use `python3.12 -m venv .venv` and
`source .venv/bin/activate`. On Windows use `py -3.12 -m venv .venv` and
`.venv\Scripts\activate.bat`. Install both sets of requirements together.

```sh
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt -r ../Kandinsky3D/requirements.txt
python ../Kandinsky3D/comfyui/install.py
```

## Generate a mesh

Obtain a geometry snapshot from the model owner. Enter its local directory or
confirmed Hub ID in **Load Kandinsky3D** under `model`; there is no assumed
default model ID. DINOv3 ViT-H+ is gated: request access to
[the upstream repository](https://huggingface.co/facebook/dinov3-vith16plus-pretrain-lvd1689m)
and run `hf auth login`. Keep credentials out of workflows.

Start ComfyUI from the same environment. These commands set the
[CUDA allocator](../README.md#run-the-script) before Torch starts.
`--disable-cuda-malloc` prevents ComfyUI from appending a second allocator
setting. Kandinsky3D manages staged CPU/GPU placement itself.

**Linux**

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python main.py --disable-cuda-malloc --cache-classic --disable-dynamic-vram
```

**Windows Command Prompt**

```bat
set "PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync"
python main.py --disable-cuda-malloc --cache-classic --disable-dynamic-vram
```

1. Open **Templates → Extensions → ComfyUI-Kandinsky3D → Kandinsky3D** or drag
   [Kandinsky3D.json](example_workflows/Kandinsky3D.json) onto the canvas.
2. In **Load Image**, choose one image. Connect both outputs.
   White in `MASK` means transparent (`alpha = 1 - mask`). Invert foreground
   masks first. With Load Image's empty placeholder mask, Kandinsky3D runs
   the pinned RMBG-2.0 background remover; Hub access is required on first use.
3. Set the seed, coarse steps, detail steps and target faces. The example uses
   50 and 30 steps on a 2048 grid and requests 1,500,000 faces before cleanup.
   Set either step count or the face target to `0` to use its checkpoint value.
4. Click **Run**. Orbit the result in **Preview 3D (Advanced)**. The collapsed
   camera node sets its initial view. Find the numbered GLB in `output/3d/`.
   With the seed fixed, changing only `filename_prefix` reuses the cached mesh.

Weights load on first use and stay in ComfyUI's cache between runs. To release
them, restart ComfyUI or clear its execution cache with `POST /free` and
`{"free_memory": true, "unload_models": true}`. This clears other workflows too.
Progress covers the two sampling stages. Cancellation takes effect at step
boundaries. Decoding, repair and export may have to finish first.

## Tested environments

Tested with [ComfyUI v0.49.2](https://github.com/Comfy-Org/ComfyUI/tree/7eab59be245c66aeed421b7999020c748e44399a),
frontend 1.61.21 and PyTorch 2.7.1+cu128 on Windows 11 (RTX 5080 16 GB,
Python 3.12.11, triton-windows 3.3.1.post21) and Ubuntu 22.04 (H100 80 GB,
Python 3.12.16, Triton 3.3.1). On a 16 GB GPU, start with this workflow
alone. Other models can still occupy system RAM after GPU offload.
