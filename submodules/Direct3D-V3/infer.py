import argparse
from pathlib import Path

import torch
from PIL import Image

from direct3d import Direct3DV3Pipeline
from direct3d.pipeline import DEFAULT_MAX_TOKENS, DEFAULT_MODEL_ID, DEFAULT_TARGET_FACES, RESOLUTIONS
from direct3d.texture import TEXTURE_RESOLUTIONS
from direct3d.utils.inputs import DEFAULT_VECSHAPE_MODEL_ID, generate_coarse_mesh, load_vecshape

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


def load_qwen_editor(device):
    from diffusers import QwenImage21Pipeline

    editor = QwenImage21Pipeline.from_pretrained("Qwen/Qwen-Image-2.1-Turbo", torch_dtype=torch.bfloat16)
    editor.enable_model_cpu_offload(device=device)
    return editor


def generate_reference_image(editor, image, seed, device, *, prompt_filename="prompt_normal.txt"):
    prompt_path = Path(__file__).resolve().parent / "assets" / prompt_filename
    prompt = prompt_path.read_text(encoding="utf-8").strip()
    generator = torch.Generator(device=device).manual_seed(seed)
    return editor(image=image, prompt=prompt, width=1280, height=1280, generator=generator).images[0]


def generate_clay_render(editor, image, seed, device):
    return generate_reference_image(editor, image, seed, device, prompt_filename="prompt.txt")


def files_by_stem(directory, extensions):
    paths = {}
    for path in directory.iterdir():
        if path.is_file() and path.suffix.lower() in extensions:
            if path.stem in paths:
                raise ValueError(f"Multiple files named {path.stem} in {directory}.")
            paths[path.stem] = path
    return paths


def input_pairs(image, coarse, output, *, final_mesh=False):
    if image.is_dir():
        if coarse is not None and not coarse.is_dir():
            raise ValueError(
                "For an image directory, supply a mesh directory with matching filenames."
            )
        images = sorted(p for p in image.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        if not images:
            raise ValueError(f"No images found in {image}")
        meshes = {}
        if coarse is not None:
            extensions = {".obj", ".glb", ".ply"} if final_mesh else {".obj"}
            meshes = files_by_stem(coarse, extensions)
        pairs = [(p, meshes.get(p.stem) if coarse else None, output / f"{p.stem}.glb") for p in images]
        if coarse is not None:
            for p, mesh, _ in pairs:
                if mesh is None:
                    raise ValueError(f"No matching mesh for {p.name} in {coarse}.")
    else:
        pairs = [(image, coarse, output)]
    outputs = set()
    for source, mesh, dest in pairs:
        if not source.is_file():
            raise FileNotFoundError(source)
        if mesh is not None and not mesh.is_file():
            raise FileNotFoundError(mesh)
        if dest.suffix.lower() not in {".obj", ".glb", ".ply"}:
            raise ValueError("Choose an OBJ, GLB or PLY output filename.")
        resolved = dest.resolve()
        if resolved in outputs or resolved == source.resolve() or (mesh is not None and resolved == mesh.resolve()):
            raise ValueError(f"Conflicting output path: {dest}")
        outputs.add(resolved)
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Generate a 3D mesh from a reference image.")
    parser.add_argument(
        "--model", help=f"Hugging Face repository ID or local model directory (default: {DEFAULT_MODEL_ID})",
    )
    parser.add_argument(
        "--vecshape-model", default=DEFAULT_VECSHAPE_MODEL_ID,
        help="VecShape Hub repository ID or local model directory for coarse mesh generation (default: %(default)s)",
    )
    parser.add_argument(
        "--checkpoint", type=Path, help="Run a single stage from a local safetensors checkpoint"
    )
    parser.add_argument("--image", "--infer_path", type=Path, required=True, help="Input image or directory")
    mesh_inputs = parser.add_mutually_exclusive_group()
    mesh_inputs.add_argument(
        "--coarse-mesh", type=Path,
        help="Use an aligned OBJ, GLB or PLY (or a matching OBJ directory) with the supplied image, skipping VecShape and Qwen",
    )
    parser.add_argument(
        "--no-enhance", action="store_true",
        help="Use the original image for Direct3D-V3. By default, when generating a coarse mesh, "
             "Qwen-Image-2.1-Turbo produces a surface normal map under the Qwen Research License.",
    )
    mesh_inputs.add_argument("--texture-mesh", type=Path, help="Apply albedo to an existing final mesh or mesh directory.")
    parser.add_argument("--texture", action="store_true", help="Generate and bake RGB albedo after geometry.")
    parser.add_argument("--texture-image", type=Path, help="Optional RGB texture reference or matching image directory (default: --image).")
    parser.add_argument("--texture-resolution", type=int, choices=TEXTURE_RESOLUTIONS,
                        help="Select an albedo checkpoint by voxel resolution (default: highest in the model index).")
    parser.add_argument("--texture-size", type=int, default=2048, help="Square UV atlas size, 2048 to 4096 pixels.")
    parser.add_argument("--texture-steps", type=int, help="Albedo sampling steps (model default: 15).")
    parser.add_argument("--texture-cfg", type=float, help="Albedo guidance scale (model default: 2.0).")
    parser.add_argument("--texture-time-shift", type=float, default=2.0, help="Albedo flow time shift.")
    parser.add_argument("--time-shift", type=float, default=1.0, help="SDF flow time shift for every geometry stage.")
    parser.add_argument("--output", type=Path, help="Output mesh or batch output directory")
    parser.add_argument("--resolution", "--voxel_size", type=int, choices=RESOLUTIONS, default=1024)
    parser.add_argument(
        "--steps",
        nargs="+",
        type=int,
        help="One step count for all Direct3D-V3 stages or one per active resolution in ascending order",
    )
    parser.add_argument(
        "--cfg",
        "--guidance-scale",
        nargs="+",
        type=float,
        help="One CFG scale for all Direct3D-V3 stages or one per active resolution in ascending order",
    )
    for stage in RESOLUTIONS:
        parser.add_argument(f"--steps-{stage}", type=int, help=f"Override the step count for {stage} only")
        parser.add_argument(f"--cfg-{stage}", type=float, help=f"Override the CFG scale for {stage} only")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--max-tokens", type=int, default=DEFAULT_MAX_TOKENS,
        help="Maximum sparse tokens per stage (default: %(default)s). Lower this if you run out of GPU memory. "
             "The mesh may lose fine surface detail.",
    )
    parser.add_argument(
        "--mc-threshold", "--mc_threshold", type=float, help="Override the threshold for every stage"
    )
    clean = parser.add_mutually_exclusive_group()
    clean.add_argument(
        "--clean",
        action="store_const",
        const=DEFAULT_TARGET_FACES,
        dest="target_faces",
        help="Use the default final target of %(const)s triangles",
    )
    clean.add_argument("--target-faces", type=int, help="Custom final triangle budget")
    clean.add_argument(
        "--no-simplify",
        action="store_const",
        const=None,
        dest="target_faces",
        help="Keep all final triangles",
    )
    parser.set_defaults(target_faces=DEFAULT_TARGET_FACES)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    stages = (args.resolution,) if args.checkpoint else tuple(r for r in RESOLUTIONS if r <= args.resolution)

    def stage_values(option):
        shared = getattr(args, option)
        values = {}
        if shared:
            if len(shared) == 1:
                values = dict.fromkeys(stages, shared[0])
            elif len(shared) == len(stages):
                values = dict(zip(stages, shared))
            else:
                parser.error(f"--{option} expects one value or one per active stage {stages}.")
        for stage in stages:
            override = getattr(args, f"{option}_{stage}")
            if override is not None:
                values[stage] = override
        return values

    steps = stage_values("steps")
    guidance = stage_values("cfg")
    output = args.output or Path("output" if args.image.is_dir() else "output.glb")
    try:
        with_texture = args.texture or args.texture_mesh is not None
        if args.texture_image and not with_texture:
            raise ValueError("--texture-image requires --texture or --texture-mesh.")
        if args.texture_resolution is not None and not with_texture:
            raise ValueError("--texture-resolution requires --texture or --texture-mesh.")
        if with_texture and not 2048 <= args.texture_size <= 4096:
            raise ValueError("--texture-size must be between 2048 and 4096.")
        pairs = input_pairs(args.image, args.texture_mesh or args.coarse_mesh, output, final_mesh=args.texture_mesh is not None)
        if with_texture and any(dest.suffix.lower() != ".glb" for _, _, dest in pairs):
            raise ValueError("Choose a .glb output to embed the albedo texture.")
        texture_images = {}
        if args.texture_image:
            if args.texture_image.is_file() and not args.image.is_dir():
                texture_images[args.image.stem] = args.texture_image
            elif args.texture_image.is_dir() and args.image.is_dir():
                texture_images = files_by_stem(args.texture_image, IMAGE_EXTENSIONS)
                for source, _, _ in pairs:
                    if source.stem not in texture_images:
                        raise ValueError(f"No matching texture image for {source.name}.")
            else:
                raise ValueError("Provide a texture image for one input or a matching directory for a batch.")
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))
    vecshape = load_vecshape(args.vecshape_model, args.device) if args.coarse_mesh is None and args.texture_mesh is None else None
    editor = load_qwen_editor(args.device) if vecshape is not None and not args.no_enhance else None
    texture_only = args.texture_mesh is not None
    if args.checkpoint is None:
        pipe = Direct3DV3Pipeline.from_pretrained(
            args.model or DEFAULT_MODEL_ID, texture_only=texture_only, texture_resolution=args.texture_resolution,
        )
    else:
        pipe = Direct3DV3Pipeline.from_single_file(
            args.checkpoint, resolution=None if texture_only else args.resolution,
            config_repo=args.model, texture_only=texture_only, texture_resolution=args.texture_resolution,
        )
    pipe.to(args.device)
    for image, coarse, dest in pairs:
        reference_image = image
        if vecshape is not None:
            print(f"Generating coarse mesh with VecShape: {image}", flush=True)
            coarse = generate_coarse_mesh(vecshape, image, args.seed)
        if editor is not None:
            print(f"Generating surface normal map with Qwen-Image-2.1-Turbo: {image}", flush=True)
            with Image.open(image) as original:
                reference_image = generate_reference_image(editor, original, args.seed, args.device)
        texture_image = texture_images.get(image.stem, image)
        if args.texture_mesh is not None:
            result = pipe.texture_mesh(
                texture_image, coarse, texture_size=args.texture_size, seed=args.seed,
                num_inference_steps=args.texture_steps, guidance_scale=args.texture_cfg, time_shift=args.texture_time_shift,
            )
        else:
            result = pipe(
                reference_image, coarse, resolution=args.resolution, num_inference_steps=steps, guidance_scale=guidance,
                seed=args.seed, max_tokens=args.max_tokens, mc_threshold=args.mc_threshold, target_faces=args.target_faces,
                time_shift=args.time_shift, generate_texture=with_texture, texture_image=texture_image,
                texture_size=args.texture_size, texture_steps=args.texture_steps, texture_guidance_scale=args.texture_cfg,
                texture_time_shift=args.texture_time_shift,
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        result.export(dest)
        print(f"{dest} ({len(result.faces):,} triangles)", flush=True)


if __name__ == "__main__":
    main()
