import json
import math
from os import PathLike, environ
from pathlib import Path

import torch
import trimesh
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import EntryNotFoundError
from PIL import Image

from .schedulers import sample_albedo, sample_x0
from .texture import TEXTURE_RESOLUTIONS
from .utils.image import BackgroundRemover, prepare_image, prepare_texture_image
from .utils.mesh import export_mesh, load_coarse

RESOLUTIONS = (512, 1024, 1536)
DEFAULT_MODEL_ID = "wushuang98/Direct3D-V3-1.1"
DEFAULT_MAX_TOKENS = 180_000
DEFAULT_TARGET_FACES = 2_000_000


def _stage_overrides(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        if any(stage not in RESOLUTIONS for stage in value):
            raise ValueError(f"Sampling overrides must use resolution keys from {RESOLUTIONS}.")
        return value
    return dict.fromkeys(RESOLUTIONS, value)


class Direct3DV3Pipeline:
    """Generate a mesh from a reference image and aligned coarse geometry."""

    def __init__(
        self, repo, *, image_encoder, torch_dtype, revision, local_files_only, stages=RESOLUTIONS,
        checkpoint=None, texture_resolution=None,
    ):
        from .models.image_encoder import DINOv3FeatureExtractor

        local = Path(repo).expanduser()
        self.repo = local if local.is_dir() else str(repo)
        self._stages = stages
        self.revision = revision
        self.local_files_only = local_files_only
        self.device = torch.device("cpu")
        try:
            config = self._read_config("config.json")
        except (FileNotFoundError, EntryNotFoundError):
            # Earlier releases load model_index.json directly.
            config = {}
        index = self._read_config(config.get("model_index", "model_index.json"))
        if torch_dtype is None:
            dtype_name = index.get("inference_dtype", "float16")
            dtypes = {"float16": torch.float16, "bfloat16": torch.bfloat16}
            if dtype_name not in dtypes:
                raise ValueError(f"Unsupported inference_dtype in the model index: {dtype_name!r}")
            torch_dtype = dtypes[dtype_name]
        if torch_dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("torch_dtype must be torch.float16 or torch.bfloat16.")
        self.dtype = torch_dtype
        encoder_options = (
            self._image_encoder_options(index)
            if image_encoder is None
            else {"model_name_or_path": image_encoder}
        )
        folders = {
            r: index[f"texture_transformers_{r}"]
            for r in TEXTURE_RESOLUTIONS if f"texture_transformers_{r}" in index
        }
        if not stages and checkpoint is not None and texture_resolution is None and len(folders) > 1:
            matches = [r for r, folder in folders.items() if checkpoint.parent.name == Path(folder).name]
            if len(matches) != 1:
                raise ValueError("Specify texture_resolution for a standalone albedo checkpoint.")
            texture_resolution = matches[0]
        if texture_resolution is None:
            texture_resolution = max(folders, default=None)
        if texture_resolution is not None and type(texture_resolution) is not int:
            raise ValueError("texture_resolution must be an integer.")
        if texture_resolution not in folders and (texture_resolution is not None or not stages):
            raise ValueError(f"No matching albedo model. Available texture resolutions: {tuple(folders)}.")
        self.texture_resolution = texture_resolution
        self._denoisers = {
            stage: self._load_stage(stage, index[f"shape_transformers_{stage}"], checkpoint) for stage in stages
        }
        self._texture_stage = None
        if texture_resolution is not None:
            self._texture_stage = self._load_stage(
                texture_resolution, folders[texture_resolution], checkpoint if not stages else None
            )
        self._encoder = DINOv3FeatureExtractor(
            **encoder_options, dtype=self.dtype, local_files_only=self.local_files_only
        )
        self._remover = None

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path=DEFAULT_MODEL_ID,
        *,
        image_encoder=None,
        torch_dtype=None,
        revision=None,
        local_files_only=False,
        texture_only=False,
        texture_resolution=None,
    ):
        """Load from a Hugging Face model ID or a directory with per-stage safetensors."""
        return cls(
            pretrained_model_name_or_path,
            stages=() if texture_only else RESOLUTIONS,
            texture_resolution=texture_resolution,
            image_encoder=image_encoder,
            torch_dtype=torch_dtype,
            revision=revision,
            local_files_only=local_files_only,
        )

    @classmethod
    def from_single_file(
        cls,
        checkpoint,
        *,
        resolution=None,
        config_repo=None,
        image_encoder=None,
        torch_dtype=None,
        revision=None,
        local_files_only=False,
        texture_only=False,
        texture_resolution=None,
    ):
        """Load a standalone stage to generate geometry at its native resolution."""
        path = Path(checkpoint).expanduser()
        if not path.is_file():
            raise FileNotFoundError(path)
        if texture_only and resolution is not None:
            if texture_resolution not in (None, resolution):
                raise ValueError("Conflicting resolutions for the albedo checkpoint.")
            texture_resolution = resolution
        if not texture_only and resolution not in RESOLUTIONS:
            raise ValueError(f"Geometry resolution must be one of {RESOLUTIONS}.")
        if config_repo is None:
            root = path.parent.parent
            if (root / "model_index.json").is_file():
                config_repo = root
            else:
                config_repo = environ.get("DIRECT3D_MODEL") or DEFAULT_MODEL_ID
        return cls(
            config_repo,
            image_encoder=image_encoder,
            torch_dtype=torch_dtype,
            revision=revision,
            local_files_only=local_files_only,
            stages=() if texture_only else (resolution,),
            checkpoint=path,
            texture_resolution=texture_resolution,
        )

    def _model_file(self, filename):
        if isinstance(self.repo, Path):
            return self.repo / filename
        return Path(
            hf_hub_download(self.repo, filename, revision=self.revision, local_files_only=self.local_files_only)
        )

    def _read_config(self, filename):
        return json.loads(self._model_file(filename).read_text(encoding="utf-8"))

    def _image_encoder_options(self, index):
        if "image_encoder" in index:
            model = index["image_encoder"]
        else:
            # Older model indexes store the encoder in a separate config.
            model = self._read_config(index["image_encoder_config"])["image_encoder"]["model_name_or_path"]

        if model.startswith("./"):
            if isinstance(self.repo, Path):
                return {"model_name_or_path": self.repo / model}
            return {"model_name_or_path": self.repo, "subfolder": model[2:], "revision": self.revision}
        return {"model_name_or_path": model}

    def _load_stage(self, resolution, folder, checkpoint):
        from .models.checkpoint import load_denoiser

        config = self._read_config(f"{folder}/config.json")
        if type(config["resolution"]) is not int or config["resolution"] != resolution:
            raise ValueError(f"Expected the {resolution} stage config in {folder}.")
        path = checkpoint or self._model_file(f"{folder}/model.safetensors")
        return config, load_denoiser(path, config["denoiser"], self.dtype, allow_wrapped=checkpoint is not None)

    def to(self, device):
        """Move the geometry and albedo models to the selected CUDA device."""
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("Direct3D-V3 generation requires CUDA.")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        if self._texture_stage is not None:
            self._texture_stage[1].to(device)
        for _, denoiser in self._denoisers.values():
            denoiser.to(device)
        self.device = device
        return self

    @property
    def sampling_defaults(self):
        return {
            stage: (config["sampling"]["steps"], config["sampling"]["guidance_scale"])
            for stage, (config, _) in self._denoisers.items()
        }

    @torch.inference_mode()
    def remove_background(self, image):
        """Return the full-size RGBA foreground used for image conditioning."""
        if self.device.type == "cpu":
            self.to("cuda")
        if self._remover is None:
            self._remover = BackgroundRemover(self.local_files_only)
        with torch.cuda.device(self.device):
            return self._remover(image, self.device)

    @torch.inference_mode()
    def __call__(
        self,
        image: Image.Image | str | PathLike,
        coarse_mesh: trimesh.Trimesh | str | PathLike | None = None,
        *,
        resolution: int = 1024,
        num_inference_steps: int | dict[int, int] | None = None,
        guidance_scale: float | dict[int, float] | None = None,
        clamp_range: tuple[float, float] | None = None,
        time_shift: float = 1.0,
        generate_texture: bool = False,
        texture_image: Image.Image | str | PathLike | None = None,
        texture_size: int = 2048,
        texture_steps: int | None = None,
        texture_guidance_scale: float | None = None,
        texture_time_shift: float = 2.0,
        seed: int = 2026,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        mc_threshold: float | None = None,
        target_faces: int | None = DEFAULT_TARGET_FACES,
        background_removed: bool = False,
        on_sampling_step=None,
    ) -> trimesh.Trimesh:
        """Generate a mesh. on_sampling_step(stage, completed, total) reports diffusion progress."""
        if coarse_mesh is None:
            raise ValueError("Provide a coarse mesh aligned with the reference image.")
        if resolution not in self._stages:
            raise ValueError(f"Available output resolutions for this pipeline: {self._stages}.")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer.")
        steps = _stage_overrides(num_inference_steps)
        guidance = _stage_overrides(guidance_scale)
        if any(type(n) is not int or n < 1 for n in steps.values()):
            raise ValueError("num_inference_steps must specify a positive integer for each stage.")
        if any(type(g) not in (int, float) or not math.isfinite(g) or g < 0 for g in guidance.values()):
            raise ValueError("guidance_scale must specify a finite nonnegative number for each stage.")
        if target_faces is not None and (not isinstance(target_faces, int) or target_faces < 10000):
            raise ValueError("target_faces must be an integer of at least 10000.")
        if generate_texture:
            self._check_texture(texture_size)
        mesh = load_coarse(coarse_mesh)
        if self.device.type == "cpu":
            self.to("cuda")
        with torch.cuda.device(self.device):
            foreground = image if background_removed else self.remove_background(image)
            pixels = prepare_image(foreground)
            vertices = torch.tensor(mesh.vertices, dtype=torch.float32, device=self.device)
            faces = torch.tensor(mesh.faces, dtype=torch.int32, device=self.device)
            generator = torch.Generator(device=self.device).manual_seed(seed)
            for stage in self._stages:
                if stage > resolution:
                    break
                sampling = self._denoisers[stage][0]["sampling"].copy()
                sampling["time_shift"] = time_shift
                if stage in steps:
                    sampling["steps"] = steps[stage]
                if stage in guidance:
                    sampling["guidance_scale"] = guidance[stage]
                if clamp_range is not None:
                    sampling["clamp_range"] = clamp_range
                if on_sampling_step is not None:
                    on_sampling_step(stage, 0, sampling["steps"])
                vertices, faces = self._generate_stage(
                    vertices, faces, pixels, stage, sampling, generator, mc_threshold, max_tokens, on_sampling_step
                )
            mesh = export_mesh(vertices, faces, target_faces)
        if generate_texture:
            # Pass the original RGB image as texture_image when geometry uses a normal map.
            if texture_image is None or texture_image is image:
                texture_image = foreground
            return self.texture_mesh(
                texture_image, mesh, texture_size=texture_size,
                num_inference_steps=texture_steps, guidance_scale=texture_guidance_scale,
                time_shift=texture_time_shift, seed=seed,
            )
        return mesh

    def _check_texture(self, size):
        if self._texture_stage is None:
            raise ValueError("The model index has no supported albedo checkpoint.")
        if type(size) is not int or not 2048 <= size <= 4096:
            raise ValueError("texture_size must be an integer between 2048 and 4096.")

    @torch.inference_mode()
    def texture_mesh(self, image, mesh, *, texture_size=2048, num_inference_steps=None,
                     guidance_scale=None, time_shift=2.0, seed=2026):
        """Bake albedo using the reference's alpha mask or automatic background removal."""
        self._check_texture(texture_size)
        from .texture.bake import bake_texture
        from .texture.surface import Surface

        mesh = load_coarse(mesh)
        if self.device.type == "cpu":
            self.to("cuda")
        config, model = self._texture_stage
        sampling = config["sampling"]
        if num_inference_steps is None:
            num_inference_steps = sampling["steps"]
        if guidance_scale is None:
            guidance_scale = sampling["guidance_scale"]
        if not math.isfinite(guidance_scale) or guidance_scale < 0:
            raise ValueError("Texture guidance scale must be finite and nonnegative.")
        with torch.cuda.device(self.device):
            pixels = prepare_texture_image(image, config["image_size"], remove_background=self.remove_background)
            context = self._encode_image(pixels, config["image_size"])
            surface = Surface(mesh, self.device, resolution=config["resolution"])
            generator = torch.Generator(device=self.device).manual_seed(seed)
            with torch.autocast("cuda", dtype=self.dtype):
                colors = sample_albedo(
                    model, surface.coords, context, generator, resolution=surface.resolution,
                    patch_size=config["denoiser"]["patch_size"], steps=num_inference_steps,
                    guidance_scale=guidance_scale, cfg_interval=sampling["cfg_interval"], time_shift=time_shift,
                )
            return bake_texture(surface, colors, texture_size)

    def _encode_image(self, pixels, image_size):
        self._encoder.to(self.device)
        try:
            with torch.autocast("cuda", dtype=self.dtype):
                return self._encoder(pixels, image_size)
        finally:
            self._encoder.cpu()

    def _generate_stage(self, vertices, faces, pixels, stage, sampling, generator, threshold, max_tokens, on_sampling_step):
        from .utils.sparse_mc import sparse_mc_infer
        from .utils.voxelization import mesh_patches

        config, denoiser = self._denoisers[stage]
        patch_size = config["denoiser"]["patch_size"]
        coords = mesh_patches(vertices, faces, stage, patch_size, max_tokens)
        context = self._encode_image(pixels, config["image_size"])
        with torch.autocast("cuda", dtype=self.dtype):
            sdf = sample_x0(
                denoiser, coords.int(), context, generator, patch_size=patch_size, resolution=stage,
                on_sampling_step=on_sampling_step, **sampling
            )
        if threshold is None:
            threshold = config["mc_threshold"]
        return sparse_mc_infer(sdf.float(), coords[:, 1:], stage, patch_size, mc_threshold=threshold)
