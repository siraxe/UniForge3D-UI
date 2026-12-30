"""Standalone inference pipeline for six-view albedo and material generation."""

from contextlib import nullcontext
import inspect
import json
from pathlib import Path
import tempfile
from typing import Optional, Sequence, Union
import warnings

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from diffusers import AutoencoderKL, DiffusionPipeline, FlowMatchEulerDiscreteScheduler
from diffusers.pipelines.cogview4.pipeline_cogview4 import calculate_shift, retrieve_timesteps
from diffusers.utils.torch_utils import randn_tensor
import trimesh

from ...models.transformers.cogview_texture import Kandinsky3DTextureTransformer
from ...rendering.blender import render_six_view, resolve_blender
from ...texture_projection import run_def
from ...uv_utils import prepare_mesh_uv
from .output import Kandinsky3DTexturePipelineOutput


MapInput = Union[torch.Tensor, Image.Image, Sequence[Union[torch.Tensor, Image.Image, np.ndarray]]]


class Kandinsky3DTexturePipeline(DiffusionPipeline):
    """Generate albedo and PBR material sheets from an RGBA image and six-view maps.

    A map sequence is ordered front, right, back, left, top, bottom and each entry
    is RGB in [0, 1] or [-1, 1]. A single image/tensor may instead be a preassembled
    2-column by 3-row contact sheet.
    """

    model_cpu_offload_seq = "vae->transformer->vae"

    def __init__(self, transformer: Kandinsky3DTextureTransformer,
                 vae: AutoencoderKL, scheduler: FlowMatchEulerDiscreteScheduler,
                 canvas_height: int = 1536, canvas_width: int = 1024,
                 num_inference_steps: int = 20, guidance_scale: float = 2.5,
                 material_guidance_scale: float = 1.5, n_rows: int = 3,
                 n_cols: int = 2, uv_resolution: int = 2048,
                 render_resolution: int = 512,
                 blender_path: Optional[str] = None,
                 align_image_to_mesh: bool = True,
                 pbr_start: bool = True) -> None:
        super().__init__()
        self.register_modules(transformer=transformer, vae=vae, scheduler=scheduler)
        self.register_to_config(
            canvas_height=canvas_height, canvas_width=canvas_width,
            num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
            material_guidance_scale=material_guidance_scale, n_rows=n_rows, n_cols=n_cols,
            uv_resolution=uv_resolution, render_resolution=render_resolution,
            blender_path=blender_path, align_image_to_mesh=align_image_to_mesh,
            pbr_start=pbr_start,
        )
        self.vae_scale_factor = 2 ** (len(vae.config.block_out_channels) - 1)

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, **kwargs):
        """Load normally, with a component-loader fallback for Diffusers 0.35.x.

        Diffusers 0.35.x treats the fully qualified Kandinsky3D transformer module in
        ``model_index.json`` as Hub-provided source code and rejects it if that
        source file is not copied into the model repository. The transformer is
        already part of the installed ``kandinsky3d`` package, so load its component
        class directly in that case.
        """
        try:
            return super().from_pretrained(
                pretrained_model_name_or_path, *args, **kwargs,
            )
        except ValueError as error:
            message = str(error)
            unsupported_custom_component = (
                "not a module in 'diffusers/pipelines'" in message
                or "does not seem to have any of the loading methods" in message
            )
            if not unsupported_custom_component:
                raise
            if args:
                raise ValueError(
                    "The Kandinsky3D compatibility loader accepts keyword options only"
                ) from error
            warnings.warn(
                "This Diffusers version cannot load the installed Kandinsky3D texture "
                "transformer from model_index.json; loading its components through "
                "Kandinsky3DTexturePipeline.from_pretrained instead.",
                RuntimeWarning,
                stacklevel=2,
            )

        from huggingface_hub import snapshot_download
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler

        from ...models.transformers.cogview_texture import Kandinsky3DTextureTransformer

        options = dict(kwargs)
        model_path = Path(pretrained_model_name_or_path).expanduser()
        if not model_path.is_dir():
            snapshot_keys = (
                "revision", "cache_dir", "token", "local_files_only",
                "force_download", "proxies", "resume_download",
            )
            snapshot_options = {
                key: options[key] for key in snapshot_keys if key in options
            }
            model_path = Path(snapshot_download(
                str(pretrained_model_name_or_path), **snapshot_options,
            ))
        options.pop("revision", None)

        index_path = model_path / "model_index.json"
        if not index_path.is_file():
            raise FileNotFoundError(f"Missing texture model index: {index_path}")
        index = json.loads(index_path.read_text(encoding="utf-8"))

        dtype = options.pop("torch_dtype", None)
        requested_dtype = options.pop("dtype", None)
        if dtype is not None and requested_dtype is not None:
            raise ValueError("Pass only one of `dtype` or `torch_dtype`.")
        if requested_dtype is not None:
            dtype = requested_dtype

        component_option_names = {
            "cache_dir", "force_download", "local_files_only", "token",
            "variant", "use_safetensors", "proxies", "resume_download",
        }
        component_options = {
            key: options.pop(key) for key in tuple(options)
            if key in component_option_names
        }
        if dtype is not None:
            component_options["torch_dtype"] = dtype

        transformer = Kandinsky3DTextureTransformer.from_pretrained(
            str(model_path), subfolder="transformer", **component_options,
        )
        vae = AutoencoderKL.from_pretrained(
            str(model_path), subfolder="vae", **component_options,
        )
        scheduler_options = {
            key: value for key, value in component_options.items()
            if key != "torch_dtype"
        }
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            str(model_path), subfolder="scheduler", **scheduler_options,
        )

        component_names = {"transformer", "vae", "scheduler"}
        pipeline_config = {
            key: value for key, value in index.items()
            if key not in component_names and not key.startswith("_")
        }
        init_parameters = set(inspect.signature(cls.__init__).parameters) - {
            "self", "transformer", "vae", "scheduler",
        }
        pipeline_overrides = {
            key: options.pop(key) for key in tuple(options)
            if key in init_parameters
        }
        if options:
            unknown = ", ".join(sorted(options))
            raise TypeError(f"Unexpected from_pretrained options: {unknown}")
        pipeline_config.update(pipeline_overrides)
        return cls(transformer, vae, scheduler, **pipeline_config)

    def _tensor(self, value, *, device):
        if isinstance(value, Image.Image):
            array = np.asarray(value.convert("RGB"), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1)
        elif isinstance(value, np.ndarray):
            tensor = torch.as_tensor(value)
            if tensor.ndim == 3 and tensor.shape[-1] in (3, 4):
                tensor = tensor[..., :3].permute(2, 0, 1)
        else:
            tensor = torch.as_tensor(value)
            if tensor.ndim == 3 and tensor.shape[-1] in (3, 4):
                tensor = tensor[..., :3].permute(2, 0, 1)
        if tensor.ndim != 3 or tensor.shape[0] not in (1, 3, 4):
            raise ValueError("Each image/map must have shape [C,H,W] or [H,W,C] with 1, 3, or 4 channels")
        tensor = tensor[:3].to(device=device, dtype=torch.float32)
        if tensor.numel() and tensor.max() > 1.0:
            tensor = tensor / 255.0
        if tensor.shape[0] == 1:
            tensor = tensor.expand(3, -1, -1)
        return tensor

    @staticmethod
    def _rgba(value, *, device):
        if isinstance(value, Image.Image):
            array = np.asarray(value.convert("RGBA"), dtype=np.float32) / 255.0
            tensor = torch.from_numpy(array).permute(2, 0, 1)
        else:
            tensor = torch.as_tensor(value)
            if tensor.ndim == 3 and tensor.shape[-1] in (3, 4):
                tensor = tensor.permute(2, 0, 1)
            if tensor.ndim != 3 or tensor.shape[0] not in (3, 4):
                raise ValueError("Reference image must be RGB or RGBA with shape [C,H,W] or [H,W,C]")
            tensor = tensor[:4].to(dtype=torch.float32)
            if tensor.max() > 1:
                tensor = tensor / 255.0
            if tensor.shape[0] == 3:
                tensor = torch.cat([tensor, torch.ones_like(tensor[:1])], dim=0)
        tensor = tensor.to(device=device, dtype=torch.float32).clamp(0, 1)
        rgb, alpha = tensor[:3], tensor[3:4]
        height, width = rgb.shape[-2:]
        if height != width:
            side = max(height, width)
            top, left = (side - height) // 2, (side - width) // 2
            bottom, right = side - height - top, side - width - left
            rgb = F.pad(rgb, (left, right, top, bottom))
            alpha = F.pad(alpha, (left, right, top, bottom))
        return rgb, alpha

    @staticmethod
    def _prepare_source_image(image, *, remove_background=False, background_remover=None):
        if isinstance(image, Image.Image):
            source_image = image.copy()
            if remove_background and source_image.mode != "RGBA":
                if background_remover is None:
                    raise ValueError("remove_background=True requires an explicit background_remover")
                source_image = background_remover(source_image.convert("RGB"))
            elif not remove_background and source_image.mode != "RGBA":
                raise ValueError(
                    "Texture conditioning expects an RGBA image with a supplied alpha mask; "
                    "pass remove_background=True with a background_remover for RGB input."
                )
            return source_image.convert("RGBA")

        if remove_background:
            raise TypeError("remove_background=True currently requires a PIL image")
        if isinstance(image, np.ndarray) or torch.is_tensor(image):
            channels = image.shape[-1] if image.ndim == 3 and image.shape[-1] in (3, 4) else (
                image.shape[0] if image.ndim == 3 else None
            )
        else:
            channels = None
        if channels != 4:
            raise ValueError("Texture conditioning expects RGBA input with an alpha channel")
        rgb, alpha = Kandinsky3DTexturePipeline._rgba(image, device=torch.device("cpu"))
        rgba = torch.cat((rgb, alpha), dim=0).permute(1, 2, 0).mul(255).byte().numpy()
        return Image.fromarray(rgba, mode="RGBA")

    @staticmethod
    def _validate_transformer_dtype(dtype):
        if dtype == torch.float16:
            raise ValueError(
                "The texture checkpoint does not support float16; load it with "
                "torch.bfloat16 (or torch.float32) before UV preparation and rendering."
            )

    @staticmethod
    def _align_image_to_depth(image: Image.Image, depth_views: list[np.ndarray],
                              size: int = 512) -> Image.Image:
        """Align the source image framing to the closest of six depth views."""
        rgba = image.convert("RGBA")
        alpha = np.asarray(rgba.getchannel("A"))
        image_points = np.argwhere(alpha > 0)
        if not len(image_points):
            raise ValueError("Cannot align a fully transparent reference image")
        image_box = (int(image_points[:, 1].min()), int(image_points[:, 0].min()),
                     int(image_points[:, 1].max()) + 1, int(image_points[:, 0].max()) + 1)
        cropped = rgba.crop(image_box)
        source_ratio = cropped.width / max(cropped.height, 1)
        candidate_boxes = []
        for depth in depth_views:
            # texture_gen_hun converts each normalized depth view to uint8
            # before find_closest_bbox tests its red channel for nonzero.
            candidate = (np.asarray(depth)[..., None] * 255).astype(np.uint8)
            points = np.argwhere(candidate[..., 0] > 0)
            if not len(points):
                continue
            x0, y0 = int(points[:, 1].min()), int(points[:, 0].min())
            x1, y1 = int(points[:, 1].max()) + 1, int(points[:, 0].max()) + 1
            candidate_boxes.append((x0, y0, x1, y1, (x1 - x0) / max(y1 - y0, 1)))
        if not candidate_boxes:
            raise RuntimeError("Blender depth passes contain no visible mesh pixels")
        x0, y0, x1, y1, _ = min(candidate_boxes, key=lambda box: abs(box[4] - source_ratio))
        # Keep the one-pixel endpoint convention used by the depth bounding box.
        target_width, target_height = (x1 - x0 - 1) * 1.1, (y1 - y0 - 1) * 1.1
        width, height = cropped.size
        width_scale, height_scale = target_width / width, target_height / height
        scale = width_scale if abs(1 - width_scale) > abs(1 - height_scale) else height_scale
        scale = min(scale, size / width, size / height)
        resized = cropped.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            Image.Resampling.LANCZOS,
        )
        result = Image.new("RGBA", (size, size), (0, 0, 0, 0))
        result.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
        return result

    def _canvas(self, value: MapInput, *, device):
        if isinstance(value, (Image.Image, torch.Tensor, np.ndarray)):
            image = self._tensor(value, device=device)
            return F.interpolate(image[None], size=(self.config.canvas_height, self.config.canvas_width),
                                 mode="bilinear", align_corners=False)
        if len(value) != self.config.n_rows * self.config.n_cols:
            raise ValueError(f"Expected {self.config.n_rows * self.config.n_cols} ordered view maps")
        tiles = [self._tensor(item, device=device) for item in value]
        h, w = self.config.canvas_height // self.config.n_rows, self.config.canvas_width // self.config.n_cols
        tiles = [
            tile if tile.shape[-2:] == (h, w) else
            F.interpolate(tile[None], size=(h, w), mode="bilinear", align_corners=False)[0]
            for tile in tiles
        ]
        rows = [torch.cat(tiles[i:i + self.config.n_cols], dim=2) for i in range(0, len(tiles), self.config.n_cols)]
        return torch.cat(rows, dim=1)[None]

    def _encode(self, image):
        autocast_enabled = self.vae.dtype in (torch.float16, torch.bfloat16)
        if image.device.type == "cuda" and autocast_enabled:
            with torch.autocast("cuda", dtype=self.vae.dtype, enabled=True):
                posterior = self.vae.encode(image).latent_dist
        else:
            posterior = self.vae.encode(image).latent_dist
        # Posterior samples use the global torch RNG. Keep the explicit diffusion
        # generator untouched until the initial DiT noise is drawn.
        return posterior.sample() * self.vae.config.scaling_factor

    @staticmethod
    def _normal_vae_range(image):
        # Blender face-normal AOVs are converted from [-1, 1] to [0, 1].
        return image * 2 - 1 if image.min() >= 0 else image

    @torch.no_grad()
    def generate_texture_maps(self, image: Union[Image.Image, torch.Tensor, np.ndarray],
                 position_maps: MapInput, normal_maps: MapInput, *,
                 num_inference_steps: Optional[int] = None,
                 guidance_scale: Optional[float] = None,
                 material_guidance_scale: Optional[float] = None,
                 generator: Optional[torch.Generator] = None,
                 output_type: str = "pt", return_dict: bool = True):
        device = self._execution_device
        dtype = self.transformer.dtype
        source_rgb, source_alpha = self._rgba(image, device=device)
        # Apply a binary alpha mask before building the repeated six-view canvas.
        # This initial encode consumes global RNG even though its latent is not
        # used by the DiT, so keep it before the conditioning encodes for
        # reproducible seeded generation.
        source_mask = (source_alpha > (128.0 / 255.0)).to(source_rgb.dtype)
        source_tile = source_rgb * source_mask
        image_canvas = self._canvas(
            [source_tile] * (self.config.n_rows * self.config.n_cols), device=device
        )
        image_canvas = image_canvas * self._canvas(
            [source_mask] * (self.config.n_rows * self.config.n_cols), device=device
        )
        self._encode(image_canvas * 2 - 1)
        pos_canvas = self._canvas(position_maps, device=device)
        normal_canvas = self._canvas(normal_maps, device=device)
        # CogView4 was trained on [-1, 1] RGB conditioning canvases.
        # Position values are raw normalized Blender world coordinates; the
        # training VAE received them directly. Normal AOVs are RGB in [0, 1].
        # Condition on one source-image cell and its alpha mask.
        source, alpha = source_rgb[None] * source_mask[None], source_mask[None]
        source = F.interpolate(source, size=(self.config.canvas_height // 3, self.config.canvas_width // 2),
                               mode="bilinear", align_corners=False) * 2 - 1
        alpha = F.interpolate(alpha, size=source.shape[-2:], mode="bilinear", align_corners=False)
        source_latent = self._encode(source)
        mask_latent = self._encode(alpha.expand(-1, 3, -1, -1))
        zeros = torch.zeros_like(source_latent)
        img_cond = torch.cat([source_latent, zeros, zeros, mask_latent], dim=1).to(dtype=dtype)
        normal_signed = self._normal_vae_range(normal_canvas)
        control = torch.cat([self._encode(pos_canvas), self._encode(normal_signed)], dim=1)
        control = control.to(dtype=dtype)

        batch = image_canvas.shape[0]
        latent_h, latent_w = self.config.canvas_height // self.vae_scale_factor, self.config.canvas_width // self.vae_scale_factor
        latent_channels = self.transformer.config.out_channels
        latents = randn_tensor((batch, latent_channels, latent_h, latent_w), generator=generator,
                               device=device, dtype=dtype)
        if self.config.pbr_start and latent_channels >= 2:
            # The signed normal canvas maps the black AOV background to -1.
            # Testing the raw [0, 1] AOV would mark every texel as surface.
            roughness_start = torch.where(
                (normal_signed == -1).all(dim=1, keepdim=True), -1.0, 1.0
            )
            material_start = torch.cat(
                (-torch.ones_like(roughness_start), roughness_start, -torch.ones_like(roughness_start)),
                dim=1,
            )
            material_latent = self._encode(material_start).to(dtype=dtype)
            channel_count = latent_channels // 2
            if material_latent.shape[1] != channel_count:
                raise ValueError(
                    f"PBR start VAE has {material_latent.shape[1]} channels; expected {channel_count}"
                )
            latents[:, channel_count:] = material_latent
        steps = self.config.num_inference_steps if num_inference_steps is None else num_inference_steps
        image_seq_len = latent_h * latent_w // (self.transformer.config.patch_size ** 2)
        mu = calculate_shift(image_seq_len, self.scheduler.config.base_image_seq_len,
                             self.scheduler.config.base_shift, self.scheduler.config.max_shift)
        # Use integer timestep samples from [num_train_timesteps, 1], with
        # sigmas derived from those values. This schedule is part of the
        # checkpoint's expected sampling behavior.
        timesteps_schedule = np.linspace(
            self.scheduler.config.num_train_timesteps, 1.0, steps
        ).astype(np.int64).astype(np.float32)
        sigmas = timesteps_schedule / self.scheduler.config.num_train_timesteps
        timesteps, _ = retrieve_timesteps(
            self.scheduler, steps, device,
            timesteps=timesteps_schedule.tolist(), sigmas=sigmas.tolist(), mu=mu,
        )
        scale = self.config.guidance_scale if guidance_scale is None else guidance_scale
        mat_scale = self.config.material_guidance_scale if material_guidance_scale is None else material_guidance_scale
        original_size = torch.tensor([[self.config.canvas_height, self.config.canvas_width]], device=device, dtype=dtype).expand(batch, -1)
        crop = torch.zeros((batch, 2), device=device, dtype=dtype)
        for t in self.progress_bar(timesteps):
            model_input = torch.cat([latents, control], dim=1)
            t_batch = t.expand(batch)
            autocast_enabled = device.type == "cuda" and dtype in (torch.float16, torch.bfloat16)
            autocast = (torch.autocast("cuda", dtype=dtype, enabled=True)
                        if autocast_enabled else nullcontext())
            with autocast:
                # Prompt zeros stay float32 inside the active autocast context.
                prompt_embeds = torch.zeros(batch, 16, 4096, device=device)
                cond = self.transformer(model_input, prompt_embeds, img_cond, t_batch,
                                        original_size, original_size, crop, return_dict=False)[0]
                if scale > 1 or mat_scale > 1:
                    uncond = self.transformer(model_input, prompt_embeds, torch.zeros_like(img_cond),
                                              t_batch, original_size, original_size, crop,
                                              return_dict=False)[0]
                    prediction = uncond + scale * (cond - uncond)
                    if latent_channels >= 2 and mat_scale != scale:
                        half = latent_channels // 2
                        prediction[:, half:] = uncond[:, half:] + mat_scale * (cond - uncond)[:, half:]
                else:
                    prediction = cond
            latents = self.scheduler.step(prediction, t, latents, generator=generator).prev_sample

        if not torch.isfinite(latents).all():
            raise FloatingPointError(
                f"Texture DiT produced non-finite latents in {dtype}; load this checkpoint with "
                "torch_dtype=torch.bfloat16 (the texture DiT checkpoint expects bf16)."
            )
        chunks = latents.chunk(2, dim=1)
        if device.type == "cuda" and self.vae.dtype in (torch.float16, torch.bfloat16):
            with torch.autocast("cuda", dtype=self.vae.dtype, enabled=True):
                decoded = [((self.vae.decode(chunk / self.vae.config.scaling_factor).sample.float().clamp(-1, 1) + 1) / 2)
                           for chunk in chunks]
        else:
            decoded = [((self.vae.decode(chunk / self.vae.config.scaling_factor).sample.float().clamp(-1, 1) + 1) / 2)
                       for chunk in chunks]
        if any(not torch.isfinite(sample).all() for sample in decoded):
            raise FloatingPointError("CogView VAE decode produced non-finite texture values")
        result = Kandinsky3DTexturePipelineOutput(albedo=decoded[0], material=decoded[1], latents=latents)
        if output_type == "pil":
            result.albedo = self.numpy_to_pil(result.albedo.permute(0, 2, 3, 1).cpu().numpy())
            result.material = self.numpy_to_pil(result.material.permute(0, 2, 3, 1).cpu().numpy())
        elif output_type != "pt":
            raise ValueError("output_type must be 'pt' or 'pil'")
        return result if return_dict else (result.albedo, result.material)

    @torch.no_grad()
    def __call__(self, image: Union[Image.Image, torch.Tensor, np.ndarray],
                 mesh: trimesh.Trimesh, *,
                 generator: Optional[torch.Generator] = None,
                 num_inference_steps: Optional[int] = None,
                 guidance_scale: Optional[float] = None,
                 material_guidance_scale: Optional[float] = None,
                 remove_background: bool = False,
                 background_remover=None,
                 blender_path: Optional[str] = None,
                 render_timeout_seconds: float = 600.0,
                 xatlas_timeout_seconds: float = 300.0) -> Kandinsky3DTexturePipelineOutput:
        """Generate view textures from ``image`` and bake them onto ``mesh``."""
        self._validate_transformer_dtype(self.transformer.dtype)
        if not isinstance(mesh, trimesh.Trimesh):
            raise TypeError(f"mesh must be trimesh.Trimesh, got {type(mesh).__name__}")
        source_image = self._prepare_source_image(
            image,
            remove_background=remove_background,
            background_remover=background_remover,
        )

        blender = resolve_blender(blender_path or self.config.blender_path)
        with tempfile.TemporaryDirectory(prefix="kandinsky3d-texture-") as temporary:
            prepared_mesh, _ = prepare_mesh_uv(
                mesh, self.config.uv_resolution, work_dir=temporary,
                xatlas_timeout_seconds=xatlas_timeout_seconds,
            )
            rendered, normal_maps, position_maps = render_six_view(
                prepared_mesh, temporary, blender_path=blender,
                resolution=self.config.render_resolution, timeout_seconds=render_timeout_seconds,
            )
            if self.config.align_image_to_mesh:
                source_image = self._align_image_to_depth(
                    source_image, [item["depth"] for item in rendered], size=self.config.canvas_height // 3,
                )
            diffusion = self.generate_texture_maps(
                source_image, position_maps=position_maps, normal_maps=normal_maps,
                generator=generator, num_inference_steps=num_inference_steps,
                guidance_scale=guidance_scale,
                material_guidance_scale=material_guidance_scale,
                output_type="pt", return_dict=True,
            )
            albedo_views = self._split_contact_sheet(diffusion.albedo[0])
            material_views = self._split_contact_sheet(diffusion.material[0])
            views = [np.concatenate((albedo, material[..., 1:2], material[..., :1]), axis=-1)
                     for albedo, material in zip(albedo_views, material_views)]
            baked, _, _ = run_def(
                prepared_mesh, views, rendered, self.config.uv_resolution,
                self._execution_device, [1.0] * 6,
            )

        albedo_image = Image.fromarray(baked[..., :3], mode="RGB")
        metallic_roughness = np.zeros((*baked.shape[:2], 3), dtype=np.uint8)
        metallic_roughness[..., 1] = baked[..., 3]  # glTF G = roughness
        metallic_roughness[..., 2] = baked[..., 4]  # glTF B = metallic
        mr_image = Image.fromarray(metallic_roughness, mode="RGB")
        material = trimesh.visual.texture.PBRMaterial(
            baseColorTexture=albedo_image, metallicRoughnessTexture=mr_image,
            metallicFactor=1.0, roughnessFactor=1.0,
        )
        prepared_mesh.visual = trimesh.visual.texture.TextureVisuals(
            uv=np.asarray(prepared_mesh.visual.uv), image=albedo_image, material=material,
        )
        return Kandinsky3DTexturePipelineOutput(
            albedo=diffusion.albedo, material=diffusion.material, latents=diffusion.latents,
            mesh=prepared_mesh, albedo_texture=albedo_image,
            metallic_roughness_texture=mr_image,
        )

    def _split_contact_sheet(self, image: torch.Tensor) -> list[np.ndarray]:
        rows, cols = self.config.n_rows, self.config.n_cols
        if image.shape[-2] % rows or image.shape[-1] % cols:
            raise ValueError("Texture canvas dimensions must divide evenly into the view grid")
        height, width = image.shape[-2] // rows, image.shape[-1] // cols
        array = image.detach().float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
        return [array[row * height:(row + 1) * height, col * width:(col + 1) * width]
                for row in range(rows) for col in range(cols)]
