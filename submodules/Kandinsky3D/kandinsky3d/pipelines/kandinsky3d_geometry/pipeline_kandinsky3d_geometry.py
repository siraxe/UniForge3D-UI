import time
from contextlib import contextmanager
from torch.nn.utils.stateless import _reparametrize_module
from functools import wraps
from pathlib import Path
from typing import Optional, Sequence, Tuple, Union

import torch
from diffusers import SchedulerMixin
from diffusers.pipelines.pipeline_utils import DiffusionPipeline
from PIL import Image

from ...background_removal import RMBGBackgroundRemover, RMBG_MODEL_ID, RMBG_REVISION
from ...dino_encoder import (
    GEOMETRY_DINO_INPUT_DTYPE,
    GEOMETRY_DINO_MODEL_ID,
    GEOMETRY_DINO_REVISION,
)
from ...image_processor import Kandinsky3DImageCondition, Kandinsky3DImageProcessor, encode_dino_condition
from ...mesh_processor import DetailAnchors, coarse_mesh_to_anchors, finalize_detail_mesh
from ...models import AutoencoderHybrid, HybridFlowTransformerModel
from ...utils.torch_utils import stage_timed
from ...schedulers import copy_flow_scheduler
from .pipeline_output import Kandinsky3DGeometryPipelineOutput

def _snapshot_download(repo_id: str, **kwargs) -> str:
    """Fetch a whole Hub geometry repo, including the canvas config outside `model_index.json`.

    `DiffusionPipeline.download` cannot be used for this package: it rejects any component
    library that is not `diffusers`/`transformers` (our components live in `kandinsky3d.models.*`)
    and it skips `image_processor/`, which `save_auxiliary_configs` serializes separately.
    """
    from huggingface_hub import snapshot_download

    return snapshot_download(
        repo_id,
        revision=kwargs.get("revision"),
        cache_dir=kwargs.get("cache_dir"),
        token=kwargs.get("token"),
        local_files_only=kwargs.get("local_files_only", False),
        force_download=kwargs.get("force_download", False),
        proxies=kwargs.get("proxies"),
        ignore_patterns=["image_encoder/**", "feature_extractor/**"],
    )


def _release_hooks_after_call(method):
    @wraps(method)
    def wrapped(self, *args, **kwargs):
        try:
            return method(self, *args, **kwargs)
        finally:
            self.maybe_free_model_hooks()
    return wrapped


class Kandinsky3DGeometryPipeline(DiffusionPipeline):
    """Image to mesh in two flow-matching stages.

    The coarse stage samples fixed-key latents on a BCC lattice and decodes a 512^3 mesh;
    its voxelized surface gives the anchor points of the detail stage, which samples point
    latents there and decodes a 2048^3 mesh that is repaired and decimated.

    image_encoder / feature_extractor: external DINOv3 ViT-H+/16 checkpoint and its HF processor;
        the geometry snapshot stores only the model id and revision, not DINO files.
    image_processor: RGBA conditioning canvas (hub: image_processor/preprocessor_config.json).
    coarse_transformer, coarse_vae, coarse_scheduler: the first stage.
    transformer, vae, scheduler: the detail stage.
    postprocessing_config.json: keyword arguments of ops.repair_ops.postprocess_mesh_cuda.
    """

    _optional_components = ["image_encoder", "feature_extractor", "image_processor"]

    model_cpu_offload_seq = "image_encoder->coarse_transformer->coarse_vae->transformer->vae"

    def __init__(
        self,
        image_encoder,
        feature_extractor,
        coarse_transformer: HybridFlowTransformerModel,
        coarse_vae: AutoencoderHybrid,
        coarse_scheduler: SchedulerMixin,
        transformer: HybridFlowTransformerModel,
        vae: AutoencoderHybrid,
        scheduler: SchedulerMixin,
        image_processor: Kandinsky3DImageProcessor,
        postprocess: Optional[dict] = None,
        dino_model_id: str = GEOMETRY_DINO_MODEL_ID,
        dino_revision: Optional[str] = GEOMETRY_DINO_REVISION,
    ):
        super().__init__()
        # `image_processor` is a required `__init__` argument, so diffusers derives it from the
        # signature and expects it in `components`. It is stored as `_image_processor` (so it is
        # excluded from the model CPU-offload walk, the same way `_optional_components` are
        # handled) and reaches `model_index.json` via `save_auxiliary_configs`. Registering the
        # name with `None` puts the key the check wants into `config` without claiming a diffusers
        # component; without it diffusers 0.35.1 raises "incorrectly initialized" on `components`.
        self._image_processor = image_processor
        self._background_remover = None
        self._rmbg_options = {}
        self.register_to_config(image_processor=(None, None))
        self.register_modules(
            image_encoder=image_encoder,
            feature_extractor=feature_extractor,
            coarse_transformer=coarse_transformer,
            coarse_vae=coarse_vae,
            coarse_scheduler=copy_flow_scheduler(coarse_scheduler),
            transformer=transformer,
            vae=vae,
            scheduler=copy_flow_scheduler(scheduler),
        )
        # Mesh cleanup policy is stored in postprocessing_config.json, not model_index.
        self.postprocess = dict(postprocess or {})
        self.register_to_config(dino_model_id=dino_model_id, dino_revision=dino_revision)
        from ...loaders.pipeline_io import assert_image_cond_dims_match_dino
        assert_image_cond_dims_match_dino(self)
        if not coarse_transformer.fixed_positions:
            raise ValueError("The coarse stage requires fixed BCC positions")
        if transformer.fixed_positions:
            raise ValueError("The detail stage requires mesh anchor positions")

        for stage, flow, decoder in (("coarse", coarse_transformer, coarse_vae),
                                     ("detail", transformer, vae)):
            width = decoder.config.vae_inference_config.get("latent_dim")
            if width is not None and flow.latent_dim != int(width):
                raise ValueError(f"{stage} transformer/VAE latent_dim mismatch: {flow.latent_dim} != {width}")
            fixed = bool(decoder.config.vae_inference_config.get("key_fix", False))
            if fixed != flow.fixed_positions:
                raise ValueError(f"{stage} transformer/VAE key_fix mismatch")
            if fixed and flow.grid_res != decoder.res_fix:
                raise ValueError(f"{stage} transformer/VAE res_fix mismatch")


    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *args, pinned_cpu_offload=None, **kwargs):
        """Stage one model at a time from pageable CPU memory by default."""
        from ...loaders.pipeline_io import resolve_image_processor
        from transformers import AutoImageProcessor

        # Resolve one immutable snapshot for standard and auxiliary components alike.
        hub_path = Path(pretrained_model_name_or_path)
        if not hub_path.is_dir():
            hub_path = Path(_snapshot_download(pretrained_model_name_or_path, **kwargs))
        if "image_processor" not in kwargs:
            kwargs["image_processor"] = resolve_image_processor(hub_path)

        # DINO weights are sourced from their upstream Hub repo, not duplicated in
        # every geometry snapshot. The model id and immutable revision are recorded
        # in model_index.json, while explicit call kwargs can select another version.
        pipeline_config = cls.load_config(str(hub_path))
        from ...loaders.pipeline_io import resolve_postprocessing_config

        kwargs.setdefault("postprocess", resolve_postprocessing_config(hub_path, pipeline_config))
        dino_model_id = kwargs.get(
            "dino_model_id", pipeline_config.get("dino_model_id", GEOMETRY_DINO_MODEL_ID)
        )
        dino_revision = kwargs.get(
            "dino_revision", pipeline_config.get("dino_revision", GEOMETRY_DINO_REVISION)
        )
        kwargs["dino_model_id"] = dino_model_id
        kwargs["dino_revision"] = dino_revision
        token = kwargs.get("token")
        local_files_only = kwargs.get("local_files_only", False)
        if kwargs.get("image_encoder") is None:
            from ...dino_encoder import load_geometry_image_encoder

            kwargs["image_encoder"] = load_geometry_image_encoder(
                dino_model_id, revision=dino_revision, token=token,
                local_files_only=local_files_only,
            )
        if kwargs.get("feature_extractor") is None:
            kwargs["feature_extractor"] = AutoImageProcessor.from_pretrained(
                dino_model_id, revision=dino_revision, token=token,
                local_files_only=local_files_only,
            )
        dtype = kwargs.pop("dtype", None)
        if dtype is not None:
            if "torch_dtype" in kwargs:
                raise ValueError("Pass only one of `dtype` or `torch_dtype`.")
            # The pinned Diffusers 0.35.1 loader still consumes torch_dtype.
            # Newer Diffusers resolves either spelling to its component dtype.
            kwargs["torch_dtype"] = dtype
        dtype = kwargs.get("torch_dtype")
        if isinstance(dtype, torch.dtype):
            kwargs["torch_dtype"] = {"default": dtype}
        elif isinstance(dtype, dict):
            kwargs["torch_dtype"] = dict(dtype)
        pipe = super().from_pretrained(str(hub_path), *args, **kwargs)
        pipe._rmbg_options = {
            "local_files_only": local_files_only,
            "cache_dir": kwargs.get("cache_dir"),
        }
        from ...dino_encoder import configure_geometry_dino

        configure_geometry_dino(pipe.image_encoder)
        if pinned_cpu_offload is not False and kwargs.get("device_map") is None and torch.cuda.is_available():
            pipe.enable_stage_cpu_offload(torch.cuda.current_device(), pin_memory=bool(pinned_cpu_offload))
        return pipe

    _stage_device = None

    def enable_pinned_cpu_offload(self, gpu_id=0):
        """Keep weights in pinned host memory and upload only the current stage."""
        self.enable_stage_cpu_offload(gpu_id, pin_memory=True)

    def enable_stage_cpu_offload(self, gpu_id=0, *, pin_memory=False):
        """Retain CPU weights and upload one stage at a time."""
        self.remove_all_hooks()
        for name in self.model_cpu_offload_seq.split("->"):
            module = getattr(self, name).cpu()
            if pin_memory:
                module._apply(lambda t: t if t.is_pinned() else t.pin_memory())
            else:
                # Fault in mapped weights without allocating a pinned copy.
                for tensor in (*module.parameters(), *module.buffers()):
                    if tensor.ndim and tensor.is_contiguous():
                        tensor.view(-1).view(torch.uint8)[::4096].sum()
        self._stage_device = torch.device("cuda", gpu_id)

    def to(self, *args, **kwargs):
        # Explicit Diffusers placement (including model offload) takes precedence.
        pipe = super().to(*args, **kwargs)
        device = kwargs.get("device", args[0] if args else None)
        if device is not None and not isinstance(device, torch.dtype):
            self._stage_device = None
        return pipe

    @property
    def _execution_device(self):
        return self._stage_device or super()._execution_device

    @contextmanager
    def _stage(self, module):
        if self._stage_device is None:
            yield
            return
        buffers = dict(module.named_buffers())
        state = {name: tensor.to(self._stage_device, non_blocking=True)
                 for name, tensor in (*module.named_parameters(), *buffers.items())}
        with _reparametrize_module(module, state, strict=True, stack_weights=True):
            yield
            for name, host in buffers.items():
                host.copy_(module.get_buffer(name), non_blocking=True)
            if buffers:
                torch.cuda.current_stream(self._stage_device).synchronize()

    def save_pretrained(self, save_directory, **kwargs):
        from ...loaders.pipeline_io import save_auxiliary_configs

        push_to_hub = kwargs.pop("push_to_hub", False)
        repo_id = kwargs.pop("repo_id", Path(save_directory).name)
        token = kwargs.pop("token", None)
        private = kwargs.pop("private", None)
        commit_message = kwargs.pop("commit_message", None)
        create_pr = kwargs.pop("create_pr", False)
        image_encoder, feature_extractor = self.image_encoder, self.feature_extractor
        self.register_modules(image_encoder=None, feature_extractor=None)
        try:
            super().save_pretrained(save_directory, **kwargs)
        finally:
            self.register_modules(image_encoder=image_encoder, feature_extractor=feature_extractor)
        save_auxiliary_configs(self, save_directory)
        if push_to_hub:
            from huggingface_hub import HfApi

            api = HfApi(token=token)
            repo = api.create_repo(repo_id, private=private, exist_ok=True)
            return self._upload_folder(
                save_directory, repo.repo_id, token=token,
                commit_message=commit_message, create_pr=create_pr,
            )

    @property
    def image_processor(self) -> Kandinsky3DImageProcessor:
        return self._image_processor

    def runtime_info(self) -> dict:
        """Report the selected kernels and precision without reading environment secrets."""
        from importlib.metadata import version
        from ...nn.dit import inference_stack as dit
        from ...nn.vae import inference_stack as vae
        return {
            "torch": torch.__version__, "cuda": torch.version.cuda,
            "diffusers": version("diffusers"), "transformers": version("transformers"),
            "placement": "staged" if self._stage_device else str(self.device),
            "dit_attention": dit._dit_flash_pref,
            "vae_attention": vae._vae_flash_pref,
            "transformer_dtype": str(self.transformer.dtype),
            "vae_dtype": str(self.vae.dtype),
            "fast_fmc": getattr(self.vae._decode_backend, "fast_fmc", None),
            "transformer_config_schema": self.transformer.config.config_schema_version,
        }

    def prepare_image(
        self,
        image: Union[Image.Image, torch.Tensor],
        *,
        remove_background: bool = False,
    ) -> torch.Tensor:
        """Prepare the conditioning canvas; optionally remove an RGB background with RMBG."""
        if torch.is_tensor(image):
            if image.ndim != 4 or image.shape[0] != 1 or image.shape[1] != 4:
                raise ValueError("Prepared image must have shape [1, 4, H, W]")
            if not image.is_floating_point() or not torch.isfinite(image).all():
                raise ValueError("Prepared image must contain finite floating-point values")
            if image.min() < 0 or image.max() > 1:
                raise ValueError("Prepared image values must be in [0, 1]")
            return image.to(self._execution_device)
        if remove_background and image.mode != "RGBA":
            if self._background_remover is None:
                self._background_remover = RMBGBackgroundRemover.from_pretrained(
                    RMBG_MODEL_ID,
                    revision=RMBG_REVISION,
                    trust_remote_code=True,
                    device="cpu",
                    **self._rmbg_options,
                )
            if self._stage_device is None:
                self._background_remover.model.to(self._execution_device)
            with self._stage(self._background_remover.model):
                image = self._background_remover(image)
        return self.image_processor.preprocess(image, device=self._execution_device)

    @torch.no_grad()
    def encode_image(self, image: torch.Tensor, transformer: HybridFlowTransformerModel) -> Kandinsky3DImageCondition:
        """DINOv3 tokens of the canvas at the image resolution and masking of the given transformer."""
        config = transformer.config.dit_config
        return encode_dino_condition(
            image,
            self.image_encoder,
            self.feature_extractor,
            img_res=int(config.get("img_res", 1024)),
            mask_image=bool(config.get("mask_image", True)),
            luma=bool(config.get("luma", False)),
            dino_dtype=GEOMETRY_DINO_INPUT_DTYPE,
        )

    @torch.no_grad()
    def _denoise(
        self,
        transformer: HybridFlowTransformerModel,
        scheduler: SchedulerMixin,
        condition: Kandinsky3DImageCondition,
        positions: Optional[torch.Tensor],
        num_inference_steps: Optional[int],
        guidance_scale: Optional[float],
        guidance_interval: Optional[Sequence[float]],
        generator: Optional[torch.Generator],
        callback=None,
    ) -> torch.Tensor:
        """Sample flow latents using an invocation-local scheduler."""
        defaults = transformer.sampling_defaults()
        steps = defaults["num_inference_steps"] if num_inference_steps is None else int(num_inference_steps)
        cfg = defaults["guidance_scale"] if guidance_scale is None else float(guidance_scale)
        interval = list(defaults["guidance_interval"] if guidance_interval is None else guidance_interval)
        from ..sampling import sample_flow_latents

        device = self._execution_device
        with self._stage(transformer), self.progress_bar(total=(steps - 1) * scheduler.order + 1) as progress_bar:
            def on_step(index, timestep, latents):
                progress_bar.update()
                if callback is not None:
                    return callback(index, timestep, latents)

            latents = sample_flow_latents(
                transformer,
                image_embeds=[feature.to(device) for feature in condition.features],
                image_positions=[position.to(device) for position in condition.positions],
                image_token=condition.token.to(device),
                key_pcd=positions.to(device) if positions is not None else None,
                generator=generator, scheduler=scheduler,
                num_inference_steps=steps, guidance_scale=cfg,
                guidance_interval=interval, callback=on_step,
            )

        return latents

    @stage_timed("sampled fix latent")
    def sample_coarse(
        self,
        condition: Kandinsky3DImageCondition,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        guidance_interval: Optional[Sequence[float]] = None,
        generator: Optional[torch.Generator] = None,
        callback=None,
    ) -> torch.Tensor:
        """First-stage latents [1, N_bcc, C] (denormalized) on the BCC lattice."""
        return self._denoise(
            self.coarse_transformer, self.coarse_scheduler, condition, None,
            num_inference_steps, guidance_scale, guidance_interval, generator, callback,
        )

    @torch.no_grad()
    @stage_timed("decoded fix mesh")
    def decode_coarse(self, latents: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """First-stage mesh (vertices, faces) in the coarse frame."""
        with self._stage(self.coarse_vae):
            decoded = self.coarse_vae.decode(latents)
        return decoded.vertices[0], decoded.faces[0]

    @torch.no_grad()
    def prepare_detail_points(
        self,
        vertices: torch.Tensor,
        faces: torch.Tensor,
        generator: Optional[torch.Generator] = None,
    ) -> DetailAnchors:
        """Anchors of the detail latents on the voxelized coarse surface."""
        return coarse_mesh_to_anchors(
            vertices, faces,
            vox_res=int(self.transformer.config.dit_config["res"]),
            n_queries=int(self.transformer.latent_res),
            voxel_generator=generator,
        )

    @stage_timed("hybrid_dit sample")
    def sample_detail(
        self,
        condition: Kandinsky3DImageCondition,
        key_pcd: torch.Tensor,
        num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        guidance_interval: Optional[Sequence[float]] = None,
        generator: Optional[torch.Generator] = None,
        callback=None,
    ) -> torch.Tensor:
        """Detail latents [1, N, C] (denormalized) at the anchors key_pcd [1, N, 3]."""
        return self._denoise(
            self.transformer, self.scheduler, condition, key_pcd,
            num_inference_steps, guidance_scale, guidance_interval, generator, callback,
        )

    @torch.no_grad()
    @stage_timed("hybrid_vae decode")
    def _decode_detail_vae(
        self, latents: torch.Tensor, key_pcd: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        with self._stage(self.vae):
            decoded = self.vae.decode(latents, key_pcd)
        vertices, faces = decoded.vertices[0], decoded.faces[0]
        del decoded
        return vertices, faces

    @torch.no_grad()
    def decode_mesh(
        self,
        latents: torch.Tensor,
        key_pcd: torch.Tensor,
        deadline: Optional[float] = None,
        return_orig_mesh: bool = False,
    ):
        """Final mesh in the export frame.

        deadline is a time.monotonic() value; ops.mesh.MeshDeadlineExceeded is raised past it.
        """
        from kandinsky3d.ops.mesh import check_mesh_deadline

        vertices, faces = self._decode_detail_vae(latents, key_pcd)
        check_mesh_deadline(deadline, "detail VAE decode")
        return finalize_detail_mesh(
            vertices, faces,
            postprocess=self.postprocess,
            deadline=deadline,
            return_orig_mesh=return_orig_mesh,
        )

    @torch.no_grad()
    @_release_hooks_after_call
    def __call__(
        self,
        image: Union[Image.Image, torch.Tensor],
        num_inference_steps: Optional[int] = None,
        coarse_num_inference_steps: Optional[int] = None,
        guidance_scale: Optional[float] = None,
        coarse_guidance_scale: Optional[float] = None,
        guidance_interval: Optional[Sequence[float]] = None,
        coarse_guidance_interval: Optional[Sequence[float]] = None,
        generator: Optional[torch.Generator] = None,
        coarse_generator: Optional[torch.Generator] = None,
        decode_budget_seconds: Optional[float] = None,
        anchor_voxel_seed: Optional[int] = 42,
        return_orig_mesh: bool = False,
        return_dict: bool = True,
        callback_on_step_end=None,
        return_intermediates: bool = False,
        *,
        seed: Optional[int] = 42,
        remove_background: bool = False,
    ):
        """Generate one mesh.

        image: PIL image or prepared canvas [1, 4, R, R]. Set ``remove_background=True``
            to run RMBG on RGB PIL input; RGBA alpha is preserved as supplied.
        num_inference_steps, guidance_scale, guidance_interval (and coarse_*): None takes the
            values of the original config; CFG is applied while guidance_interval[0] <= t <= [1].
        seed: fallback diffusion seed. Without explicit generators, the two stages use
            independent local generators initialized with this seed. None picks a fresh seed.
        generator / coarse_generator: explicit RNGs override seed. If only generator is
            supplied, both stages consume it in sequence.
        anchor_voxel_seed: independent seed for surface sampling; None picks a fresh seed.
        decode_budget_seconds: wall time budget of the detail decode and postprocess, None for no limit.
        """
        if isinstance(image, (list, tuple)):
            if len(image) != 1:
                raise ValueError("Kandinsky3DGeometryPipeline generates one mesh per call")
            image = image[0]
        device = self._execution_device
        if device.type != "cuda":
            raise RuntimeError(
                "Kandinsky3DGeometryPipeline requires CUDA for mesh decoding. "
                "Enable pinned CPU offload or call pipe.to('cuda')."
            )
        if generator is None:
            generator = torch.Generator(device=device)
            if seed is None:
                generator.seed()
            else:
                generator.manual_seed(int(seed))
            if coarse_generator is None:
                coarse_generator = torch.Generator(device=device).manual_seed(generator.initial_seed())
        elif coarse_generator is None:
            coarse_generator = generator

        voxel_generator = torch.Generator(device=device)
        if anchor_voxel_seed is None:
            voxel_generator.seed()
        else:
            voxel_generator.manual_seed(int(anchor_voxel_seed))

        canvas = self.prepare_image(image, remove_background=remove_background)
        with self._stage(self.image_encoder):
            detail_condition = self.encode_image(canvas, self.transformer)
            coarse_condition = self.encode_image(canvas.clone(), self.coarse_transformer)

        coarse_latents = self.sample_coarse(
            coarse_condition, coarse_num_inference_steps, coarse_guidance_scale, coarse_guidance_interval,
            coarse_generator,
            (lambda i, t, x: callback_on_step_end(self, i, t, {"latents": x, "stage": "coarse"})) if callback_on_step_end else None,
        )

        vertices, faces = self.decode_coarse(coarse_latents)

        anchors = self.prepare_detail_points(vertices, faces, generator=voxel_generator)
        del vertices, faces, coarse_condition

        latents = self.sample_detail(
            detail_condition, anchors.key_pcd, num_inference_steps, guidance_scale, guidance_interval,
            generator,
            (lambda i, t, x: callback_on_step_end(self, i, t, {"latents": x, "stage": "detail"})) if callback_on_step_end else None,
        )

        deadline = time.monotonic() + decode_budget_seconds if decode_budget_seconds is not None else None
        mesh = self.decode_mesh(latents, anchors.key_pcd, deadline, return_orig_mesh)
        meshes = [mesh]

        output = Kandinsky3DGeometryPipelineOutput(
            meshes=meshes,
            runtime_info=self.runtime_info(),
            coarse_meshes=[anchors.coarse_mesh] if return_intermediates else None,
            latents=latents if return_intermediates else None,
            coarse_latents=coarse_latents if return_intermediates else None,
            key_pcd=anchors.key_pcd if return_intermediates else None,
            source_shift=anchors.shift if return_intermediates else None,
            source_scale=anchors.scale if return_intermediates else None,
            source_margin=anchors.margin if return_intermediates else None,
            image=canvas if return_intermediates else None,
        )
        if not return_dict:
            return (meshes,)
        return output
