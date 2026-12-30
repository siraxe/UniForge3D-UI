"""ComfyUI nodes for the installed Kandinsky3D geometry pipeline."""
from pathlib import Path

import folder_paths
import torch

from comfy import model_management
from comfy.utils import ProgressBar
from comfy_api.latest import ComfyExtension, Types, io, ui
from kandinsky3d.comfyui_utils import conditioning_image

Pipeline = io.Custom("KANDINSKY3D_PIPELINE")
Mesh = io.Custom("KANDINSKY3D_MESH")


class LoadKandinsky3D(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="LoadKandinsky3D", display_name="Load Kandinsky3D", category="3d/Kandinsky3D",
            inputs=[
                io.String.Input("model", default="ai-forever/Kandinsky3D-geo", tooltip="Hub ID or local snapshot directory"),
                io.String.Input("dino", default="", tooltip="Leave blank to use the checkpoint's DINO encoder"),
            ],
            outputs=[Pipeline.Output("pipeline")],
        )

    @classmethod
    def execute(cls, model, dino=""):
        if not model.strip():
            raise ValueError("Enter a geometry Hub ID or local snapshot directory.")
        from kandinsky3d import Kandinsky3DGeometryPipeline

        options = {"dino_model_id": dino} if dino else {}
        pipe = Kandinsky3DGeometryPipeline.from_pretrained(model, torch_dtype=torch.float16, **options)
        pipe.set_progress_bar_config(disable=True)
        return io.NodeOutput(pipe)


class GenerateKandinsky3DMesh(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="GenerateKandinsky3DMesh", display_name="Generate Kandinsky3D Mesh", category="3d/Kandinsky3D",
            inputs=[
                Pipeline.Input("pipeline"), io.Image.Input("image"),
                io.Mask.Input("mask", tooltip="Connect Load Image's MASK. White is transparent."),
                io.Int.Input("seed", default=42, min=0, max=2**53 - 1, control_after_generate=io.ControlAfterGenerate.fixed),
                io.Int.Input("coarse_steps", optional=True, default=0, min=0, tooltip="0 uses the checkpoint setting"),
                io.Int.Input("detail_steps", optional=True, default=0, min=0, tooltip="0 uses the checkpoint setting"),
                io.Int.Input("target_faces", optional=True, default=0, min=0, tooltip="Before cleanup. 0 uses the checkpoint setting"),
            ],
            outputs=[Mesh.Output("mesh")],
        )

    @classmethod
    def execute(cls, pipeline, image, mask, seed, coarse_steps=0, detail_steps=0, target_faces=0):
        image, remove_background = conditioning_image(image, mask)
        model_management.unload_all_models()
        model_management.soft_empty_cache()
        coarse = coarse_steps or pipeline.coarse_transformer.sampling_defaults()["num_inference_steps"]
        detail = detail_steps or pipeline.transformer.sampling_defaults()["num_inference_steps"]
        progress = ProgressBar(coarse + detail)

        def on_step(pipe, index, timestep, state):
            model_management.throw_exception_if_processing_interrupted()
            offset = coarse if state["stage"] == "detail" else 0
            progress.update_absolute(offset + index + 1)

        original = pipeline.postprocess
        try:
            if target_faces:
                pipeline.postprocess = dict(original, n_faces=target_faces)
            result = pipeline(image, seed=seed, coarse_num_inference_steps=coarse,
                              num_inference_steps=detail, callback_on_step_end=on_step,
                              remove_background=remove_background)
            return io.NodeOutput(result.meshes[0])
        finally:
            pipeline.postprocess = original


class SaveKandinsky3DMesh(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="SaveKandinsky3DMesh", display_name="Save Kandinsky3D Mesh", category="3d/Kandinsky3D",
            is_output_node=True,
            inputs=[Mesh.Input("mesh"), io.String.Input("filename_prefix", default="3d/Kandinsky3D")],
            outputs=[io.File3DGLB.Output("glb"), io.String.Output("path")],
        )

    @classmethod
    def execute(cls, mesh, filename_prefix):
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory()
        )
        filename = f"{name}_{counter:05}_.glb"
        path = str(Path(folder) / filename)
        mesh.export(path)
        saved = ui.SavedResult(filename, subfolder, io.FolderType.output)
        return io.NodeOutput(Types.File3D(path), path, ui=ui.Saved3DModels([saved]))


class Kandinsky3DExtension(ComfyExtension):
    async def get_node_list(self):
        return [LoadKandinsky3D, GenerateKandinsky3DMesh, SaveKandinsky3DMesh]


async def comfy_entrypoint():
    return Kandinsky3DExtension()
