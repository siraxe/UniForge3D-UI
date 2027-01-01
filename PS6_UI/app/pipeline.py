"""Generation, upscale, repair and refinement workflows."""

import shutil
import time
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QObject, Signal
from PySide6.QtWidgets import QFileDialog, QMessageBox

from dialogs import stage2_rescale_enabled as _stage2_rescale_enabled
from model_paths import (missing_direct3d_assets,
                         missing_direct3d_int8_assets, missing_hi3d_assets,
                         missing_lato2_assets, missing_ultratex_assets)
from app.state import VIEWS_FILENAME
from paths import (
    MODEL_DIR,
    OUTPUT_DIR,
    ROOT,
    _cellocut_output_path,
    _coarse_state_path,
    _detail_state_path,
    _direct3d_output_path,
    _hi3d_output_path,
    _kandi_detail_output_path,
    _kandi_final_output_path,
    _lato_output_path,
    _paths_equal,
    _shape512_state_path,
    _shape_state_path,
    _stage2_output_path,
    _textured_output_path,
)


NL = chr(10)


def _same_dir(left: Path, right: Path) -> bool:
    try:
        return Path(left).resolve() == Path(right).resolve()
    except OSError:
        return Path(left) == Path(right)


def _mesh_file_has_uvs(path) -> bool:
    """True when the mesh file on disk carries texture coordinates."""
    try:
        import trimesh
        scene = trimesh.load(str(path), force="scene", process=False)
        for geom in scene.geometry.values():
            if getattr(getattr(geom, "visual", None), "uv", None) is not None:
                return True
    except Exception:
        pass
    return False

class Pipeline(QObject):
    """Runs the model pipeline and reacts to its finished jobs."""

    log = Signal(str, str)
    changed = Signal()

    def __init__(self, window, viewer, jobs, models, edits, app, left,
                 parent=None):
        super().__init__(parent)
        self.window = window
        self.viewer = viewer
        self.jobs = jobs
        self.models = models
        self.edits = edits
        self.app = app
        self.left = left
        #: source -> (stored source, stored cutout) of the generation in
        #: flight, applied to the image list when it finishes
        self._generate_input_map: dict = {}

    # -- generation ----------------------------------------------------------
    def generate(self):
        if self.jobs.busy:
            return
        if not self.app.image_paths:
            QMessageBox.information(self.window, "UniForge3D",
                                    "Add an input image first.")
            return
        sources = list(self.app.image_paths)
        self.queue_after_cutouts(
            sources, lambda: self._start_generate(sources))

    def _start_generate(self, sources: list[Path]):
        sources = [p for p in sources if p in self.app.image_paths]
        if not sources:
            self.log.emit("No input images left; generation cancelled.", "warn")
            return
        images = [self.app.cutout_map.get(p, p) for p in sources]
        ready = sum(1 for p in sources if p in self.app.cutout_map)
        if ready:
            self.log.emit(f"Using pre-removed backgrounds for "
                          f"{ready}/{len(sources)} image(s) - RMBG-2.0 will "
                          "be skipped for them.", "info")
        self.models.clear_stage1()
        geometry_only = self.left.mode_combo.currentIndex() == 1
        stop_at_stage1 = self.left.stop_stage1_check.isChecked()
        geometry_only = geometry_only or stop_at_stage1
        base_name = sources[0].stem + "_" + time.strftime("%Y%m%d_%H%M%S")
        out_dir = OUTPUT_DIR / base_name
        output_name = ("obj_512.glb" if stop_at_stage1
                       else "obj.glb")
        suffix = 2
        while any((out_dir / name).exists()
                  for name in ("obj.glb", "obj_512.glb")):
            out_dir = OUTPUT_DIR / f"{base_name}_{suffix}"
            suffix += 1
        output_path = out_dir / output_name
        self._generate_input_map = self._copy_input_images(out_dir, sources)
        state_path = (_shape_state_path(output_path)
                      if geometry_only and not stop_at_stage1 else None)
        self.jobs.begin("stage1" if stop_at_stage1 else
                        "geometry" if geometry_only else "textured",
                        state_path, images)
        self.changed.emit()
        self.jobs.worker.start_run(
            images, output_path,
            seed=(None if self.left.seed_spin.value() < 0
                  else self.left.seed_spin.value()),
            grid_size=int(self.left.grid_combo.currentText()),
            texture_size=int(self.left.tex_combo.currentText()),
            steps=self.left.steps_spin.value(),
            texture=not geometry_only,
            shape_state=state_path,
            stop_at_stage1=stop_at_stage1,
        )
        self.log.emit("Generation queued.", "info")

    # -- Kandinsky3D generator (Generator dropdown = Kandinsky3D) ------------
    def _kandi_pick_image(self) -> Path | None:
        """Single-image pick for Kandinsky3D: the REF-tagged image wins,
        otherwise the first image in the list (logging which is used)."""
        sources = list(self.app.image_paths)
        if not sources:
            return None
        source = self.app.ref_reference
        if source not in sources:
            source = sources[0]
            if len(sources) > 1:
                self.log.emit(
                    "Kandinsky3D is single-image; using the first image "
                    f"({source.name}). Tag a thumbnail REF to pick another.",
                    "warn")
        else:
            self.log.emit(
                "Kandinsky3D is single-image; using the REF image "
                f"({source.name}).", "info")
        return source

    def run_kandinsky(self):
        """Kandinsky3D stage 1: image -> coarse 512 mesh + sidecar."""
        if self.jobs.busy:
            return
        source = self._kandi_pick_image()
        if source is None:
            QMessageBox.information(self.window, "Kandinsky3D",
                                    "Add an input image first.")
            return
        sources = [source]
        self.queue_after_cutouts(
            sources, lambda: self._start_kandinsky(sources),
            what="the Kandinsky3D coarse stage")

    def _start_kandinsky(self, sources: list[Path]):
        sources = [p for p in sources if p in self.app.image_paths]
        if not sources:
            self.log.emit("No input images left; generation cancelled.",
                          "warn")
            self.changed.emit()
            return
        image = self.app.cutout_map.get(sources[0], sources[0])
        self.models.clear_stage1()
        base_name = sources[0].stem + "_" + time.strftime("%Y%m%d_%H%M%S")
        out_dir = OUTPUT_DIR / base_name
        suffix = 2
        while (out_dir / "obj_512.glb").exists():
            out_dir = OUTPUT_DIR / f"{base_name}_{suffix}"
            suffix += 1
        output_path = out_dir / "obj_512.glb"
        self._generate_input_map = self._copy_input_images(out_dir, sources)
        self.jobs.begin("geometry", None, [image])
        self.changed.emit()
        self.jobs.kandinsky.start(
            image, output_path,
            seed=(None if self.left.seed_spin.value() < 0
                  else self.left.seed_spin.value()),
            coarse_steps=self.left.kandi_coarse_steps.value(),
            guidance_scale=self.left.kandi_guidance.value(),
            max_faces=self.left.kandi_max_faces.value(),
            low_vram=self.left.kandi_low_vram.isChecked(),
            mode="coarse",
        )
        self.log.emit("Kandinsky3D stage 1 (coarse 512) queued; Run detail "
                      "is available when it finishes.", "info")

    # -- Kandinsky3D staged continuation -------------------------------------
    def run_detail_stage(self):
        """Stage 2: coarse mesh -> detail latents + raw 1024 preview."""
        if self.jobs.busy:
            self.changed.emit()
            return
        loaded = self.viewer.current_path
        if loaded is None or not loaded.is_file():
            QMessageBox.information(
                self.window, "Kandinsky3D",
                "Load the coarse 512 mesh first; Run detail continues from "
                "its .coarse_state.npz sidecar.")
            self.changed.emit()
            return
        coarse_state = _coarse_state_path(loaded)
        # The mesh always travels with the request: the worker uses it to
        # build a sidecar when none exists, and to detect a stale one
        # (edited mesh, or a sidecar written before scale-back existed).
        coarse_mesh = loaded
        if not coarse_state.is_file():
            self.log.emit(
                f"No .coarse_state.npz next to {loaded.name}; Run detail "
                "will build one from the mesh in the scene.", "info")
        source = self._kandi_pick_image()
        if source is None:
            QMessageBox.information(
                self.window, "Kandinsky3D",
                "Add the input image used for the coarse pass.")
            return
        sources = [source]
        self.queue_after_cutouts(
            sources, lambda: self._start_detail_stage(sources, loaded,
                                                      coarse_state,
                                                      coarse_mesh),
            what="the detail stage")

    def _start_detail_stage(self, sources: list[Path], loaded: Path,
                            coarse_state: Path,
                            coarse_mesh: Path | None = None):
        sources = [p for p in sources if p in self.app.image_paths]
        if not sources:
            self.log.emit("No input images left; detail stage cancelled.",
                          "warn")
            self.changed.emit()
            return
        image = self.app.cutout_map.get(sources[0], sources[0])
        output_path = _kandi_detail_output_path(loaded)
        self._copy_input_images(output_path.parent, sources)
        self.jobs.begin("geometry", None, [image])
        self.changed.emit()
        self.jobs.kandinsky.start(
            image, output_path,
            seed=(None if self.left.seed_spin.value() < 0
                  else self.left.seed_spin.value()),
            steps=self.left.kandi_detail_steps.value(),
            guidance_scale=self.left.kandi_guidance.value(),
            dec_faces=self.left.kandi_dec1024.value(),
            low_vram=self.left.kandi_low_vram.isChecked(),
            mode="detail",
            coarse_state=coarse_state,
            coarse_mesh=coarse_mesh,
        )
        self.log.emit("Kandinsky3D stage 2 (detail 1024) queued; Extract "
                      "final is available when it finishes.", "info")

    def run_kandi_extract(self):
        """Stage 3: saved detail latents -> repaired 2048 final mesh.

        Without a .detail_state.pt sidecar (any other selected mesh) the
        same CUDA cleanup runs directly on the mesh instead - no diffusion
        models load, scale/position are preserved."""
        if self.jobs.busy:
            self.changed.emit()
            return
        loaded = self.viewer.current_path
        if loaded is None or not loaded.is_file():
            QMessageBox.information(
                self.window, "Kandinsky3D",
                "Load a mesh first; Extract final decodes its detail "
                "latents at 2048, or cleans up the mesh itself when no "
                "latents sidecar exists.")
            self.changed.emit()
            return
        detail_state = _detail_state_path(loaded)
        if not detail_state.is_file():
            output_path = _kandi_final_output_path(
                loaded, self.left.kandi_max_faces.value())
            self.jobs.begin("geometry", None, None)
            self.changed.emit()
            self.jobs.kandinsky.start(
                None, output_path,
                max_faces=self.left.kandi_max_faces.value(),
                low_vram=self.left.kandi_low_vram.isChecked(),
                mode="repair",
                mesh=loaded,
            )
            self.log.emit(
                f"No .detail_state.pt next to {loaded.name}; running the "
                "CUDA cleanup (hole fill, orientation, simplify) on the "
                "mesh itself instead of a 2048 latent decode.", "info")
            return
        output_path = _kandi_final_output_path(
            loaded, self.left.kandi_max_faces.value())
        self.jobs.begin("geometry", None, None)
        self.changed.emit()
        self.jobs.kandinsky.start(
            None, output_path,
            max_faces=self.left.kandi_max_faces.value(),
            low_vram=self.left.kandi_low_vram.isChecked(),
            mode="extract",
            detail_state=detail_state,
        )
        self.log.emit("Kandinsky3D stage 3 (extract 2048) queued.", "info")

    def _copy_input_images(self, out_dir: Path, sources: list[Path]):
        """Copy the images used by this run into out_dir/inputs.

        Returns ``{source: (stored source, stored cutout or None)}`` so the
        caller can point the UI at the stored copies."""
        inputs_dir = out_dir / "inputs"
        used = 0
        copied = 0
        views: dict[str, str] = {}
        mapping: dict[Path, tuple[Path, Path | None]] = {}
        try:
            for src in sources:
                src = Path(src)
                if not src.is_file():
                    continue
                inputs_dir.mkdir(parents=True, exist_ok=True)
                if _same_dir(src.parent, inputs_dir):
                    # Already stored in this folder's inputs (the image was
                    # added while the project was open); never copy a file
                    # onto a duplicate of itself.
                    target = src
                else:
                    stem, n = src.stem, 2
                    target = inputs_dir / f"{stem}_src{src.suffix}"
                    while target.exists():
                        target = inputs_dir / f"{stem}_{n}_src{src.suffix}"
                        n += 1
                    shutil.copy2(src, target)
                    copied += 1
                used += 1
                view = self.app.view_map.get(src)
                if view:
                    views[target.name] = view
                stored_cutout = None
                cutout = self.app.cutout_map.get(src)
                if cutout is not None and Path(cutout).is_file():
                    cutout = Path(cutout)
                    if _same_dir(cutout.parent, inputs_dir):
                        stored_cutout = cutout
                    else:
                        base = (target.stem[:-4]
                                if target.stem.endswith("_src")
                                else target.stem)
                        stored_cutout = inputs_dir / f"{base}_cutout.png"
                        shutil.copy2(cutout, stored_cutout)
                mapping[src] = (target, stored_cutout)
            if used:
                note = ""
                if views and self.app.save_views(inputs_dir, views):
                    note = (f"; {len(views)} reference view(s) saved to "
                            f"{VIEWS_FILENAME}")
                if copied:
                    self.log.emit(f"Copied {copied} input image(s) to "
                                  f"{inputs_dir}.{note}", "info")
                elif note:
                    self.log.emit(f"Input image(s) already in {inputs_dir}"
                                  f"{note}", "info")
        except OSError as ex:
            self.log.emit("Could not copy input images into the run folder: "
                          f"{ex}", "warn")
        return mapping

    def open_folder(self, folder: Path):
        """Load a project folder's images, then its models."""
        folder = Path(folder)
        self.jobs.clear_pending()
        # The Early-stop run bookkeeping belongs to the previously opened
        # project; keeping it would make Hi3D / 2nd stage prefer that run's
        # images over this folder's REF selection.
        self.models.clear_stage1()
        loaded = self.app.load_folder(folder)
        if loaded is not None:
            count, restored, inputs = loaded
            where = "inputs subfolder" if inputs else "folder"
            note = f"; {restored} cutout(s) restored." if restored else "."
            self.log.emit(f"Loaded {count} input image(s) from the project "
                          f"{where}{note}", "info")
        self.models.open_folder(folder)
        if loaded is None and self.app.image_paths:
            # A folder without stored images was opened while imported
            # (loose) images are already in the workspace: keep them in the
            # project by copying them into its inputs folder.
            stored = self.app.store_loose_images(folder)
            if stored:
                self.log.emit(f"Stored {stored} previously imported "
                              f"image(s) in {folder.name}/inputs.", "info")
        self.changed.emit()

    def _cutout_backend(self) -> tuple[str, str]:
        """(worker key, display label) chosen in the input panel."""
        combo = getattr(self.left, "rmbg_model_combo", None)
        key = (combo.currentData() if combo is not None else None) or "birefnet"
        label = combo.currentText() if combo is not None else "BiRefNet"
        return str(key), str(label)

    def remove_background(self):
        """Cut out the imported images with the selected model (light process).

        Always re-runs on every imported image so switching the dropdown
        (BiRefNet / RMBG) recuts existing cutouts with the other model.
        """
        if self.jobs.busy:
            return
        todo = list(self.app.image_paths)
        if not todo:
            self.log.emit("No imported images to remove backgrounds from.",
                          "info")
            return
        model, label = self._cutout_backend()
        self.log.emit(f"Removing backgrounds for {len(todo)} image(s) with "
                      f"{label} (loads only the segmentation model) ...",
                      "info")
        self.changed.emit()
        self.jobs.rmbg.start(todo, model=model)

    def queue_after_cutouts(self, sources: list[Path],
                            start: Callable[[], None],
                            what: str = "generation") -> None:
        """Cut out missing images with the selected model, then *start*."""
        todo = [p for p in sources if p not in self.app.cutout_map]
        if not todo:
            start()
            return
        model, label = self._cutout_backend()
        self.log.emit(f"Removing backgrounds for {len(todo)} image(s) with "
                      f"{label} before {what} ...", "info")
        self.jobs.queue_after_rmbg(start)
        self.changed.emit()
        try:
            self.jobs.rmbg.start(todo, model=model)
        except Exception as ex:  # keep generation possible if RMBG cannot start
            self.jobs.cancel_after_rmbg()
            self.log.emit(f"Background removal could not start: {ex}", "error")
            self.log.emit("Starting generation; the pipeline will remove "
                          "backgrounds internally.", "warn")
            start()

    def generate_texture(self):
        if self.jobs.busy:
            return
        state = self.models.texture_state
        if state is None or not state.is_file():
            QMessageBox.information(
                self.window, "UniForge3D",
                "Run a Geometry only generation first; Generate Texture "
                "reuses its saved Shape-1024 state.")
            return
        if self.models.texture_source is None:
            QMessageBox.warning(self.window, "UniForge3D",
                                "The geometry output path is missing.")
            return
        if not self.app.image_paths:
            QMessageBox.information(
                self.window, "UniForge3D",
                "Add the input images used for the geometry pass.")
            return
        sources = list(self.app.image_paths)
        self.queue_after_cutouts(
            sources, lambda: self._start_generate_texture(sources),
            what="texture generation")

    def _start_generate_texture(self, sources: list[Path]):
        sources = [p for p in sources if p in self.app.image_paths]
        if not sources:
            self.log.emit("No input images left; texture generation "
                          "cancelled.", "warn")
            return
        images = [self.app.cutout_map.get(p, p) for p in sources]
        output_path = _textured_output_path(self.models.texture_source)
        self._copy_input_images(output_path.parent, sources)
        self.jobs.begin("texture")
        self.changed.emit()
        self.jobs.worker.start_texture(
            images, output_path, self.models.texture_state,
            seed=(None if self.left.seed_spin.value() < 0
                  else self.left.seed_spin.value()),
            texture_size=int(self.left.tex_combo.currentText()),
            steps=self.left.steps_spin.value(),
        )
        self.log.emit(f"Texture generation queued (size "
                      f"{self.left.tex_combo.currentText()}); reusing "
                      f"{self.models.texture_source.name}.", "info")

    # -- 2nd stage -----------------------------------------------------------
    def run_stage2(self):
        if self.jobs.busy:
            self.changed.emit()
            return
        picked = self._stage2_source()
        if picked is None:
            self.changed.emit()
            return
        loaded, shape_source = picked
        images = self._stage2_images()
        if not images:
            return
        output_path = _stage2_output_path(loaded)
        state_path = _shape_state_path(output_path)
        original = {v.resolve(): k for k, v in self.app.cutout_map.items()}
        sources = [original.get(p.resolve(), p) for p in images]

        def start():
            ready = [self.app.cutout_map.get(p, p) for p in sources]
            self.jobs.scale_back = None
            self.jobs.begin("stage2", state_path, ready)
            self.changed.emit()
            self.jobs.worker.start_stage2(
                ready, output_path, shape_source,
                seed=(None if self.left.seed_spin.value() < 0
                      else self.left.seed_spin.value()),
                grid_size=int(self.left.grid_combo.currentText()),
                texture_size=int(self.left.tex_combo.currentText()),
                steps=self.left.steps_spin.value(),
                texture=False,
                shape_state=state_path,
            )
            self.log.emit(f"Running 2nd stage: Shape-1024 upscale from "
                          f"{loaded.name} ({shape_source.name}; stage 1 is "
                          "not re-run) ...", "info")

        self.queue_after_cutouts(sources, start, what="the 2nd stage")

    def _stage2_source(self):
        """Loaded model + the Shape-512 checkpoint to upscale, or None."""
        loaded = self.viewer.current_path
        if loaded is None or not loaded.is_file():
            QMessageBox.information(
                self.window, "UniForge3D",
                "Load or generate a model first; Run 2nd stage upscales the "
                "displayed mesh.")
            return None
        if self.left.upscale_scene.isChecked():
            sidecar = self._write_shape512_from_scene(
                loaded, edit=self.edits.pending)
            if sidecar is None:
                QMessageBox.information(
                    self.window, "UniForge3D",
                    "The mesh in the scene could not be exported to a "
                    "Shape-512 checkpoint; save it first, then run the "
                    "2nd stage.")
                return None
            return loaded, sidecar
        sidecar = _shape512_state_path(loaded)
        if not sidecar.is_file():
            QMessageBox.information(
                self.window, "UniForge3D",
                f"No {sidecar.name} found next to {loaded.name}.\n\n"
                "Tick 'Apply to mesh in scene' to upscale the displayed "
                "mesh, or run an Early stop / CelloCut result first.")
            return None
        if loaded.stat().st_mtime - sidecar.stat().st_mtime >= 10:
            self.log.emit(f"{sidecar.name} is older than {loaded.name}; tick "
                          "'Apply to mesh in scene' to upscale the displayed "
                          "mesh instead.", "warn")
        if self.edits.pending is not None:
            self.log.emit("2nd stage: an unsaved edit is pending but 'Apply "
                          "to mesh in scene' is off - the checkpoint on disk "
                          "(not the edit) will be upscaled.", "warn")
        return loaded, sidecar

    def _stage2_images(self):
        """Conditioning images: the Early stop run's, imported ones, or a pick."""
        stage1_images = self.models.stage1_images
        if stage1_images:
            images = [p for p in stage1_images if p.exists()]
            if images:
                return images
        sources = [p for p in self.app.image_paths if p.exists()]
        if sources:
            images = [self.app.cutout_map.get(p, p) for p in sources]
            ready = sum(1 for p in sources if p in self.app.cutout_map)
            if ready:
                self.log.emit(f"2nd stage: using pre-removed backgrounds for "
                              f"{ready}/{len(sources)} image(s).", "info")
            return images
        files, _ = QFileDialog.getOpenFileNames(
            self.window, "Select input image(s) for the 2nd stage",
            str(OUTPUT_DIR if OUTPUT_DIR.is_dir() else ROOT),
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
        if not files:
            return None
        return [Path(f) for f in files]

    def _write_shape512_from_scene(self, loaded: Path,
                                   edit: dict | None) -> Path | None:
        """Write a Shape-512 checkpoint from the mesh currently displayed."""
        import os

        import numpy as np
        try:
            import torch
        except ImportError:
            return None
        if edit is not None:
            vertices = np.asarray(edit.get("vertices"), dtype=np.float32)
            faces = np.asarray(edit.get("faces"), dtype=np.int64)
            target = loaded.with_name(loaded.stem + "_scene.shape512.pt")
        else:
            try:
                import trimesh
                mesh = trimesh.load(str(loaded), force="mesh",
                                    process=False, merge_primitives=True)
            except Exception:
                return None
            if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
                return None
            vertices = mesh.vertices.astype(np.float32, copy=False)
            faces = mesh.faces.astype(np.int64, copy=False)
            target = _shape512_state_path(loaded)
        if (vertices.ndim != 2 or vertices.shape[1] != 3
                or faces.ndim != 2 or faces.shape[1] != 3
                or len(faces) == 0):
            return None
        payload = {
            "format": 1,
            "vertices": torch.from_numpy(np.ascontiguousarray(vertices)),
            "faces": torch.from_numpy(np.ascontiguousarray(faces)),
        }
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_name(target.name + ".tmp")
            torch.save(payload, temporary)
            os.replace(temporary, target)
        except OSError as ex:
            self.log.emit(f"Could not write {target.name}: {ex}", "warn")
            return None
        source_label = ("the unsaved edit" if edit is not None
                        else loaded.name)
        self.log.emit(f"Wrote {target.name} from {source_label}; the 2nd "
                      "stage will upscale exactly this mesh.", "info")
        return target

    def _auto_rescale(self, info: dict):
        """Apply the inverse normalization and save the result in place.

        Used by both the 2nd stage and Hi3D: each worker reports the transform
        needed to undo the unit normalization applied to its output.
        """
        loaded = self.viewer.current_path
        target = None
        try:
            target = Path(info.get("output"))
        except (TypeError, ValueError):
            return
        if (not info.get("scaled") or loaded is None or not loaded.is_file()
                or target is None or not _paths_equal(loaded, target)):
            return
        vertices, faces = self.edits.arrays_for(loaded)
        if vertices is None or faces is None:
            try:
                import trimesh
                mesh = trimesh.load(str(loaded), force="mesh",
                                    process=False, merge_primitives=True)
            except Exception as ex:  # noqa: BLE001 - report in the UI
                self.log.emit(f"Auto rescale: could not read {loaded.name}: "
                              f"{ex}", "error")
                return
            if not isinstance(mesh, trimesh.Trimesh):
                self.log.emit(f"Auto rescale: {loaded.name} did not load as "
                              "one mesh.", "error")
                return
            vertices, faces = mesh.vertices, mesh.faces
        try:
            from tools._loader import load_tool
            result = load_tool("mesh_edit").scale_back_arrays(
                vertices, faces, info=info,
                log=lambda message, level="info": self.log.emit(message, level))
        except Exception as ex:  # noqa: BLE001 - report in the UI
            self.log.emit(f"Auto rescale failed: {ex}", "error")
            return
        result["target_path"] = str(loaded)
        factor = float(info.get("scale_back_factor", 1.0))
        offset = info.get("translation_display") or [0.0, 0.0, 0.0]
        self.log.emit(
            f"Auto rescale: restoring the source size/location "
            f"(x{factor:.6g}, offset "
            f"[{offset[0]:g}, {offset[1]:g}, {offset[2]:g}]) and saving ...",
            "info")
        if self.edits.accept_result("Rescale", result):
            self.jobs.scale_back = None
            self.edits.save(replace=True)

    # -- Hi3D / CelloCut -----------------------------------------------------
    def _hi3d_condition_image(self) -> Path | None:
        stage1_images = self.models.stage1_images or []
        run_images = {p.resolve() for p in stage1_images}
        if self.app.ref_reference is not None:
            source = self.app.ref_reference
            candidate = self.app.cutout_map.get(source, source)
            if not run_images:
                # Opened from a project folder: there is no tracked Early stop
                # run, but the REF panel already holds this project's images.
                if candidate.is_file():
                    return candidate
                if source.is_file():
                    return source
            else:
                for path in (candidate, source):
                    if path.resolve() in run_images:
                        return path
                self.log.emit("The selected REF image was not part of the "
                              "Early stop run; using that run's first image "
                              "instead.", "warn")
        if stage1_images:
            return stage1_images[0]
        # No run bookkeeping at all: fall back to the imported project images
        # so a REF selection made in the panel is honoured after Open folder.
        for source in self.app.image_paths:
            if source.is_file():
                return self.app.cutout_map.get(source, source)
        return None

    def run_hi3d(self):
        """Run Hi3D v1.0 with the passes chosen in the dropdown."""
        selection = self.left.hi3d_pass_combo.currentData() or (None, 1536)
        self._run_hi3d(start_structure=selection[0],
                       resolution=selection[1])

    def _run_hi3d(self, *, start_structure, resolution=1536):
        if self.jobs.busy:
            return
        loaded = self.viewer.current_path
        if loaded is None or not loaded.is_file():
            QMessageBox.information(
                self.window, "UniForge3D",
                "Load or generate a model first; Hi3D 1536 refines the "
                "displayed mesh.")
            self.changed.emit()
            return
        image = self._hi3d_condition_image()
        if image is None:
            file, _ = QFileDialog.getOpenFileName(
                self.window, "Select the reference image for Hi3D",
                str(OUTPUT_DIR if OUTPUT_DIR.is_dir() else ROOT),
                "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
            if not file:
                return
            image = Path(file)
        if not image.is_file():
            QMessageBox.warning(
                self.window, "UniForge3D",
                f"Reference image not found:\n{image}")
            return
        missing = missing_hi3d_assets(MODEL_DIR)
        if missing:
            self.log.emit("Hi3D is not ready; missing: " + "; ".join(missing),
                          "error")
            shown = "\n".join(missing[:8])
            if len(missing) > 8:
                shown += f"\n... and {len(missing) - 8} more"
            QMessageBox.warning(
                self.window, "Hi3D is not ready",
                "Hi3D 1536 needs the Hi3D v1.0 source and its models.\n"
                "Run get_models.bat first.\n\nMissing:\n" + shown)
            return
        output_path = _hi3d_output_path(loaded, resolution)
        if self.jobs.worker.alive:
            self.jobs.worker.stop()
            self.log.emit("UniForge3D worker unloaded to free GPU memory for "
                          "Hi3D.", "info")
        self.jobs.begin("hi3d")
        self.changed.emit()
        self.jobs.hi3d.start(
            image, loaded, output_path, resolution=resolution,
            seed=(None if self.left.seed_spin.value() < 0
                  else self.left.seed_spin.value()),
            start_structure=start_structure,
            steps=self.left.hi3d_steps.value(),
            budget_percent=self.left.hi3d_budget.value(),
            low_vram=(False if self.left.hi3d_fullgpu.isChecked() else None))
        structures = (64, 128, 192)
        if start_structure is None:
            passes = "passes 1-3 (structures 64 > 128 > 192)"
        else:
            first = structures.index(start_structure) + 1
            last = (512, 1024, 1536).index(resolution) + 1
            skipped = "; earlier passes skipped" if first > 1 else ""
            if first == last:
                passes = (f"pass {first} only (structure {start_structure}"
                          f"{skipped})")
            else:
                passes = (f"passes {first}-{last} (structures "
                          f"{' > '.join(str(s) for s in structures[first - 1:last])}"
                          f"{skipped})")
        self.log.emit(
            f"Running Hi3D ({passes}, output {resolution}): refining "
            f"{loaded.name} with {image.name} "
            f"({self.left.hi3d_steps.value()} steps/pass, voxel budget "
            f"{self.left.hi3d_budget.value()}%, "
            f"{'full GPU residency' if self.left.hi3d_fullgpu.isChecked() else 'global memory mode'}, "
            "geometry only) ...", "info")

    # -- Direct3D-V3 ---------------------------------------------------------
    def _direct3d_front_image(self) -> Path | None:
        """REF image, else an image tagged 'front', else the usual pick."""
        if self.app.ref_reference is None:
            for path in self.app.image_paths:
                if self.app.view_map.get(path) == "front":
                    return self.app.cutout_map.get(path, path)
        return self._hi3d_condition_image()

    def _direct3d_extra_views(self, front_source: Path | None
                              ) -> list[tuple[str, Path]]:
        """Images tagged with a non-front view, in Direct3D-V3's order."""
        views: list[tuple[str, Path]] = []
        front = front_source.resolve() if front_source is not None else None
        for name in ("back", "left", "right", "top", "bottom"):
            for path in self.app.image_paths:
                if self.app.view_map.get(path) != name:
                    continue
                if front is not None and Path(path).resolve() == front:
                    continue
                views.append((name, Path(path)))
                break
        return views

    def run_direct3d(self):
        """Refine the displayed mesh with Direct3D-V3 1.1 (1024 or 1536).

        1536 refines the displayed mesh directly with the 1536 stage (the
        mesh is normalized/voxelized at 1536 as that stage's coarse input);
        the 1024 stage is not run first. Results save as
        ``<model>_d3d_<resolution>.glb`` next to the displayed mesh.
        """
        if self.jobs.busy:
            self.changed.emit()
            return
        resolution = int(self.left.d3d_res_combo.currentText())
        use_int8 = self.left.d3d_int8.isChecked()
        loaded = self.viewer.current_path
        if loaded is None or not loaded.is_file():
            QMessageBox.information(
                self.window, "UniForge3D",
                "Load or generate a model first; Direct3D-V3 refines the "
                "displayed mesh.")
            self.changed.emit()
            return
        if use_int8:
            missing = missing_direct3d_int8_assets(MODEL_DIR, resolution)
        else:
            missing = missing_direct3d_assets(MODEL_DIR, resolution)
        if missing:
            label = "Direct3D-V3 1.1 INT8" if use_int8 else "Direct3D-V3"
            self.log.emit(f"{label} is not ready; missing: "
                          + "; ".join(missing), "error")
            shown = "\n".join(missing[:8])
            if len(missing) > 8:
                shown += f"\n... and {len(missing) - 8} more"
            if use_int8:
                detail = (
                    "Direct3D-V3 1.1 INT8 needs its w8g32 weights, the "
                    "shared DINOv3 ViT-H+ encoder and the source checkout.\n"
                    "Run get_models.bat --groups direct3d-int8 first.\n\n"
                    "Missing:\n" + shown)
            else:
                detail = (
                    "Direct3D-V3 1.1 needs its source checkout and models.\n"
                    "Run get_models.bat --groups direct3d and install.bat "
                    "first.\n\nMissing:\n" + shown)
            QMessageBox.warning(self.window, f"{label} is not ready", detail)
            return
        image = self._direct3d_front_image()
        if image is None:
            file, _ = QFileDialog.getOpenFileName(
                self.window, "Select the reference image for Direct3D-V3",
                str(OUTPUT_DIR if OUTPUT_DIR.is_dir() else ROOT),
                "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
            if not file:
                return
            image = Path(file)
        if not image.is_file():
            QMessageBox.warning(
                self.window, "UniForge3D",
                f"Reference image not found:\n{image}")
            return
        original = {v.resolve(): k for k, v in self.app.cutout_map.items()}
        source = original.get(Path(image).resolve(), Path(image))
        multiview = self.left.d3d_multiview.isChecked()
        views = self._direct3d_extra_views(source) if multiview else []
        # "dupl side": if only one side view is tagged, mirror it in RAM as
        # the missing opposite side (symmetric models only).
        mirror_from = None
        if self.left.d3d_dupl_side.isChecked() and views:
            side_names = {name for name, _ in views}
            if "left" in side_names and "right" not in side_names:
                mirror_from = ("left", "right")
            elif "right" in side_names and "left" not in side_names:
                mirror_from = ("right", "left")

        def start():
            image_path = self.app.cutout_map.get(source, source)
            view_items = [(name, self.app.cutout_map.get(path, path))
                          for name, path in views]
            mirror_note = ""
            if mirror_from is not None:
                src_name, dst_name = mirror_from
                mirror_path = next(path for name, path in view_items
                                   if name == src_name)
                view_items.append((dst_name, mirror_path, True))
                mirror_note = f"{dst_name} mirrored from {src_name}"
                self.log.emit(
                    f"Direct3D-V3: mirroring the {src_name} view "
                    f"horizontally to fill the missing {dst_name} view "
                    "(symmetric model assumed; 'dupl side' is on).", "info")
            output_path = _direct3d_output_path(loaded, resolution)
            if self.jobs.worker.alive:
                self.jobs.worker.stop()
                self.log.emit("UniForge3D worker unloaded to free GPU memory "
                              "for Direct3D-V3.", "info")
            self.jobs.begin("direct3d")
            self.changed.emit()
            seed = (None if self.left.seed_spin.value() < 0
                    else self.left.seed_spin.value())
            fast_views = self.left.d3d_mv_fast.isChecked()
            self.jobs.direct3d.start(
                image_path, loaded, output_path,
                resolution=resolution, seed=seed,
                steps=self.left.d3d_steps.value(),
                cfg=self.left.d3d_cfg.value(),
                max_tokens=self.left.d3d_tokens.value(),
                views=view_items, share_uncond=fast_views,
                use_int8=use_int8)
            view_note = ""
            if view_items:
                view_note = " + " + ", ".join(name for name, *_ in view_items)
                if mirror_note:
                    view_note += f" ({mirror_note})"
                if fast_views:
                    view_note += " fast"
            label = ("Direct3D-V3 1.1 INT8" if use_int8
                     else "Direct3D-V3 1.1")
            if resolution > 1024:
                self.log.emit(
                    "Direct3D-V3 1536: using the current mesh directly as "
                    "the 1536 stage input (the 1024 stage is skipped); "
                    f"saving as {output_path.name}.", "info")
            self.log.emit(
                f"Running {label} ({resolution}, "
                f"{self.left.d3d_steps.value()} steps, cfg "
                f"{self.left.d3d_cfg.value():g}, tokens "
                f"{self.left.d3d_tokens.value():,}{view_note}): refining "
                f"{loaded.name} with {image_path.name} ...", "info")

        cutout_sources = [source] + [path for _, path in views]
        self.queue_after_cutouts(cutout_sources, start, what="Direct3D-V3")

    def run_ultratex(self, *, output_mode, render_size, bake_size, steps,
                     seed, refine, second_rig, ws_low=False):
        """Texture the displayed mesh with UltraTex (FLUX.2 Klein 9B).

        The in-app sampling worker lands in milestone M2/M3 (see
        ULTRATEX_PLAN.md); for now this validates the inputs and reports
        what will run.
        """
        if self.jobs.busy:
            return
        loaded = self.viewer.current_path
        # A circle-marked (middle-click) Outliner entry donates its geometry
        # for the normal renders; the displayed mesh stays the texturing
        # target (its UVs are required and the outputs land next to it).
        ghost = self.viewer.ghost_path
        render_mesh = None
        if ghost is not None and Path(ghost).is_file() and (
                loaded is None or not _paths_equal(loaded, ghost)):
            render_mesh = Path(ghost)
        if loaded is None or not loaded.is_file():
            QMessageBox.information(
                self.window, "UniForge3D",
                "Load or generate a model first; UltraTex textures the "
                "displayed mesh.")
            self.changed.emit()
            return
        # "Use on low": condition the views on the prebaked WS normal map
        # (high-poly normals over the low-poly silhouette) when it exists;
        # the engine then ignores the circle-marked donor.
        ws_map = None
        if ws_low:
            cand = loaded.with_name(loaded.stem + "_wsnormal.png")
            if cand.is_file():
                ws_map = cand
            else:
                self.log.emit(
                    "Use on low: no <mesh>_wsnormal.png next to the "
                    "displayed mesh -- run Bake WS Normal first. Rendering "
                    "plain world normals.", "warn")
        pending = self.window.edits.pending
        has_uvs = bool(pending and pending.get("uvs") is not None)
        if not has_uvs and _mesh_file_has_uvs(loaded):
            # saved earlier with TEXCOORD_0 (pending was cleared on Save)
            has_uvs = True
        if not has_uvs:
            QMessageBox.information(
                self.window, "UltraTex needs UVs",
                "This mesh has no texture coordinates. Click Unwrap UVs "
                "in the UV accordion, then Save (or Bake) so the mesh "
                "carries TEXCOORD_0, and run UltraTex again.")
            return
        seed_text = ("random" if seed is None else str(seed))
        pbr = output_mode == "albedo_pbr"
        # One reference image: the selected REF when one is picked, else the
        # Early stop run's first image (same policy as Hi3D). A cutout's
        # alpha channel serves as the object mask inside the worker.
        image = self._hi3d_condition_image()
        if image is None:
            file, _ = QFileDialog.getOpenFileName(
                self.window, "Select the reference image for UltraTex",
                str(OUTPUT_DIR if OUTPUT_DIR.is_dir() else ROOT),
                "Images (*.png *.jpg *.jpeg *.webp *.bmp)")
            if not file:
                return
            image = Path(file)
        if not image.is_file():
            QMessageBox.warning(
                self.window, "UniForge3D",
                f"Reference image not found:\n{image}")
            return
        missing = missing_ultratex_assets(MODEL_DIR)
        if missing:
            self.log.emit("UltraTex is not ready; missing: "
                          + "; ".join(missing), "error")
            shown = NL.join(missing[:8])
            if len(missing) > 8:
                shown += NL + f"... and {len(missing) - 8} more"
            QMessageBox.warning(
                self.window, "UltraTex is not ready",
                "UltraTex needs the UltraTex model group (get_models.bat) "
                "and the vendored ComfyUI core. " + NL + NL + "Missing:" + NL + shown)
            return
        # cutout alpha doubles as the object mask inside the engine
        mask = None
        cutout = getattr(self.app, "cutout_map", {}).get(image)
        if cutout is not None and Path(cutout).is_file():
            mask = Path(cutout)
        # View tags from the input accordion: each tagged image conditions
        # its own rig view (cutouts preferred -- their alpha doubles as the
        # object mask); missing views fall back to the closest tag inside
        # the engine. The REF/first image stays the front fallback when
        # nothing is tagged.
        view_refs: dict[str, Path] = {}
        for src, view in self.app.reference_views:
            if not src.is_file():
                continue
            img = Path(self.app.cutout_map.get(src, src))
            if img.is_file():
                view_refs.setdefault(view, img)
        if self.jobs.worker.alive:
            self.jobs.worker.stop()
            self.log.emit("UniForge worker unloaded to free GPU memory for "
                          "UltraTex.", "info")
        self.jobs.begin("ultratex")
        self.changed.emit()
        self.jobs.ultratex.start(
            loaded, image, mask=mask,
            seed=(None if seed is None else int(seed)),
            steps=int(steps), render_size=int(render_size),
            bake_size=int(bake_size), use_pbr=pbr, use_refine=bool(refine),
            use_second_rig=bool(second_rig), render_mesh=render_mesh,
            ws_normal_map=ws_map, reference_views=view_refs or None)
        self.log.emit(
            f"UltraTex: texturing {loaded.name} | reference {image.name}"
            + (f" | views: {', '.join(sorted(view_refs))}"
               if view_refs else "")
            + (" | WS normal map on" if ws_map is not None else "")
            + f" | render {render_size}px, bake {bake_size}px, steps {steps}, "
            f"seed {seed_text}, refine {'on' if refine else 'off'}, second "
            f"rig {'on' if second_rig else 'off'}, PBR {'on' if pbr else 'off'}",
            "info")

    def run_bake_ws_normal(self, resolution):
        """World-space normal atlas: the displayed (UV'd) mesh is the
        low-poly bake target, the circle-marked Outliner mesh is the
        high-poly source."""
        if self.jobs.busy:
            return
        loaded = self.viewer.current_path
        if loaded is None or not loaded.is_file():
            QMessageBox.information(
                self.window, "UniForge3D",
                "Load or generate a model first; the displayed mesh is the "
                "low-poly bake target.")
            self.changed.emit()
            return
        donor = self.viewer.ghost_path
        if donor is None or not Path(donor).is_file() or (
                _paths_equal(donor, loaded)):
            QMessageBox.information(
                self.window, "Bake WS Normal",
                "Middle-click a mesh in the Outliner first: the marked mesh "
                "is the high-poly source, the displayed mesh is the target "
                "the normals are baked onto.")
            return
        pending = self.window.edits.pending
        has_uvs = bool(pending and pending.get("uvs") is not None)
        if not has_uvs and _mesh_file_has_uvs(loaded):
            # saved earlier with TEXCOORD_0 (pending was cleared on Save)
            has_uvs = True
        if not has_uvs:
            QMessageBox.information(
                self.window, "Bake WS Normal needs UVs",
                "The displayed mesh has no texture coordinates. Click "
                "Unwrap UVs in the UV accordion, then Save (or Bake) so the "
                "mesh carries TEXCOORD_0, and try again.")
            return
        if self.jobs.worker.alive:
            self.jobs.worker.stop()
            self.log.emit("UniForge worker unloaded to free GPU memory for "
                          "the WS normal bake.", "info")
        self.jobs.begin("utexws")
        self.changed.emit()
        self.jobs.ultratex.bake_ws(loaded, Path(donor),
                                   resolution=int(resolution))
        self.log.emit(
            f"Bake WS Normal: target {loaded.name} | source "
            f"{Path(donor).name} | {resolution}px atlas", "info")

    def on_ws_normal_done(self, data: dict):
        out = data["output"]
        res = data.get("stats", {}).get("resolution")
        ts = data.get("stats", {}).get("ts_normal")
        self.log.emit(
            f"Bake WS Normal saved: {Path(out).name}"
            + (f" ({res}px)" if res else "")
            + (f" + tangent-space {Path(ts).name} (OpenGL, green up)"
               if ts else ""), "ok")
        self.changed.emit()

    def run_lato2(self):
        """Regenerate the displayed mesh with LATO.2 (retopology)."""
        if self.jobs.busy:
            return
        loaded = self.viewer.current_path
        if loaded is None or not loaded.is_file():
            QMessageBox.information(
                self.window, "UniForge3D",
                "Load or generate a model first; LATO.2 retopologizes the "
                "displayed mesh.")
            self.changed.emit()
            return
        missing = missing_lato2_assets(MODEL_DIR)
        if missing:
            self.log.emit("LATO.2 is not ready; missing: "
                          + "; ".join(missing), "error")
            shown = "\n".join(missing[:8])
            if len(missing) > 8:
                shown += f"\n... and {len(missing) - 8} more"
            QMessageBox.warning(
                self.window, "LATO.2 is not ready",
                "LATO.2 needs the LATO.2 source and its checkpoints.\n"
                "Run get_models.bat (LATO.2) first.\n\nMissing:\n" + shown)
            return
        panel = self.window.right_panel
        vert_num = int(panel.lato2_verts.value())
        fill_rings = panel.lato2_fill_rings.isChecked()
        drop_tiny = panel.lato2_drop_tiny.isChecked()
        # Name the output after the requested target count so repeated runs
        # at different settings stay side by side (<model>_lato_2000.glb).
        output_path = _lato_output_path(loaded, vert_num)
        state_path = _shape512_state_path(output_path)
        if self.jobs.worker.alive:
            self.jobs.worker.stop()
            self.log.emit("UniForge3D worker unloaded to free GPU memory for "
                          "LATO.2.", "info")
        self.jobs.begin("lato2")
        self.changed.emit()
        self.jobs.lato2.start(
            loaded, output_path, vert_num=vert_num,
            seed=(None if self.left.seed_spin.value() < 0
                  else self.left.seed_spin.value()),
            fill_quad_rings=fill_rings, drop_tiny_patches=drop_tiny,
            shape512_state=state_path)
        self.log.emit(
            f"Running LATO.2: retopologizing {loaded.name} with a target of "
            f"{vert_num:,} vertices (V-Flow + T-Flow, geometry only; "
            f"quad rings {'on' if fill_rings else 'off'}, "
            f"drop small patches {'on' if drop_tiny else 'off'}) ...",
            "info")

    def run_cellocut(self):
        """Watertight-repair the displayed mesh with CelloCut."""
        if self.jobs.busy:
            return
        loaded = self.viewer.current_path
        if loaded is None or not loaded.is_file():
            QMessageBox.information(
                self.window, "UniForge3D",
                "Load or generate a model first; CelloCut repairs the "
                "displayed mesh.")
            self.changed.emit()
            return
        output_path = _cellocut_output_path(loaded)
        state_path = _shape512_state_path(output_path)
        if self.jobs.worker.alive:
            self.jobs.worker.stop()
            self.log.emit("UniForge3D worker unloaded to free GPU memory for "
                          "CelloCut.", "info")
        self.jobs.begin("cellocut")
        self.changed.emit()
        self.jobs.cellocut.start(loaded, output_path, shape512_state=state_path)
        self.log.emit(f"Running CelloCut watertight repair on "
                      f"{loaded.name} (512^3 UDF, graph cut, "
                      "geometry only) ...", "info")

    def set_low_vram(self, checked: bool):
        self.jobs.worker.set_low_vram(checked)
        self.jobs.hi3d.set_low_vram(checked)
        self.jobs.kandinsky.set_low_vram(checked)
        message = (
            "Low VRAM enabled: only the active stage stays on the GPU."
            if checked else
            "Low VRAM disabled: full-precision weights; needs substantially "
            "more GPU memory.")
        if self.jobs.worker.alive and not self.jobs.worker.generating:
            self.jobs.worker.stop()
            message += " Worker will reload on the next run."
        self.log.emit(message, "info")

    # -- stop / job events ---------------------------------------------------
    def stop(self):
        cellocut, hi3d, lato2, worker = (
            self.jobs.cellocut, self.jobs.hi3d, self.jobs.lato2,
            self.jobs.worker)
        direct3d = self.jobs.direct3d
        if self.jobs.kandinsky.running:
            self.jobs.kandinsky.stop()
            self.jobs.clear_pending()
            self.log.emit("Kandinsky3D stopped (worker killed); the staged "
                          "sidecars on disk are untouched.", "warn")
            self.changed.emit()
            return
        if self.jobs.ultratex.running:
            self.jobs.ultratex.stop()
            self.jobs.clear_pending()
            self.log.emit("UltraTex stopped (worker killed); nothing was "
                          "written.", "warn")
            self.changed.emit()
            return
        if cellocut.running:
            cellocut.stop()
            self.jobs.clear_pending()
            self.log.emit("CelloCut repair stopped (worker killed); the 512 "
                          "mesh is unchanged.", "warn")
            self.changed.emit()
            return
        if lato2.running:
            lato2.stop()
            self.jobs.clear_pending()
            self.log.emit("LATO.2 generation stopped (worker killed); the "
                          "source mesh is unchanged.", "warn")
            self.changed.emit()
            return
        if direct3d.running:
            direct3d.stop()
            self.jobs.clear_pending()
            self.log.emit("Direct3D-V3 refinement stopped (worker killed); "
                          "Direct3D-V3 reloads on the next run.", "warn")
            self.changed.emit()
            return
        if hi3d.refining:
            hi3d.stop()
            self.jobs.clear_pending()
            self.log.emit("Hi3D refinement stopped (worker killed); Hi3D "
                          "reloads on the next refinement.", "warn")
            self.changed.emit()
            return
        if not worker.generating:
            return
        worker.stop()
        self.jobs.clear_pending()
        self.log.emit("Generation stopped (worker killed); the model reloads "
                      "on the next run.", "warn")
        self.changed.emit()

    def on_cutout_ready(self, source: str, processed: str):
        self.app.set_cutout(source, processed)
        self.log.emit(f"Cutout ready: {Path(processed).name}", "ok")

    def on_rmbg_finished(self, code: int):
        ready = sum(1 for p in self.app.image_paths
                    if p in self.app.cutout_map)
        if code != 0:
            self.log.emit(f"Background removal process failed (exit code "
                          f"{code}) - see terminal for details.", "error")
        else:
            self.log.emit(f"Background removal finished "
                          f"({ready}/{len(self.app.image_paths)} ready); "
                          "segmentation model unloaded.", "ok")
        self.changed.emit()

    def on_generation_failed(self, msg: str):
        self._failed("Generation failed", msg)

    def on_hi3d_failed(self, msg: str):
        self._failed("Hi3D refinement failed", msg)

    def on_lato2_failed(self, msg: str):
        self._failed("LATO.2 mesh generation failed", msg)

    def on_cellocut_failed(self, msg: str):
        self._failed("CelloCut repair failed", msg)

    def _failed(self, title: str, msg: str):
        self.log.emit(msg, "error")
        QMessageBox.warning(self.window, title, msg)
        self.changed.emit()

    def on_generation_done(self, data: dict):
        out = data["output"]
        kind = data["kind"]
        state_path = data["state_path"]
        pending_images = data["images"]
        scale_back = data["scale_back"]
        self.log.emit(f"Done -> {out}", "ok")
        self.app.set_seed(data["seed"])
        self.models.track_output(out)
        if kind in ("stage1", "geometry", "textured"):
            # Point the image list at the copies this run stored in the new
            # project's inputs folder, so Clear / Remove / Remove BG act on
            # that folder's files.
            mapping, self._generate_input_map = self._generate_input_map, {}
            self.app.rebind_images(mapping)
        if kind == "stage1":
            self.models.set_texture_state(None, None)
            self.log.emit(f"Shape-512 preview finished ({out.name}); 1024 "
                          "upscale and texture were skipped.", "info")
            stage1_state = _shape512_state_path(out)
            if stage1_state.is_file() and pending_images:
                self.models.set_stage1_state(stage1_state, out, pending_images)
                self.log.emit("Run 2nd stage is available; it will upscale "
                              "this Shape-512 mesh with Shape-1024.", "ok")
            else:
                self.models.clear_stage1()
                self.log.emit("The Shape-512 state was not saved; Run 2nd "
                              "stage is unavailable.", "warn")
        elif kind == "geometry":
            if state_path is not None and state_path.is_file():
                self.models.set_texture_state(state_path, out)
                self.log.emit("Geometry saved; Generate Texture is available.",
                              "ok")
            else:
                self.models.set_texture_state(None, None)
                self.log.emit("Geometry finished, but its texture state was "
                              "not saved; Generate Texture is unavailable.",
                              "warn")
        elif kind == "textured":
            self.models.set_texture_state(None, None)
        elif kind == "stage2":
            if state_path is not None and state_path.is_file():
                self.models.set_texture_state(state_path, out)
                self.log.emit("2nd stage finished; Generate Texture is "
                              "available.", "ok")
            else:
                self.models.set_texture_state(None, None)
                self.log.emit("2nd stage finished, but its texture state was "
                              "not saved; Generate Texture is unavailable.",
                              "warn")
            if isinstance(scale_back, dict) and scale_back.get("scaled"):
                info = self.jobs.scale_back or {}
                if _stage2_rescale_enabled():
                    self.log.emit(
                        "The 2nd-stage source mesh was normalized by UniForge "
                        f"(x{float(info.get('uniform_scale', 1.0)):.6g} into "
                        "the canonical cube); Uniforge 2nd stage Rescale will "
                        "restore the source's original size/location and "
                        "overwrite the result.", "info")
                else:
                    factor = float(info.get("scale_back_factor", 1.0))
                    offset = (info.get("translation_display")
                              or [0.0, 0.0, 0.0])
                    self.log.emit(
                        "The 2nd-stage source mesh was normalized by UniForge "
                        f"(x{float(info.get('uniform_scale', 1.0)):.6g} into "
                        "the canonical cube); enable Uniforge 2nd stage "
                        "Rescale in Settings to restore its original "
                        f"size/location (x{factor:.6g}, offset "
                        f"[{offset[0]:g}, {offset[1]:g}, {offset[2]:g}]).",
                        "info")
            elif isinstance(scale_back, dict):
                self.log.emit("The 2nd-stage source was already in UniForge's "
                              "canonical bounds; no rescale is needed.",
                              "info")
        same_model = (
            kind == "texture"
            and self.models.texture_source is not None
            and self.viewer.current_path is not None
            and self.viewer.current_path.resolve()
            == self.models.texture_source.resolve()
        )
        if same_model and self.viewer.add_textured(out):
            self.log.emit("Texture added; the first three materials are "
                          "unchanged. Click the 4th swatch to view the "
                          "textured model.", "ok")
        elif self.viewer.load(out):
            if kind == "texture":
                self.edits.discard("another model was loaded")
            else:
                self.models.adopt(out)
            self.log.emit(f"Loaded result into viewer: {out.name}", "ok")
            if (kind == "stage2" and self.jobs.scale_back is not None
                    and _stage2_rescale_enabled()):
                self._auto_rescale(self.jobs.scale_back)
        else:
            self.log.emit("Could not display result in viewer.", "error")
        self.jobs.convert(out)
        self.changed.emit()

    def on_hi3d_done(self, data: dict):
        out = data["output"]
        scale_back = data.get("scale_back")
        will_rescale = bool(
            scale_back and scale_back.get("scaled")
            and _stage2_rescale_enabled())
        self.log.emit(f"Hi3D finished -> {out}", "ok")
        self.app.set_seed(data["seed"])
        if will_rescale:
            self.log.emit("Hi3D outputs unit-radius geometry; auto-rescale "
                          "will restore the source size/location.", "info")
        else:
            self.log.emit("Hi3D recenters the result and normalizes it to "
                          "unit radius; absolute scale is not preserved.",
                          "info")
        if self.viewer.load(out):
            self.edits.discard("another model was loaded")
            self.log.emit(f"Loaded Hi3D result into viewer: {out.name}", "ok")
            if will_rescale:
                info = dict(scale_back)
                info["output"] = str(out)
                self._auto_rescale(info)
        else:
            self.log.emit("Could not display the Hi3D result in viewer.",
                          "error")
        self.models.track_output(out)
        self.jobs.convert(out)
        self.changed.emit()

    def on_d3d_done(self, data: dict):
        out = data["output"]
        scale_back = data.get("scale_back")
        will_rescale = bool(
            scale_back and scale_back.get("scaled")
            and _stage2_rescale_enabled())
        self.log.emit(f"Direct3D-V3 finished -> {out}", "ok")
        self.app.set_seed(data["seed"])
        if will_rescale:
            self.log.emit("Direct3D-V3 normalizes its output per stage; "
                          "auto-rescale will restore the source "
                          "size/location.", "info")
        else:
            self.log.emit("Direct3D-V3 normalizes its output per stage; "
                          "absolute scale is not preserved.", "info")
        if self.viewer.load(out):
            self.edits.discard("another model was loaded")
            self.log.emit(f"Loaded Direct3D-V3 result into viewer: "
                          f"{out.name}", "ok")
            if will_rescale:
                info = dict(scale_back)
                info["output"] = str(out)
                self._auto_rescale(info)
        else:
            self.log.emit("Could not display the Direct3D-V3 result in "
                          "viewer.", "error")
        self.models.track_output(out)
        self.jobs.convert(out)
        self.changed.emit()

    def on_d3d_failed(self, msg: str):
        self._failed("Direct3D-V3 refinement failed", msg)

    def on_lato2_done(self, data: dict):
        out = data["output"]
        self.log.emit(f"LATO.2 finished -> {out}", "ok")
        self.app.set_seed(data["seed"])
        self.log.emit("LATO.2 generates new vertices and connectivity and "
                      "normalizes the result to the canonical cube; absolute "
                      "scale is not preserved.", "info")
        if self.viewer.load(out):
            self.edits.discard("another model was loaded")
            self.log.emit(f"Loaded LATO.2 result into viewer: {out.name}",
                          "ok")
        else:
            self.log.emit("Could not display the LATO.2 result in viewer.",
                          "error")
        self.models.track_output(out)
        self.models.set_texture_state(None, None)
        if _shape512_state_path(out).is_file():
            self.log.emit("Run 2nd stage can upscale this LATO.2 mesh.", "ok")
        self.jobs.convert(out)
        self.changed.emit()

    def on_cellocut_done(self, data: dict):
        repaired = data["output"]
        self.log.emit(f"CelloCut finished; saved {repaired.name} "
                      "(the source mesh is untouched).", "ok")
        self.edits.discard("CelloCut finished")
        if self.viewer.load(repaired, preserve_camera=True,
                            preserve_material=True):
            self.log.emit("Showing the watertight mesh (camera kept).", "ok")
        else:
            self.log.emit("Could not display the repaired mesh in viewer.",
                          "error")
        self.models.track_output(repaired)
        self.jobs.convert(repaired)
        self.changed.emit()

    def on_ultratex_done(self, data: dict):
        out = data["output"]
        stats = data.get("stats") or {}
        seed = data.get("seed")
        self.log.emit(f"UltraTex finished -> {out.name}", "ok")
        if seed is not None:
            self.app.set_seed(seed)
        for key, label in (("albedo", "albedo atlas"),
                           ("metallic", "metallic atlas"),
                           ("roughness", "roughness atlas"),
                           ("confidence", "confidence map")):
            path = stats.get(key)
            if path:
                self.log.emit(f"UltraTex {label}: {Path(path).name}", "info")
        views_dir = stats.get("views_dir")
        if views_dir:
            self.log.emit(f"UltraTex view renders: {views_dir}", "info")
        # show the textured mesh on the 4th material swatch; the first
        # three presets keep their materials
        if out.is_file() and self.viewer.add_textured(out):
            # jump straight to the textured preset so the result is visible
            # immediately, and highlight the textured GLB in the Outliner
            # (models bookkeeping stays on the source mesh)
            self.viewer.set_material_preset("textured")
            self.viewer.set_display_path(out)
            self.log.emit("Texture added; textured preset (4th swatch) "
                          "is now active.", "ok")
        elif out.is_file() and out.suffix.lower() == ".glb"                 and self.viewer.load(out, preserve_camera=True,
                                     preserve_material=True):
            self.log.emit(f"Loaded textured mesh: {out.name}", "ok")
        else:
            self.log.emit("Open the atlas files from the output folder.",
                          "info")
        self.models.track_output(out)
        self.changed.emit()

    def on_ultratex_failed(self, msg: str):
        self.log.emit(f"UltraTex failed: {msg}", "error")
        self.changed.emit()
