"""Shared application and action state."""

import json
import shutil
from dataclasses import dataclass
from pathlib import Path

from PySide6.QtCore import QObject, Signal

from paths import IMAGE_SUFFIXES


VIEW_NAMES = ("front", "left", "right", "top", "bottom", "back")
VIEWS_FILENAME = "reference_views.json"


class AppState(QObject):
    """Imported images, their cutouts, the REF selection, and last seed."""

    changed = Signal()          # images / cutouts / reference changed
    seed_changed = Signal()
    log = Signal(str, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.image_paths: list[Path] = []
        self.cutout_map: dict[Path, Path] = {}
        self.ref_reference: Path | None = None
        #: path -> one of VIEW_NAMES ("front", "left", ...) or "clear" absent
        self.view_map: dict[Path, str] = {}
        #: folder the images were loaded from (persist view tags there)
        self.project_dir: Path | None = None
        #: project folder currently open in the Outliner (None when detached)
        self.project_folder: Path | None = None
        self.last_seed: int | None = None

    @property
    def reference_views(self) -> list[tuple[Path, str]]:
        """[(path, view), ...] for images with an assigned view."""
        return [(p, v) for p, v in self.view_map.items()
                if p in self.image_paths]

    # -- project inputs folder --------------------------------------------
    def set_project_folder(self, folder):
        """Track the open project folder (None when the workspace is
        detached, e.g. after File > New).  While it is set, imported images
        are stored in <folder>/inputs and Clear / Remove delete them again;
        with no project open files on disk are never touched."""
        self.project_folder = Path(folder) if folder is not None else None
        if self.project_folder is None:
            self.project_dir = None

    def _project_inputs(self) -> Path | None:
        if self.project_folder is None:
            return None
        return self.project_folder / "inputs"

    @staticmethod
    def _in_dir(path: Path, folder: Path) -> bool:
        try:
            return Path(path).resolve().parent == Path(folder).resolve()
        except OSError:
            return Path(path).parent == Path(folder)

    @staticmethod
    def _cutout_sibling(src: Path) -> Path:
        """The <stem>_cutout.png stored beside a project input image."""
        stem = src.stem[:-4] if src.stem.endswith("_src") else src.stem
        return src.with_name(stem + "_cutout.png")

    def _store_in_project(self, path: Path) -> Path:
        """Copy an imported image into the open project's inputs folder.

        Returns the stored path (the original file is left untouched), or
        *path* itself when no project is open or the copy failed."""
        inputs = self._project_inputs()
        if inputs is None or not path.is_file():
            return path
        target = self._copy_into(inputs, path)
        if target != path:
            self.project_dir = inputs
        return target

    def _copy_into(self, inputs: Path, path: Path) -> Path:
        """Copy *path* into *inputs*, or return *path* when it is already
        there or the copy fails."""
        if self._in_dir(path, inputs):
            return path
        if not path.is_file():
            return path
        try:
            inputs.mkdir(parents=True, exist_ok=True)
            # Keep the imported file's own name (the run folder is named
            # after sources[0].stem); number duplicates instead.
            target = inputs / path.name
            n = 2
            while target.exists():
                target = inputs / f"{path.stem}_{n}{path.suffix}"
                n += 1
            shutil.copy2(path, target)
        except OSError as ex:
            self.log.emit(f"Could not copy {path.name} into the project "
                          f"inputs folder: {ex}", "warn")
            return path
        return target

    def store_loose_images(self, folder: Path) -> int:
        """Copy imported images that live outside any project into
        ``<folder>/inputs``.

        Used when a project folder is opened after images were already
        imported into the fresh workspace.  Images already stored in an
        inputs folder (loaded from another project) are left alone.
        Returns the number of images stored."""
        folder = Path(folder)
        inputs = folder / "inputs"
        remap = {}
        stored = 0
        for path in self.image_paths:
            path = Path(path)
            if self._in_dir(path, inputs) or path.parent.name == "inputs":
                continue
            target = self._copy_into(inputs, path)
            if target != path:
                remap[path] = target
                stored += 1
        if not stored:
            return 0
        self.image_paths = [remap.get(Path(p), p) for p in self.image_paths]
        for old, new in remap.items():
            cutout = self.cutout_map.pop(old, None)
            if cutout is not None and Path(cutout).is_file():
                sibling = self._cutout_sibling(new)
                try:
                    if not (sibling.exists()
                            and Path(cutout).resolve() == sibling.resolve()):
                        shutil.copy2(cutout, sibling)
                    self.cutout_map[new] = sibling
                except OSError:
                    self.cutout_map[new] = Path(cutout)
            if self.ref_reference == old:
                self.ref_reference = new
            view = self.view_map.pop(old, None)
            if view:
                self.view_map[new] = view
        self.project_folder = folder
        self.project_dir = inputs
        self.changed.emit()
        return stored

    def _delete_project_files(self, paths) -> int:
        """Delete the files among *paths* that live in the open project's
        inputs folder; anything outside it is never touched."""
        inputs = self._project_inputs()
        if inputs is None:
            return 0
        removed = 0
        seen = set()
        for path in paths:
            path = Path(path)
            if not self._in_dir(path, inputs):
                continue
            try:
                key = path.resolve()
            except OSError:
                key = path
            if key in seen:
                continue
            seen.add(key)
            try:
                path.unlink()
                removed += 1
            except FileNotFoundError:
                pass
            except OSError as ex:
                self.log.emit(f"Could not delete {path.name} from the "
                              f"project inputs folder: {ex}", "warn")
        return removed

    def rebind_images(self, mapping: dict) -> None:
        """Point the current images (REF and view tags included) at the
        copies a generation stored in its project's inputs folder.

        *mapping* maps an old source path to ``(stored_source,
        stored_cutout or None)`` as returned by Pipeline._copy_input_images,
        so later Clear / Remove / Remove BG act on the project's files."""
        if not mapping:
            return
        remap = {Path(old): (Path(new), cutout)
                 for old, (new, cutout) in mapping.items()}
        if not any(path in remap for path in self.image_paths):
            return
        new_paths = []
        inputs_dir = None
        for path in self.image_paths:
            entry = remap.get(path)
            if entry is None:
                new_paths.append(path)
                continue
            stored, stored_cutout = entry
            old_cutout = self.cutout_map.pop(path, None)
            if stored_cutout is not None:
                self.cutout_map[stored] = stored_cutout
            elif old_cutout is not None and Path(old_cutout).is_file():
                self.cutout_map[stored] = old_cutout
            if self.ref_reference == path:
                self.ref_reference = stored
            view = self.view_map.pop(path, None)
            if view:
                self.view_map[stored] = view
            new_paths.append(stored)
            if stored.parent.name == "inputs":
                inputs_dir = stored.parent
        self.image_paths = new_paths
        if inputs_dir is not None:
            self.project_dir = inputs_dir
        self.changed.emit()

    def add_images(self, paths) -> bool:
        added = False
        stored = 0
        for raw in paths:
            path = Path(raw)
            if path in self.image_paths:
                continue
            target = self._store_in_project(path)
            if target != path:
                stored += 1
            if target not in self.image_paths:
                self.image_paths.append(target)
                added = True
        if added:
            if self.project_folder is not None and stored:
                self.log.emit(f"Saved {stored} input image(s) to "
                              f"{self.project_folder.name}/inputs.", "ok")
            elif self.project_folder is None:
                self.log.emit("No project folder is open: images are used "
                              "from their current location. Open a project "
                              "folder (or Generate) to store them in its "
                              "inputs folder.", "info")
            self.changed.emit()
        return added

    def clear(self):
        if (not self.image_paths and not self.cutout_map
                and self.ref_reference is None and not self.view_map):
            return
        targets = list(self.image_paths)
        for src, cutout in self.cutout_map.items():
            targets.extend((Path(src), Path(cutout),
                            self._cutout_sibling(Path(src))))
        targets.extend(self._cutout_sibling(Path(p)) for p in self.image_paths)
        removed = self._delete_project_files(targets)
        if removed:
            self.log.emit(f"Removed {removed} image file(s) from the project "
                          "inputs folder.", "info")
        self.image_paths.clear()
        self.cutout_map.clear()
        self.view_map.clear()
        if self.project_dir is not None:
            self._save_current_views()   # drops reference_views.json
        if self.project_folder is None:
            self.project_dir = None
        self.ref_reference = None
        self.changed.emit()

    def remove_image(self, path) -> bool:
        path = Path(path)
        removed = path in self.image_paths
        if removed:
            self.image_paths.remove(path)
            cutout = self.cutout_map.get(path)
            targets = [path, self._cutout_sibling(path)]
            if cutout is not None:
                targets.append(Path(cutout))
            self._delete_project_files(targets)
        self.cutout_map.pop(path, None)
        self.view_map.pop(path, None)
        if path == self.ref_reference:
            self.ref_reference = None
            removed = True
        if removed:
            self._save_current_views()
            self.changed.emit()
        return removed

    def set_view(self, path, view: str | None) -> bool:
        """Assign a reference view to an image; None clears it."""
        path = Path(path)
        if path not in self.image_paths:
            return False
        if view:
            view = view.lower()
            if view not in VIEW_NAMES or self.view_map.get(path) == view:
                return False
            self.view_map[path] = view
        elif path not in self.view_map:
            return False
        else:
            del self.view_map[path]
        self._save_current_views()
        self.changed.emit()
        return True

    def _save_current_views(self):
        """Persist view tags to the project folder immediately (if any)."""
        if self.project_dir is None:
            return
        mapping = {p.name: v for p, v in self.view_map.items()
                   if p.parent == self.project_dir}
        self.save_views(self.project_dir, mapping)

    def save_views(self, inputs_dir: Path, mapping: dict[str, str]) -> bool:
        """Write ``{filename: view}`` into *inputs_dir* as JSON.

        *mapping* keys are image file names relative to the folder. Returns
        True when the file was written. An empty mapping removes a stale
        file instead."""
        inputs_dir = Path(inputs_dir)
        if not mapping:
            try:
                (inputs_dir / VIEWS_FILENAME).unlink(missing_ok=True)
            except OSError:
                pass
            return False
        try:
            inputs_dir = Path(inputs_dir)
            inputs_dir.mkdir(parents=True, exist_ok=True)
            (inputs_dir / VIEWS_FILENAME).write_text(
                json.dumps(mapping, indent=2), encoding="utf-8")
            return True
        except (OSError, TypeError):
            return False

    def set_reference(self, path) -> bool:
        path = Path(path)
        if path not in self.image_paths or path == self.ref_reference:
            return False
        self.ref_reference = path
        self.changed.emit()
        return True

    def set_cutout(self, source, processed):
        source, processed = Path(source), Path(processed)
        inputs = self._project_inputs()
        # Store the cutout beside its source in the project's inputs folder
        # (only while the image is still in the list: a late worker result
        # for a cleared image must not recreate a file there).
        if (source in self.image_paths and inputs is not None
                and self._in_dir(source, inputs)):
            target = self._cutout_sibling(source)
            try:
                if not (processed.exists() and target.exists()
                        and processed.resolve() == target.resolve()):
                    shutil.copy2(processed, target)
                processed = target
            except OSError as ex:
                self.log.emit(f"Could not save the cutout for "
                              f"{source.name} into the project inputs "
                              f"folder: {ex}", "warn")
        self.cutout_map[source] = processed
        self.changed.emit()

    def set_seed(self, seed):
        try:
            value = int(seed)
        except (TypeError, ValueError):
            return
        self.last_seed = value
        self.seed_changed.emit()

    def load_folder(self, folder: Path):
        """Replace the image list with the images stored in *folder*.

        Returns ``(count, restored_cutouts, used_inputs_dir)`` or None."""
        folder = Path(folder)
        inputs_dir = folder / "inputs"
        search = inputs_dir if inputs_dir.is_dir() else folder
        try:
            files = sorted(
                p for p in search.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES
                and not p.stem.endswith("_cutout"))
        except OSError:
            return None
        if not files:
            return None
        self.image_paths = list(files)
        self.cutout_map.clear()
        self.view_map.clear()
        self.project_dir = search
        self.ref_reference = None
        restored_views = self._load_views(search, files)
        restored = 0
        for src in files:
            # _copy_input_images stores sources as <stem>_src.png next to
            # <stem>_cutout.png, so strip the _src suffix before probing for
            # the cutout (a drag-dropped <stem>.png maps to <stem>_cutout.png).
            stem = src.stem[:-4] if src.stem.endswith("_src") else src.stem
            cutout = src.with_name(stem + "_cutout.png")
            if cutout.is_file():
                self.cutout_map[src] = cutout
                restored += 1
        self.changed.emit()
        return len(files), restored, inputs_dir.is_dir()

    def _load_views(self, search: Path, files: list[Path]) -> int:
        """Restore view tags from ``reference_views.json`` next to the images.

        Returns the number of restored assignments."""
        views_file = search / VIEWS_FILENAME
        if not views_file.is_file():
            return 0
        try:
            saved = json.loads(views_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return 0
        if not isinstance(saved, dict):
            return 0
        present = set(files)
        for name, view in saved.items():
            if not isinstance(view, str) or view not in VIEW_NAMES:
                continue
            path = search / name
            if path in present:
                self.view_map[path] = view
        return len(self.view_map)


@dataclass(frozen=True)
class ActionState:
    """Snapshot of what the UI is allowed to do right now."""

    busy: bool = False
    cutting: bool = False
    refining: bool = False
    lato2: bool = False
    repairing: bool = False
    utex: bool = False
    direct3d: bool = False
    reprojecting: bool = False
    polishing: bool = False
    inflating: bool = False
    remeshing: bool = False
    decimating: bool = False
    subdividing: bool = False
    closing_holes: bool = False
    deleting_hidden: bool = False
    mirroring: bool = False
    has_images: bool = False
    has_model: bool = False
    has_texture_state: bool = False
    has_coarse_state: bool = False
    has_detail_state: bool = False
    kandinsky: bool = False
    kandinsky_stage: str = ""
    pending_edit: bool = False
    donor_ok: bool = False
    has_ghost: bool = False
    ghost_visible: bool = False
    pending_kind: str | None = None

    @property
    def idle(self) -> bool:
        return not (self.busy or self.cutting or self.refining
                    or self.lato2 or self.repairing or self.utex
                    or self.direct3d or self.edit_running)

    @property
    def edit_running(self) -> bool:
        return any((self.reprojecting, self.polishing, self.inflating,
                    self.remeshing, self.decimating, self.subdividing,
                    self.closing_holes, self.deleting_hidden, self.mirroring))

    @property
    def activity(self) -> str:
        if self.cutting:
            return "Running: background removal"
        if self.refining:
            return "Running: Hi3D 1536 refinement"
        if self.direct3d:
            return "Running: Direct3D-V3 1.1 refinement"
        if self.lato2:
            return "Running: LATO.2 mesh generation"
        if self.repairing:
            return "Running: CelloCut watertight repair"
        if self.utex:
            return {"utexws": "Running: WS normal bake"}.get(
                self.pending_kind, "Running: UltraTex texturing")
        if self.reprojecting:
            return "Running: detail reprojection"
        if self.mirroring:
            return "Running: mirror and merge"
        if self.polishing:
            return "Running: Polish"
        if self.inflating:
            return "Running: Inflate"
        if self.remeshing:
            return "Running: Remesh"
        if self.decimating:
            return "Running: Decimate"
        if self.subdividing:
            return "Running: Subdivide"
        if self.closing_holes:
            return "Running: Close holes"
        if self.deleting_hidden:
            return "Running: Delete hidden"
        if self.busy:
            if self.kandinsky:
                return {
                    "coarse": "Running: Kandinsky3D coarse (512)",
                    "detail": "Running: Kandinsky3D detail (1024)",
                    "extract": "Running: Kandinsky3D extract (2048)",
                    "repair": "Running: Kandinsky3D cleanup",
                    "generate": "Running: Kandinsky3D generation",
                }.get(self.kandinsky_stage,
                      "Running: Kandinsky3D generation")
            return {
                "texture": "Running: texture generation",
                "stage2": "Running: 2nd stage (1024 upscale)",
            }.get(self.pending_kind, "Running: UniForge3D generation")
        return "Idle"

