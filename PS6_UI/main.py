"""UniForge3D - PySide6 + VTK desktop UI for image-to-3D generation.

Native Windows app (no browser): PySide6 controls on the left, an embedded
VTK 3D viewer (GLB/OBJ/STL/PLY with PBR materials) on the right.

Feature parity with the Flet UI:
  - imported-image thumbnails with per-image remove buttons
  - pre-generation background removal (RMBG-2.0 in a light worker process),
    with the resulting RGBA cutouts shown as thumbnails of their own; Generate
    runs this automatically for any image that has no cutout yet
  - textured / geometry-only mode, grid, texture size, steps, seed, the
    Low VRAM switch (on by default; off runs fp32 weights + bf16 compute),
    and an optional early stop after Shape-512 (skips the 1024 upscale);
    Run 2nd stage can later resume the 1024 upscale from that saved mesh,
    or from any currently displayed mesh.  The upscale normalizes its source
    into UniForge's canonical cube; when that changed an imported mesh's
    size/location, the "Uniforge 2nd stage Rescale" setting (Settings dialog,
    on by default) automatically applies the inverse to the 1024 result and
    overwrites the saved stage-2 mesh with it (off leaves the result as-is).
  - Open folder fills the slim Outliner column (attached to the left
    controls) with one button per *.glb in the folder (plus any *.obj that
    has no same-stem GLB), so any stage of a result can be viewed (camera
    and material preserved) and used directly:
    Run CelloCut, Run 2nd stage, Run Hi3D 1536 and Run Direct3D-V3 all
    operate on the displayed model.  Right-clicking an entry offers Rename..., Show obj,
    Duplicate and Delete; Show obj selects the matching .obj sibling in
    Explorer, and a renamed/deleted entry takes its .shape512.pt/
    .shape_state.pt sidecars with it (a Duplicate copies only the GLB).
    The controls|Outliner, Outliner|view and view|edit boundaries are all
    draggable splitters.
  - Run Hi3D 1536 refines the displayed mesh with Hi3D v1.0
    (image-conditioned, geometry only); a dropdown picks the passes:
    1-3, 2-3, 1, 2 or 3. Each rung outputs its own resolution
    (64 -> 512, 128 -> 1024, 192 -> 1536), saved as
    <model>_hi3d_<out>.glb next to the source. It runs in one-shot
    workers/hi3d_worker.py so its transformers/VAE unload immediately afterwards;
    the decode phase reports per-stage progress in the log.
  - Run LATO.2 retopologizes the displayed mesh with LATO.2 (V-Flow +
    T-Flow), using a controllable target vertex count. It conditions on a
    white-model render of the source mesh, saves <model>_lato_<verts>.glb
    plus its .shape512.pt checkpoint for Run 2nd stage, and runs in
    one-shot workers/lato2_worker.py so its ~5 GB of weights unload
    immediately afterwards.
  - Run CelloCut (watertight) repairs the displayed mesh with CelloCut
    (constructive 512^3 UDF + graph-cut remeshing; no model download),
    saving <model>_cellocut.glb plus a regenerated <model>_cellocut
    .shape512.pt state next to it - the source mesh is untouched, and
    Run 2nd stage / Hi3D can continue from the repaired geometry.
  - The scrollable edit side panel (right of the 3D view) stacks three
    geometry operations in memory:
      * Reproject: copies the ghosted donor mesh's detail (middle-click an
        entry in the Outliner column; Ctrl+1 hides/shows the overlay) onto
        the displayed mesh with four modes (exact ProjectAll snap,
        normal-only, high-pass detail, higher-subdiv snap).
      * Polish: umbrella smoothing plus 5..25 tangential relaxation passes.
      * Decimate: quadric-error reduction to a target triangle count
        (tools/decimate; the compiled submodules/TKDecimate worker is
        preferred, with open3d / fast_simplification as fallbacks).
      * Remesh: native Python quad remesher (tools/remesh) rebuilds the
        displayed geometry as a quad-dominant grid.
    Running any operation only updates the view; the pinned Save button
    below the panel writes the combined result as <model>_edit.glb.

Generation runs in a separate worker process (workers/worker.py) so
Stop can hard-kill a run and this process stays lightweight (no torch import).
Background removal uses workers/rmbg_worker.py, which only loads RMBG-2.0 (~never the
26 GB pipeline).

Run with:  .venv/Scripts/python.exe PS6_UI/main.py   (or start_ps6.bat)
"""

import sys
import time
from pathlib import Path

# The hot-reloadable tools package (tools/_loader.py, tools/mesh_edit/...)
# lives in the project root, one level above this directory.  Put the root
# on sys.path before anything imports `tools`, or the import machinery
# can't find tools._loader and every panel tool fails to load.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PySide6.QtCore import QTimer, Qt
from PySide6.QtGui import QAction
from PySide6.QtWidgets import (
    QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QMainWindow,
    QMessageBox, QPushButton, QSplitter, QVBoxLayout, QWidget,
)

import viewer as viewer_mod

from paths import (IMAGE_SUFFIXES, OUTPUT_DIR, ROOT, _coarse_state_path,
                   _detail_state_path, _paths_equal)
import hotkeys
from app.state import ActionState, AppState
from app.editing import EditSession
from app.jobs import JobCoordinator
from app.models import ModelLibrary
from app.pipeline import Pipeline
from app.folder_rename import FolderRenameWorker, is_lock_error
from panels import LeftPanel, OutlinerPanel, RightPanel
from utils.theme import DARK_PALETTE, SPLITTER_STYLE, apply_tooltip_font
from dialogs import SettingsDialog, app_settings as _app_settings

def _format_clock(seconds: float) -> str:
    """mm:ss (or h:mm:ss) for the live job timer."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _format_elapsed(seconds: float) -> str:
    """Readable duration for status/log lines ('1m 23s', '2s')."""
    total = max(0, int(round(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours}h {minutes:02d}m {secs:02d}s"
    if minutes:
        return f"{minutes}m {secs:02d}s"
    return f"{secs}s"


# ---------------------------------------------------------------------------
# Main window
# ---------------------------------------------------------------------------
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("UniForge3D - image to 3D")
        self.resize(1500, 900)
        self.setPalette(DARK_PALETTE)
        apply_tooltip_font()

        # Elapsed-time display for background jobs: starts on the first
        # busy state, ticks the status label every 0.5 s, and logs the total
        # duration when the workspace returns to Idle.
        self._busy_started: float | None = None
        self._busy_label = ""
        self._busy_timer = QTimer(self)
        self._busy_timer.setInterval(500)
        self._busy_timer.timeout.connect(self._tick_busy_timer)

        self.app_state = AppState(self)
        self._build_jobs()

        self._build_menu()
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)

        split_style = SPLITTER_STYLE

        # Every vertical panel boundary is draggable:
        #   controls | Outliner | 3D view | edit panel
        # The left controls start slightly narrower than before and the
        # Outliner column is free to grow/shrink instead of being fixed.
        self.left_split = QSplitter(Qt.Horizontal)
        self.left_split.setChildrenCollapsible(False)
        self.left_split.setHandleWidth(4)
        self.left_split.setStyleSheet(split_style)
        self.left_panel = LeftPanel(self)
        self.outliner = OutlinerPanel(self)
        self.left_split.addWidget(self.left_panel)
        self.left_split.addWidget(self.outliner)
        self.left_split.setStretchFactor(0, 1)   # extra room -> controls/log
        self.left_split.setStretchFactor(1, 0)   # Outliner keeps its width
        self.left_split.setSizes([300, 152])

        self.root_split = QSplitter(Qt.Horizontal)
        self.root_split.setChildrenCollapsible(False)
        self.root_split.setHandleWidth(4)
        self.root_split.setStyleSheet(split_style)
        self.root_split.addWidget(self.left_split)
        self.root_split.addWidget(self._build_viewer())
        self.root_split.setStretchFactor(0, 0)   # window growth -> 3D view
        self.root_split.setStretchFactor(1, 1)
        self.root_split.setSizes([456, 1024])
        root.addWidget(self.root_split)
        self._build_domains()
        self._refresh_buttons()
        self.outliner.refresh()

    # -- background jobs ---------------------------------------------------
    def _build_jobs(self):
        self.jobs = JobCoordinator(self)
        self.jobs.log.connect(self.log)
        self.jobs.changed.connect(self._refresh_buttons)
        self.jobs.edit_failed.connect(self._on_edit_failed)
        # Copy fallback for renaming a project folder Windows reports as
        # locked (see app/folder_rename.py).
        self.renamer = FolderRenameWorker(self)
        self.renamer.log_line.connect(self.log)
        self.renamer.done.connect(self._on_rename_copied)
        self.renamer.failed.connect(self._on_rename_copy_failed)
        self._pending_rename_name = ""

    # -- domain services ---------------------------------------------------
    def _build_domains(self):
        self.edits = EditSession(self.viewer, self.jobs, self)
        # Model swaps turn Draw mode off inside the viewer; keep the
        # Outliner panel's Draw button in sync (signals blocked there).
        self.viewer.drawModeChanged.connect(self.outliner.sync_draw_button)
        self.models = ModelLibrary(self.viewer, self.jobs, self.edits, self)
        self.pipeline = Pipeline(self, self.viewer, self.jobs, self.models,
                                 self.edits, self.app_state, self.left_panel,
                                 self)
        self.viewer.smoothEdited.connect(self.edits.capture_smooth_brush)
        self.jobs.edit_done.connect(self.edits.accept_result)
        for signal in (self.edits.log, self.models.log, self.pipeline.log,
                       self.app_state.log):
            signal.connect(self.log)
        self.edits.failed.connect(self._on_job_failed)
        self.edits.changed.connect(self._on_edit_changed)
        self.edits.saved.connect(self._on_edit_saved)
        self.edits.folder_changed.connect(self.models.set_folder)
        self.models.changed.connect(self._on_models_changed)
        self.pipeline.changed.connect(self._refresh_buttons)
        self.app_state.changed.connect(self._on_images_changed)
        self.app_state.seed_changed.connect(
            self.left_panel._update_seed_button)
        self.jobs.remesh_progress.connect(
            self.right_panel.on_remesh_progress)
        self.jobs.ultratex.log_line.connect(
            self.right_panel.on_ultratex_status)
        self.jobs.cutout_ready.connect(self.pipeline.on_cutout_ready)
        self.jobs.rmbg_finished.connect(self.pipeline.on_rmbg_finished)
        self.jobs.generation_done.connect(self.pipeline.on_generation_done)
        self.jobs.generation_failed.connect(
            self.pipeline.on_generation_failed)
        self.jobs.hi3d_done.connect(self.pipeline.on_hi3d_done)
        self.jobs.hi3d_failed.connect(self.pipeline.on_hi3d_failed)
        self.jobs.d3d_done.connect(self.pipeline.on_d3d_done)
        self.jobs.d3d_failed.connect(self.pipeline.on_d3d_failed)
        self.jobs.lato2_done.connect(self.pipeline.on_lato2_done)
        self.jobs.lato2_failed.connect(self.pipeline.on_lato2_failed)
        self.jobs.cellocut_done.connect(self.pipeline.on_cellocut_done)
        self.jobs.cellocut_failed.connect(self.pipeline.on_cellocut_failed)
        self.jobs.ultratex_done.connect(self.pipeline.on_ultratex_done)
        self.jobs.ultratex_ws_done.connect(self.pipeline.on_ws_normal_done)
        self.jobs.ultratex_failed.connect(self.pipeline.on_ultratex_failed)

    def _on_images_changed(self):
        self.left_panel.rebuild_thumbs()

    def _on_edit_changed(self):
        self.right_panel.refresh_edit_state()
        self._refresh_buttons()

    def _on_edit_saved(self, output, shown):
        if shown:
            self.models.adopt(output)
        else:
            self.models.track_output(output)

    def _on_models_changed(self):
        folder = self.models.folder
        # Keep the image list bound to the open project's inputs folder so
        # Clear/Remove delete its files and Add/Remove BG save new ones there.
        self.app_state.set_project_folder(folder)
        # Name field mirrors the project name saved for this folder; empty
        # for unnamed folders and cleared entirely when no project is open.
        self.edit_project_name.setText(self._project_name(folder))
        has_folder = bool(folder and folder.is_dir())
        self.edit_project_name.setEnabled(has_folder)
        self.btn_rename.setEnabled(has_folder)
        self.outliner.refresh()
        self._refresh_buttons()

    # -- UI construction ------------------------------------------------
    def _build_menu(self):
        m = self.menuBar().addMenu("&File")
        act_new = QAction("&New", self)
        act_new.setShortcut(hotkeys.seq("new_project"))
        act_new.setToolTip(
            "Clear the workspace: model, ghost, pending edit and input "
            "images (files on disk are kept)")
        act_new.triggered.connect(self.on_new_project)
        m.addAction(act_new)
        m.addSeparator()
        act_open = QAction("Open &folder...", self)
        act_open.setShortcut(hotkeys.seq("open_folder"))
        act_open.triggered.connect(self.on_open_folder)
        m.addAction(act_open)
        # Open Recent: submenu rebuilt from QSettings every time it shows.
        self.menu_recent = m.addMenu("Open &Recent")
        self.menu_recent.aboutToShow.connect(self._rebuild_recent_menu)
        m.addSeparator()
        act_quit = QAction("E&xit", self)
        act_quit.setShortcut(hotkeys.seq("exit"))
        act_quit.triggered.connect(self.close)
        m.addAction(act_quit)

        view = self.menuBar().addMenu("&View")
        act_reset = QAction("Reset &view", self)
        act_reset.setToolTip("Refit camera to the model")
        act_reset.triggered.connect(self.viewer_reset)
        view.addAction(act_reset)
        view.addSeparator()
        self.act_backface = QAction("&Backface culling", self)
        self.act_backface.setCheckable(True)
        self.act_backface.setChecked(True)   # default ON (before connecting)
        self.act_backface.setToolTip("Cull back-facing polygons")
        self.act_backface.toggled.connect(
            lambda checked: self.viewer.set_backface_culling(checked))
        view.addAction(self.act_backface)
        view.addSeparator()
        # Ctrl+1: hide/show the ghost overlay mesh (middle-clicked in the
        # Outliner column) without dropping the ghost selection - reproject
        # keeps using it as the donor while it is hidden.
        self.act_ghost_visible = QAction("&Ghost mesh visible", self)
        self.act_ghost_visible.setCheckable(True)
        self.act_ghost_visible.setChecked(True)   # default ON (before connect)
        self.act_ghost_visible.setShortcut(hotkeys.seq("ghost_visible"))
        self.act_ghost_visible.setEnabled(False)  # no ghost picked yet
        self.act_ghost_visible.setToolTip("Show or hide the ghost")
        self.act_ghost_visible.toggled.connect(
            lambda visible: self.viewer.set_ghost_visible(visible))
        view.addAction(self.act_ghost_visible)

        settings_menu = self.menuBar().addMenu("&Settings")
        act_settings = QAction("&General...", self)
        act_settings.setShortcut(hotkeys.seq("settings"))
        act_settings.triggered.connect(self.on_open_settings)
        settings_menu.addAction(act_settings)

    def on_open_settings(self):
        """Show the Settings dialog and persist the chosen options."""
        dialog = SettingsDialog(self)
        if dialog.exec() != QDialog.Accepted:
            return
        enabled = dialog.stage2_rescale.isChecked()
        _app_settings().setValue("settings/stage2_rescale", enabled)
        extra = dialog.upscale_extra.currentText()
        _app_settings().setValue("settings/upscale_extra", extra)
        self.left_panel.apply_upscale_extra(extra)
        self.log(
            "Settings saved: auto-rescale for 2nd stage, Hi3D and "
            f"Direct3D-V3 1.1 is {'ON' if enabled else 'OFF'}; "
            f"upscale extra: {extra}.", "info")

    def _build_viewer(self) -> QWidget:
        panel = QWidget()
        row = QHBoxLayout(panel)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(6)

        # 3D view with its toolbar; the edit side panel (Reproject, Polish,
        # Remesh) sits to the right so its controls stay next to the model.
        view = QWidget()
        v = QVBoxLayout(view)
        v.setContentsMargins(0, 0, 0, 0)
        bar = QHBoxLayout()
        b_open = QPushButton("Open folder")
        b_open.setToolTip("Open a model folder")
        b_open.clicked.connect(self.on_open_folder)
        self.btn_folder = QPushButton("Open output folder")
        self.btn_folder.clicked.connect(self.on_open_output_folder)
        self.btn_folder.setVisible(False)
        bar.addSpacing(12)               # left offset before "Open folder"
        bar.addWidget(b_open)
        bar.addWidget(self.btn_folder)
        # Project name: prefixes the project folder name on disk
        # (<name>_<folder>); empty until the user types one and hits Rename.
        self.edit_project_name = QLineEdit()
        self.edit_project_name.setToolTip("Project name")
        self.edit_project_name.setFixedWidth(140)
        self.edit_project_name.setEnabled(False)
        self.edit_project_name.returnPressed.connect(self.on_rename_project)
        self.btn_rename = QPushButton("Rename")
        self.btn_rename.setToolTip(
            "Prefix the project folder with the name above "
            "(<name>_<folder>) and reopen it")
        self.btn_rename.setEnabled(False)
        self.btn_rename.clicked.connect(self.on_rename_project)
        bar.addWidget(self.edit_project_name)
        bar.addWidget(self.btn_rename)
        bar.addStretch(1)
        # The per-model buttons live in the Outliner column attached to the
        # left controls. Reset view and Backface culling are in the View menu.
        self.row_status = QLabel("● Idle")
        self.row_status.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        self.row_status.setStyleSheet(
            "color: #7bd88f; font-size: 11px;")
        self.row_status.setToolTip("Current background/GPU activity")
        bar.addWidget(self.row_status)
        bar.addSpacing(10)               # gap between status and projection toggle
        self.btn_projection = QPushButton("Perspective")
        self.btn_projection.setFixedWidth(96)
        self.btn_projection.setToolTip("Toggle perspective or orthographic")
        self.btn_projection.clicked.connect(self.on_toggle_projection)
        bar.addWidget(self.btn_projection)
        bar.addSpacing(10)               # gap between projection toggle and edge
        bar.addSpacing(12)               # breathing room from the window edge
        v.addLayout(bar)

        self.viewer = viewer_mod.ModelViewer(view)
        v.addWidget(self.viewer, 1)
        view.setMinimumWidth(360)
        # Smooth-brush strokes reach EditSession via the connection made in
        # _build_domains; its pending-stack changes drive the Save footer.
        self.viewer.notice.connect(self.log)

        # The edit panel is drag-resizable rather than a fixed column, so the
        # user can trade width between it and the 3D canvas (or narrow the
        # canvas when the panel needs more room for hint text).
        self.edit_split = QSplitter(Qt.Horizontal)
        self.edit_split.setChildrenCollapsible(False)
        self.edit_split.setHandleWidth(4)
        self.edit_split.setStyleSheet(SPLITTER_STYLE)
        self.edit_split.addWidget(view)
        self.right_panel = RightPanel(self)
        self.edit_split.addWidget(self.right_panel)
        self.edit_split.setStretchFactor(0, 1)   # extra width -> 3D view
        self.edit_split.setStretchFactor(1, 0)   # panel keeps its dragged size
        self.edit_split.setSizes([810, 320])
        row.addWidget(self.edit_split, 1)
        return panel

    def _action_state(self) -> ActionState:
        loaded = self.viewer.current_path
        donor = self.viewer.ghost_path
        has_model = bool(loaded and loaded.is_file())
        return ActionState(
            busy=(self.jobs.worker.generating
                  or self.jobs.kandinsky.running),
            kandinsky=self.jobs.kandinsky.running,
            kandinsky_stage=self.jobs.kandinsky.mode,
            cutting=self.jobs.rmbg.running,
            refining=self.jobs.hi3d.refining,
            direct3d=self.jobs.direct3d.running,
            lato2=self.jobs.lato2.running,
            repairing=self.jobs.cellocut.running,
            utex=self.jobs.ultratex.running,
            reprojecting=self.jobs.reproject.running,
            polishing=self.jobs.polish.running,
            inflating=self.jobs.inflate.running,
            remeshing=self.jobs.remesh.running,
            decimating=self.jobs.decimate.running,
            subdividing=self.jobs.subdivide.running,
            closing_holes=self.jobs.close_holes.running,
            deleting_hidden=self.jobs.delete_faces.running,
            mirroring=self.jobs.mirror_merge.running,
            has_images=bool(self.app_state.image_paths),
            has_model=has_model,
            has_texture_state=bool(self.models.texture_state
                                   and self.models.texture_state.is_file()),
            has_coarse_state=bool(loaded
                                  and _coarse_state_path(loaded).is_file()),
            has_detail_state=bool(loaded
                                  and _detail_state_path(loaded).is_file()),
            pending_edit=self.edits.has_pending,
            donor_ok=bool(donor is not None and donor.is_file()
                          and (not has_model
                               or not _paths_equal(donor, loaded))),
            has_ghost=donor is not None,
            ghost_visible=self.viewer.ghost_visible,
            pending_kind=self.jobs.pending_kind,
        )

    def _refresh_buttons(self):
        state = self._action_state()
        self.left_panel.set_state(state)
        self.right_panel.set_state(state)
        self.act_ghost_visible.setEnabled(state.has_ghost)
        self.act_ghost_visible.blockSignals(True)
        self.act_ghost_visible.setChecked(state.ghost_visible)
        self.act_ghost_visible.blockSignals(False)
        busy = not state.idle
        if busy:
            if self._busy_started is None:
                self._busy_started = time.monotonic()
                self._busy_timer.start()
            if state.activity != "Idle":
                self._busy_label = state.activity
            elapsed = time.monotonic() - self._busy_started
        else:
            elapsed = 0.0
            if self._busy_started is not None:
                elapsed = time.monotonic() - self._busy_started
                label = self._busy_label or "Processing"
                name = (label[len("Running: "):]
                        if label.startswith("Running: ") else label)
                self._busy_started = None
                self._busy_label = ""
                self._busy_timer.stop()
                if elapsed >= 1.0:
                    self.log(f"{name} finished in "
                             f"{_format_elapsed(elapsed)}.", "info")
        color = "#f0c674" if busy else "#7bd88f"
        if busy:
            label = self._busy_label or "Working"
            self.row_status.setText(f"● {label}  [{_format_clock(elapsed)}]")
            self.statusBar().showMessage(
                f"{label} ({_format_elapsed(elapsed)})")
        else:
            self.row_status.setText("● Idle")
            self.statusBar().showMessage("Ready.")
        self.row_status.setStyleSheet(f"color: {color}; font-size: 11px;")
        self.btn_folder.setVisible(
            state.idle and (state.has_model
                            or self.models.last_output is not None))

    def _tick_busy_timer(self):
        """Update the live elapsed-time readout while a job runs."""
        if self._busy_started is None:
            self._busy_timer.stop()
            return
        elapsed = time.monotonic() - self._busy_started
        label = self._busy_label or "Working"
        self.row_status.setText(f"● {label}  [{_format_clock(elapsed)}]")
        self.statusBar().showMessage(f"{label} ({_format_elapsed(elapsed)})")

    # -- Handlers ---------------------------------------------------------
    def viewer_reset(self):
        if hasattr(self, "viewer"):
            self.viewer.reset_camera()

    def on_add_images(self):
        exts = " ".join("*" + s for s in sorted(IMAGE_SUFFIXES))
        files, _ = QFileDialog.getOpenFileNames(
            self, "Add input image(s)", str(ROOT / "assets"),
            f"Images ({exts})")
        self.app_state.add_images(files)

    def on_clear_images(self):
        if self.jobs.cancel_after_rmbg():
            self.log("Pending generation cancelled (images cleared).", "warn")
        self.app_state.clear()

    def on_new_project(self):
        """File > New: clean the UI of the current project.

        Drops the displayed model, ghost overlay, pending edit, tracked
        outputs and input images.  Nothing on disk is deleted."""
        if self.jobs.busy:
            QMessageBox.information(
                self, "New project",
                "Wait for the current background job to finish first.")
            return
        if self.jobs.cancel_after_rmbg():
            self.log("Pending generation cancelled (new project).", "warn")
        self.models.reset()
        self.app_state.clear()

    def on_open_folder(self):
        """Pick a folder; its GLBs fill the Outliner column and one loads."""
        start = str(self.models.folder or
                    (OUTPUT_DIR if OUTPUT_DIR.is_dir() else ROOT))
        chosen = QFileDialog.getExistingDirectory(
            self, "Open model folder", start)
        if not chosen:
            return
        self.pipeline.open_folder(Path(chosen))
        self._push_recent_folder(Path(chosen))

    # -- Open Recent -------------------------------------------------------

    #: Recent project folders remembered under File > Open Recent.
    RECENT_MAX = 6

    def _recent_folders(self):
        """Persisted recent folders, most-recent first; dead ones dropped."""
        raw = _app_settings().value("recent/folders", []) or []
        if isinstance(raw, str):        # QSettings collapses 1-item lists
            raw = [raw]
        out = []
        for p in raw:
            folder = Path(p)
            if folder.is_dir() and folder not in out:
                out.append(folder)
        return out[:self.RECENT_MAX]

    def _push_recent_folder(self, folder: Path):
        """Remember a folder as most-recent (dedup, cap at RECENT_MAX)."""
        folder = Path(folder)
        recents = [f for f in self._recent_folders() if f != folder]
        recents.insert(0, folder)
        _app_settings().setValue(
            "recent/folders", [str(f) for f in recents[:self.RECENT_MAX]])

    def _rebuild_recent_menu(self):
        """Populate the Open Recent submenu just before it opens."""
        self.menu_recent.clear()
        recents = self._recent_folders()
        if not recents:
            act = self.menu_recent.addAction("(no recent folders)")
            act.setEnabled(False)
            return
        for folder in recents:
            act = self.menu_recent.addAction(folder.name)
            act.setToolTip(str(folder))
            act.triggered.connect(
                lambda checked=False, f=folder: self._open_recent_folder(f))

    def _open_recent_folder(self, folder: Path):
        """File > Open Recent: reopen a previously opened project folder."""
        self.pipeline.open_folder(folder)
        self._push_recent_folder(folder)

    def on_open_output_folder(self):
        """Open the folder holding the last generated model (glb/obj/...)."""
        self.models.open_output_folder()

    # -- project name / folder rename --------------------------------------

    def _name_key(self, folder: Path) -> str:
        """QSettings key storing the project name given to a folder."""
        return f"recent/name/{folder.as_posix().replace('/', chr(92))}"

    def _project_name(self, folder: Path | None) -> str:
        """The project name the user assigned to a folder ('' if none)."""
        if folder is None:
            return ""
        return _app_settings().value(self._name_key(folder), "") or ""

    def _base_dirname(self, folder: Path) -> str:
        """Folder name with a previously assigned project prefix removed,
        so re-renaming replaces the prefix instead of stacking them."""
        name = folder.name
        old = self._project_name(folder)
        if old and name.startswith(old + "_"):
            return name[len(old) + 1:]
        return name

    def on_rename_project(self):
        """Prefix the current project folder's name with the project name.

        Renames the folder on disk to <name>_<old folder name>, updates the
        Open Recent entry and reopens the renamed folder."""
        folder = self.models.folder
        if folder is None or not folder.is_dir():
            return
        if self.jobs.busy:
            QMessageBox.information(
                self, "Rename project",
                "Wait for the current background job to finish first.")
            return
        if self.renamer.running:
            QMessageBox.information(
                self, "Rename project",
                "A folder rename is already in progress; wait for it to "
                "finish.")
            return
        name = self.edit_project_name.text().strip()
        if not name:
            QMessageBox.information(
                self, "Rename project", "Enter a project name first.")
            return
        for ch in '<>:"/\\|?*':            # keep the name filesystem-safe
            name = name.replace(ch, "_")
        new_path = folder.with_name(f"{name}_{self._base_dirname(folder)}")
        if new_path.exists():
            QMessageBox.warning(
                self, "Rename project",
                f"A folder named {new_path.name} already exists.")
            return
        try:
            new_path = folder.rename(new_path)
        except OSError as exc:
            if not is_lock_error(exc):
                QMessageBox.warning(
                    self, "Rename project",
                    f"Could not rename the folder:\n{exc}")
                return
            # Windows denies renaming a directory while any process holds a
            # handle on the folder or on a file inside it (WinError 5/32) --
            # typically the app's own OBJ converter publishing <glb>.obj
            # just after a run, or an Explorer window left open on the
            # project.  Reading is still allowed, so copy the folder to the
            # new name in the background and delete the original afterwards.
            self._pending_rename_name = name
            self.log(f"Folder {folder.name} is in use; using the copy "
                     "fallback ...", "warn")
            self.renamer.start(
                folder, new_path,
                is_busy=lambda: self.jobs.converter.busy)
            return
        self._apply_project_rename(folder, new_path, name)

    def _apply_project_rename(self, old: Path, new_path: Path, name: str):
        """Persist a completed rename and reopen the folder at its new path."""
        settings = _app_settings()
        settings.remove(self._name_key(old))
        settings.setValue(self._name_key(new_path), name)
        self._retarget_recent(old, new_path)
        self.log(f"Project renamed to {new_path.name}.", "info")
        # Reload everything from the new location; _on_models_changed picks
        # up the new folder and refreshes the name field from settings.
        self.pipeline.open_folder(new_path)

    def _on_rename_copied(self, old, new_path, _method: str,
                          old_removed: bool):
        """The copy fallback finished: finish the rename in the UI."""
        name = self._pending_rename_name
        self._pending_rename_name = ""
        old, new_path = Path(old), Path(new_path)
        if not old_removed:
            self.log(f"The original folder {old} is still in use and was "
                     "left in place; delete it manually once it is free.",
                     "warn")
            QMessageBox.warning(
                self, "Rename project",
                f"The project was copied to {new_path.name}, but the "
                "original folder is still in use and could not be deleted:\n"
                f"{old}\n\n"
                "Close any program or Explorer window using it, then delete "
                "the folder manually.")
        self._apply_project_rename(old, new_path, name)

    def _on_rename_copy_failed(self, msg: str):
        self._pending_rename_name = ""
        self.log(f"Rename fallback failed: {msg}", "error")
        QMessageBox.warning(
            self, "Rename project",
            f"Could not rename the folder:\n{msg}")

    def _retarget_recent(self, old: Path, new: Path):
        """Point an Open Recent entry at the renamed folder, keeping order.

        Uses the raw stored list: the old path is already gone from disk, so
        the existence-filtered view would silently drop the entry."""
        raw = _app_settings().value("recent/folders", []) or []
        if isinstance(raw, str):        # QSettings collapses 1-item lists
            raw = [raw]
        out = []
        for p in raw:
            q = new if Path(p) == old else Path(p)
            if q not in out:
                out.append(q)
        _app_settings().setValue(
            "recent/folders", [str(f) for f in out[:self.RECENT_MAX]])

    def on_toggle_projection(self):
        """Swap the 3D camera between perspective and orthographic."""
        mode = self.viewer.toggle_projection()
        self.btn_projection.setText(mode)

    # -- job events --------------------------------------------------------

    def _on_job_failed(self, title: str, msg: str):
        self.log(msg, "error")
        QMessageBox.warning(self, title, msg)
        self._refresh_buttons()

    def _on_edit_failed(self, title: str, msg: str):
        if msg.endswith("cancelled."):
            self.log(msg, "warn")
            self._refresh_buttons()
        else:
            self._on_job_failed(f"{title} failed", msg)

    def log(self, msg: str, level: str = "info"):
        self.left_panel.log_box.appendPlainText(msg)

    def closeEvent(self, event):
        self.jobs.shutdown()
        super().closeEvent(event)


def main() -> int:
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    app.setApplicationName("UniForge3D")
    win = MainWindow()
    win.show()
    return app.exec()

if __name__ == "__main__":
    sys.exit(main())
