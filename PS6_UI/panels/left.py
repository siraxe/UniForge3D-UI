"""Left controls column: images, generation/upscale settings, log."""

from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, Signal
from PySide6.QtGui import (
    QColor, QDragEnterEvent, QDragLeaveEvent, QDragMoveEvent, QDropEvent,
    QPainter, QPen,
)
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout,
    QFrame, QGroupBox, QHBoxLayout, QLabel, QListWidget, QListWidgetItem,
    QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget,
)

from dialogs import generator_backend, set_generator_backend, upscale_extra_mode
from paths import IMAGE_SUFFIXES
from utils.theme import DARK_PALETTE
from widgets import THUMB_SIZE, _Thumb


class _SettingsPopup(QFrame):
    """Floating panel with the UniForge generation settings.

    A plain child widget of the main window (not a separate window) that
    is raised above the viewer beside its toggle button. An application
    event filter hides it on the next mouse press outside it, so it
    behaves like a popover without Qt.Popup's grab/replay behaviour.
    """

    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("settingsPopup")
        self.setMinimumWidth(250)
        self._anchor: QWidget | None = None
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
        # NOTE: no stylesheet here - styling the panel would make Qt
        # re-polish every child with the (light) application palette.
        # The frame is painted manually in paintEvent.

    def paintEvent(self, event):
        super().paintEvent(event)
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(QColor("#4a4d52"), 1))
        painter.setBrush(QColor("#232528"))
        painter.drawRoundedRect(self.rect().adjusted(0, 0, -1, -1), 6, 6)

    def show_beside(self, anchor: QWidget) -> None:
        """Show the panel to the right of *anchor* inside its window."""
        self._anchor = anchor
        self._place_beside()
        self.show()
        self.raise_()

    def _place_beside(self) -> None:
        anchor, host = self._anchor, self.window()
        if anchor is None or host is None:
            return
        self.adjustSize()
        # Same top edge as the button, just past its right edge.
        pos = anchor.mapTo(host, QPoint(anchor.width() + 6, 0))
        x = max(0, min(pos.x(), host.width() - self.width()))
        y = max(0, min(pos.y(), host.height() - self.height()))
        self.move(x, y)

    def _is_inside(self, obj) -> bool:
        """True when *obj* is this panel or one of its children.

        Walks parentWidget() manually: combo dropdowns are Qt.Popup
        windows, and QWidget.isAncestorOf() stops at window boundaries.
        """
        widget = obj if isinstance(obj, QWidget) else None
        while widget is not None:
            if widget is self:
                return True
            widget = widget.parentWidget()
        return False

    def eventFilter(self, obj, event):
        if not self.isVisible():
            return False
        etype = event.type()
        if etype == QEvent.MouseButtonPress:
            pos = event.globalPosition().toPoint()
            # Presses inside the panel (including combo/spin popups) and
            # on the toggle button itself are not "outside" clicks. The
            # position check matters because unhandled presses on plain
            # areas of the panel are re-sent to its parent window.
            inside_panel = (self.rect().contains(self.mapFromGlobal(pos))
                            or self._is_inside(obj))
            if inside_panel:
                return False
            if self._anchor is not None:
                local = self._anchor.mapFromGlobal(pos)
                if self._anchor.rect().contains(local):
                    return False
            self.hide()
        elif etype == QEvent.KeyPress and event.key() == Qt.Key_Escape:
            self.hide()
            return True
        elif etype == QEvent.ApplicationDeactivate:
            self.hide()
        elif etype == QEvent.Resize and obj is self.window():
            self._place_beside()
        return False

    def hideEvent(self, event):
        super().hideEvent(event)
        self.closed.emit()


class _ImageDropGroup(QGroupBox):
    """Input-images group that accepts image files dropped from Explorer.

    The child widgets (thumb list, buttons) do not accept drops, so Qt
    propagates drag events over the whole group to this box. A dashed
    border marks the group while a valid image drag hovers over it.
    """

    filesDropped = Signal(list)                  # list[Path]

    def __init__(self, title: str, parent=None):
        super().__init__(title, parent)
        self.setAcceptDrops(True)
        self._drag_paths: list[Path] = []
        self._drag_hover = False

    @staticmethod
    def _image_paths(mime) -> list[Path]:
        """Local files in *mime* whose suffix is a supported image type."""
        if not mime.hasUrls():
            return []
        paths = []
        for url in mime.urls():
            if not url.isLocalFile():
                continue
            path = Path(url.toLocalFile())
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
                paths.append(path)
        return paths

    def dragEnterEvent(self, event: QDragEnterEvent):
        paths = self._image_paths(event.mimeData())
        if not paths:
            event.ignore()
            return
        self._drag_paths = paths
        self._drag_hover = True
        self.update()
        event.acceptProposedAction()

    def dragMoveEvent(self, event: QDragMoveEvent):
        if self._drag_paths:
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event: QDragLeaveEvent):
        self._end_drag()
        super().dragLeaveEvent(event)

    def dropEvent(self, event: QDropEvent):
        paths = self._image_paths(event.mimeData()) or self._drag_paths
        self._end_drag()
        if not paths:
            event.ignore()
            return
        event.acceptProposedAction()
        self.filesDropped.emit(paths)

    def _end_drag(self):
        self._drag_paths = []
        if self._drag_hover:
            self._drag_hover = False
            self.update()

    def paintEvent(self, event):
        super().paintEvent(event)
        if not self._drag_hover:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        painter.setPen(QPen(QColor("#6FA8FF"), 2, Qt.DashLine))
        painter.setBrush(Qt.NoBrush)
        painter.drawRoundedRect(self.rect().adjusted(1, 1, -2, -2), 5, 5)


class LeftPanel(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        self.setMinimumWidth(260)   # keep labels usable when dragged narrow
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)

        # Input images with thumbnails ------------------------------------
        grp_input = _ImageDropGroup("Input image(s)")
        grp_input.setToolTip("Drop image files here, or click Add...")
        grp_input.filesDropped.connect(self._on_images_dropped)
        v = QVBoxLayout(grp_input)
        self.thumb_list = QListWidget()
        self.thumb_list.setViewMode(QListWidget.IconMode)
        self.thumb_list.setResizeMode(QListWidget.Adjust)
        self.thumb_list.setMovement(QListWidget.Static)
        self.thumb_list.setSpacing(6)
        self.thumb_list.setUniformItemSizes(True)
        self.thumb_list.setIconSize(QSize(THUMB_SIZE, THUMB_SIZE))
        self.thumb_list.setMaximumHeight(THUMB_SIZE * 2 + 24)
        self.thumb_list.setStyleSheet(
            "QListWidget::item { border: none; background: transparent; }"
            "QListWidget::item:selected { border: none; background: transparent; }")
        self.thumb_list.itemClicked.connect(self._on_thumbnail_item_clicked)
        v.addWidget(self.thumb_list)
        row = QHBoxLayout()
        b_add = QPushButton("Add...")
        b_add.clicked.connect(self.win.on_add_images)
        b_clear = QPushButton("Clear")
        b_clear.clicked.connect(self.win.on_clear_images)
        self.btn_rmbg = QPushButton("Remove BG")
        self.btn_rmbg.setToolTip(
            "Remove image backgrounds with the selected model")
        self.btn_rmbg.clicked.connect(
            lambda: self.win.pipeline.remove_background())
        # Allow the row (and therefore the whole left panel) to get narrow
        # without the buttons pinning it at their natural width.
        for b in (b_add, b_clear):
            b.setMinimumWidth(50)
        row.addWidget(b_add)
        row.addWidget(b_clear)
        row.addStretch(1)
        v.addLayout(row)
        # Background removal row: model choice (BiRefNet default, RMBG) on
        # the left of the Remove BG button.
        rmbg_row = QHBoxLayout()
        self.rmbg_model_combo = QComboBox()
        self.rmbg_model_combo.addItem("BiRefNet", "birefnet")
        self.rmbg_model_combo.addItem("RMBG", "rmbg")
        self.rmbg_model_combo.setToolTip(
            "Background removal model: BiRefNet (Direct3D-V3 segmenter) or "
            "RMBG-2.0")
        self.rmbg_model_combo.setMinimumWidth(70)
        self.btn_rmbg.setMinimumWidth(60)
        rmbg_row.addWidget(self.rmbg_model_combo)
        rmbg_row.addWidget(self.btn_rmbg)
        rmbg_row.addStretch(1)
        v.addLayout(rmbg_row)
        self.cutout_label = QLabel("")
        self.cutout_label.setStyleSheet("color: #7bd88f; font-size: 10px;")
        self.cutout_label.setVisible(False)
        v.addWidget(self.cutout_label)
        self.cutout_list = QListWidget()
        self.cutout_list.setViewMode(QListWidget.IconMode)
        self.cutout_list.setResizeMode(QListWidget.Adjust)
        self.cutout_list.setMovement(QListWidget.Static)
        self.cutout_list.setSpacing(6)
        self.cutout_list.setUniformItemSizes(True)
        self.cutout_list.setMaximumHeight(THUMB_SIZE + 12)
        self.cutout_list.setStyleSheet(
            "QListWidget { border: none; background: transparent; }")
        self.cutout_list.setVisible(False)
        v.addWidget(self.cutout_list)
        layout.addWidget(grp_input)

        # Generator backend -------------------------------------------------
        # Picks which model family the settings group and the staged-run
        # buttons target: UniForge3D (default) or Kandinsky3D. The choice
        # swaps the settings panel below and persists between sessions.
        backend_row = QHBoxLayout()
        backend_row.setContentsMargins(0, 0, 0, 0)
        backend_row.addWidget(QLabel("Generator:"))
        self.backend_combo = QComboBox()
        self.backend_combo.addItem("UniForge3D (default)", "uniforge")
        self.backend_combo.addItem("Kandinsky3D", "kandinsky")
        self.backend_combo.setToolTip(
            "Which generator the settings panel and run buttons target")
        backend_row.addWidget(self.backend_combo, 1)
        layout.addLayout(backend_row)

        # UniForge3D settings ---------------------------------------------
        # The generation knobs live in a floating panel opened by the
        # "UniForge settings >" button, keeping this column compact; only
        # the early-stop switch and the run controls stay in the group.
        self.grp_set = QGroupBox("UniForge3D settings")
        form = QFormLayout(self.grp_set)
        # When the controls column is dragged narrow, labels stack above
        # their fields instead of forcing a wide two-column minimum.
        form.setRowWrapPolicy(QFormLayout.WrapLongRows)

        self.btn_uniforge_settings = QPushButton("UniForge settings  >")
        self.btn_uniforge_settings.setToolTip(
            "Show the generation settings in a floating panel")
        self.btn_uniforge_settings.clicked.connect(
            self._toggle_settings_popup)
        form.addRow(self.btn_uniforge_settings)

        # Floating panel holding the settings that used to fill the group
        # above. It hovers over the viewer to the right of the button and
        # closes on outside click / Escape (no dialog window). Parented to
        # the main window so it can float past the left column.
        self.settings_popup = _SettingsPopup(self.win)
        popup_layout = QVBoxLayout(self.settings_popup)
        popup_layout.setContentsMargins(10, 8, 10, 10)
        popup_layout.setSpacing(8)
        popup_title = QLabel("UniForge3D settings")
        popup_title.setStyleSheet("font-weight: 600;")
        popup_layout.addWidget(popup_title)
        popup_form = QFormLayout()
        popup_form.setContentsMargins(0, 0, 0, 0)
        popup_layout.addLayout(popup_form)
        self.settings_popup.closed.connect(self._on_settings_popup_closed)

        self.mode_combo = QComboBox()
        self.mode_combo.addItems(["Textured (PBR)", "Geometry only"])
        popup_form.addRow("Output mode", self.mode_combo)

        self.grid_combo = QComboBox()
        self.grid_combo.addItems(["256", "384", "512", "768", "1024"])
        self.grid_combo.setCurrentText("1024")
        popup_form.addRow("Geometry grid", self.grid_combo)

        self.tex_combo = QComboBox()
        self.tex_combo.addItems(["1024", "2048", "4096"])
        self.tex_combo.setCurrentText("2048")
        self.tex_combo.setToolTip("PBR texture resolution")
        popup_form.addRow("Texture size", self.tex_combo)

        self.steps_spin = QSpinBox()
        self.steps_spin.setRange(0, 64)
        self.steps_spin.setValue(20)   # pipeline default (all denoise stages)
        self.steps_spin.setSpecialValueText("default")
        popup_form.addRow("Sampler steps", self.steps_spin)

        self.low_vram_check = QCheckBox("Low VRAM")
        self.low_vram_check.setChecked(True)
        self.low_vram_check.setToolTip("Low VRAM mode")
        self.low_vram_check.toggled.connect(
            lambda checked: self.win.pipeline.set_low_vram(checked))
        popup_form.addRow("Memory mode", self.low_vram_check)

        # Apply the dark palette once the controls are children of the
        # popup so it propagates to them (setting it before the children
        # exist would leave them with the default application palette).
        self.settings_popup.setPalette(DARK_PALETTE)
        # Child widgets are visible by default; start with the panel hidden.
        self.settings_popup.hide()

        # Kandinsky3D settings (shown when the Generator dropdown selects
        # Kandinsky3D; the same floating-panel pattern as UniForge's).
        self.btn_kandinsky_settings = QPushButton("Kandinsky settings  >")
        self.btn_kandinsky_settings.setToolTip(
            "Show the Kandinsky3D generation settings in a floating panel")
        self.btn_kandinsky_settings.clicked.connect(
            lambda: self._toggle_popup(self.btn_kandinsky_settings,
                                       self.kandinsky_popup))
        form.addRow(self.btn_kandinsky_settings)
        self.btn_kandinsky_settings.setVisible(False)

        self.kandinsky_popup = _SettingsPopup(self.win)
        kandi_layout = QVBoxLayout(self.kandinsky_popup)
        kandi_layout.setContentsMargins(10, 8, 10, 10)
        kandi_layout.setSpacing(8)
        kandi_title = QLabel("Kandinsky3D settings")
        kandi_title.setStyleSheet("font-weight: 600;")
        kandi_layout.addWidget(kandi_title)
        kandi_form = QFormLayout()
        kandi_form.setContentsMargins(0, 0, 0, 0)
        kandi_layout.addLayout(kandi_form)
        self.kandinsky_popup.closed.connect(
            lambda: self.btn_kandinsky_settings.setText(
                "Kandinsky settings  >"))

        self.kandi_detail_steps = QSpinBox()
        self.kandi_detail_steps.setRange(1, 128)
        self.kandi_detail_steps.setValue(30)   # Kandinsky3D-geo default
        self.kandi_detail_steps.setToolTip(
            "Detail (2nd stage) diffusion steps. Checkpoint default: 30.")
        kandi_form.addRow("Detail steps", self.kandi_detail_steps)

        self.kandi_coarse_steps = QSpinBox()
        self.kandi_coarse_steps.setRange(1, 128)
        self.kandi_coarse_steps.setValue(50)   # coarse transformer default
        self.kandi_coarse_steps.setToolTip(
            "Coarse (1st stage) diffusion steps. Checkpoint default: 50.")
        kandi_form.addRow("Coarse steps", self.kandi_coarse_steps)

        self.kandi_guidance = QDoubleSpinBox()
        self.kandi_guidance.setRange(1.0, 20.0)
        self.kandi_guidance.setDecimals(1)
        self.kandi_guidance.setSingleStep(0.5)
        self.kandi_guidance.setValue(3.0)   # checkpoint default
        self.kandi_guidance.setToolTip(
            "Classifier-free guidance scale (both stages). "
            "Checkpoint default: 3.0.")
        kandi_form.addRow("Guidance", self.kandi_guidance)

        self.kandi_max_faces = QSpinBox()
        self.kandi_max_faces.setRange(0, 5_000_000)
        self.kandi_max_faces.setSingleStep(10_000)
        self.kandi_max_faces.setValue(0)   # 0 = no simplification
        self.kandi_max_faces.setSpecialValueText("off (full detail)")
        self.kandi_max_faces.setToolTip(
            "Simplify the extracted final mesh to this face count. 0 uses "
            "the checkpoint default (600k faces).")
        kandi_form.addRow("Max faces", self.kandi_max_faces)

        self.kandi_dec1024 = QSpinBox()
        self.kandi_dec1024.setRange(-1, 50_000_000)
        self.kandi_dec1024.setSingleStep(100_000)
        self.kandi_dec1024.setValue(2_000_000)
        self.kandi_dec1024.setSpecialValueText("off (raw)")
        self.kandi_dec1024.setToolTip(
            "Decimate the raw 1024 preview before saving (the raw decode is "
            "~20M+ triangles). -1 saves the raw mesh untouched.")
        kandi_form.addRow("1024 dec", self.kandi_dec1024)

        self.kandi_low_vram = QCheckBox("Low VRAM (pinned CPU offload)")
        self.kandi_low_vram.setChecked(True)
        self.kandi_low_vram.setToolTip(
            "ON: stage-wise CPU offload, ~half the VRAM peak at a small "
            "speed cost. OFF: full GPU residency (~30 GB free VRAM needed).")
        self.kandi_low_vram.toggled.connect(
            lambda checked: self.win.pipeline.set_low_vram(checked))
        kandi_form.addRow("Memory mode", self.kandi_low_vram)

        self.kandinsky_popup.setPalette(DARK_PALETTE)
        self.kandinsky_popup.hide()

        self.stop_stage1_check = QCheckBox("Stop at 1st stage")
        self.stop_stage1_check.setChecked(True)
        self.stop_stage1_check.setToolTip("Stop after Shape-512")
        self._stop_stage1_previous_mode = self.mode_combo.currentIndex()
        self.stop_stage1_check.toggled.connect(self._on_stop_stage1_toggled)
        form.addRow("Early stop", self.stop_stage1_check)
        # The whole row hides in Kandinsky mode (which has no early stop).
        self._stop_stage1_label = form.labelForField(self.stop_stage1_check)

        self.seed_spin = QSpinBox()
        self.seed_spin.setRange(-1, 2_147_483_647)
        self.seed_spin.setValue(-1)
        self.seed_spin.setMinimumWidth(80)
        self.seed_spin.setToolTip("Random seed per run")
        # Toggles the field between "random" and the seed used by the last
        # completed run; the label follows the field's current mode.
        self.btn_seed = QPushButton("Use last")
        self.btn_seed.setMinimumWidth(60)
        self.btn_seed.clicked.connect(self.on_seed_button)
        self.seed_spin.valueChanged.connect(self._update_seed_button)
        seed_row = QHBoxLayout()
        seed_row.setContentsMargins(0, 0, 0, 0)
        seed_row.addWidget(self.seed_spin, 1)
        seed_row.addWidget(self.btn_seed)
        seed_box = QWidget()
        seed_box.setLayout(seed_row)
        form.addRow("Seed", seed_box)
        self._update_seed_button()

        # Geometry only is the default. Texture size stays editable because
        # Generate Texture uses it to re-texture an existing geometry result.
        self.mode_combo.setCurrentIndex(1)

        run_row = QHBoxLayout()
        run_row.setContentsMargins(0, 4, 0, 0)
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setFixedHeight(32)
        self.btn_stop.setMinimumWidth(55)
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(lambda: self.win.pipeline.stop())
        self.btn_generate = QPushButton("Generate")
        self.btn_generate.setFixedHeight(32)
        self.btn_generate.setMinimumWidth(70)
        self.btn_generate.clicked.connect(self._on_generate_clicked)
        # The main action: solid green, white text; gray when disabled.
        self.btn_generate.setStyleSheet(
            "QPushButton { background-color: #2e7d32; color: white; "
            "font-weight: 600; }"
            "QPushButton:disabled { background-color: #555555; "
            "color: #aaaaaa; }")
        self.btn_generate_texture = QPushButton("Generate Texture")
        self.btn_generate_texture.setFixedHeight(32)
        self.btn_generate_texture.setToolTip("Texture from geometry-only result")
        self.btn_generate_texture.setVisible(False)
        self.btn_generate_texture.clicked.connect(
            lambda: self.win.pipeline.generate_texture())
        # Swapped: Stop sits on the left, Generate on the right.
        run_row.addWidget(self.btn_stop)
        run_row.addWidget(self.btn_generate_texture)
        run_row.addStretch(1)
        run_row.addWidget(self.btn_generate)
        run_box = QWidget()
        run_box.setLayout(run_row)
        form.addRow(run_box)

        layout.addWidget(self.grp_set)

        # Upscale settings --------------------------------------------------
        # Visible from the start; enabled once a model is displayed. The
        # upscale/repair/refine buttons all act on that model.
        self.grp_upscale = QGroupBox("Upscale settings")
        upscale_col = QVBoxLayout(self.grp_upscale)
        upscale_col.setContentsMargins(8, 6, 8, 6)

        # Top row: the scene-mesh switch for the 2nd stage.
        self.upscale_scene = QCheckBox("Apply to mesh in scene")
        self.upscale_scene.setChecked(False)
        self.upscale_scene.setToolTip("Upscale the scene mesh")
        upscale_col.addWidget(self.upscale_scene)

        # Staged-run row, directly under the scene-mesh switch. Both
        # generators share "Run detail (1024)" (UniForge's old 2nd stage);
        # Kandinsky3D additionally gets its own "Extract final (2048)".
        stage_row = QHBoxLayout()
        stage_row.setContentsMargins(0, 0, 0, 0)
        self.btn_stage2 = QPushButton("Run detail (1024)")
        self.btn_stage2.setFixedHeight(28)
        self.btn_stage2.setMinimumWidth(70)
        # Slightly green text on the default button.
        self.btn_stage2.setStyleSheet(
            "QPushButton { color: #2f9e57; }"
            "QPushButton:disabled { color: #777777; }")
        self.btn_stage2.setToolTip("Run the 1024 upscale stage")
        self.btn_stage2.clicked.connect(self._on_stage2_clicked)
        stage_row.addWidget(self.btn_stage2)

        self.btn_extract_final = QPushButton("Extract final (2048)")
        self.btn_extract_final.setFixedHeight(28)
        self.btn_extract_final.setMinimumWidth(70)
        self.btn_extract_final.setStyleSheet(
            "QPushButton { color: #2f9e57; }"
            "QPushButton:disabled { color: #777777; }")
        self.btn_extract_final.setToolTip(
            "With saved detail latents: decode them into the final repaired "
            "2048 mesh. Without: CUDA cleanup (hole fill, orientation, "
            "simplify) of the selected mesh at its own scale.")
        self.btn_extract_final.clicked.connect(self._on_extract_final_clicked)
        self.btn_extract_final.setVisible(False)
        stage_row.addWidget(self.btn_extract_final)
        upscale_col.addLayout(stage_row)

        # Hi3D block: grouped in a titled box (same style as the
        # Direct3D-V3 panel) so it can be shown/hidden as a unit by the
        # "Upscale extra:" setting in the Settings dialog.
        self.hi3d_group = QGroupBox("Hi3D (optional)")
        hi3d_col = QVBoxLayout(self.hi3d_group)
        hi3d_col.setContentsMargins(8, 6, 8, 6)
        hi3d_col.setSpacing(6)

        # Hi3D experiment knobs: sampling steps per pass and the
        # occupied-voxel budget scale. Both trade quality for speed/VRAM.
        # Row 1: steps + pass dropdown.
        hi3d_row = QHBoxLayout()
        hi3d_row.setContentsMargins(0, 0, 0, 0)
        hi3d_label = QLabel("steps")
        hi3d_row.addWidget(hi3d_label)
        self.hi3d_steps = QSpinBox()
        self.hi3d_steps.setRange(4, 50)
        self.hi3d_steps.setValue(25)
        self.hi3d_steps.setMinimumWidth(60)
        self.hi3d_steps.setToolTip("Sampling steps per Hi3D pass")
        hi3d_row.addWidget(self.hi3d_steps)
        hi3d_row.addSpacing(12)

        # Hi3D pass selection: which ladder rungs to run. Each rung refines at
        # its structure resolution and outputs its own mesh resolution
        # (64 -> 512, 128 -> 1024, 192 -> 1536); a "N pass" entry runs just
        # that rung, a "X-Y pass" entry runs rungs X through Y.
        self.hi3d_pass_combo = QComboBox()
        self.hi3d_pass_combo.setFixedHeight(28)
        self.hi3d_pass_combo.setMinimumWidth(65)
        for label, start, resolution in (
            ("1-3 pass", None, 1536),
            ("2-3 pass", 128, 1536),
            ("1 pass", 64, 512),
            ("2 pass", 128, 1024),
            ("3 pass", 192, 1536),
        ):
            self.hi3d_pass_combo.addItem(label, (start, resolution))
        self.hi3d_pass_combo.setCurrentIndex(4)   # default: 3 pass
        self.hi3d_pass_combo.setToolTip("Select Hi3D passes")
        hi3d_row.addWidget(self.hi3d_pass_combo)
        hi3d_row.addStretch(1)
        hi3d_col.addLayout(hi3d_row)

        # Row 2: voxel budget + full-GPU switch + the run button.
        hi3d_row2 = QHBoxLayout()
        hi3d_row2.setContentsMargins(0, 0, 0, 0)
        hi3d_label2 = QLabel("budget")
        hi3d_row2.addWidget(hi3d_label2)
        self.hi3d_budget = QSpinBox()
        self.hi3d_budget.setRange(25, 100)
        self.hi3d_budget.setValue(100)
        self.hi3d_budget.setMinimumWidth(60)
        self.hi3d_budget.setSuffix("%")
        self.hi3d_budget.setToolTip("Hi3D voxel budget scale")
        hi3d_row2.addWidget(self.hi3d_budget)
        hi3d_row2.addSpacing(12)
        self.hi3d_fullgpu = QCheckBox("Full GPU")
        self.hi3d_fullgpu.setMinimumWidth(60)
        self.hi3d_fullgpu.setToolTip("Keep Hi3D fully on GPU")
        hi3d_row2.addWidget(self.hi3d_fullgpu)
        hi3d_row2.addStretch(1)
        hi3d_col.addLayout(hi3d_row2)

        # Run button on its own row, aligned to the right edge.
        hi3d_row3 = QHBoxLayout()
        hi3d_row3.setContentsMargins(0, 0, 0, 0)
        self.btn_hi3d = QPushButton("Run Hi3D 1536")
        self.btn_hi3d.setFixedHeight(28)
        self.btn_hi3d.setMinimumWidth(80)
        self.btn_hi3d.setStyleSheet(
            "QPushButton { color: #2f9e57; }"
            "QPushButton:disabled { color: #777777; }")
        self.btn_hi3d.setToolTip("Refine mesh with Hi3D")
        self.btn_hi3d.clicked.connect(lambda: self.win.pipeline.run_hi3d())
        hi3d_row3.addStretch(1)
        hi3d_row3.addWidget(self.btn_hi3d)
        hi3d_col.addLayout(hi3d_row3)
        upscale_col.addWidget(self.hi3d_group)

        # Direct3D-V3 refinement block: shown instead of the Hi3D block
        # when "Upscale extra:" is set to Direct3D-V3 in Settings.
        self.d3d_panel = QGroupBox("Direct3D-V3 1.1")
        d3d_col = QVBoxLayout(self.d3d_panel)
        d3d_col.setContentsMargins(8, 6, 8, 6)
        d3d_col.setSpacing(6)

        # Row 1: sampling steps and guidance scale (per active stage).
        d3d_row = QHBoxLayout()
        d3d_row.setContentsMargins(0, 0, 0, 0)
        d3d_row.addWidget(QLabel("steps"))
        self.d3d_steps = QSpinBox()
        self.d3d_steps.setRange(1, 50)
        self.d3d_steps.setValue(15)
        self.d3d_steps.setMinimumWidth(60)
        self.d3d_steps.setToolTip("Sampling steps per Direct3D-V3 stage")
        d3d_row.addWidget(self.d3d_steps)
        d3d_row.addSpacing(12)
        d3d_row.addWidget(QLabel("cfg"))
        self.d3d_cfg = QDoubleSpinBox()
        self.d3d_cfg.setRange(0.0, 20.0)
        self.d3d_cfg.setSingleStep(0.5)
        self.d3d_cfg.setDecimals(1)
        self.d3d_cfg.setValue(4.0)
        self.d3d_cfg.setMinimumWidth(60)
        self.d3d_cfg.setToolTip("Classifier-free guidance scale")
        d3d_row.addWidget(self.d3d_cfg)
        d3d_row.addStretch(1)
        d3d_col.addLayout(d3d_row)

        # Row 2: token budget (lower it on VRAM errors) + output resolution.
        d3d_row2 = QHBoxLayout()
        d3d_row2.setContentsMargins(0, 0, 0, 0)
        d3d_row2.addWidget(QLabel("tokens"))
        self.d3d_tokens = QSpinBox()
        self.d3d_tokens.setRange(10_000, 300_000)
        self.d3d_tokens.setSingleStep(10_000)
        self.d3d_tokens.setValue(180_000)
        self.d3d_tokens.setMinimumWidth(80)
        self.d3d_tokens.setToolTip(
            "Max occupied voxel patches per stage (1.1 default 180000); "
            "lower it if generation runs out of GPU memory")
        d3d_row2.addWidget(self.d3d_tokens)
        d3d_row2.addSpacing(12)
        self.d3d_res_combo = QComboBox()
        self.d3d_res_combo.setFixedHeight(28)
        self.d3d_res_combo.setMinimumWidth(65)
        self.d3d_res_combo.addItems(["1024", "1536"])
        self.d3d_res_combo.setToolTip(
            "Output resolution: 1024 refines the current mesh at 1024; "
            "1536 refines the current mesh directly at 1536 without a "
            "1024 stage, saved as <model>_d3d_1536.glb")
        d3d_row2.addWidget(self.d3d_res_combo)
        d3d_row2.addStretch(1)
        d3d_col.addLayout(d3d_row2)

        # Row 3: multiview toggle. Extra views come from the input images
        # tagged with back/left/right/top/bottom views (thumbnail context
        # menu); the reference image is always the front view.
        d3d_row_mv = QHBoxLayout()
        d3d_row_mv.setContentsMargins(0, 0, 0, 0)
        self.d3d_multiview = QCheckBox("Multi-view")
        self.d3d_multiview.setChecked(True)
        self.d3d_multiview.setToolTip(
            "Use images tagged with back / left / right / top / bottom "
            "views as extra reference views (right-click a thumbnail to tag "
            "its view). The reference image is the front view.")
        d3d_row_mv.addWidget(self.d3d_multiview)
        self.d3d_mv_fast = QCheckBox("fast")
        self.d3d_mv_fast.setToolTip(
            "Extra views share the front view's unconditional pass (less "
            "time per view, small quality change)")
        d3d_row_mv.addWidget(self.d3d_mv_fast)
        d3d_row_mv.addStretch(1)
        self.d3d_int8 = QCheckBox("int8")
        self.d3d_int8.setChecked(False)
        self.d3d_int8.setToolTip(
            "Use the Direct3D-V3 1.1 INT8 (w8g32) weights; download them "
            "with get_models.bat --groups direct3d-int8")
        d3d_row_mv.addWidget(self.d3d_int8)
        d3d_col.addLayout(d3d_row_mv)

        # Run button on its own row, aligned to the right edge.
        d3d_row3 = QHBoxLayout()
        d3d_row3.setContentsMargins(0, 0, 0, 0)
        self.btn_d3d = QPushButton("Run Direct3D-V3")
        self.btn_d3d.setFixedHeight(28)
        self.btn_d3d.setMinimumWidth(80)
        self.btn_d3d.setStyleSheet(
            "QPushButton { color: #2f9e57; }"
            "QPushButton:disabled { color: #777777; }")
        self.btn_d3d.setToolTip(
            "Refine the displayed mesh with Direct3D-V3 1.1")
        self.btn_d3d.clicked.connect(
            lambda: self.win.pipeline.run_direct3d())
        self.d3d_dupl_side = QCheckBox("dupl side")
        self.d3d_dupl_side.setToolTip(
            "If only one of Left / Right is tagged, mirror its image "
            "horizontally in RAM as the missing opposite side (only for "
            "symmetric models)")
        d3d_row3.addWidget(self.d3d_dupl_side)
        d3d_row3.addStretch(1)
        d3d_row3.addWidget(self.btn_d3d)
        d3d_col.addLayout(d3d_row3)

        # Extra-view summary below the dupl side row.
        d3d_views_row = QHBoxLayout()
        d3d_views_row.setContentsMargins(0, 0, 0, 0)
        self.d3d_views_label = QLabel("extra views: none")
        self.d3d_views_label.setStyleSheet("color: #888c92; font-size: 10px;")
        self.d3d_views_label.setToolTip(
            "Tagged views found in the input images; right-click a thumbnail "
            "to assign its view")
        d3d_views_row.addWidget(self.d3d_views_label)
        d3d_views_row.addStretch(1)
        d3d_col.addLayout(d3d_views_row)
        upscale_col.addWidget(self.d3d_panel)

        # CelloCut keeps its own row at the bottom of the group.
        cello_row = QHBoxLayout()
        cello_row.setContentsMargins(0, 0, 0, 0)
        self.btn_cellocut = QPushButton("Run CelloCut (watertight)")
        self.btn_cellocut.setFixedHeight(28)
        self.btn_cellocut.setMinimumWidth(90)
        self.btn_cellocut.setToolTip("Repair mesh with CelloCut")
        self.btn_cellocut.clicked.connect(
            lambda: self.win.pipeline.run_cellocut())
        cello_row.addWidget(self.btn_cellocut)
        upscale_col.addLayout(cello_row)

        layout.addWidget(self.grp_upscale)

        # Start in the mode saved in Settings (None hides both panels).
        self.apply_upscale_extra(upscale_extra_mode())

        # Restore the generator dropdown saved last session (wired after
        # every widget exists so the apply pass sees them all).
        saved = generator_backend()
        index = self.backend_combo.findData(
            "kandinsky" if saved == "Kandinsky3D" else "uniforge")
        self.backend_combo.setCurrentIndex(max(0, index))
        self.backend_combo.currentIndexChanged.connect(
            self._on_backend_changed)
        self._apply_backend()

        # Log ---------------------------------------------------------------
        self.log_box = QPlainTextEdit()
        self.log_box.setReadOnly(True)
        self.log_box.setMaximumBlockCount(5000)
        layout.addWidget(self.log_box, 1)

        self.win.statusBar().showMessage("Ready.")

    # -- image thumbnails ------------------------------------------------
    def _on_images_dropped(self, paths):
        """Add image files dropped onto the Input image(s) group."""
        state = self.win.app_state
        before = len(state.image_paths)
        if state.add_images(paths):
            added = len(state.image_paths) - before
            self.win.log(f"Added {added} input image(s) by drag and drop.",
                         "ok")

    def rebuild_thumbs(self):
        win = self.win
        self.thumb_list.clear()
        for path in win.app_state.image_paths:
            item = QListWidgetItem()
            item.setSizeHint(QSize(THUMB_SIZE + 4, THUMB_SIZE + 4))
            self.thumb_list.addItem(item)
            thumb = _Thumb(path, removable=True, selectable=True)
            thumb.remove.connect(self._remove_image)
            thumb.selected.connect(self._on_reference_selected)
            thumb.viewChanged.connect(self._on_view_changed)
            thumb.set_selected(path == win.app_state.ref_reference)
            thumb.set_view_label(win.app_state.view_map.get(path))
            self.thumb_list.setItemWidget(item, thumb)
        self._rebuild_cutouts()
        win._refresh_buttons()

    def _rebuild_cutouts(self):
        win = self.win
        self.cutout_list.clear()
        items = [win.app_state.cutout_map[p] for p in win.app_state.image_paths
                 if p in win.app_state.cutout_map]
        self.cutout_label.setText(
            f"Background removed ({len(items)}/{len(win.app_state.image_paths)}):"
            if items else "")
        self.cutout_label.setVisible(bool(items))
        self.cutout_list.setVisible(bool(items))
        for path in items:
            item = QListWidgetItem()
            item.setSizeHint(QSize(THUMB_SIZE, THUMB_SIZE))
            self.cutout_list.addItem(item)
            self.cutout_list.setItemWidget(
                item, _Thumb(path, removable=False, border="#7bd88f",
                             preview=True))

    def _remove_image(self, path: Path):
        state = self.win.app_state
        was_reference = path == state.ref_reference
        if state.remove_image(path) and was_reference:
            self.win.log("Reference cleared (image removed).", "warn")

    def _on_thumbnail_item_clicked(self, item):
        row = self.thumb_list.row(item)
        if 0 <= row < len(self.win.app_state.image_paths):
            self._on_reference_selected(self.win.app_state.image_paths[row])

    def _on_reference_selected(self, path):
        win = self.win
        path = Path(path)
        if path not in win.app_state.image_paths:
            return
        if path == win.app_state.ref_reference:
            # clicking the REF thumbnail again unselects it
            win.app_state.ref_reference = None
            self._update_reference_markers()
            win.log("Reference cleared.", "info")
            win._refresh_buttons()
            return
        win.app_state.ref_reference = path
        self._update_reference_markers()
        cutout = win.app_state.cutout_map.get(path)
        note = (" (using existing background cutout)"
                if cutout is not None and cutout.is_file() else "")
        win.log(f"Reference image: {path.name}{note}.", "ok")
        win._refresh_buttons()

    def _on_view_changed(self, path, view: str):
        win = self.win
        applied = win.app_state.set_view(path, view or None)
        if applied:
            name = view or "cleared"
            win.log(f"Reference view for {Path(path).name}: {name}.", "ok")
        self._update_reference_markers()

    def _update_reference_markers(self):
        for i in range(self.thumb_list.count()):
            widget = self.thumb_list.itemWidget(self.thumb_list.item(i))
            if isinstance(widget, _Thumb):
                widget.set_selected(widget.path == self.win.app_state.ref_reference)
                widget.set_view_label(
                    self.win.app_state.view_map.get(widget.path))
        for i in range(self.thumb_list.count()):
            widget = self.thumb_list.itemWidget(self.thumb_list.item(i))
            if isinstance(widget, _Thumb):
                widget.set_selected(widget.path == self.win.app_state.ref_reference)

    def apply_upscale_extra(self, mode: str):
        """Show the extra Upscale panel chosen in Settings.

        "None" hides both panels, "Hi3D" shows the Hi3D knobs and
        "Direct3D-V3" shows the Direct3D-V3 controls.
        """
        mode = (mode or "None").strip()
        self.hi3d_group.setVisible(mode == "Hi3D")
        self.d3d_panel.setVisible(mode == "Direct3D-V3")
        self._update_d3d_views_label()

    def _update_d3d_views_label(self):
        """List the input images tagged with a non-front view."""
        app_state = getattr(self.win, "app_state", None)
        views = []
        if app_state is not None:
            for name in ("back", "left", "right", "top", "bottom"):
                if any(app_state.view_map.get(path) == name
                       for path in app_state.image_paths):
                    views.append(name)
        self.d3d_views_label.setText(
            "extra views: " + ", ".join(views) if views
            else "extra views: none")

    def set_state(self, state):
        self._update_d3d_views_label()
        self.btn_generate.setEnabled(state.idle and state.has_images)
        self.btn_generate_texture.setVisible(
            self._is_uniforge() and state.has_texture_state)
        self.btn_generate_texture.setEnabled(state.idle and state.has_images)
        # The file-based stages lock while an unsaved edit is pending.
        upscale_on = state.idle and state.has_model and not state.pending_edit
        # Kandinsky's Extract final: latent 2048 decode with saved detail
        # latents, CUDA cleanup pass on any other selected mesh - either
        # way it just needs a loaded model.
        self.btn_extract_final.setEnabled(upscale_on)
        for widget in (self.btn_cellocut, self.btn_stage2, self.hi3d_steps,
                       self.hi3d_pass_combo, self.hi3d_budget,
                       self.hi3d_fullgpu, self.btn_hi3d, self.d3d_steps,
                       self.d3d_cfg, self.d3d_tokens, self.d3d_res_combo,
                       self.d3d_multiview, self.d3d_mv_fast,
                       self.d3d_int8, self.d3d_dupl_side, self.btn_d3d):
            widget.setEnabled(upscale_on)
        self.upscale_scene.setEnabled(state.has_model)
        self.btn_stop.setEnabled(state.busy or state.refining
                                 or state.lato2 or state.repairing
                                 or state.utex or state.direct3d)
        self.rmbg_model_combo.setEnabled(state.idle)
        self.backend_combo.setEnabled(state.idle)
        self.btn_rmbg.setEnabled(state.idle and state.has_images)
        self.low_vram_check.setEnabled(state.idle)
        self.stop_stage1_check.setEnabled(state.idle)
        self.mode_combo.setEnabled(
            state.idle and not self.stop_stage1_check.isChecked())

    def on_seed_button(self):
        """Toggle between the last used seed and a random seed."""
        if self.seed_spin.value() < 0:
            if self.win.app_state.last_seed is None:
                return
            self.seed_spin.setValue(self.win.app_state.last_seed)
            self.win.log(f"Seed set to last used: {self.win.app_state.last_seed}.", "info")
        else:
            self.seed_spin.setValue(-1)
            self.win.log("Seed reset to random.", "info")

    def _update_seed_button(self, *_):
        if self.seed_spin.value() < 0:
            self.btn_seed.setText("Use last")
            self.btn_seed.setEnabled(self.win.app_state.last_seed is not None)
            self.btn_seed.setToolTip("Reuse the last run's seed."
                if self.win.app_state.last_seed is None
                else f"Reuse last seed ({self.win.app_state.last_seed}).")
        else:
            self.btn_seed.setText("random")
            self.btn_seed.setEnabled(True)
            self.btn_seed.setToolTip("Random new seed")

    def _on_stop_stage1_toggled(self, checked: bool):
        if checked:
            # A Shape-512-only export cannot be textured, so force the
            # geometry-only output mode while early stop is active.
            self._stop_stage1_previous_mode = self.mode_combo.currentIndex()
            self.mode_combo.setCurrentIndex(1)
            self.win.log("Stop at 1st stage enabled: Shape-512 mesh will be "
                     "decoded directly; Shape-1024 and texture are skipped.",
                     "info")
        else:
            self.mode_combo.setCurrentIndex(self._stop_stage1_previous_mode)
            self.win.log("Stop at 1st stage disabled: the full pipeline will "
                     "run.", "info")
        self.win._refresh_buttons()

    # -- generator backend ------------------------------------------------
    def _is_uniforge(self) -> bool:
        """True when the Generator dropdown targets UniForge3D."""
        return self.backend_combo.currentData() != "kandinsky"

    def _on_backend_changed(self, *_):
        backend = ("UniForge3D" if self._is_uniforge() else "Kandinsky3D")
        set_generator_backend(backend)
        self._apply_backend()
        self.win.log(f"Generator: {backend}.", "info")
        self.win._refresh_buttons()

    def _apply_backend(self):
        """Show the widgets matching the selected generator."""
        uniforge = self._is_uniforge()
        self.grp_set.setTitle(
            "UniForge3D settings" if uniforge else "Kandinsky3D settings")
        self.btn_uniforge_settings.setVisible(uniforge)
        self.btn_kandinsky_settings.setVisible(not uniforge)
        if not uniforge and self.settings_popup.isVisible():
            self.settings_popup.hide()
        if uniforge and self.kandinsky_popup.isVisible():
            self.kandinsky_popup.hide()
        self._stop_stage1_label.setVisible(uniforge)
        self.stop_stage1_check.setVisible(uniforge)
        self.btn_extract_final.setVisible(not uniforge)

    # -- run-button dispatch ----------------------------------------------
    def _on_generate_clicked(self):
        if self._is_uniforge():
            self.win.pipeline.generate()
        else:
            self.win.pipeline.run_kandinsky()

    def _on_stage2_clicked(self):
        if self._is_uniforge():
            self.win.pipeline.run_stage2()
        else:
            self.win.pipeline.run_detail_stage()

    def _on_extract_final_clicked(self):
        self.win.pipeline.run_kandi_extract()

    # -- floating generation-settings panel ------------------------------
    def _toggle_popup(self, button, popup):
        """Open/close a floating settings panel next to its toggle button."""
        if popup.isVisible():
            popup.hide()
            return
        button.setText(button.text().replace(">", "<"))
        popup.show_beside(button)

    def _toggle_settings_popup(self):
        """Open/close the UniForge settings panel (its toggle button)."""
        if self.settings_popup.isVisible():
            self.settings_popup.hide()
            return
        self.btn_uniforge_settings.setText("UniForge settings  <")
        self.settings_popup.show_beside(self.btn_uniforge_settings)

    def _on_settings_popup_closed(self):
        # Also fires on outside clicks and Escape, which close Qt.Popup
        # without the button ever seeing the click.
        self.btn_uniforge_settings.setText("UniForge settings  >")
