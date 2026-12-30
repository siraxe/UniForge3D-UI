"""Modal dialogs and the persistent settings store.

Split out of main.py so the window class stays focused on layout and
wiring; everything user-facing that pops up as its own dialog lives here:
  - SplitNameDialog: per-polygroup file suffix prompt (Split and save)
  - SettingsDialog: the application settings (Settings menu / Ctrl+,)
  - app_settings()/stage2_rescale_enabled(): the QSettings store those
    dialogs read and write.
"""

from __future__ import annotations

import re

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QPushButton, QVBoxLayout,
)

#: Characters that cannot appear in a file name on Windows.
_BAD_SUFFIX_CHARS = re.compile(r'[<>:"/\|?*\x00-\x1f]')


def split_suffix(text: str) -> str:
    """Turn user input into a safe file-name suffix (without separators)."""
    return _BAD_SUFFIX_CHARS.sub("_", text).strip().strip(".")


class SplitNameDialog(QDialog):
    """Ask for one polygroup's file suffix during Split-and-save."""

    def __init__(self, group, index, total, default_suffix, stem,
                 parent=None):
        super().__init__(parent)
        self.setWindowTitle("Set name")
        self.setModal(True)
        self.setMinimumWidth(340)
        layout = QVBoxLayout(self)
        title = QLabel(f"Set name for group {group}  ({index} of {total})")
        title.setStyleSheet("font-weight: 600;")
        layout.addWidget(title)
        hint = QLabel("Suffix added to the file name after the underscore:")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.edit = QLineEdit(default_suffix)
        self.edit.selectAll()
        layout.addWidget(self.edit)
        self.preview = QLabel()
        self.preview.setStyleSheet("color: #888c92; font-size: 10px;")
        self.preview.setWordWrap(True)
        layout.addWidget(self.preview)
        buttons = QHBoxLayout()
        self.btn_cancel = QPushButton("Cancel split")
        self.btn_set = QPushButton("Set")
        self.btn_set.setDefault(True)
        buttons.addWidget(self.btn_cancel)
        buttons.addStretch(1)
        buttons.addWidget(self.btn_set)
        layout.addLayout(buttons)
        self._stem = stem
        self.edit.textChanged.connect(self._refresh_preview)
        self.btn_set.clicked.connect(self.accept)
        self.btn_cancel.clicked.connect(self.reject)
        self._refresh_preview()

    def _refresh_preview(self):
        suffix = self.suffix()
        self.btn_set.setEnabled(bool(suffix))
        self.preview.setText(
            f"Will save {self._stem}_{suffix}.glb" if suffix
            else "Enter a suffix to continue.")

    def suffix(self) -> str:
        return split_suffix(self.edit.text())


#: QSettings organisation/application so the Settings dialog persists between
#: sessions (Windows registry / ini depending on the platform).
_SETTINGS_ORG = "UniForge3D"
_SETTINGS_APP = "UniForge3D-UI"


def app_settings() -> QSettings:
    """The application-wide QSettings store."""
    return QSettings(_SETTINGS_ORG, _SETTINGS_APP)


def stage2_rescale_enabled() -> bool:
    """Setting 'Uniforge 2nd stage Rescale' (on by default)."""
    return app_settings().value("settings/stage2_rescale", True, type=bool)


#: Choices of the "Upscale extra:" dropdown; None shows no extra panel.
UPSCALE_EXTRA_MODES = ("None", "Hi3D", "Direct3D-V3")


def upscale_extra_mode() -> str:
    """Setting 'Upscale extra' (None by default)."""
    mode = app_settings().value("settings/upscale_extra", "None", type=str)
    return mode if mode in UPSCALE_EXTRA_MODES else "None"


#: Choices of the generator dropdown above the settings group; the choice
#: swaps the settings panel and the staged-run buttons.
GENERATOR_BACKENDS = ("UniForge3D", "Kandinsky3D")


def generator_backend() -> str:
    """Setting 'Generator backend' (UniForge3D by default)."""
    backend = app_settings().value("settings/generator", "UniForge3D",
                                   type=str)
    return backend if backend in GENERATOR_BACKENDS else "UniForge3D"


def set_generator_backend(backend: str) -> None:
    """Persist the generator dropdown choice."""
    if backend in GENERATOR_BACKENDS:
        app_settings().setValue("settings/generator", backend)


class SettingsDialog(QDialog):
    """Application settings, opened from the Settings menu."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        self.setMinimumWidth(420)
        layout = QVBoxLayout(self)

        # "Upscale extra:" sits above the Generation panel and picks which
        # optional panel appears under Upscale settings: none, the Hi3D
        # knobs, or the Direct3D-V3 1.1 knobs.
        extra_row = QHBoxLayout()
        extra_row.addWidget(QLabel("Upscale extra:"))
        self.upscale_extra = QComboBox()
        self.upscale_extra.addItems(UPSCALE_EXTRA_MODES)
        self.upscale_extra.setCurrentText(upscale_extra_mode())
        self.upscale_extra.setToolTip(
            "Extra controls to show under Upscale settings")
        extra_row.addWidget(self.upscale_extra, 1)
        layout.addLayout(extra_row)

        box = QGroupBox("Generation")
        box_layout = QVBoxLayout(box)
        self.stage2_rescale = QCheckBox(
            "Auto-rescale 2nd stage, Hi3D and Direct3D-V3")
        self.stage2_rescale.setChecked(stage2_rescale_enabled())
        self.stage2_rescale.setToolTip(
            "Restore the source size/location after 2nd stage, Hi3D and "
            "Direct3D-V3")
        box_layout.addWidget(self.stage2_rescale)
        hint = QLabel(
            "Turn this off to keep the raw canonical-cube / unit-radius / "
            "normalized output of the 2nd stage, Hi3D and Direct3D-V3.")
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #888c92; font-size: 10px;")
        box_layout.addWidget(hint)
        layout.addWidget(box)

        buttons = QHBoxLayout()
        btn_cancel = QPushButton("Cancel")
        btn_ok = QPushButton("OK")
        btn_ok.setDefault(True)
        buttons.addWidget(btn_cancel)
        buttons.addStretch(1)
        buttons.addWidget(btn_ok)
        layout.addLayout(buttons)
        btn_ok.clicked.connect(self.accept)
        btn_cancel.clicked.connect(self.reject)
