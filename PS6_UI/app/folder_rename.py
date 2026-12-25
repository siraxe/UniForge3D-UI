"""Project-folder rename with a copy fallback for locked directories.

Windows refuses to rename a directory (WinError 5 access denied, 32 sharing
violation, 33 lock violation) while any process holds an open handle on the
folder or on a file inside it -- most often this app's own OBJ converter,
which publishes ``<glb>.obj`` in a background thread right after a run
finishes, an Explorer window left open on the project, or an antivirus scan.
Reading the folder is still allowed, so when the rename is denied the folder
is copied under the new name and the original is deleted once the lock
clears.
"""
from __future__ import annotations

import os
import shutil
import stat
import threading
import time
from pathlib import Path

from PySide6.QtCore import QObject, Signal

_LOCK_WINERRORS = {5, 32, 33}   # ACCESS_DENIED, SHARING_VIOLATION, LOCK_VIOLATION
_POLL = 0.2                     # seconds between lock retries
_CONVERTER_WAIT = 300.0         # give the app's OBJ converter this long to finish
_DELETE_RETRY = 15.0            # how long to retry deleting the locked original


def is_lock_error(exc: OSError) -> bool:
    """True when *exc* is Windows refusing to touch a locked folder."""
    return (isinstance(exc, PermissionError)
            or getattr(exc, "winerror", None) in _LOCK_WINERRORS)


class FolderRenameWorker(QObject):
    """Copies a locked project folder to its new name off the UI thread.

    Used after ``Path.rename`` failed with a lock error.  Waits for the
    app's own OBJ converter to finish (it writes into the folder), retries
    the atomic rename, and otherwise copies the tree to the new name,
    deletes the original with retries, and reports:

    ``done(old_path, new_path, method, old_removed)``
        *method* is ``"rename"`` or ``"copy"``; *old_removed* is False when
        the original folder was still locked after the retries and was left
        in place for the user to delete.
    ``failed(message)``
        no usable copy could be created.
    """

    log_line = Signal(str, str)
    done = Signal(object, object, str, bool)
    failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self, folder: Path, new_path: Path, *, is_busy=None):
        if self._running:
            return
        self._running = True
        threading.Thread(
            target=self._job,
            args=(Path(folder), Path(new_path), is_busy),
            daemon=True).start()

    def _job(self, folder: Path, new_path: Path, is_busy):
        try:
            self._wait_for_converter(is_busy)
            # The lock may have cleared while waiting; the atomic rename is
            # instant and needs no disk space, so always retry it first.
            try:
                folder.rename(new_path)
                self.log_line.emit(
                    f"Renamed {folder.name} to {new_path.name}.", "info")
                self.done.emit(folder, new_path, "rename", True)
                return
            except OSError as exc:
                if not is_lock_error(exc):
                    self.failed.emit(str(exc))
                    return
            if new_path.exists():
                self.failed.emit(
                    f"A folder named {new_path.name} already exists.")
                return
            self.log_line.emit(
                f"Copying {folder.name} to {new_path.name} ...", "info")
            try:
                shutil.copytree(folder, new_path)
            except OSError as exc:
                shutil.rmtree(new_path, ignore_errors=True)
                self.failed.emit(
                    "The folder is in use and copying it to the new name "
                    f"failed:\n{exc}")
                return
            old_removed = self._remove_original(folder)
            self.done.emit(folder, new_path, "copy", old_removed)
        except Exception as exc:  # noqa: BLE001 - surface every failure in the UI
            self.failed.emit(str(exc))
        finally:
            self._running = False

    def _wait_for_converter(self, is_busy):
        """Let the app's own OBJ converter finish first: it writes into the
        folder, so copying mid-write could catch a half-written .obj."""
        if is_busy is None or not is_busy():
            return
        self.log_line.emit(
            "Waiting for the OBJ converter to finish before renaming ...",
            "info")
        deadline = time.monotonic() + _CONVERTER_WAIT
        while is_busy() and time.monotonic() < deadline:
            time.sleep(_POLL)

    def _remove_original(self, folder: Path) -> bool:
        """Delete the locked original, retrying while the lock clears.
        Returns True when it is gone."""
        deadline = time.monotonic() + _DELETE_RETRY
        while True:
            try:
                shutil.rmtree(folder, onexc=_clear_readonly_and_retry)
            except FileNotFoundError:
                return True
            except OSError:
                if time.monotonic() >= deadline:
                    return False
                time.sleep(_POLL)
            else:
                self.log_line.emit(
                    f"Removed the original folder {folder.name}.", "info")
                return True


def _clear_readonly_and_retry(func, path, _exc):
    """rmtree error hook: clear a read-only bit and retry once."""
    os.chmod(path, stat.S_IWRITE)
    func(path)
