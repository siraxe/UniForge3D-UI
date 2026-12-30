"""Background worker controllers: generation, Hi3D, LATO.2, CelloCut,
RMBG, GLB->OBJ conversion."""
from __future__ import annotations

import json
import subprocess
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal

from paths import (
    ROOT,
    WORKER,
    RMBG_WORKER,
    HI3D_WORKER,
    DIRECT3D_WORKER,
    CELLO_WORKER,
    LATO2_WORKER,
    ULTRATEX_WORKER,
    KANDINSKY_WORKER,
    MODEL_DIR,
)

# ---------------------------------------------------------------------------
# Generation worker plumbing (JSON on stdio, one object per line)
# ---------------------------------------------------------------------------
class _WorkerReader(QThread):
    log_line = Signal(str, str)          # msg, level
    job_done = Signal(str, object, object)  # output path, seed, extra payload
    job_failed = Signal(str)             # error message
    worker_dead = Signal(int)            # nonzero exit code
    reader_finished = Signal(int)        # exit code, always emitted

    def __init__(self, proc: subprocess.Popen, parent=None):
        super().__init__(parent)
        self._proc = proc

    def run(self):
        proc = self._proc
        try:
            for line in proc.stdout:
                line = line.strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    self.log_line.emit(line, "info")
                    continue
                kind = msg.get("type")
                if kind == "log":
                    self.log_line.emit(str(msg.get("msg", "")),
                                       str(msg.get("level", "info")))
                elif kind == "done":
                    # "scale_back" is produced by the stage2 job; other jobs
                    # leave it absent, so the payload is simply None.
                    extra = (msg.get("scale_back")
                             if "scale_back" in msg else msg.get("stats"))
                    self.job_done.emit(str(msg.get("output", "")),
                                       msg.get("seed"),
                                       extra)
                elif kind == "error":
                    self.job_failed.emit(str(msg.get("msg", "")))
                elif kind == "ready":
                    self.log_line.emit("Worker ready.", "ok")
        finally:
            code = proc.wait()
            if code not in (0, None):
                self.worker_dead.emit(code)
            self.reader_finished.emit(code if code is not None else 0)


class WorkerController(QObject):
    log_line = Signal(str, str)
    state_changed = Signal(bool)          # True while generating
    generation_done = Signal(str, object, object)  # output path, seed, extra
    generation_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._reader: _WorkerReader | None = None
        self._generating = False
        self.low_vram = True
        # Memory mode the live worker was started with. The worker loads the
        # pipeline once, so changing the checkbox has to restart it.
        self._spawned_low_vram: bool | None = None

    @property
    def generating(self) -> bool:
        return self._generating

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def set_low_vram(self, enabled: bool) -> None:
        self.low_vram = bool(enabled)

    def _spawn(self):
        if self._proc and self._proc.poll() is None:
            if self._spawned_low_vram == self.low_vram:
                return
            # Idle worker from the other memory mode: reload before this job.
            self.stop()
        args = [sys.executable, str(WORKER), "--model-dir", str(MODEL_DIR),
                "--low-vram" if self.low_vram else "--no-low-vram"]
        self._spawned_low_vram = self.low_vram
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=str(ROOT),
        )
        self._reader = _WorkerReader(self._proc, self)
        self._reader.log_line.connect(self.log_line)
        self._reader.job_done.connect(self._on_done)
        self._reader.job_failed.connect(self._on_failed)
        self._reader.worker_dead.connect(self._on_dead)
        self._reader.start()

    def _send(self, cmd: dict):
        self._spawn()
        self._proc.stdin.write(json.dumps(cmd) + "\n")
        self._proc.stdin.flush()
        self._generating = True
        self.state_changed.emit(True)

    def start_run(self, images, output: Path, *, seed, grid_size: int,
                  texture_size: int, steps: int, texture: bool,
                  shape_state: Path | None = None,
                  stop_at_stage1: bool = False):
        cmd = {
            "cmd": "generate",
            "images": [str(p) for p in images],
            "output": str(output),
            "seed": seed,
            "overwrite": True,
            "grid_size": grid_size,
            "texture_size": texture_size,
            "steps": steps,
            "texture": texture,
            "stop_at_stage1": stop_at_stage1,
        }
        if shape_state is not None:
            cmd["shape_state"] = str(shape_state)
        self._send(cmd)

    def start_stage2(self, images, output: Path, shape_source: Path, *,
                     seed, grid_size: int, texture_size: int, steps: int,
                     texture: bool = False, shape_state: Path | None = None):
        # shape_source is the .shape512.pt checkpoint when present, or any
        # displayed mesh (GLB/OBJ/STL/PLY) to upscale.
        cmd = {
            "cmd": "stage2",
            "images": [str(p) for p in images],
            "output": str(output),
            "shape512_state": str(shape_source),
            "seed": seed,
            "overwrite": True,
            "grid_size": grid_size,
            "texture_size": texture_size,
            "steps": steps,
            "texture": texture,
        }
        if shape_state is not None:
            cmd["shape_state"] = str(shape_state)
        self._send(cmd)

    def start_texture(self, images, output: Path, state: Path, *,
                      seed, texture_size: int, steps: int):
        self._send({
            "cmd": "texture",
            "images": [str(p) for p in images],
            "output": str(output),
            "state": str(state),
            "seed": seed,
            "overwrite": True,
            "texture_size": texture_size,
            "steps": steps,
        })

    def stop(self):
        """Hard-kill the worker; a stopped run leaves no partial output."""
        if not self._proc:
            return
        proc, self._proc = self._proc, None
        if self._reader:
            self._reader.job_done.disconnect(self._on_done)
            self._reader.job_failed.disconnect(self._on_failed)
            self._reader.worker_dead.disconnect(self._on_dead)
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._generating = False
        self._spawned_low_vram = None
        self.state_changed.emit(False)

    def _reap_reader(self):
        """Let the stdout reader finish so no QThread outlives its parent."""
        if self._reader is None:
            return
        if not self._reader.wait(3000):
            self._reader.terminate()
            self._reader.wait(1000)
        self._reader = None

    def _on_done(self, output: str, seed=None, extra=None):
        self._generating = False
        self.state_changed.emit(False)
        self.generation_done.emit(output, seed, extra)

    def _on_failed(self, msg: str):
        self._generating = False
        self.state_changed.emit(False)
        self.generation_failed.emit(msg)

    def _on_dead(self, code: int):
        self._proc = None
        self._spawned_low_vram = None
        if self._generating:
            self._generating = False
            self.state_changed.emit(False)
            self.generation_failed.emit(
                f"Worker exited unexpectedly (code {code}).")
        self.log_line.emit(f"Worker process exited (code {code}).", "warn")

    def shutdown(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        self._reap_reader()


# ---------------------------------------------------------------------------
# Hi3D v1.0 refinement worker plumbing (one-shot process per refine)
# ---------------------------------------------------------------------------
class Hi3DController(QObject):
    log_line = Signal(str, str)
    state_changed = Signal(bool)         # True while refining
    refine_done = Signal(str, object, object)    # output path, seed, extras
    refine_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._reader: _WorkerReader | None = None
        self._refining = False
        self.low_vram = True

    @property
    def refining(self) -> bool:
        return self._refining

    def set_low_vram(self, enabled: bool) -> None:
        self.low_vram = bool(enabled)

    def start(self, image: Path, coarse_mesh: Path, output: Path, *,
              resolution: int = 1536, seed=None, start_structure=None,
              steps: int | None = None, budget_percent: int = 100,
              low_vram: bool | None = None):
        if self._refining:
            return
        # A finished one-shot worker may still be shutting down; reap it
        # before spawning the next refinement.
        if self._proc is not None and self._proc.poll() is None:
            self.stop()
        use_low_vram = self.low_vram if low_vram is None else low_vram
        args = [sys.executable, str(HI3D_WORKER),
                "--model-dir", str(MODEL_DIR),
                "--low-vram" if use_low_vram else "--no-low-vram"]
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=str(ROOT),
        )
        self._reader = _WorkerReader(self._proc, self)
        self._reader.log_line.connect(self.log_line)
        self._reader.job_done.connect(self._on_done)
        self._reader.job_failed.connect(self._on_failed)
        self._reader.worker_dead.connect(self._on_dead)
        self._reader.reader_finished.connect(self._on_reader_finished)
        self._reader.start()
        # The worker only reads stdin after its ~11 GB model load, so this
        # small command simply waits in the pipe buffer.
        cmd = {
            "cmd": "refine",
            "image": str(image),
            "coarse_mesh": str(coarse_mesh),
            "output": str(output),
            "resolution": int(resolution),
            "seed": seed,
        }
        if start_structure is not None:
            cmd["start_structure"] = int(start_structure)
        if steps is not None and int(steps) > 0:
            cmd["steps"] = int(steps)
        if int(budget_percent) != 100:
            cmd["budget_percent"] = int(budget_percent)
        self._proc.stdin.write(json.dumps(cmd) + "\n")
        self._proc.stdin.flush()
        self._refining = True
        self.state_changed.emit(True)

    def stop(self):
        """Hard-kill the worker; a stopped refine leaves no partial output."""
        if self._proc is None and self._reader is None:
            return
        proc, self._proc = self._proc, None
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._refining = False
        self.state_changed.emit(False)

    def _reap_reader(self):
        """Let the stdout reader finish so no QThread outlives its parent."""
        if self._reader is None:
            return
        if not self._reader.wait(3000):
            self._reader.terminate()
            self._reader.wait(1000)
        self._reader = None

    def _on_done(self, output: str, seed=None, extra=None):
        self._refining = False
        self.state_changed.emit(False)
        # ``extra`` carries the worker's scale_back payload (Hi3D output is
        # unit-radius); forward it so the UI can restore the source size.
        self.refine_done.emit(output, seed, extra)

    def _on_failed(self, msg: str):
        self._refining = False
        self.state_changed.emit(False)
        self.refine_failed.emit(msg)

    def _on_dead(self, code: int):
        if self._refining:
            self._refining = False
            self.state_changed.emit(False)
            self.refine_failed.emit(
                f"Hi3D worker exited unexpectedly (code {code}).")
        self.log_line.emit(f"Hi3D worker process exited (code {code}).",
                           "warn")

    def _on_reader_finished(self, code: int):
        # Ignore a late signal from a worker that a newer run replaced.
        if self.sender() is not self._reader:
            return
        self._reap_reader()
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def shutdown(self):
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._refining = False


# ---------------------------------------------------------------------------
# Direct3D-V3 refinement worker plumbing (one-shot process per refine)
# ---------------------------------------------------------------------------
class Direct3DController(QObject):
    log_line = Signal(str, str)
    state_changed = Signal(bool)          # True while refining
    d3d_done = Signal(str, object, object)   # output path, seed, extras
    d3d_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._reader: _WorkerReader | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self, image: Path, coarse_mesh: Path, output: Path, *,
              resolution: int = 1024, seed=None, steps: int = 15,
              cfg: float = 4.0, max_tokens: int = 180_000, views=None,
              share_uncond: bool = False, use_int8: bool = False):
        if self._running:
            return
        # A finished one-shot worker may still be shutting down; reap it
        # before spawning the next refinement.
        if self._proc is not None and self._proc.poll() is None:
            self.stop()
        self._proc = subprocess.Popen(
            [sys.executable, str(DIRECT3D_WORKER),
             "--model-dir", str(MODEL_DIR)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=str(ROOT),
        )
        self._reader = _WorkerReader(self._proc, self)
        self._reader.log_line.connect(self.log_line)
        self._reader.job_done.connect(self._on_done)
        self._reader.job_failed.connect(self._on_failed)
        self._reader.worker_dead.connect(self._on_dead)
        self._reader.reader_finished.connect(self._on_reader_finished)
        self._reader.start()
        # The worker reads its command before loading weights, so this small
        # JSON line simply waits in the pipe buffer.
        cmd = {
            "cmd": "refine",
            "image": str(image),
            "coarse_mesh": str(coarse_mesh),
            "output": str(output),
            "resolution": int(resolution),
            "steps": int(steps),
            "cfg": float(cfg),
            "max_tokens": int(max_tokens),
            "seed": seed,
        }
        if views:
            # (view name, image path[, mirror flag]); the front view is
            # ``image``. A mirror flag flips the image horizontally in RAM
            # (the "dupl side" option for a missing opposite side view).
            entries = []
            for view in views:
                name, path = view[0], view[1]
                entry = {"name": str(name), "image": str(path)}
                if len(view) > 2 and view[2]:
                    entry["mirror"] = True
                entries.append(entry)
            cmd["views"] = entries
            cmd["share_uncond"] = bool(share_uncond)
        if use_int8:
            cmd["use_int8"] = True
        self._proc.stdin.write(json.dumps(cmd) + "\n")
        self._proc.stdin.flush()
        self._running = True
        self.state_changed.emit(True)

    def stop(self):
        """Hard-kill the worker; a stopped refine leaves no partial output."""
        if self._proc is None and self._reader is None:
            return
        proc, self._proc = self._proc, None
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._running = False
        self.state_changed.emit(False)

    def _reap_reader(self):
        """Let the stdout reader finish so no QThread outlives its parent."""
        if self._reader is None:
            return
        if not self._reader.wait(3000):
            self._reader.terminate()
            self._reader.wait(1000)
        self._reader = None

    def _on_done(self, output: str, seed=None, extra=None):
        self._running = False
        self.state_changed.emit(False)
        # ``extra`` carries the worker's scale_back payload (Direct3D-V3
        # normalizes each stage); forward it so the UI can restore the size.
        self.d3d_done.emit(output, seed, extra)

    def _on_failed(self, msg: str):
        self._running = False
        self.state_changed.emit(False)
        self.d3d_failed.emit(msg)

    def _on_dead(self, code: int):
        if self._running:
            self._running = False
            self.state_changed.emit(False)
            self.d3d_failed.emit(
                f"Direct3D-V3 worker exited unexpectedly (code {code}).")
        self.log_line.emit(
            f"Direct3D-V3 worker process exited (code {code}).", "warn")

    def _on_reader_finished(self, code: int):
        # Ignore a late signal from a worker that a newer run replaced.
        if self.sender() is not self._reader:
            return
        self._reap_reader()
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def shutdown(self):
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._running = False


# ---------------------------------------------------------------------------
# LATO.2 mesh-generation worker plumbing (one-shot process per run)
# ---------------------------------------------------------------------------
class Lato2Controller(QObject):
    log_line = Signal(str, str)
    state_changed = Signal(bool)         # True while generating
    lato2_done = Signal(str, object)     # output path, seed used
    lato2_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._reader: _WorkerReader | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self, mesh: Path, output: Path, *, vert_num: int = 2000,
              seed=None, vflow_steps: int = 24, tflow_steps: int = 50,
              cfg_strength: float = 3.0, fill_quad_rings: bool = False,
              drop_tiny_patches: bool = True,
              shape512_state: Path | None = None):
        if self._running:
            return
        # A finished one-shot worker may still be shutting down; reap it
        # before spawning the next run.
        if self._proc is not None and self._proc.poll() is None:
            self.stop()
        self._proc = subprocess.Popen(
            [sys.executable, str(LATO2_WORKER),
             "--model-dir", str(MODEL_DIR)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=str(ROOT),
        )
        self._reader = _WorkerReader(self._proc, self)
        self._reader.log_line.connect(self.log_line)
        self._reader.job_done.connect(self._on_done)
        self._reader.job_failed.connect(self._on_failed)
        self._reader.worker_dead.connect(self._on_dead)
        self._reader.reader_finished.connect(self._on_reader_finished)
        self._reader.start()
        # The worker only reads stdin after its ~5 GB model load, so this
        # small command simply waits in the pipe buffer.
        cmd = {
            "cmd": "generate",
            "mesh": str(mesh),
            "output": str(output),
            "vert_num": int(vert_num),
            "vflow_steps": int(vflow_steps),
            "tflow_steps": int(tflow_steps),
            "cfg_strength": float(cfg_strength),
            "fill_quad_rings": bool(fill_quad_rings),
            "drop_tiny_patches": bool(drop_tiny_patches),
            "seed": seed,
        }
        if shape512_state is not None:
            cmd["shape512_state"] = str(shape512_state)
        self._proc.stdin.write(json.dumps(cmd) + "\n")
        self._proc.stdin.flush()
        self._running = True
        self.state_changed.emit(True)

    def stop(self):
        """Hard-kill the worker; a stopped run leaves no partial output."""
        if self._proc is None and self._reader is None:
            return
        proc, self._proc = self._proc, None
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._running = False
        self.state_changed.emit(False)

    def _reap_reader(self):
        """Let the stdout reader finish so no QThread outlives its parent."""
        if self._reader is None:
            return
        if not self._reader.wait(3000):
            self._reader.terminate()
            self._reader.wait(1000)
        self._reader = None

    def _on_done(self, output: str, seed=None, extra=None):
        self._running = False
        self.state_changed.emit(False)
        self.lato2_done.emit(output, seed)

    def _on_failed(self, msg: str):
        self._running = False
        self.state_changed.emit(False)
        self.lato2_failed.emit(msg)

    def _on_dead(self, code: int):
        if self._running:
            self._running = False
            self.state_changed.emit(False)
            self.lato2_failed.emit(
                f"LATO.2 worker exited unexpectedly (code {code}).")
        self.log_line.emit(f"LATO.2 worker process exited (code {code}).",
                           "warn")

    def _on_reader_finished(self, code: int):
        # Ignore a late signal from a worker that a newer run replaced.
        if self.sender() is not self._reader:
            return
        self._reap_reader()
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def shutdown(self):
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._running = False


# ---------------------------------------------------------------------------
# CelloCut watertight-remeshing worker plumbing (one-shot process per run)
# ---------------------------------------------------------------------------
class CelloCutController(QObject):
    log_line = Signal(str, str)
    state_changed = Signal(bool)         # True while repairing
    cut_done = Signal(str, object)       # output path, seed (unused)
    cut_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._reader: _WorkerReader | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def start(self, mesh: Path, output: Path, *, shape512_state: Path | None = None,
              voxel_res: int = 512, decimate_ratio: float = 0.95,
              lambda_fill: int = 20):
        if self._running:
            return
        # A finished one-shot worker may still be shutting down; reap it
        # before spawning the next run.
        if self._proc is not None and self._proc.poll() is None:
            self.stop()
        self._proc = subprocess.Popen(
            [sys.executable, str(CELLO_WORKER)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=str(ROOT),
        )
        self._reader = _WorkerReader(self._proc, self)
        self._reader.log_line.connect(self.log_line)
        self._reader.job_done.connect(self._on_done)
        self._reader.job_failed.connect(self._on_failed)
        self._reader.worker_dead.connect(self._on_dead)
        self._reader.reader_finished.connect(self._on_reader_finished)
        self._reader.start()
        # The worker only reads stdin after its module imports, so this
        # small command simply waits in the pipe buffer.
        cmd = {
            "cmd": "watertight",
            "mesh": str(mesh),
            "output": str(output),
            "voxel_res": int(voxel_res),
            "decimate_ratio": float(decimate_ratio),
            "lambda_fill": int(lambda_fill),
        }
        if shape512_state is not None:
            cmd["shape512_state"] = str(shape512_state)
        self._proc.stdin.write(json.dumps(cmd) + "\n")
        self._proc.stdin.flush()
        self._running = True
        self.state_changed.emit(True)

    def stop(self):
        """Hard-kill the worker; a stopped run leaves no partial output."""
        if self._proc is None and self._reader is None:
            return
        proc, self._proc = self._proc, None
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._running = False
        self.state_changed.emit(False)

    def _reap_reader(self):
        """Let the stdout reader finish so no QThread outlives its parent."""
        if self._reader is None:
            return
        if not self._reader.wait(3000):
            self._reader.terminate()
            self._reader.wait(1000)
        self._reader = None

    def _on_done(self, output: str, seed=None, extra=None):
        self._running = False
        self.state_changed.emit(False)
        self.cut_done.emit(output, seed)

    def _on_failed(self, msg: str):
        self._running = False
        self.state_changed.emit(False)
        self.cut_failed.emit(msg)

    def _on_dead(self, code: int):
        if self._running:
            self._running = False
            self.state_changed.emit(False)
            self.cut_failed.emit(
                f"CelloCut worker exited unexpectedly (code {code}).")
        self.log_line.emit(
            f"CelloCut worker process exited (code {code}).", "warn")

    def _on_reader_finished(self, code: int):
        # Ignore a late signal from a worker that a newer run replaced.
        if self.sender() is not self._reader:
            return
        self._reap_reader()
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def shutdown(self):
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._running = False


# ---------------------------------------------------------------------------
# Background-removal (RMBG-2.0 / BiRefNet) worker plumbing
# ---------------------------------------------------------------------------
class _RmbgReader(QThread):
    log_line = Signal(str)
    cutout_ready = Signal(str, str)      # source path, processed path
    finished = Signal(int)               # process return code

    def __init__(self, proc: subprocess.Popen, parent=None):
        super().__init__(parent)
        self._proc = proc

    def run(self):
        proc = self._proc
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                continue
            kind = msg.get("type")
            if kind == "image":
                self.cutout_ready.emit(str(msg.get("source", "")),
                                       str(msg.get("processed", "")))
            elif kind in ("log", "error"):
                self.log_line.emit(str(msg.get("msg", "")))
        code = proc.wait()
        self.finished.emit(code if code is not None else 0)


class RmbgController(QObject):
    log_line = Signal(str)
    cutout_ready = Signal(str, str)
    state_changed = Signal(bool)         # True while running
    finished = Signal(int)

    def __init__(self, out_dir: Path, parent=None):
        super().__init__(parent)
        self._out_dir = Path(out_dir)
        self._proc: subprocess.Popen | None = None
        self._reader: _RmbgReader | None = None

    @property
    def running(self) -> bool:
        return self._reader is not None and self._reader.isRunning()

    def start(self, images, model: str = "rmbg"):
        if self.running:
            return
        self._out_dir.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, str(RMBG_WORKER),
               "--out-dir", str(self._out_dir),
               "--model", str(model)]
        cmd += ["--images"] + [str(p) for p in images]
        self._proc = subprocess.Popen(
            cmd, cwd=str(ROOT), stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
        self._reader = _RmbgReader(self._proc, self)
        self._reader.log_line.connect(self.log_line)
        self._reader.cutout_ready.connect(self.cutout_ready)
        self._reader.finished.connect(self._on_finished)
        self._reader.start()
        self.state_changed.emit(True)

    def _on_finished(self, code: int):
        self._reader = None
        self._proc = None
        self.state_changed.emit(False)
        self.finished.emit(code)

    def shutdown(self):
        if self._proc and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None
        if self._reader is not None:
            if not self._reader.wait(3000):
                self._reader.terminate()
                self._reader.wait(1000)
            self._reader = None


# ---------------------------------------------------------------------------
# GLB -> OBJ conversion (runs in a plain thread; trimesh imported lazily)
# ---------------------------------------------------------------------------
class ObjConverter(QObject):
    log_line = Signal(str, str)          # msg, level

    def __init__(self, parent=None):
        super().__init__(parent)
        self._busy = False

    @property
    def busy(self) -> bool:
        return self._busy

    def convert(self, glb: Path):
        if self._busy:
            return
        self._busy = True
        threading.Thread(target=self._job, args=(Path(glb),),
                         daemon=True).start()

    def _job(self, glb: Path):
        try:
            import numpy as np
            import trimesh

            from utils.mesh import welded_smooth_normals

            stem = glb.stem
            obj = glb.with_suffix(".obj")
            # The OBJ is a published copy next to the GLB (it is never used
            # by the pipeline); skip the work when it is already up to date.
            if (obj.is_file() and obj.stat().st_mtime >= glb.stat().st_mtime):
                self.log_line.emit(
                    f"OBJ copy of {glb.name} is up to date "
                    f"({obj.name}); conversion skipped.", "info")
                return
            self.log_line.emit(
                f"Publishing OBJ copy of {glb.name} ({stem}.obj) ...", "info")
            before = {p.name for p in glb.parent.iterdir()}
            loaded = trimesh.load(str(glb))
            geometries = (loaded.geometry.values()
                          if hasattr(loaded, "geometry") else [loaded])
            geometries = list(geometries)
            for geom in geometries:
                material = getattr(getattr(geom, "visual", None),
                                   "material", None)
                if material is not None and hasattr(material, "name"):
                    # trimesh derives the exported texture file name from the
                    # material name; match it to the OBJ stem.
                    material.name = stem
            if len(geometries) == 1 and isinstance(
                    geometries[0], trimesh.Trimesh):
                # Export the Trimesh directly. Going through the Scene
                # export path dumps (copies) every geometry, and Trimesh
                # .copy() drops the normals cache -- trimesh then recomputed
                # normals on the seam-split topology, so every UV shell
                # shaded independently and the model looked like it was
                # made from chunks. Keep the file's stored (welded)
                # normals; when the GLB has none, compute Maya-style welded
                # ones so UV seams never show as shading breaks.
                mesh = geometries[0]
                if "vertex_normals" not in mesh._cache.cache:
                    mesh.vertex_normals = welded_smooth_normals(
                        np.asarray(mesh.vertices), np.asarray(mesh.faces))
                loaded = mesh
            loaded.export(str(glb.with_suffix(".obj")),
                          include_texture=True, mtl_name=f"{stem}.mtl",
                          include_normals=True)
            sidecars = sorted(p.name for p in glb.parent.iterdir()
                              if p.name not in before
                              and p.suffix.lower() != ".obj")
            self.log_line.emit(
                f"Saved {stem}.obj"
                + (f" (+ {', '.join(sidecars)})" if sidecars
                   else " (mesh only, no texture)"), "ok")
        except Exception as ex:
            self.log_line.emit(f"OBJ conversion failed: {ex}", "error")
        finally:
            self._busy = False


class UltraTexController(QObject):
    """One-shot UltraTex texturing worker (FLUX.2 Klein 9B int8-convrot)."""

    log_line = Signal(str, str)
    state_changed = Signal(bool)         # True while texturing
    utex_done = Signal(str, object, object)   # textured glb, seed, stats
    utex_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._reader: _WorkerReader | None = None
        self._running = False

    @property
    def running(self) -> bool:
        return self._running

    def _spawn_send(self, cmd: dict):
        """Spawn the one-shot worker and queue *cmd* on its stdin."""
        if self._running:
            return
        # A finished one-shot worker may still be shutting down; reap it
        # before spawning the next run.
        if self._proc is not None and self._proc.poll() is None:
            self.stop()
        self._proc = subprocess.Popen(
            [sys.executable, str(ULTRATEX_WORKER),
             "--model-dir", str(MODEL_DIR)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=str(ROOT),
        )
        self._reader = _WorkerReader(self._proc, self)
        self._reader.log_line.connect(self.log_line)
        self._reader.job_done.connect(self._on_done)
        self._reader.job_failed.connect(self._on_failed)
        self._reader.worker_dead.connect(self._on_dead)
        self._reader.reader_finished.connect(self._on_reader_finished)
        self._reader.start()
        self._proc.stdin.write(json.dumps(cmd) + '\n')
        self._proc.stdin.flush()
        self._running = True
        self.state_changed.emit(True)

    def start(self, mesh: Path, reference: Path, *, mask=None,
              seed=None, steps: int = 8, render_size: int = 2048,
              bake_size: int = 4096, use_pbr: bool = True,
              use_refine: bool = True, use_second_rig: bool = True,
              use_distill_lora: bool = True, render_mesh: Path | None = None,
              ws_normal_map: Path | None = None,
              reference_views: dict | None = None):
        cmd = {
            "cmd": "texture",
            "mesh": str(mesh),
            "reference": str(reference),
            "seed": seed,
            "steps": int(steps),
            "render_size": int(render_size),
            "bake_size": int(bake_size),
            "use_pbr": bool(use_pbr),
            "use_refine": bool(use_refine),
            "use_second_rig": bool(use_second_rig),
            "use_distill_lora": bool(use_distill_lora),
        }
        if mask is not None:
            cmd["mask"] = str(mask)
        if render_mesh is not None:
            cmd["render_mesh"] = str(render_mesh)
        if ws_normal_map is not None:
            cmd["ws_normal_map"] = str(ws_normal_map)
        if reference_views:
            cmd["reference_views"] = {view: str(path) for view, path
                                      in reference_views.items()}
        self._spawn_send(cmd)

    def bake_ws(self, mesh: Path, donor: Path, *, resolution: int = 4096):
        """World-space normal bake: the displayed mesh is the low-poly
        target, the circle-marked mesh is the high-poly source. Uses only
        the comfy-core mesh tools (no FLUX model load)."""
        self._spawn_send({
            "cmd": "bake_ws_normal",
            "mesh": str(mesh),
            "donor": str(donor),
            "resolution": int(resolution),
        })

    def stop(self):
        """Hard-kill the worker; a stopped run leaves partial atlases on
        disk (the engine writes them as it goes) but no edited state."""
        if self._proc is None and self._reader is None:
            return
        proc, self._proc = self._proc, None
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._running = False
        self.state_changed.emit(False)

    def shutdown(self):
        self.stop()

    def _reap_reader(self):
        """Let the stdout reader finish so no QThread outlives its parent."""
        if self._reader is None:
            return
        if not self._reader.wait(3000):
            self._reader.terminate()
            self._reader.wait(1000)
        self._reader = None

    def _on_done(self, output: str, seed=None, stats=None):
        self._running = False
        self.state_changed.emit(False)
        self.utex_done.emit(output, seed, stats)

    def _on_failed(self, msg: str):
        self._running = False
        self.state_changed.emit(False)
        self.utex_failed.emit(msg)

    def _on_dead(self, code: int):
        if self._running:
            self._running = False
            self.state_changed.emit(False)
            self.utex_failed.emit(
                f"UltraTex worker exited unexpectedly (code {code}).")
        self.log_line.emit(f"UltraTex worker process exited (code {code}).",
                           "warn")

    def _on_reader_finished(self, code: int):
        # Ignore a late signal from a worker that a newer run replaced.
        if self._proc is None and self._reader is not None:
            self._reader = None


# ---------------------------------------------------------------------------
# Kandinsky3D geometry worker plumbing (one-shot process per generation)
# ---------------------------------------------------------------------------
class KandinskyController(QObject):
    log_line = Signal(str, str)
    state_changed = Signal(bool)          # True while generating
    kandinsky_done = Signal(str, object, object)  # output path, seed, stats
    kandinsky_failed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._proc: subprocess.Popen | None = None
        self._reader: _WorkerReader | None = None
        self._running = False
        self.low_vram = True
        self.mode = "generate"   # coarse | detail | extract | generate

    @property
    def running(self) -> bool:
        return self._running

    def set_low_vram(self, enabled: bool) -> None:
        self.low_vram = bool(enabled)

    def start(self, image: Path | None, output: Path, *, seed=None,
              steps: int = 0, coarse_steps: int = 0,
              guidance_scale: float = 0.0, max_faces: int = 0,
              low_vram: bool | None = None, mode: str = "generate",
              coarse_state: Path | None = None,
              coarse_mesh: Path | None = None,
              detail_state: Path | None = None,
              mesh: Path | None = None,
              dec_faces: int | None = None):
        if self._running:
            return
        # A finished one-shot worker may still be shutting down; reap it
        # before spawning the next generation.
        if self._proc is not None and self._proc.poll() is None:
            self.stop()
        self.mode = str(mode)
        use_low_vram = self.low_vram if low_vram is None else low_vram
        args = [sys.executable, str(KANDINSKY_WORKER),
                "--model-dir", str(MODEL_DIR),
                "--low-vram" if use_low_vram else "--no-low-vram"]
        self._proc = subprocess.Popen(
            args,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            text=True, encoding="utf-8", bufsize=1, cwd=str(ROOT),
        )
        self._reader = _WorkerReader(self._proc, self)
        self._reader.log_line.connect(self.log_line)
        self._reader.job_done.connect(self._on_done)
        self._reader.job_failed.connect(self._on_failed)
        self._reader.worker_dead.connect(self._on_dead)
        self._reader.reader_finished.connect(self._on_reader_finished)
        self._reader.start()
        # The worker only reads stdin after its ~14 GB model load, so this
        # small command simply waits in the pipe buffer.
        cmd = {
            "cmd": str(mode),
            "output": str(output),
            "seed": seed,
            "steps": int(steps),
            "coarse_steps": int(coarse_steps),
            "guidance_scale": float(guidance_scale),
            "max_faces": int(max_faces),
        }
        if image is not None:
            cmd["image"] = str(image)
        if coarse_state is not None:
            cmd["coarse_state"] = str(coarse_state)
        if coarse_mesh is not None:
            cmd["coarse_mesh"] = str(coarse_mesh)
        if detail_state is not None:
            cmd["detail_state"] = str(detail_state)
        if mesh is not None:
            cmd["mesh"] = str(mesh)
        if dec_faces is not None:
            cmd["dec_faces"] = int(dec_faces)
        self._proc.stdin.write(json.dumps(cmd) + "\n")
        self._proc.stdin.flush()
        self._running = True
        self.state_changed.emit(True)

    def stop(self):
        """Hard-kill the worker; a stopped run leaves no partial output."""
        if self._proc is None and self._reader is None:
            return
        proc, self._proc = self._proc, None
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
        self._reap_reader()
        self._running = False
        self.state_changed.emit(False)

    def _reap_reader(self):
        """Let the stdout reader finish so no QThread outlives its parent."""
        if self._reader is None:
            return
        if not self._reader.wait(3000):
            self._reader.terminate()
            self._reader.wait(1000)
        self._reader = None

    def _on_done(self, output: str, seed=None, stats=None):
        self._running = False
        self.state_changed.emit(False)
        self.kandinsky_done.emit(output, seed, stats)

    def _on_failed(self, msg: str):
        self._running = False
        self.state_changed.emit(False)
        self.kandinsky_failed.emit(msg)

    def _on_dead(self, code: int):
        if self._running:
            self._running = False
            self.state_changed.emit(False)
            self.kandinsky_failed.emit(
                f"Kandinsky3D worker exited unexpectedly (code {code}).")
        self.log_line.emit(
            f"Kandinsky3D worker process exited (code {code}).", "warn")

    def _on_reader_finished(self, code: int):
        # Ignore a late signal from a worker that a newer run replaced.
        if self.sender() is not self._reader:
            return
        self._reap_reader()
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()

    def shutdown(self):
        if self._reader is not None:
            for signal, slot in (
                (self._reader.job_done, self._on_done),
                (self._reader.job_failed, self._on_failed),
                (self._reader.worker_dead, self._on_dead),
                (self._reader.reader_finished, self._on_reader_finished),
            ):
                try:
                    signal.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
        proc, self._proc = self._proc, None
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
