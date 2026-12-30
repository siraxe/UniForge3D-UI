#!/usr/bin/env python3
"""Minimal subprocess entry point for terminable xatlas parametrization."""
from pathlib import Path
import sys

import numpy as np
import xatlas


def main(input_path: str, output_path: str) -> None:
    with np.load(Path(input_path), allow_pickle=False) as source:
        vertices = np.asarray(source["vertices"], np.float64)
        faces = np.asarray(source["faces"], np.int64)
    vmapping, indices, uv = xatlas.parametrize(vertices, faces)
    np.savez(Path(output_path),
             vmapping=np.asarray(vmapping, np.int64),
             faces=np.asarray(indices, np.int64),
             uv=np.asarray(uv, np.float32))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("usage: uv_xatlas_worker.py INPUT.npz OUTPUT.npz")
    main(sys.argv[1], sys.argv[2])
