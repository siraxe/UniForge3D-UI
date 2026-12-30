#!/usr/bin/env bash
# Creates a NEW environment; never updates a pre-existing one implicitly.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_NAME="${1:-kandinsky3d}"
CONDA_BIN="${CONDA_EXE:-$(command -v conda)}"
if [[ "$(uname -s)" != Linux || "$(uname -m)" != x86_64 ]]; then
    echo 'Only Linux x86_64 is supported.' >&2
    exit 1
fi
CONDA_CHANNEL_PRIORITY=strict "$CONDA_BIN" env create --name "$ENV_NAME" --file "$ROOT/environment.yml"
PREFIX_PATH="$("$CONDA_BIN" run --name "$ENV_NAME" python -c 'import sys; print(sys.prefix)')"

# Conda saves/restores these on activate/deactivate, including in bash and zsh.
# No reference to a different environment or /usr/local/cuda is retained.
"$CONDA_BIN" env config vars set --prefix "$PREFIX_PATH" \
    "CUDA_HOME=$PREFIX_PATH" \
    "CUDA_PATH=$PREFIX_PATH" \
    "CUDACXX=$PREFIX_PATH/bin/nvcc" \
    "PYTORCH_NVCC=$PREFIX_PATH/bin/nvcc" \
    "CPATH=$PREFIX_PATH/targets/x86_64-linux/include" \
    "LIBRARY_PATH=$PREFIX_PATH/targets/x86_64-linux/lib:$PREFIX_PATH/lib" \
    "FLASH_ATTENTION_HOME=$PREFIX_PATH/var/cache/flashattention" \
    "FLEX_GEMM_AUTOTUNE_CACHE_PATH=$PREFIX_PATH/.flex_gemm/autotune_cache.json" \
    "TORCH_EXTENSIONS_DIR=$PREFIX_PATH/var/cache/torch_extensions" \
    "TORCHINDUCTOR_CACHE_DIR=$PREFIX_PATH/var/cache/torchinductor"
"$CONDA_BIN" run --no-capture-output --name "$ENV_NAME" \
    bash "$ROOT/build_extensions.sh"
"$CONDA_BIN" run --no-capture-output --name "$ENV_NAME" \
    python "$ROOT/benchmark_attention.py" --save
printf '\nReady: conda activate %s\n' "$ENV_NAME"
