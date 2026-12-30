@echo off
setlocal
set "ENV_NAME=%~1"
if not defined ENV_NAME set "ENV_NAME=kandinsky3d"
call conda env create --name "%ENV_NAME%" --file "%~dp0environment-windows.yml" || exit /b 1
call conda activate "%ENV_NAME%" || exit /b 1
set "FLEX_GEMM_AUTOTUNE_CACHE_PATH=%CONDA_PREFIX%\.flex_gemm\autotune_cache.json"
call conda env config vars set "FLEX_GEMM_AUTOTUNE_CACHE_PATH=%FLEX_GEMM_AUTOTUNE_CACHE_PATH%" || exit /b 1
python "%~dp0build_extensions.py" || exit /b 1
python "%~dp0benchmark_attention.py" --save || exit /b 1
echo Ready: conda activate %ENV_NAME%
