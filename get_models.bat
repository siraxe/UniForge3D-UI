@echo off
setlocal EnableExtensions
cd /d "%~dp0"

rem Download every model file needed by UniForge3D, Hi3D v1.0, LATO.2,
rem UltraTex and Direct3D-V3 into:
rem   models\<owner>\<repo>\...
rem
rem Public sources only:
rem   Hugging Face: xibushu/UniForge3D, microsoft/TRELLIS.2-4B,
rem                 microsoft/TRELLIS-image-large,
rem                 hi3d-official/Hi3Dv1.0 (Run Hi3D 1536),
rem                 facebook/dinov2-large and
rem                 openai/clip-vit-large-patch14 (Hi3D encoders),
rem                 0x4c48/LATO.2 (Run LATO.2),
rem                 Comfy-Org/UltraTex (Run UltraTex texture generation),
rem                 wushuang98/Direct3D-V3-1.1 (1024/1536 stages only),
rem                 visualbruno/Direct3D-V3-1.1-int8 (INT8 1024/1536 only),
rem                 ai-forever/Kandinsky3D-geo (Kandinsky generator),
rem                 ZhengPeng7/BiRefNet (Remove BG / BiRefNet option)
rem   ModelScope:   public mirrors of gated facebook/dinov3...,
rem                 facebook/dinov3-vith16plus... and briaai/RMBG-2.0
rem   Meta:         dl.fbaipublicfiles.com DINOv2-L/14-reg (LATO.2 encoder)
rem
rem Hi3D v1.0 adds about 10.7 GB; LATO.2 adds about 4.8 GB; UltraTex adds
rem about 11.1 GB (FLUX.2 Klein 9B int8-convrot only; the 18.2 GB bf16
rem diffusion model is NOT downloaded); Direct3D-V3 1.1 adds about 12.2 GB
rem (1024/1536 geometry stages only) plus about 3.4 GB for the DINOv3
rem ViT-H+ encoder when it is not already present (the 512 checkpoint and
rem the optional albedo texture model are NOT downloaded). Direct3D-V3 1.1
rem INT8 (visualbruno w8g32) adds about 3.4 GB (1024/1536 geometry weights
rem only; 512 stage and albedo texture NOT downloaded; uses the shared
rem DINOv3 ViT-H+ encoder from the Direct3D-V3 1.1 set). Kandinsky3D adds
rem about 14 GB (geometry snapshot, required for the Kandinsky3D generator;
rem the separate texture snapshot is NOT downloaded - texturing is not
rem implemented). Main models now
rem include BiRefNet so "Remove BG" can always choose BiRefNet or RMBG.
rem Existing files are skipped on rerun.
rem
rem CelloCut (Run CelloCut watertight button) needs NO model download; it
rem ships as compiled wheels in .whl\ installed by install.bat.
rem UV unwrapping (Unwrap UVs button) needs NO model download either; it
rem uses the xatlas pip module.
rem
rem No models\hf_cache is created: files are fetched directly.
rem
rem Usage:
rem   get_models.bat             ask which model sets to download, then
rem                              download/resume, skipping existing files
rem   get_models.bat --check     report missing files only (no prompt)
rem   get_models.bat --verify    also re-hash existing files (no prompt)
rem   get_models.bat --groups main|hi3d|lato2|ultratex|direct3d|direct3d-int8|kandinsky|all
rem                              select a model set without the prompt
rem                              (combine with commas, e.g. main,lato2)
rem
rem Optional env:
rem   UNIFORGE_NO_PAUSE=1
rem   UNIFORGE_GROUPS=main|hi3d|lato2|ultratex|direct3d|direct3d-int8|kandinsky|all
rem                              skip the selection prompt

set "PY_CMD="
if exist ".venv\Scripts\python.exe" set "PY_CMD=.venv\Scripts\python.exe"

if not defined PY_CMD (
    py -3.12 -c "import sys" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=py -3.12"
)

if not defined PY_CMD (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)" >nul 2>&1
    if not errorlevel 1 set "PY_CMD=python"
)

if not defined PY_CMD (
    echo [get-models] Python 3.10+ was not found.
    echo [get-models] Install Python 3.12 x64 or run install.bat first.
    if not defined UNIFORGE_NO_PAUSE pause
    exit /b 1
)

set "PYTHONUNBUFFERED=1"

rem If command-line arguments were given, use them as-is (advanced mode).
set "ARGS=%*"

if not defined ARGS if defined UNIFORGE_GROUPS set "ARGS=--groups %UNIFORGE_GROUPS%"
if defined ARGS goto have_args

set "SEL_MAIN= "
set "SEL_HI3D= "
set "SEL_LATO= "
set "SEL_UTEX= "
set "SEL_D3D= "
set "SEL_D3D8= "
set "SEL_KANDI= "

call :show_menu

:ask_main
choice /c YN /n /m "   Download Main models? [Y/N] "
if errorlevel 2 (set "SEL_MAIN=0") else (set "SEL_MAIN=1")
call :show_menu
choice /c YN /n /m "   Download Hi3Dv1.0?   [Y/N] "
if errorlevel 2 (set "SEL_HI3D=0") else (set "SEL_HI3D=1")
call :show_menu
choice /c YN /n /m "   Download LATO.2?     [Y/N] "
if errorlevel 2 (set "SEL_LATO=0") else (set "SEL_LATO=1")
call :show_menu
choice /c YN /n /m "   Download UltraTex?   [Y/N] "
if errorlevel 2 (set "SEL_UTEX=0") else (set "SEL_UTEX=1")
call :show_menu
choice /c YN /n /m "   Download Direct3D-V3 1.1? [Y/N] "
if errorlevel 2 (set "SEL_D3D=0") else (set "SEL_D3D=1")
call :show_menu
choice /c YN /n /m "   Download Direct3D-V3 1.1 INT8? [Y/N] "
if errorlevel 2 (set "SEL_D3D8=0") else (set "SEL_D3D8=1")
call :show_menu
choice /c YN /n /m "   Download Kandinsky3D? [Y/N] "
if errorlevel 2 (set "SEL_KANDI=0") else (set "SEL_KANDI=1")
call :show_menu
echo.
if "%SEL_MAIN%"=="0" if "%SEL_HI3D%"=="0" if "%SEL_LATO%"=="0" if "%SEL_UTEX%"=="0" if "%SEL_D3D%"=="0" if "%SEL_D3D8%"=="0" if "%SEL_KANDI%"=="0" (
    echo   Nothing selected. Please pick at least one model set.
    echo.
    goto ask_main
)
rem Build the --groups list incrementally from the checked sets.
set "ARGS="
if "%SEL_MAIN%"=="1" set "ARGS=main"
if "%SEL_HI3D%"=="1" if defined ARGS (set "ARGS=%ARGS%,hi3d") else set "ARGS=hi3d"
if "%SEL_LATO%"=="1" if defined ARGS (set "ARGS=%ARGS%,lato2") else set "ARGS=lato2"
if "%SEL_UTEX%"=="1" if defined ARGS (set "ARGS=%ARGS%,ultratex") else set "ARGS=ultratex"
if "%SEL_D3D%"=="1" if defined ARGS (set "ARGS=%ARGS%,direct3d") else set "ARGS=direct3d"
if "%SEL_D3D8%"=="1" if defined ARGS (set "ARGS=%ARGS%,direct3d-int8") else set "ARGS=direct3d-int8"
if "%SEL_KANDI%"=="1" if defined ARGS (set "ARGS=%ARGS%,kandinsky") else set "ARGS=kandinsky"
if defined ARGS set "ARGS=--groups %ARGS%"
goto have_args

:show_menu
rem Clears the screen and redraws the list; call after each answer.
set "CB_MAIN=[ ]"
set "CB_HI3D=[ ]"
set "CB_LATO=[ ]"
set "CB_UTEX=[ ]"
set "CB_D3D=[ ]"
set "CB_D3D8=[ ]"
set "CB_KANDI=[ ]"
if "%SEL_MAIN%"=="1" set "CB_MAIN=[x]"
if "%SEL_HI3D%"=="1" set "CB_HI3D=[x]"
if "%SEL_LATO%"=="1" set "CB_LATO=[x]"
if "%SEL_UTEX%"=="1" set "CB_UTEX=[x]"
if "%SEL_D3D%"=="1" set "CB_D3D=[x]"
if "%SEL_D3D8%"=="1" set "CB_D3D8=[x]"
if "%SEL_KANDI%"=="1" set "CB_KANDI=[x]"
cls
echo ============================================================
echo   Which models do you want to download?
echo ============================================================
echo.
echo   %CB_MAIN% Main models
echo         UniForge3D + TRELLIS checkpoints + DINOv3/RMBG preprocessors
echo         + BiRefNet segmenter. Required for image-to-3D and Remove BG.
echo.
echo   %CB_HI3D% Hi3Dv1.0
echo         Hi3D refinement model + DINOv2/CLIP encoders.
echo         Required for "Run Hi3D 1536". Adds about 10.7 GB.
echo.
echo   %CB_LATO% LATO.2
echo         V-Flow/T-Flow mesh generation checkpoints + DINOv2-L/14-reg
echo         encoder. Required for "Run LATO.2". Adds about 4.8 GB.
echo.
echo   %CB_UTEX% UltraTex
echo         FLUX.2 Klein 9B int8 model + 2 VAEs + UltraTex albedo/
echo         metallic-roughness LoRAs + empty-prompt embedding.
echo         Required for "Run UltraTex". Adds about 11.1 GB
echo         (the 18.2 GB bf16 model is NOT downloaded).
echo.
echo   %CB_D3D% Direct3D-V3 1.1
echo         Direct3D-V3 1.1 1024/1536 geometry denoisers + DINOv3 ViT-H+
echo         encoder. Adds about 12.2 GB (plus about 3.4 GB for the encoder
echo         when not already present; the 512 checkpoint and albedo texture
echo         model are NOT downloaded).
echo.
echo   %CB_D3D8% Direct3D-V3 1.1 INT8
echo         INT8 (w8g32) 1024/1536 geometry weights (visualbruno).
echo         Adds about 3.4 GB; uses the Direct3D-V3 1.1 encoder.
echo         The 512 stage and int8 albedo texture are NOT downloaded.
echo.
echo   %CB_KANDI% Kandinsky3D
echo         Kandinsky3D geometry snapshot (ai-forever) for the
echo         Kandinsky3D generator. Adds about 14 GB.
echo.
exit /b 0

:have_args
echo [get-models] Destination: models\ (grouped by owner and repo, no hf_cache)
%PY_CMD% "tools\download_models.py" %ARGS%
set "status=%ERRORLEVEL%"

if not "%status%"=="0" (
    echo.
    echo [get-models] FAILED with exit code %status%.
    echo [get-models] The model set is incomplete or a download failed.
    echo [get-models] Run get_models.bat again to download or resume.
    if not defined UNIFORGE_NO_PAUSE pause
    exit /b %status%
)

echo.
echo [get-models] Done.
if not defined UNIFORGE_NO_PAUSE pause
exit /b 0
