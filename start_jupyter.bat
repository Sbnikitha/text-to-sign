@echo off
setlocal EnableExtensions
cd /d "%~dp0"

echo.
echo LipSign GPU Jupyter Lab
echo Project folder: %CD%
echo.
echo Folder layout:
echo   src\                  text rules, dataset, GRU model, clip composer
echo   data\processed\       controlled sentence table
echo   data\sign_clips\      one MP4 per gloss token
echo   checkpoints\          trained model
echo   outputs\              composed demo video
echo   Lip2Sign_Part2_Text_to_ASL_GPU.ipynb
echo.

if not exist "data\processed" mkdir "data\processed"
if not exist "data\sign_clips" mkdir "data\sign_clips"
if not exist "checkpoints" mkdir "checkpoints"
if not exist "outputs" mkdir "outputs"

if not exist ".venv\Scripts\python.exe" (
    echo Creating the LipSign virtual environment...
    py -3 -m venv .venv
    if errorlevel 1 goto :fail
)

set "PY=%CD%\.venv\Scripts\python.exe"

"%PY%" -c "import jupyterlab, torch, pandas, matplotlib, imageio, PIL" 1>nul 2>nul
if errorlevel 1 (
    echo Installing Jupyter Lab and the RTX GPU packages. This can take several minutes.
    "%PY%" -m pip install --upgrade pip
    if errorlevel 1 goto :fail
    "%PY%" -m pip install jupyterlab ipykernel numpy pandas matplotlib pillow imageio imageio-ffmpeg
    if errorlevel 1 goto :fail
    "%PY%" -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
    if errorlevel 1 goto :fail
)

echo Registering the LipSign GPU kernel...
"%PY%" -m ipykernel install --sys-prefix --name lipsign-gpu --display-name "LipSign GPU"
if errorlevel 1 goto :fail
"%PY%" -m ipykernel install --user --name lipsign-gpu --display-name "LipSign GPU"
if errorlevel 1 goto :fail

echo.
echo Kernel name: LipSign GPU
echo Opening Jupyter Lab in this folder.
echo In the notebook, use the LipSign GPU kernel.
echo.
set "PATH=%CD%\.venv\Scripts;%PATH%"
"%CD%\.venv\Scripts\jupyter-lab.exe" --notebook-dir="%CD%"
exit /b %ERRORLEVEL%

:fail
echo.
echo Setup failed. Leave this window open and read the message above.
pause
exit /b 1
