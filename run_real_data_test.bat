@echo off
setlocal
set OPENBLAS_NUM_THREADS=1
set MKL_NUM_THREADS=1
set OMP_NUM_THREADS=1
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
  echo Python environment .venv was not found.
  echo Run setup_pinn.bat once, then start this file again.
  pause
  exit /b 1
)
.venv\Scripts\python.exe -m pinn.benchmark_real --profile desktop %*
pause
