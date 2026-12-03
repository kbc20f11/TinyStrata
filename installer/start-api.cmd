@echo off
setlocal
set "TINYSTRATA_BETA_ROOT=%~dp0"
cd /d "%TINYSTRATA_BETA_ROOT%TinyStrata" || exit /b 1
"%TINYSTRATA_BETA_ROOT%python\python.exe" -B run.py --backend cuda --model-family gemma4 --host 127.0.0.1 --port 18080 --lib-dir "%TINYSTRATA_BETA_ROOT%TinyStrata-work\runtime" %*
exit /b %errorlevel%
