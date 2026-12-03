@echo off
setlocal
rem This installed API uses its own settings or an explicit --api-key argument.
set "STRATA_API_KEY="
set "TINYSTRATA_BETA_ROOT=%~dp0"
cd /d "%TINYSTRATA_BETA_ROOT%TinyStrata" || exit /b 1
if exist "portable_api.py" goto :portable
"%TINYSTRATA_BETA_ROOT%python\python.exe" -B run.py --backend cuda --model-family gemma4 --host 127.0.0.1 --port 18080 --lib-dir "%TINYSTRATA_BETA_ROOT%TinyStrata-work\runtime" %*
exit /b %errorlevel%
:portable
"%TINYSTRATA_BETA_ROOT%python\python.exe" -B portable_api.py %*
exit /b %errorlevel%
