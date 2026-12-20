@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv || goto failed
)
set "PY=.venv\Scripts\python.exe"
"%PY%" -c "import aiohttp,websockets,serial,mujoco,numpy,tomllib" 2>nul
if errorlevel 1 (
    "%PY%" -c "import tomllib,subprocess,sys; p=tomllib.load(open('pyproject.toml','rb'))['project']; subprocess.check_call([sys.executable,'-m','pip','install',*[d for d in p['dependencies'] if not d.startswith('moonshine-voice')],*p['optional-dependencies']['sim']])" || goto failed
)
if not exist "node_modules\three\build\three.module.min.js" (
    call npm ci --ignore-scripts --no-audit --no-fund || goto failed
)
"%PY%" -m sim.assets || goto failed
"%PY%" -m sim.server || goto failed
exit /b 0
:failed
echo Simulator could not start. Check the message above and the simulator section in README.md.
pause
exit /b 1
