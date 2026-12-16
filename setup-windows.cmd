@echo off
setlocal
cd /d "%~dp0" || exit /b 1
set "venv_python=.venv\Scripts\python.exe"
if exist .venv goto validate

rem Some Python installations are on PATH but unknown to the py launcher.
for %%P in (python3.12.exe "py.exe -3.12" python.exe python3.exe) do (
    %%~P -I -c "import sys; sys.exit(sys.version_info[:2] != (3, 12))" >nul 2>&1
    if not errorlevel 1 (
        echo Creating .venv with %%~P
        %%~P -I -m venv .venv || exit /b 1
        goto validate
    )
)
echo Install Python 3.12 for Windows, add it to PATH and reopen PowerShell. 1>&2
exit /b 1

:validate
"%venv_python%" -I -c "import sys; sys.exit(sys.prefix == sys.base_prefix or sys.version_info[:2] != (3, 12))" >nul 2>&1
if errorlevel 1 (
    echo The existing .venv needs Python 3.12. Rename it and run setup again. 1>&2
    exit /b 1
)
"%venv_python%" -m pip install -r requirements-win-py312.lock || exit /b 1
"%venv_python%" -m pip check || exit /b 1
echo Setup complete. Start IntelliSignal with the following command.
echo .\.venv\Scripts\python.exe -m streamlit run dashboard.py
