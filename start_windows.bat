@echo off
rem Двойной щелчок: скачает Python 3.12 и библиотеки (только в первый раз) и запустит приложение.
chcp 65001 >nul
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"

where uv >nul 2>nul
if errorlevel 1 (
    echo Первый запуск: устанавливаю uv — он скачает Python и библиотеки...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    where uv >nul 2>nul
    if errorlevel 1 goto :fail
)

if not exist ".venv\Scripts\python.exe" (
    echo Готовлю окружение с Python 3.12...
    uv venv --python 3.12 .venv
    if errorlevel 1 goto :fail
)

echo Проверяю библиотеки...
uv pip install --quiet --python ".venv\Scripts\python.exe" -r requirements.txt
if errorlevel 1 goto :fail

rem Солвер на Rust: собирается, только если на компьютере есть Rust; без него приложение тоже работает.
".venv\Scripts\python.exe" -c "from poker_coach.native_version import compatible; assert compatible()" >nul 2>nul
if errorlevel 1 (
    where cargo >nul 2>nul
    if not errorlevel 1 (
        echo Собираю солвер на Rust — это нужно один раз...
        uv pip install --quiet --python ".venv\Scripts\python.exe" maturin
        ".venv\Scripts\python.exe" -m maturin build --release --locked -m solver_rs\Cargo.toml -o solver_rs\dist -i ".venv\Scripts\python.exe"
        for %%f in (solver_rs\dist\*cp312*.whl) do uv pip install --quiet --reinstall --python ".venv\Scripts\python.exe" "%%f"
    )
)

start "" ".venv\Scripts\pythonw.exe" run_app.py
exit /b 0

:fail
echo.
echo Не получилось подготовить запуск. Проверьте подключение к интернету и запустите файл ещё раз.
pause
exit /b 1
