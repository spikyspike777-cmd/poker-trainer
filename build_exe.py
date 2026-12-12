"""Сборка приложения в один исполняемый файл (PyInstaller).

    python build_exe.py

Результат — в каталоге dist/: PokerTrainer.exe (Windows), PokerTrainer.app (macOS) или PokerTrainer (Linux).
Солвер на Rust попадёт в сборку, если перед этим установлен (см. README); без него ривер считает солвер
на Python, флоп и тёрн — эвристика.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SEP = os.pathsep


def main() -> None:
    import PyInstaller.__main__
    icon = ROOT / "poker_coach" / "data" / "icon.png"
    args = [
        str(ROOT / "run_app.py"),
        "--name", "PokerTrainer",
        "--noconfirm", "--clean",
        "--windowed",                                  # без окна консоли
        "--add-data", f"{ROOT / 'poker_coach' / 'data'}{SEP}poker_coach/data",
        "--add-data", f"{ROOT / 'samples'}{SEP}samples",
        "--hidden-import", "solver_rs",
        "--collect-submodules", "poker_coach",
        "--collect-all", "eval7",                       # части eval7 на Cython PyInstaller сам не находит
        "--collect-all", "rapidocr_onnxruntime",
        "--collect-binaries", "onnxruntime",
        # только для обучения и замеров — в приложение не нужны
        "--exclude-module", "torch", "--exclude-module", "sklearn", "--exclude-module", "joblib",
        "--exclude-module", "matplotlib", "--exclude-module", "pytest",
        "--exclude-module", "PySide6.QtWebEngineCore", "--exclude-module", "PySide6.QtWebEngineWidgets",
        "--exclude-module", "PySide6.Qt3DCore", "--exclude-module", "PySide6.QtQuick",
        "--exclude-module", "PySide6.QtQml", "--exclude-module", "PySide6.QtMultimedia",
        "--exclude-module", "PySide6.QtPdf",
    ]
    if sys.platform != "darwin":
        args.append("--onefile")                        # на Windows и Linux — один файл
    if icon.exists():
        args += ["--icon", str(icon)]
    PyInstaller.__main__.run(args)


if __name__ == "__main__":
    main()
