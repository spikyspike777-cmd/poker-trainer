#!/bin/bash
# Двойной щелчок: скачает Python 3.12 и библиотеки (только в первый раз) и запустит приложение.
cd "$(dirname "$0")" || exit 1
export PATH="$HOME/.local/bin:$PATH"
set -e
if ! command -v uv >/dev/null; then
  echo "Первый запуск: устанавливаю uv — он скачает Python и библиотеки..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
[ -x .venv/bin/python ] || { echo "Готовлю окружение с Python 3.12..."; uv venv --python 3.12 .venv; }
echo "Проверяю библиотеки..."
uv pip install --quiet --python .venv/bin/python -r requirements.txt
# Солвер на Rust: собирается, только если на компьютере есть Rust; без него приложение тоже работает.
if ! .venv/bin/python -c "from poker_coach.native_version import compatible; assert compatible()" 2>/dev/null && command -v cargo >/dev/null; then
  echo "Собираю солвер на Rust — это нужно один раз..."
  uv pip install --quiet --python .venv/bin/python maturin
  .venv/bin/python -m maturin build --release --locked -m solver_rs/Cargo.toml -o solver_rs/dist -i .venv/bin/python
  uv pip install --quiet --reinstall --python .venv/bin/python solver_rs/dist/*cp312*.whl
fi
exec .venv/bin/python run_app.py
