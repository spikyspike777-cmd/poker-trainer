import os
import sys

# Тестам, которые рисуют виджеты и шаблоны, не нужен экран
if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
