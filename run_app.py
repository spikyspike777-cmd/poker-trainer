"""Точка входа приложения (и для сборки в exe).

    python run_app.py              # открыть приложение
    python run_app.py --selftest   # проверка без окна: все разделы, разбор, распознавание; код выхода 0 — всё работает
"""
from __future__ import annotations

import os
import sys


def selftest() -> int:
    if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    app = QApplication(sys.argv)
    from poker_coach import vision
    from poker_coach.coach import SOLVER
    from poker_coach.state import GameState
    from poker_coach.ui import MainWindow
    from poker_coach.ui_theme import theme
    theme.apply("light")
    w = MainWindow()
    w.show()
    for i in range(w.tabs.count()):  # все разделы
        w.tabs.setCurrentIndex(i)
        app.processEvents()
    t = w.trainer
    t.set_state(GameState(hero_cards="Ah Qh", board="Kh 7h 2c", hero_pos="BB", villain_pos="BTN",
                          preflop_line="villain_open_hero_call", pot=8.5, to_call=3, stack=94.5))
    t.run(None)
    from PySide6.QtCore import QEventLoop
    loop = QEventLoop()
    t.worker.finished.connect(loop.quit)
    loop.exec()
    advice = t.coach.headline.text()
    w.session.load_sample()
    w.session.worker.finished.connect(loop.quit)
    loop.exec()
    w.learn.chapters.setCurrentRow(5)
    g = w.game_tab
    g.sync = True
    g.new_hand()
    app.processEvents()
    shot = w.game_tab.table.grab().toImage()
    reading = vision.read(vision.qimage_to_array(shot))
    ok = t.analysis is not None and bool(advice) and advice != "Не получается посчитать" and w.session.list.count() > 0 \
        and sorted(reading.hero) == sorted(g.game.players[0].cards)
    report = (f"solver: {type(SOLVER).__name__}\nadvice: {advice}\nsession decisions: {w.session.list.count()}\n"
              f"screenshot: hero={reading.hero} board={reading.board}\nselftest {'ok' if ok else 'FAILED'}\n")
    print(report, end="")
    out = os.environ.get("POKER_SELFTEST_OUT")       # у программы без консоли вывод теряется — пишем в файл
    if out:
        with open(out, "w", encoding="utf-8") as f:
            f.write(report)
    w.close()
    return 0 if ok else 1


def main() -> int:
    if "--selftest" in sys.argv:
        return selftest()
    from poker_coach.ui import main as run
    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
