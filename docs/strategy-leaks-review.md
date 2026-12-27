# Стратегия и повторяющиеся потери: проверка

[Рабочая ветка](https://github.com/spikyspike777-cmd/poker-trainer/tree/work/poker-trainer-analytics-strategy) · [Сравнение с базой 1f01e07](https://github.com/spikyspike777-cmd/poker-trainer/compare/1f01e07794fe60db3a46aa9aa96a5a30c6110c4c...work/poker-trainer-analytics-strategy) · [CI рабочей ветки](https://github.com/spikyspike777-cmd/poker-trainer/actions/workflows/training-checks.yml?query=branch%3Awork%2Fpoker-trainer-analytics-strategy)

### Результаты по этапам

| Этап | Коммит на GitHub | Проверенный пример |
|---|---|---|
| 0. Согласование данных | [7bddd69](https://github.com/spikyspike777-cmd/poker-trainer/commit/7bddd695d738123ce8035d7a2577a8c5175aaaed) | Для подтверждённого покрытия при олл-ине отдельно сохранены заявленная и уравниваемая суммы. В старом Later нет подтверждения частоты только по наличию числа; EV можно смотреть отдельно. |
| 1. Сравнение действий | [b6c0203](https://github.com/spikyspike777-cmd/poker-trainer/commit/b6c0203372d19e8d587ba7b8ce6f274c1db44f17) | Внесено 5,5 BB. Колл до 16,5 добавляет 11 и имеет лучший EV +1; рейз до 30 добавляет 24,5 с EV +0,5 и чаще выбирается (60%). Рейз до 30,000001 не получает цену 30. Один виджет в инспекторе, отчёте и после ответа. |
| 2. Карта, выборка и серия | [cad2677](https://github.com/spikyspike777-cmd/poker-trainer/commit/cad26776dcf763858daf14cfdb6f3d14085ae0ed) | 10/12 оценено: три колла потеряли 0,7 + 0,3 + 0,2 BB, ещё семь нулей. Сумма 1,2 BB, среднее 0,12. Дубликат и три ошибки в одной раздаче не создают повтор. |
| 3. Сравнение со стратегией | [f59c9fd](https://github.com/spikyspike777-cmd/poker-trainer/commit/f59c9fd161163b0e769a752104f6a64c2e491e42) | Сыграно 3 колла из 4, модель 20%, 40%, 60%, 80%: 75% против 50% (+25 п.п.). Добавление пропуска только меняет покрытие на 4/5. Выбор сегмента или примеров сыгранного действия не меняет знаменатель. |
| 4. Интерфейс и интеграция | [06d3175](https://github.com/spikyspike777-cmd/poker-trainer/commit/06d317530fff5e72976705678c0d448c30a66ca4) | Оба источника, слепая тренировка, возвращение к той же группе, таблицы обеих тем, кадры 1280×720 и 1920×1080. |

### За пару кликов

1. **Импорт PokerStars → Упражнения** на загруженных решениях (или **Итоги сессии → Фильтры и личные упражнения**).
2. Переключить **Группы → Карта потерь**, выбрать единицу и **По сумме** или **По средней потере**. Числитель в ячейке — число оценённых решений. Ноль не скрывается. Для призовых без общей шкалы нет общей суммы/среднего или сопоставимой стратегии.
3. Нажать на ячейку → выбрать ситуацию → **Разобрать**. Доступны исходные решения, отдельные действия и «Назад» на один уровень. **Мои действия / Стратегия** показывает только сопоставимые точные распределения; по сегментам можно смотреть примеры, не меняя базу сравнения.
4. Выбрать решение → **Сравнить действия**. Выбор в таблице подсвечивает тот же сегмент частот, когда они подтверждены. Карты и данные до хода показаны при наличии состояния. История свёрнута. Возврат сохраняет место в отчёте.
5. Нажать **Тренировать группу** или **Только ошибки**. После ответа открыть сравнение, завершить серию. Исходная карта/группа сохранена, а попытки записаны отдельно от реальных наблюдений.

### Проверка

Использованы временные Qt-настройки, временный журнал SQLite, настоящий PySide6 (offscreen), пример PokerStars из репозитория и RustCFR, собранный с Cargo.lock. В проверке двух входов подменены точки расчёта, OCR и сеть функциями, роняющими тест; дамп исходного журнала сравнен до и после. Числа для демонстрации заданы явно: это не результаты новых расчётов.

```bash
export QT_QPA_PLATFORM=offscreen
python -m pytest -q tests/test_training*.py tests/test_drills15.py tests/test_loss_groups.py tests/test_range_readonly.py
python -m pytest -q tests/test_ev_contract.py tests/test_import_fixes.py tests/test_betting_rules.py tests/test_payout_fixes.py tests/test_session_revisions.py
python run_app.py --selftest
git diff --check
git diff 1f01e07...HEAD --check
```

Первая команда: **34 теста прошли**, вторая: **54 теста прошли**. Самопроверка: RustCFR, 8 импортированных решений, распознаны карты, selftest ok. Обе проверки diff прошли. В этом цикле запускались указанные в задании наборы, а не все тесты репозитория.

### Демонстрация (реальные виджеты на демонстрационных данных)

| Экран | Светлая тема | Тёмная тема |
|---|---|---|
| Карта | [PNG](training-demo/light-strategy-map.png) | [PNG](training-demo/dark-strategy-map.png) |
| Одна оценённая раздача | [PNG](training-demo/light-strategy-small.png) | [PNG](training-demo/dark-strategy-small.png) |
| Повторяющиеся потери | [PNG](training-demo/light-strategy-pattern.png) | [PNG](training-demo/dark-strategy-pattern.png) |
| Разные лидеры по EV и частоте | [PNG](training-demo/light-strategy-decision.png) | [PNG](training-demo/dark-strategy-decision.png) |
| Мои действия / Стратегия | [PNG](training-demo/light-strategy-cohort.png) | [PNG](training-demo/dark-strategy-cohort.png) |
| Нет частот | [PNG](training-demo/light-strategy-without-frequencies.png) | [PNG](training-demo/dark-strategy-without-frequencies.png) |
| До ответа | [PNG](training-demo/light-strategy-before.png) | [PNG](training-demo/dark-strategy-before.png) |
| После ответа | [PNG](training-demo/light-strategy-after.png) | [PNG](training-demo/dark-strategy-after.png) |

Для воспроизведения запустить `python tools/capture_training_demo.py light` и `dark` с профилем offscreen нужного размера. В CI артефакт training-demo содержит оба разрешения для новых экранов.

### Что нельзя заключить

Это не оценка точности солвера, винрейта или статистической значимости. Порог рекомендации — минимум 10 разных оценённых раздач и одно и то же действие с потерей выше ERROR в трёх разных раздачах. Частоты эвристик, абстрактных групп и неполные распределения не используются для вывода о точных руках; допускается погрешность суммы не более 0,001 (остаток не растягивается до единицы). В ручной очереди и режиме повторяющихся ошибок сравнение типичного поведения отключено. Без состояния нельзя доказать легальность дерева; старые значения надо рассматривать индивидуально. Нативные интерфейсы Windows и macOS, физический дисплей и работу живого пользователя на скорость в этом цикле не проверяли. Математическое ядро и формат импорта не менялись; релиз и слияние в main не выполнены.
