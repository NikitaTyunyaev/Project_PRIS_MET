# ElectroDepot Optimizer — приложение (`/app`)

Реализация двухэтапного оптимизационного решателя расписания и мощности зарядки электробусов в депо:
- **Этап 1 (комбинаторный):** имитация отжига (`SA`) или альтернативный генетический алгоритм (`GA`) — назначение электробусов на посты и выбор очерёдности.
- **Этап 2 (непрерывный ЛП):** **собственная реализация двухфазного симплекс-метода с ограниченными переменными** (`src/optimizers/simplex.py`) — распределение мощностей по слотам при лимитах постов, батарей и подстанции.

## Установка

Требуется Python 3.10+.

```bash
cd app
python3 -m venv ../.venv
source ../.venv/bin/activate
pip install -r requirements.txt
```

## Запуск CLI

1. **Проверка входного файла:**
   ```bash
   python -m src.cli validate --input data/depot_scenario.json
   ```
2. **Решение основного сценария с экспортом JSON, CSV и графиков:**
   ```bash
   python -m src.cli solve \
     --input data/depot_scenario.json \
     --method sa \
     --mode nominal \
     --seed 42 \
     --max-iter 220 \
     --output data/sample_output.json \
     --csv data/sample_schedule.csv \
     --plots-dir ../docs/diagrams
   ```
3. **Сравнение алгоритмов SA vs GA:**
   ```bash
   python -m src.cli compare --input data/depot_scenario.json --seed 42 --plots-dir ../docs/diagrams
   ```
4. **Сравнение принципов работы со случайностью (mean / expected SAA / minimax):**
   ```bash
   python -m src.cli stochastic --input data/depot_scenario.json --seed 42 --plots-dir ../docs/diagrams
   ```
5. **Анализ чувствительности (лимит подстанции и целевой SoC):**
   ```bash
   python -m src.cli sensitivity --input data/depot_scenario.json --seed 42 --plots-dir ../docs/diagrams
   ```

## Запуск локального веб-интерфейса и REST API

```bash
python -m src.web --port 8000
```
Откройте `http://127.0.0.1:8000` в браузере. Доступные эндпоинты:
- `GET /api/health` — проверка готовности сервиса;
- `GET /api/scenarios` — список доступных JSON-сценариев;
- `POST /api/solve` — запуск оптимизации (принимает `scenario` или встроенный `problem`, а также `method`, `mode`, `seed`, `max_iter`).

## Формат входных данных (JSON)

Полная JSON Schema находится в [data/input_schema.json](data/input_schema.json).

| Раздел | Поле | Тип / диапазон | Описание |
| --- | --- | --- | --- |
| `meta` | `name`, `version`, `description`, `source` | string | Название и происхождение данных |
| `horizon` | `num_slots` | int, `[1, 96]` | Число временных слотов |
| `horizon` | `dt_hours` | float, `(0, 2.0]` | Длительность слота, ч |
| `horizon` | `start_time` | `ЧЧ:ММ` | Время начала горизонта планирования |
| `substation` | `max_power_kw` | float, `> 0` | Максимальная суммарная мощность подстанции, кВт |
| `substation` | `undercharge_penalty_rub_per_kwh` | float, `> 0` | Штраф за недозаряд, руб/(кВт·ч) |
| `posts[]` | `id`, `name`, `max_power_kw` | str, str, float `> 0` | Зарядные посты (уникальные `id`) |
| `tariffs` | `base_rub_per_kwh` | float[`num_slots`], `>= 0` | Почасовой/получасовой тариф, руб/(кВт·ч) |
| `tariffs` | `volatility_std`, `worst_case_multiplier` | `[0, 0.5]`, `[1, 2]` | Параметры неопределённости тарифа |
| `stochastic` | `delay_slots_probs` | dict `{int: prob}` | Дискретное распределение опозданий (сумма `= 1.0`) |
| `buses[]` | `id`, `route`, `arrival_slot`, `max_delay_slots`, `departure_slot`, `battery_kwh`, `initial_soc`, `required_soc`, `max_power_kw`, `efficiency` | см. схему | Характеристики электробусов и окон пребывания |

## Коды ошибок и валидация

- `0` — успешный расчёт, все ограничения выполнены (`feasible = true`).
- `1` — ошибка валидации входных данных (печатается понятное сообщение `[ОШИБКА ВАЛИДАЦИИ] ...`: например, несовпадение длины массива тарифов, сумма вероятностей ≠ 1, недостижимый SoC за отведённое окно, дублирующиеся `id`).
- `2` — расчёт завершён, но получено решение с недозарядом (например, при нехватке мощности подстанции).
- `3` — непредвиденная ошибка выполнения.

## Запуск модульных тестов

```bash
pytest -v
```

## Структура `/app`

```
/app/
  README.md
  requirements.txt
  data/
    input_schema.json
    small_example.json
    depot_scenario.json
    sample_output.json
  src/
    models.py                    # модели данных и валидация
    io_utils.py                  # экспорт JSON/CSV и журнал расчёта
    visualize.py                 # генерация графиков matplotlib
    cli.py                       # интерфейс командной строки
    web.py                       # локальный веб-интерфейс и REST API
    optimizers/
      base.py                    # абстрактный интерфейс Optimizer.solve()
      schedule_builder.py        # декодирование окон на постах
      simplex.py                 # собственный двухфазный симплекс-метод
      simulated_annealing.py     # имитация отжига (SA)
      genetic.py                 # генетический алгоритм (GA)
      hybrid.py                  # оркестратор, проверки, SciPy, SAA, чувствительность
  tests/
    test_simplex.py
    test_models_validation.py
    test_small_example.py
    test_hybrid_solver.py
```
