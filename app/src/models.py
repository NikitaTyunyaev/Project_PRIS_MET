"""Модели предметной области и строгая валидация входных данных."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json
from pathlib import Path


class ValidationError(ValueError):
    """Понятная ошибка валидации входного сценария."""


@dataclass(frozen=True)
class Bus:
    """Параметры одного электробуса."""

    id: str
    route: str
    arrival_slot: int
    max_delay_slots: int
    departure_slot: int
    battery_kwh: float
    initial_soc: float
    required_soc: float
    max_power_kw: float
    efficiency: float

    @property
    def required_energy_kwh(self) -> float:
        """Требуемая энергия, зачисленная в батарею (кВт·ч)."""
        return max(0.0, self.battery_kwh * (self.required_soc - self.initial_soc))

    @property
    def required_grid_energy_kwh(self) -> float:
        """Требуемая энергия от сети с учётом КПД зарядки (кВт·ч)."""
        return self.required_energy_kwh / self.efficiency


@dataclass(frozen=True)
class Post:
    """Параметры зарядного поста."""

    id: str
    name: str
    max_power_kw: float


@dataclass(frozen=True)
class DepotProblem:
    """Полное описание задачи оптимизации зарядки электробусного депо."""

    name: str
    version: str
    description: str
    source: str
    num_slots: int
    dt_hours: float
    start_time: str
    substation_max_power_kw: float
    undercharge_penalty_rub_per_kwh: float
    posts: Tuple[Post, ...]
    base_tariffs: Tuple[float, ...]
    tariff_volatility_std: float
    tariff_worst_case_multiplier: float
    delay_probs: Dict[int, float]
    mc_scenarios: int
    buses: Tuple[Bus, ...]

    def slot_to_time(self, slot: int) -> str:
        """Преобразовать индекс слота в строку времени ЧЧ:ММ."""
        h0, m0 = map(int, self.start_time.split(":"))
        total_minutes = h0 * 60 + m0 + int(round(slot * self.dt_hours * 60))
        hh = (total_minutes // 60) % 24
        mm = total_minutes % 60
        return f"{hh:02d}:{mm:02d}"

    def expected_delay_slots(self) -> int:
        """Ожидаемое опоздание (округлённое до ближайшего слота)."""
        if not self.delay_probs:
            return 0
        mean_val = sum(k * p for k, p in self.delay_probs.items())
        return int(round(mean_val))

    def effective_arrivals(self, mode: str) -> List[int]:
        """Эффективные слоты прибытия в зависимости от принципа работы со случайностью."""
        if mode == "minimax":
            return [min(b.departure_slot - 1, b.arrival_slot + b.max_delay_slots) for b in self.buses]
        if mode == "mean":
            exp_d = self.expected_delay_slots()
            return [min(b.departure_slot - 1, b.arrival_slot + min(exp_d, b.max_delay_slots)) for b in self.buses]
        if mode in ("nominal", "expected"):
            return [b.arrival_slot for b in self.buses]
        raise ValidationError(f"Неизвестный режим работы со случайностью: {mode!r}")

    def effective_tariffs(self, mode: str) -> List[float]:
        """Эффективные тарифы в зависимости от принципа работы со случайностью."""
        if mode == "minimax":
            return [t * self.tariff_worst_case_multiplier for t in self.base_tariffs]
        return list(self.base_tariffs)


@dataclass
class ScheduleAssignment:
    """Дискретное расписание первого этапа: назначение электробусов на посты и временные окна."""

    bus_post: List[int]  # bus_idx -> post_idx
    bus_windows: List[Tuple[int, int]]  # bus_idx -> (start_slot, end_slot) exclusive
    # Матрица доступности y[i][t] in {0, 1}
    availability: List[List[int]]


@dataclass
class ConstraintCheck:
    """Результат проверки отдельного ограничения."""

    code: str
    name: str
    satisfied: bool
    max_violation: float
    units: str
    details: str


@dataclass
class SolutionResult:
    """Единый формат результата оптимизации для всех решателей."""

    method_name: str
    mode: str
    objective_value: float  # Полная целевая функция (стоимость + штраф)
    energy_cost_rub: float  # Чистая стоимость электроэнергии (руб.)
    penalty_cost_rub: float  # Штраф за недозаряд (руб.)
    total_undercharge_kwh: float
    undercharge_by_bus: List[float]
    energy_delivered_by_bus: List[float]
    power_schedule: List[List[float]]  # [bus_idx][slot] -> кВт
    total_power_by_slot: List[float]  # [slot] -> кВт
    assignment: ScheduleAssignment
    feasible: bool
    constraint_checks: List[ConstraintCheck]
    solve_time_sec: float
    iterations: int
    seed: Optional[int]
    convergence_history: List[float] = field(default_factory=list)
    effective_arrivals: List[int] = field(default_factory=list)
    effective_tariffs: List[float] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)
    simplex_reference_diff: Optional[float] = None


def validate_problem_dict(raw: dict) -> DepotProblem:
    """Провалидировать словарь входного сценария и вернуть DepotProblem.

    Выполняет как проверку типов/диапазонов, так и предметную валидацию
    (недостаточность окна, совпадение длины тарифов, уникальность id и т.д.).
    """
    if not isinstance(raw, dict):
        raise ValidationError("Корень входного JSON-файла должен быть объектом.")

    required_top = ("meta", "horizon", "substation", "posts", "tariffs", "buses")
    for key in required_top:
        if key not in raw:
            raise ValidationError(f"Отсутствует обязательный раздел '{key}'.")

    # Meta
    meta = raw["meta"]
    if not isinstance(meta, dict) or not meta.get("name"):
        raise ValidationError("Раздел 'meta' должен содержать непустое поле 'name'.")

    # Horizon
    horizon = raw["horizon"]
    try:
        num_slots = int(horizon["num_slots"])
        dt_hours = float(horizon["dt_hours"])
        start_time = str(horizon["start_time"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError(f"Некорректный раздел 'horizon': {exc}") from exc

    if not (1 <= num_slots <= 96):
        raise ValidationError(f"horizon.num_slots={num_slots} вне допустимого диапазона [1, 96].")
    if not (0 < dt_hours <= 2.0):
        raise ValidationError(f"horizon.dt_hours={dt_hours} должен быть в диапазоне (0, 2.0].")
    if len(start_time) != 5 or start_time[2] != ":":
        raise ValidationError(f"horizon.start_time='{start_time}' должен иметь формат ЧЧ:ММ.")
    try:
        hh, mm = int(start_time[:2]), int(start_time[3:])
        if not (0 <= hh <= 23 and 0 <= mm <= 59):
            raise ValueError
    except ValueError as exc:
        raise ValidationError(f"Некорректное время начала horizon.start_time='{start_time}'.") from exc

    # Substation
    sub = raw["substation"]
    try:
        sub_max = float(sub["max_power_kw"])
        penalty = float(sub.get("undercharge_penalty_rub_per_kwh", 250.0))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValidationError(f"Некорректный раздел 'substation': {exc}") from exc
    if sub_max <= 0:
        raise ValidationError("substation.max_power_kw должен быть строго больше 0.")
    if penalty <= 0:
        raise ValidationError("substation.undercharge_penalty_rub_per_kwh должен быть > 0.")

    # Posts
    raw_posts = raw["posts"]
    if not isinstance(raw_posts, list) or len(raw_posts) == 0:
        raise ValidationError("Список 'posts' должен содержать хотя бы один зарядный пост.")
    posts: List[Post] = []
    seen_post_ids = set()
    for idx, p in enumerate(raw_posts):
        if not isinstance(p, dict) or "id" not in p or "max_power_kw" not in p:
            raise ValidationError(f"Пост #{idx} должен содержать поля 'id' и 'max_power_kw'.")
        pid = str(p["id"]).strip()
        if not pid or pid in seen_post_ids:
            raise ValidationError(f"Пустой или дублирующийся идентификатор поста: '{pid}'.")
        seen_post_ids.add(pid)
        mp = float(p["max_power_kw"])
        if mp <= 0:
            raise ValidationError(f"Пост '{pid}': max_power_kw={mp} должен быть > 0.")
        posts.append(Post(id=pid, name=str(p.get("name", pid)), max_power_kw=mp))

    # Tariffs
    raw_tariffs = raw["tariffs"]
    if not isinstance(raw_tariffs, dict) or "base_rub_per_kwh" not in raw_tariffs:
        raise ValidationError("Раздел 'tariffs' должен содержать массив 'base_rub_per_kwh'.")
    base_tariffs = [float(x) for x in raw_tariffs["base_rub_per_kwh"]]
    if len(base_tariffs) != num_slots:
        raise ValidationError(
            f"Длина tariffs.base_rub_per_kwh ({len(base_tariffs)}) не совпадает с horizon.num_slots ({num_slots})."
        )
    if any(t < 0 for t in base_tariffs):
        raise ValidationError("Тарифы на электроэнергию не могут быть отрицательными.")
    vol_std = float(raw_tariffs.get("volatility_std", 0.0))
    if not (0.0 <= vol_std <= 0.5):
        raise ValidationError(f"tariffs.volatility_std={vol_std} вне диапазона [0, 0.5].")
    wc_mult = float(raw_tariffs.get("worst_case_multiplier", 1.0))
    if not (1.0 <= wc_mult <= 2.0):
        raise ValidationError(f"tariffs.worst_case_multiplier={wc_mult} вне диапазона [1.0, 2.0].")

    # Stochastic
    stoch = raw.get("stochastic", {}) or {}
    raw_dp = stoch.get("delay_slots_probs", {"0": 1.0})
    delay_probs: Dict[int, float] = {}
    for k, v in raw_dp.items():
        ik = int(k)
        fv = float(v)
        if ik < 0:
            raise ValidationError(f"Опоздание в delay_slots_probs не может быть отрицательным: {ik}.")
        if fv < 0:
            raise ValidationError(f"Вероятность в delay_slots_probs не может быть отрицательной: {fv}.")
        delay_probs[ik] = fv
    prob_sum = sum(delay_probs.values())
    if abs(prob_sum - 1.0) > 1e-6:
        raise ValidationError(
            f"Сумма вероятностей в stochastic.delay_slots_probs равна {prob_sum:.6f}, ожидается 1.0."
        )
    mc_scenarios = int(stoch.get("mc_scenarios", 200))
    if mc_scenarios < 1:
        raise ValidationError("stochastic.mc_scenarios должно быть >= 1.")

    # Buses
    raw_buses = raw["buses"]
    if not isinstance(raw_buses, list) or len(raw_buses) == 0:
        raise ValidationError("Список 'buses' должен содержать хотя бы один электробус.")
    buses: List[Bus] = []
    seen_bus_ids = set()
    max_post_power = max(p.max_power_kw for p in posts)
    for idx, b in enumerate(raw_buses):
        if not isinstance(b, dict):
            raise ValidationError(f"Элемент buses[{idx}] должен быть объектом.")
        try:
            bid = str(b["id"]).strip()
            route = str(b.get("route", "—"))
            arr = int(b["arrival_slot"])
            max_delay = int(b.get("max_delay_slots", 0))
            dep = int(b["departure_slot"])
            bat = float(b["battery_kwh"])
            s0 = float(b["initial_soc"])
            sreq = float(b["required_soc"])
            pmax = float(b["max_power_kw"])
            eff = float(b["efficiency"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValidationError(f"Некорректное описание электробуса buses[{idx}]: {exc}") from exc

        if not bid or bid in seen_bus_ids:
            raise ValidationError(f"Пустой или дублирующийся идентификатор электробуса: '{bid}'.")
        seen_bus_ids.add(bid)

        if not (0 <= arr < num_slots):
            raise ValidationError(f"Электробус '{bid}': arrival_slot={arr} вне [0, {num_slots - 1}].")
        if not (arr < dep <= num_slots):
            raise ValidationError(
                f"Электробус '{bid}': departure_slot={dep} должен удовлетворять {arr} < dep <= {num_slots}."
            )
        if max_delay < 0:
            raise ValidationError(f"Электробус '{bid}': max_delay_slots={max_delay} должен быть >= 0.")
        if arr + max_delay >= dep:
            raise ValidationError(
                f"Электробус '{bid}': даже при макс. опоздании ({arr}+{max_delay}) не остаётся времени до выезда ({dep})."
            )
        if bat <= 0 or pmax <= 0:
            raise ValidationError(f"Электробус '{bid}': battery_kwh и max_power_kw должны быть > 0.")
        if not (0.0 <= s0 <= 1.0 and 0.0 <= sreq <= 1.0):
            raise ValidationError(f"Электробус '{bid}': SoC должен быть в [0, 1].")
        if sreq < s0:
            raise ValidationError(f"Электробус '{bid}': required_soc ({sreq}) меньше initial_soc ({s0}).")
        if not (0.0 < eff <= 1.0):
            raise ValidationError(f"Электробус '{bid}': efficiency={eff} должен быть в (0, 1].")

        # Физическая проверка достижимости минимального времени зарядки
        req_e = bat * (sreq - s0)
        max_possible_p = min(pmax, max_post_power, sub_max)
        max_possible_e = max_possible_p * eff * dt_hours * (dep - arr)
        if req_e > max_possible_e + 1e-6:
            raise ValidationError(
                f"Электробус '{bid}': требуется {req_e:.1f} кВт·ч, но физически доступно не более "
                f"{max_possible_e:.1f} кВт·ч за окно [{arr}, {dep})."
            )

        buses.append(
            Bus(
                id=bid,
                route=route,
                arrival_slot=arr,
                max_delay_slots=max_delay,
                departure_slot=dep,
                battery_kwh=bat,
                initial_soc=s0,
                required_soc=sreq,
                max_power_kw=pmax,
                efficiency=eff,
            )
        )

    return DepotProblem(
        name=str(meta["name"]),
        version=str(meta.get("version", "1.0")),
        description=str(meta.get("description", "")),
        source=str(meta.get("source", "Пользовательский ввод")),
        num_slots=num_slots,
        dt_hours=dt_hours,
        start_time=start_time,
        substation_max_power_kw=sub_max,
        undercharge_penalty_rub_per_kwh=penalty,
        posts=tuple(posts),
        base_tariffs=tuple(base_tariffs),
        tariff_volatility_std=vol_std,
        tariff_worst_case_multiplier=wc_mult,
        delay_probs=delay_probs,
        mc_scenarios=mc_scenarios,
        buses=tuple(buses),
    )


def load_problem(path: str | Path) -> DepotProblem:
    """Загрузить и провалидировать задачу из JSON-файла."""
    p = Path(path)
    if not p.exists():
        raise ValidationError(f"Файл сценария не найден: {p}")
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Ошибка синтаксиса JSON в файле '{p}': {exc}") from exc
    return validate_problem_dict(data)
