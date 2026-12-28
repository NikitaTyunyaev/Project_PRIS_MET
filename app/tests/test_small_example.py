"""Тест малого контрольного примера с известным аналитическим ответом."""

from __future__ import annotations

from pathlib import Path

from src.models import load_problem
from src.optimizers.hybrid import get_optimizer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_small_example_matches_hand_calculation():
    problem = load_problem(DATA_DIR / "small_example.json")
    opt = get_optimizer("sa")
    res = opt.solve(problem, {"mode": "nominal", "seed": 42, "max_iter": 50})

    # Ручной расчёт (02_formulation.md):
    # B1 (100 кВт·ч) заряжается в слоте 1 (4 руб/кВт·ч) -> 400 руб.
    # B2 (80 кВт·ч) заряжается в слоте 2 (4 руб/кВт·ч) -> 320 руб.
    # Итого глобальный оптимум = 720.00 руб.
    assert res.feasible
    assert res.total_undercharge_kwh < 1e-6
    assert abs(res.energy_cost_rub - 720.0) < 1e-4
    assert res.simplex_reference_diff is not None
    assert res.simplex_reference_diff < 1e-6
