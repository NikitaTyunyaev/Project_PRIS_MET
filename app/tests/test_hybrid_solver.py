"""Тесты двухэтапного решателя: воспроизводимость, допустимость и расширяемость."""

from __future__ import annotations

from pathlib import Path

from src.models import load_problem
from src.optimizers.hybrid import get_optimizer

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_reproducibility_with_same_seed():
    problem = load_problem(DATA_DIR / "depot_scenario.json")
    opt = get_optimizer("sa")
    r1 = opt.solve(problem, {"mode": "nominal", "seed": 77, "max_iter": 80})
    r2 = opt.solve(problem, {"mode": "nominal", "seed": 77, "max_iter": 80})

    assert abs(r1.energy_cost_rub - r2.energy_cost_rub) < 1e-9
    assert r1.power_schedule == r2.power_schedule


def test_main_scenario_feasible_and_matches_scipy():
    problem = load_problem(DATA_DIR / "depot_scenario.json")
    opt = get_optimizer("sa")
    res = opt.solve(problem, {"mode": "nominal", "seed": 42, "max_iter": 180})

    assert res.feasible, f"Нарушены ограничения: {[c for c in res.constraint_checks if not c.satisfied]}"
    assert res.total_undercharge_kwh < 1e-4
    assert all(ch.satisfied for ch in res.constraint_checks)
    assert res.simplex_reference_diff is not None and res.simplex_reference_diff < 1e-4


def test_genetic_algorithm_plugs_in_same_interface():
    problem = load_problem(DATA_DIR / "depot_scenario.json")
    opt = get_optimizer("ga")
    res = opt.solve(problem, {"mode": "nominal", "seed": 42, "pop_size": 12, "generations": 6})

    assert res.feasible
    assert res.simplex_reference_diff is not None and res.simplex_reference_diff < 1e-4


def test_minimax_stricter_than_mean():
    problem = load_problem(DATA_DIR / "depot_scenario.json")
    opt = get_optimizer("sa")
    r_mean = opt.solve(problem, {"mode": "mean", "seed": 42, "max_iter": 140})
    r_mm = opt.solve(problem, {"mode": "minimax", "seed": 42, "max_iter": 140})

    assert r_mean.feasible
    assert r_mm.feasible
    # Минимакс учитывает коэффициент worst_case_multiplier = 1.15 и поздние прибытия
    assert r_mm.energy_cost_rub > r_mean.energy_cost_rub
