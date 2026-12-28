"""Тесты валидации входных данных."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import pytest

from src.models import ValidationError, load_problem, validate_problem_dict

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def _base_dict() -> dict:
    return json.loads((DATA_DIR / "small_example.json").read_text(encoding="utf-8"))


def test_valid_scenarios_load():
    p_small = load_problem(DATA_DIR / "small_example.json")
    p_main = load_problem(DATA_DIR / "depot_scenario.json")
    assert len(p_small.buses) == 2
    assert len(p_main.buses) == 12
    assert len(p_main.posts) == 4


def test_tariff_length_mismatch_raises():
    d = _base_dict()
    d["tariffs"]["base_rub_per_kwh"] = [5.0, 4.0]
    with pytest.raises(ValidationError, match="не совпадает"):
        validate_problem_dict(d)


def test_probability_sum_invalid_raises():
    d = _base_dict()
    d["stochastic"]["delay_slots_probs"] = {"0": 0.4, "1": 0.4}
    with pytest.raises(ValidationError, match="Сумма вероятностей"):
        validate_problem_dict(d)


def test_unreachable_energy_window_raises():
    d = copy.deepcopy(_base_dict())
    d["buses"][0]["departure_slot"] = 1
    d["buses"][0]["max_power_kw"] = 50.0  # за 1 слот максимум 50 кВт·ч, нужно 100
    with pytest.raises(ValidationError, match="физически доступно"):
        validate_problem_dict(d)
