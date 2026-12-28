"""Ввод-вывод: экспорт JSON-отчёта, CSV-расписания и текстового журнала расчёта."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from .models import DepotProblem, SolutionResult


def result_to_dict(problem: DepotProblem, result: SolutionResult) -> Dict[str, Any]:
    """Преобразовать результат оптимизации в сериализуемый словарь JSON."""
    schedule_rows = []
    for i, b in enumerate(problem.buses):
        post_idx = result.assignment.bus_post[i]
        win_s, win_e = result.assignment.bus_windows[i]
        active_slots = [
            {
                "slot": t,
                "time": problem.slot_to_time(t),
                "power_kw": round(result.power_schedule[i][t], 3),
                "tariff_rub_per_kwh": round(result.effective_tariffs[t], 3),
            }
            for t in range(problem.num_slots)
            if result.power_schedule[i][t] > 1e-4
        ]
        schedule_rows.append({
            "bus_id": b.id,
            "route": b.route,
            "post_id": problem.posts[post_idx].id,
            "arrival_time": problem.slot_to_time(result.effective_arrivals[i]),
            "departure_time": problem.slot_to_time(b.departure_slot),
            "window": [problem.slot_to_time(win_s), problem.slot_to_time(win_e)],
            "required_energy_kwh": round(b.required_energy_kwh, 3),
            "delivered_energy_kwh": round(result.energy_delivered_by_bus[i], 3),
            "undercharge_kwh": round(result.undercharge_by_bus[i], 4),
            "active_slots": active_slots,
        })

    return {
        "problem": {
            "name": problem.name,
            "num_buses": len(problem.buses),
            "num_posts": len(problem.posts),
            "num_slots": problem.num_slots,
            "dt_hours": problem.dt_hours,
            "substation_max_power_kw": problem.substation_max_power_kw,
        },
        "solution": {
            "method": result.method_name,
            "mode": result.mode,
            "seed": result.seed,
            "feasible": result.feasible,
            "objective_value_rub": round(result.objective_value, 4),
            "energy_cost_rub": round(result.energy_cost_rub, 4),
            "penalty_cost_rub": round(result.penalty_cost_rub, 4),
            "total_undercharge_kwh": round(result.total_undercharge_kwh, 6),
            "peak_substation_kw": round(max(result.total_power_by_slot), 3),
            "solve_time_sec": round(result.solve_time_sec, 4),
            "iterations": result.iterations,
            "simplex_scipy_diff_rub": (
                round(result.simplex_reference_diff, 8)
                if result.simplex_reference_diff is not None
                else None
            ),
        },
        "constraint_checks": [asdict(c) for c in result.constraint_checks],
        "bus_schedules": schedule_rows,
        "total_power_by_slot_kw": [round(x, 3) for x in result.total_power_by_slot],
        "effective_tariffs_rub_per_kwh": [round(x, 3) for x in result.effective_tariffs],
        "convergence_history": [round(x, 2) for x in result.convergence_history],
        "notes": result.notes,
    }


def save_result_json(problem: DepotProblem, result: SolutionResult, path: str | Path) -> Path:
    """Сохранить полный отчёт расчёта в JSON."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(result_to_dict(problem, result), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return out


def save_schedule_csv(problem: DepotProblem, result: SolutionResult, path: str | Path) -> Path:
    """Экспортировать почасовое расписание зарядки в CSV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["bus_id", "route", "post_id", "slot", "time", "power_kw", "energy_kwh", "tariff_rub_kwh", "cost_rub"])
        for i, b in enumerate(problem.buses):
            pid = problem.posts[result.assignment.bus_post[i]].id
            for t in range(problem.num_slots):
                p = result.power_schedule[i][t]
                if p > 1e-5:
                    e = p * problem.dt_hours
                    tar = result.effective_tariffs[t]
                    writer.writerow([
                        b.id, b.route, pid, t, problem.slot_to_time(t),
                        f"{p:.2f}", f"{e:.2f}", f"{tar:.2f}", f"{e * tar:.2f}",
                    ])
    return out


def format_run_log(problem: DepotProblem, result: SolutionResult) -> str:
    """Сформировать читаемый текстовый журнал расчёта."""
    lines = [
        "=" * 72,
        f"ЖУРНАЛ РАСЧЁТА: {problem.name}",
        "=" * 72,
        f"Метод:              {result.method_name}",
        f"Режим случайности:  {result.mode}",
        f"Seed:               {result.seed}",
        f"Время расчёта:      {result.solve_time_sec:.4f} с",
        f"Итераций (этап 1):  {result.iterations}",
        f"Допустимость:       {'ДА' if result.feasible else 'НЕТ'}",
        f"Стоимость энергии:  {result.energy_cost_rub:.2f} руб.",
        f"Штраф за недозаряд: {result.penalty_cost_rub:.2f} руб. ({result.total_undercharge_kwh:.4f} кВт·ч)",
        f"Целевая функция:    {result.objective_value:.2f} руб.",
        f"Пик подстанции:     {max(result.total_power_by_slot):.2f} / {problem.substation_max_power_kw:.2f} кВт",
    ]
    if result.simplex_reference_diff is not None:
        lines.append(f"Сверка с SciPy LP:  |Δ| = {result.simplex_reference_diff:.2e} руб.")
    lines.append("-" * 72)
    lines.append("ПРОВЕРКА ОГРАНИЧЕНИЙ:")
    for ch in result.constraint_checks:
        mark = "OK  " if ch.satisfied else "FAIL"
        lines.append(f"  [{mark}] {ch.code}: {ch.name} — {ch.details}")
    lines.append("-" * 72)
    lines.append(f"{'Автобус':<8} {'Марш.':<6} {'Пост':<6} {'Окно':<13} {'Треб., кВт·ч':>12} {'Факт, кВт·ч':>12} {'Недозар.':>9}")
    for i, b in enumerate(problem.buses):
        pid = problem.posts[result.assignment.bus_post[i]].id
        ws, we = result.assignment.bus_windows[i]
        win_str = f"{problem.slot_to_time(ws)}-{problem.slot_to_time(we)}"
        lines.append(
            f"{b.id:<8} {b.route:<6} {pid:<6} {win_str:<13} "
            f"{b.required_energy_kwh:>12.2f} {result.energy_delivered_by_bus[i]:>12.2f} {result.undercharge_by_bus[i]:>9.4f}"
        )
    if result.notes:
        lines.append("-" * 72)
        lines.append("ПРИМЕЧАНИЯ:")
        for note in result.notes:
            lines.append(f"  • {note}")
    lines.append("=" * 72)
    return "\n".join(lines)
