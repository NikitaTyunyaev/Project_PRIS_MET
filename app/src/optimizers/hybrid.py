"""Оркестратор: сборка результата, проверка ограничений, сверка с SciPy,
анализ чувствительности и стохастическое сравнение (минимакс / среднее / E[F]).
"""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.optimize import linprog

from ..models import (
    ConstraintCheck,
    DepotProblem,
    ScheduleAssignment,
    SolutionResult,
)
from .base import Optimizer
from .genetic import GeneticAlgorithmOptimizer
from .schedule_builder import decode_schedule
from .simulated_annealing import SimulatedAnnealingOptimizer
from .simplex import solve_power_allocation_lp


SOLVER_REGISTRY: Dict[str, type[Optimizer]] = {
    "sa": SimulatedAnnealingOptimizer,
    "ga": GeneticAlgorithmOptimizer,
}


def get_optimizer(method_key: str) -> Optimizer:
    """Фабрика решателей по ключу ('sa' | 'ga')."""
    key = method_key.strip().lower()
    if key not in SOLVER_REGISTRY:
        raise ValueError(
            f"Неизвестный метод '{method_key}'. Доступные варианты: {', '.join(SOLVER_REGISTRY.keys())}."
        )
    return SOLVER_REGISTRY[key]()


def check_constraints(
    problem: DepotProblem,
    assignment: ScheduleAssignment,
    power: np.ndarray,
    undercharge: np.ndarray,
    arrivals: Sequence[int],
    tol: float = 1e-4,
) -> Tuple[bool, List[ConstraintCheck]]:
    """Независимая проверка всех ограничений математической модели (этап б)."""
    n_buses = len(problem.buses)
    n_slots = problem.num_slots
    checks: List[ConstraintCheck] = []

    # C1: Энергетический баланс (отсутствие недозаряда)
    delivered = np.array(
        [problem.buses[i].efficiency * problem.dt_hours * float(np.sum(power[i])) for i in range(n_buses)]
    )
    req = np.array([b.required_energy_kwh for b in problem.buses])
    deficits = np.maximum(0.0, req - delivered)
    max_def = float(np.max(deficits)) if n_buses > 0 else 0.0
    checks.append(
        ConstraintCheck(
            code="C1",
            name="Достижение целевого SoC (энергобаланс)",
            satisfied=max_def <= tol,
            max_violation=max_def,
            units="кВт·ч",
            details=f"Макс. недозаряд = {max_def:.4f} кВт·ч; суммарный = {float(np.sum(deficits)):.4f} кВт·ч",
        )
    )

    # C2: Лимит мощности подстанции
    total_by_slot = np.sum(power, axis=0)
    sub_viol = float(np.max(np.maximum(0.0, total_by_slot - problem.substation_max_power_kw)))
    checks.append(
        ConstraintCheck(
            code="C2",
            name="Лимит мощности подстанции депо",
            satisfied=sub_viol <= tol,
            max_violation=sub_viol,
            units="кВт",
            details=f"Пик нагрузки = {float(np.max(total_by_slot)):.2f} / {problem.substation_max_power_kw:.2f} кВт",
        )
    )

    # C3: Лимиты мощности электробуса и зарядного поста + запрет зарядки вне окна
    p_viol = 0.0
    for i, b in enumerate(problem.buses):
        lim = min(b.max_power_kw, problem.posts[assignment.bus_post[i]].max_power_kw)
        for t in range(n_slots):
            if assignment.availability[i][t] == 0:
                p_viol = max(p_viol, abs(float(power[i, t])))
            else:
                p_viol = max(p_viol, float(power[i, t]) - lim, -float(power[i, t]))
    checks.append(
        ConstraintCheck(
            code="C3",
            name="Ограничения мощности постов, батарей и окон",
            satisfied=p_viol <= tol,
            max_violation=p_viol,
            units="кВт",
            details=f"Макс. отклонение от допустимых границ мощности = {p_viol:.6f} кВт",
        )
    )

    # C4: Непересечение электробусов на одном зарядном посту
    overlap_count = 0
    for k in range(len(problem.posts)):
        for t in range(n_slots):
            occ = sum(
                assignment.availability[i][t]
                for i in range(n_buses)
                if assignment.bus_post[i] == k
            )
            if occ > 1:
                overlap_count += occ - 1
    checks.append(
        ConstraintCheck(
            code="C4",
            name="Исключительность использования поста",
            satisfied=overlap_count == 0,
            max_violation=float(overlap_count),
            units="конфл.",
            details=f"Наложений на одном посту = {overlap_count}",
        )
    )

    # C5: Соблюдение временных окон [arrival_i, departure_i)
    win_viol = 0
    for i, b in enumerate(problem.buses):
        arr = arrivals[i]
        dep = b.departure_slot
        for t in range(n_slots):
            if assignment.availability[i][t] == 1 and (t < arr or t >= dep):
                win_viol += 1
    checks.append(
        ConstraintCheck(
            code="C5",
            name="Соблюдение окон пребывания [a_i, d_i)",
            satisfied=win_viol == 0,
            max_violation=float(win_viol),
            units="слот.",
            details=f"Слотов вне окна пребывания = {win_viol}",
        )
    )

    all_ok = all(ch.satisfied for ch in checks)
    return all_ok, checks


def verify_lp_with_scipy(
    problem: DepotProblem,
    assignment: ScheduleAssignment,
    tariffs: Sequence[float],
) -> float:
    """Независимая проверка собственного симплекс-метода через scipy.optimize.linprog (HiGHS).

    Возвращает разницу значений целевой функции |f_custom - f_scipy|.
    """
    n_buses = len(problem.buses)
    n_slots = problem.num_slots

    active_pairs: List[Tuple[int, int]] = []
    bounds: List[Tuple[float, Optional[float]]] = []
    c: List[float] = []
    for i, b in enumerate(problem.buses):
        p_lim = min(b.max_power_kw, problem.posts[assignment.bus_post[i]].max_power_kw, problem.substation_max_power_kw)
        for t in range(n_slots):
            if assignment.availability[i][t] == 1:
                active_pairs.append((i, t))
                bounds.append((0.0, p_lim))
                c.append(tariffs[t] * problem.dt_hours)
    n_p = len(active_pairs)
    for _ in range(n_buses):
        bounds.append((0.0, None))  # u_i >= 0
        c.append(problem.undercharge_penalty_rub_per_kwh)

    n_vars = n_p + n_buses
    A_ub = np.zeros((n_buses + n_slots, n_vars), dtype=float)
    b_ub = np.zeros(n_buses + n_slots, dtype=float)

    for j, (i, t) in enumerate(active_pairs):
        A_ub[i, j] = -problem.buses[i].efficiency * problem.dt_hours
        A_ub[n_buses + t, j] = 1.0
    for i, b in enumerate(problem.buses):
        A_ub[i, n_p + i] = -1.0
        b_ub[i] = -b.required_energy_kwh
    for t in range(n_slots):
        b_ub[n_buses + t] = problem.substation_max_power_kw

    sp_res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")

    lp_res, _, _ = solve_power_allocation_lp(
        availability=assignment.availability,
        bus_post=assignment.bus_post,
        post_max_kw=[p.max_power_kw for p in problem.posts],
        bus_max_kw=[b.max_power_kw for b in problem.buses],
        bus_efficiency=[b.efficiency for b in problem.buses],
        bus_req_energy_kwh=[b.required_energy_kwh for b in problem.buses],
        substation_max_kw=problem.substation_max_power_kw,
        tariffs_rub_per_kwh=tariffs,
        dt_hours=problem.dt_hours,
        penalty_rub_per_kwh=problem.undercharge_penalty_rub_per_kwh,
    )
    if not sp_res.success or not lp_res.success:
        return float("inf")
    return abs(float(lp_res.fun) - float(sp_res.fun))


def build_solution_result(
    problem: DepotProblem,
    method_name: str,
    mode: str,
    assignment: ScheduleAssignment,
    power: np.ndarray,
    undercharge: np.ndarray,
    arrivals: Sequence[int],
    tariffs: Sequence[float],
    solve_time_sec: float,
    iterations: int,
    seed: Optional[int],
    convergence_history: List[float],
    notes: Optional[List[str]] = None,
) -> SolutionResult:
    """Собрать единый объект SolutionResult с проверкой ограничений и сверкой с SciPy."""
    tariffs_arr = np.asarray(tariffs, dtype=float)
    total_by_slot = np.sum(power, axis=0)
    energy_cost = float(np.sum(total_by_slot * tariffs_arr * problem.dt_hours))
    total_under = float(np.sum(np.maximum(0.0, undercharge)))
    penalty_cost = total_under * problem.undercharge_penalty_rub_per_kwh
    obj = energy_cost + penalty_cost

    delivered = [
        float(problem.buses[i].efficiency * problem.dt_hours * np.sum(power[i]))
        for i in range(len(problem.buses))
    ]
    feasible, checks = check_constraints(problem, assignment, power, undercharge, arrivals)
    diff = verify_lp_with_scipy(problem, assignment, tariffs)

    return SolutionResult(
        method_name=method_name,
        mode=mode,
        objective_value=obj,
        energy_cost_rub=energy_cost,
        penalty_cost_rub=penalty_cost,
        total_undercharge_kwh=total_under,
        undercharge_by_bus=[float(x) for x in undercharge],
        energy_delivered_by_bus=delivered,
        power_schedule=[[float(v) for v in row] for row in power],
        total_power_by_slot=[float(v) for v in total_by_slot],
        assignment=assignment,
        feasible=feasible,
        constraint_checks=checks,
        solve_time_sec=solve_time_sec,
        iterations=iterations,
        seed=seed,
        convergence_history=convergence_history,
        effective_arrivals=list(arrivals),
        effective_tariffs=list(tariffs),
        notes=list(notes or []),
        simplex_reference_diff=diff,
    )


def sample_scenarios(
    problem: DepotProblem,
    n_scenarios: int,
    seed: int = 123,
) -> List[Tuple[List[int], List[float]]]:
    """Сгенерировать выборку случайных сценариев (время возвращения, тариф)."""
    rng = np.random.default_rng(seed)
    delays = sorted(problem.delay_probs.keys())
    probs = np.array([problem.delay_probs[d] for d in delays], dtype=float)
    probs /= probs.sum()

    scenarios: List[Tuple[List[int], List[float]]] = []
    for _ in range(n_scenarios):
        arr = []
        for b in problem.buses:
            d = int(rng.choice(delays, p=probs))
            d = min(d, b.max_delay_slots)
            arr.append(min(b.departure_slot - 1, b.arrival_slot + d))
        if problem.tariff_volatility_std > 0:
            factors = np.clip(
                rng.normal(1.0, problem.tariff_volatility_std, size=problem.num_slots),
                0.75,
                1.35,
            )
            tar = [float(t * f) for t, f in zip(problem.base_tariffs, factors)]
        else:
            tar = list(problem.base_tariffs)
        scenarios.append((arr, tar))
    return scenarios


def evaluate_schedule_monte_carlo(
    problem: DepotProblem,
    assignment: ScheduleAssignment,
    scenarios: Sequence[Tuple[List[int], List[float]]],
) -> Dict[str, float]:
    """Оценить устойчивость фиксированного расписания постов на выборке случайных сценариев.

    При опоздании автобуса его слоты до реального прибытия блокируются (y_{i,t}=0),
    после чего пересчитывается оптимальная мощность ЛП.
    """
    n_buses = len(problem.buses)
    n_slots = problem.num_slots
    costs: List[float] = []
    undercharges: List[float] = []
    totals: List[float] = []
    fail_count = 0

    post_max = [p.max_power_kw for p in problem.posts]
    bus_max = [b.max_power_kw for b in problem.buses]
    bus_eff = [b.efficiency for b in problem.buses]
    bus_req = [b.required_energy_kwh for b in problem.buses]

    for arr, tar in scenarios:
        avail = [list(row) for row in assignment.availability]
        for i in range(n_buses):
            for t in range(min(arr[i], n_slots)):
                avail[i][t] = 0
        lp_res, power, under = solve_power_allocation_lp(
            availability=avail,
            bus_post=assignment.bus_post,
            post_max_kw=post_max,
            bus_max_kw=bus_max,
            bus_efficiency=bus_eff,
            bus_req_energy_kwh=bus_req,
            substation_max_kw=problem.substation_max_power_kw,
            tariffs_rub_per_kwh=tar,
            dt_hours=problem.dt_hours,
            penalty_rub_per_kwh=problem.undercharge_penalty_rub_per_kwh,
        )
        e_cost = float(np.sum(np.sum(power, axis=0) * np.asarray(tar) * problem.dt_hours))
        u_sum = float(np.sum(np.maximum(0.0, under)))
        costs.append(e_cost)
        undercharges.append(u_sum)
        totals.append(e_cost + u_sum * problem.undercharge_penalty_rub_per_kwh)
        if u_sum > 1e-3:
            fail_count += 1

    return {
        "mean_energy_cost_rub": float(np.mean(costs)),
        "p95_energy_cost_rub": float(np.percentile(costs, 95)),
        "mean_undercharge_kwh": float(np.mean(undercharges)),
        "max_undercharge_kwh": float(np.max(undercharges)),
        "undercharge_risk_pct": 100.0 * fail_count / len(scenarios),
        "mean_total_objective": float(np.mean(totals)),
    }


def solve_expected_saa(
    problem: DepotProblem,
    train_scenarios: Sequence[Tuple[List[int], List[float]]],
    seed: int = 42,
    max_iter: int = 160,
) -> SolutionResult:
    """Оптимизация по выборочному математическому ожиданию E[F(x, xi)] (SAA)."""
    import random
    from .schedule_builder import build_initial_assignment

    t0 = time.perf_counter()
    rng = random.Random(seed)
    n_buses = len(problem.buses)
    n_posts = len(problem.posts)
    n_slots = problem.num_slots
    post_max = [p.max_power_kw for p in problem.posts]
    bus_max = [b.max_power_kw for b in problem.buses]
    bus_eff = [b.efficiency for b in problem.buses]
    bus_req = [b.required_energy_kwh for b in problem.buses]

    # Для устойчивости расписания постов строим окна с учётом ожидаемого опоздания + запаса
    mean_arr = problem.effective_arrivals("mean")
    cur_post, cur_orders = build_initial_assignment(problem, mean_arr)

    def eval_saa(bp: List[int], orders: List[List[int]]) -> Tuple[float, ScheduleAssignment]:
        assign = decode_schedule(problem, bp, orders, mean_arr, problem.base_tariffs)
        total = 0.0
        for arr, tar in train_scenarios:
            avail = [list(row) for row in assign.availability]
            for i in range(n_buses):
                for t in range(min(arr[i], n_slots)):
                    avail[i][t] = 0
            lp_res, _, _ = solve_power_allocation_lp(
                availability=avail,
                bus_post=assign.bus_post,
                post_max_kw=post_max,
                bus_max_kw=bus_max,
                bus_efficiency=bus_eff,
                bus_req_energy_kwh=bus_req,
                substation_max_kw=problem.substation_max_power_kw,
                tariffs_rub_per_kwh=tar,
                dt_hours=problem.dt_hours,
                penalty_rub_per_kwh=problem.undercharge_penalty_rub_per_kwh,
            )
            total += lp_res.fun if lp_res.success else 1e9
        return total / len(train_scenarios), assign

    sa = SimulatedAnnealingOptimizer()
    cur_obj, cur_assign = eval_saa(cur_post, cur_orders)
    best_obj, best_assign = cur_obj, copy.deepcopy(cur_assign)
    history = [best_obj]
    temp = 2000.0

    for _ in range(max_iter):
        cand_post, cand_orders = sa._mutate_state(rng, cur_post, cur_orders, n_posts)
        cand_obj, cand_assign = eval_saa(cand_post, cand_orders)
        delta = cand_obj - cur_obj
        if delta <= 0 or (temp > 1e-6 and rng.random() < np.exp(-min(700.0, delta / temp))):
            cur_post, cur_orders, cur_obj = cand_post, cand_orders, cand_obj
            if cand_obj < best_obj - 1e-9:
                best_obj = cand_obj
                best_assign = copy.deepcopy(cand_assign)
        history.append(best_obj)
        temp *= 0.965

    # Финальное отображение мощностей при номинальном сценарии (для графиков/таблиц)
    _, power, under = solve_power_allocation_lp(
        availability=best_assign.availability,
        bus_post=best_assign.bus_post,
        post_max_kw=post_max,
        bus_max_kw=bus_max,
        bus_efficiency=bus_eff,
        bus_req_energy_kwh=bus_req,
        substation_max_kw=problem.substation_max_power_kw,
        tariffs_rub_per_kwh=problem.base_tariffs,
        dt_hours=problem.dt_hours,
        penalty_rub_per_kwh=problem.undercharge_penalty_rub_per_kwh,
    )
    elapsed = time.perf_counter() - t0
    return build_solution_result(
        problem=problem,
        method_name="SAA (Simulated Annealing + Simplex)",
        mode="expected",
        assignment=best_assign,
        power=power,
        undercharge=under,
        arrivals=mean_arr,
        tariffs=problem.base_tariffs,
        solve_time_sec=elapsed,
        iterations=max_iter,
        seed=seed,
        convergence_history=history,
        notes=[f"Обучено на выборке из {len(train_scenarios)} сценариев, E[F]={best_obj:.2f} руб."],
    )


def _solve_best_of_seeds(
    problem: DepotProblem,
    mode: str,
    seeds: Sequence[int],
    sa_iter: int,
) -> SolutionResult:
    sa = SimulatedAnnealingOptimizer()
    best: Optional[SolutionResult] = None
    for sd in seeds:
        r = sa.solve(problem, {"mode": mode, "seed": sd, "max_iter": sa_iter})
        if best is None or r.objective_value < best.objective_value:
            best = r
    assert best is not None
    return best


def run_stochastic_comparison(
    problem: DepotProblem,
    seed: int = 42,
    sa_iter: int = 240,
) -> Dict[str, Any]:
    """Сравнить три принципа работы со случайными факторами:
    1) Среднее значение (mean)
    2) Принцип гарантированного результата (minimax)
    3) Математическое ожидание критерия E[F(x, xi)] (SAA)
    на независимой контрольной выборке Монте-Карло.
    """
    seeds = (seed, seed + 17, seed + 31)
    res_mean = _solve_best_of_seeds(problem, "mean", seeds, sa_iter)
    res_minimax = _solve_best_of_seeds(problem, "minimax", seeds, sa_iter)

    train_sc = sample_scenarios(problem, n_scenarios=25, seed=seed + 100)
    res_saa = solve_expected_saa(problem, train_sc, seed=seed, max_iter=150)

    test_sc = sample_scenarios(problem, n_scenarios=problem.mc_scenarios, seed=seed + 999)
    mc_mean = evaluate_schedule_monte_carlo(problem, res_mean.assignment, test_sc)
    mc_minimax = evaluate_schedule_monte_carlo(problem, res_minimax.assignment, test_sc)
    mc_saa = evaluate_schedule_monte_carlo(problem, res_saa.assignment, test_sc)

    return {
        "mc_scenarios": len(test_sc),
        "modes": {
            "mean": {"plan": res_mean, "mc": mc_mean},
            "expected": {"plan": res_saa, "mc": mc_saa},
            "minimax": {"plan": res_minimax, "mc": mc_minimax},
        },
    }


def run_sensitivity_analysis(
    problem: DepotProblem,
    substation_values: Sequence[float],
    target_socs: Sequence[float],
    seed: int = 42,
    sa_iter: int = 200,
) -> Dict[str, Any]:
    """Анализ чувствительности по двум ключевым параметрам:
    1) Лимит мощности подстанции P^sub (кВт)
    2) Целевой уровень заряда к выезду s^req (доля)
    """
    seeds = (seed, seed + 11, seed + 23)
    sub_results = []
    for p_sub in substation_values:
        p_mod = copy.deepcopy(problem)
        object.__setattr__(p_mod, "substation_max_power_kw", float(p_sub))
        res = _solve_best_of_seeds(p_mod, "nominal", seeds, sa_iter)
        sub_results.append({
            "substation_kw": float(p_sub),
            "energy_cost_rub": res.energy_cost_rub,
            "undercharge_kwh": res.total_undercharge_kwh,
            "feasible": res.feasible,
            "peak_kw": max(res.total_power_by_slot),
        })

    soc_results = []
    for s_req in target_socs:
        from ..models import Bus
        new_buses = tuple(
            Bus(
                id=b.id,
                route=b.route,
                arrival_slot=b.arrival_slot,
                max_delay_slots=b.max_delay_slots,
                departure_slot=b.departure_slot,
                battery_kwh=b.battery_kwh,
                initial_soc=b.initial_soc,
                required_soc=max(b.initial_soc, float(s_req)),
                max_power_kw=b.max_power_kw,
                efficiency=b.efficiency,
            )
            for b in problem.buses
        )
        p_mod = copy.deepcopy(problem)
        object.__setattr__(p_mod, "buses", new_buses)
        res = _solve_best_of_seeds(p_mod, "nominal", seeds, sa_iter)
        soc_results.append({
            "required_soc": float(s_req),
            "energy_cost_rub": res.energy_cost_rub,
            "undercharge_kwh": res.total_undercharge_kwh,
            "feasible": res.feasible,
            "total_req_kwh": sum(b.required_energy_kwh for b in new_buses),
        })

    return {"substation_sweep": sub_results, "soc_sweep": soc_results}
