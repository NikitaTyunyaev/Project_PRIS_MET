"""Собственная реализация алгоритма имитации отжига (Simulated Annealing, SA)
для комбинаторного этапа оптимизации очерёдности зарядки электробусов.
"""

from __future__ import annotations

import copy
import math
import random
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from ..models import DepotProblem, ScheduleAssignment, SolutionResult
from .base import Optimizer
from .schedule_builder import build_initial_assignment, decode_schedule
from .simplex import solve_power_allocation_lp


def build_post_orders_from_keys(
    bus_post: Sequence[int],
    n_posts: int,
    priority_keys: Sequence[float],
) -> List[List[int]]:
    """Построить списки очередей по постам из вектора приоритетов."""
    orders: List[List[int]] = [[] for _ in range(n_posts)]
    for bi, k in enumerate(bus_post):
        orders[k].append(bi)
    for k in range(n_posts):
        orders[k].sort(key=lambda bi: priority_keys[bi])
    return orders


def make_evaluator(
    problem: DepotProblem,
    arrivals: Sequence[int],
    tariffs: Sequence[float],
) -> Callable[[List[int], List[List[int]]], Tuple[float, ScheduleAssignment, Any, Any, int]]:
    """Создать функцию оценки состояния (декодер -> симплекс-метод этапа 2)."""
    post_max = [p.max_power_kw for p in problem.posts]
    bus_max = [b.max_power_kw for b in problem.buses]
    bus_eff = [b.efficiency for b in problem.buses]
    bus_req = [b.required_energy_kwh for b in problem.buses]

    cache: Dict[Tuple[Tuple[int, ...], ...], Tuple[float, ScheduleAssignment, Any, Any, int]] = {}

    def evaluate(bus_post: List[int], post_orders: List[List[int]]):
        key = tuple(tuple(order) for order in post_orders)
        if key in cache:
            return cache[key]
        assignment = decode_schedule(problem, bus_post, post_orders, arrivals, tariffs)
        lp_res, power, undercharge = solve_power_allocation_lp(
            availability=assignment.availability,
            bus_post=assignment.bus_post,
            post_max_kw=post_max,
            bus_max_kw=bus_max,
            bus_efficiency=bus_eff,
            bus_req_energy_kwh=bus_req,
            substation_max_kw=problem.substation_max_power_kw,
            tariffs_rub_per_kwh=tariffs,
            dt_hours=problem.dt_hours,
            penalty_rub_per_kwh=problem.undercharge_penalty_rub_per_kwh,
        )
        obj = lp_res.fun if lp_res.success else float("inf")
        val = (obj, assignment, power, undercharge, lp_res.iterations)
        if len(cache) < 2000:
            cache[key] = val
        return val

    return evaluate


class SimulatedAnnealingOptimizer(Optimizer):
    """Двухэтапный решатель: Имитация отжига (этап 1) + Симплекс-метод (этап 2)."""

    @property
    def name(self) -> str:
        return "Simulated Annealing + Simplex (двухэтапный)"

    def _mutate_state(
        self,
        rng: random.Random,
        bus_post: List[int],
        post_orders: List[List[int]],
        n_posts: int,
    ) -> Tuple[List[int], List[List[int]]]:
        """Сгенерировать соседнее состояние одним из трёх операторов:
        1) перенос случайного электробуса на другой пост (move);
        2) перестановка двух электробусов местами (swap);
        3) сдвиг порядка внутри одного поста (reorder).
        """
        new_post = list(bus_post)
        new_orders = [list(o) for o in post_orders]
        n_buses = len(new_post)
        move_type = rng.random()

        if n_posts > 1 and move_type < 0.45:
            # Перенос автобуса на другой пост в случайную позицию
            bi = rng.randrange(n_buses)
            old_k = new_post[bi]
            candidates = [k for k in range(n_posts) if k != old_k]
            new_k = rng.choice(candidates)
            new_orders[old_k].remove(bi)
            pos = rng.randint(0, len(new_orders[new_k]))
            new_orders[new_k].insert(pos, bi)
            new_post[bi] = new_k
        elif move_type < 0.80 and n_buses >= 2:
            # Обмен двух автобусов (внутри одного поста или между разными постами)
            b1, b2 = rng.sample(range(n_buses), 2)
            k1, k2 = new_post[b1], new_post[b2]
            i1 = new_orders[k1].index(b1)
            i2 = new_orders[k2].index(b2)
            new_orders[k1][i1] = b2
            new_orders[k2][i2] = b1
            new_post[b1], new_post[b2] = k2, k1
        else:
            # Локальная перестановка соседних автобусов на случайном непустом посту
            non_empty = [k for k in range(n_posts) if len(new_orders[k]) >= 2]
            if non_empty:
                k = rng.choice(non_empty)
                o = new_orders[k]
                i1, i2 = rng.sample(range(len(o)), 2)
                o[i1], o[i2] = o[i2], o[i1]
            elif n_posts > 1:
                bi = rng.randrange(n_buses)
                old_k = new_post[bi]
                new_k = rng.choice([k for k in range(n_posts) if k != old_k])
                new_orders[old_k].remove(bi)
                new_orders[new_k].append(bi)
                new_post[bi] = new_k

        return new_post, new_orders

    def solve(self, problem: DepotProblem, params: Optional[Dict[str, Any]] = None) -> SolutionResult:
        from .hybrid import build_solution_result  # локальный импорт без циклов

        params = params or {}
        mode = str(params.get("mode", "nominal"))
        seed = int(params.get("seed", 42))
        max_iter = int(params.get("max_iter", 220))
        t_init = float(params.get("t_init", 2500.0))
        t_min = float(params.get("t_min", 5.0))
        cooling = float(params.get("cooling", 0.975))
        arrivals = params.get("arrivals_override") or problem.effective_arrivals(mode)
        tariffs = params.get("tariffs_override") or problem.effective_tariffs(mode)

        t0 = time.perf_counter()
        rng = random.Random(seed)
        n_posts = len(problem.posts)

        cur_post, cur_orders = build_initial_assignment(problem, arrivals)
        evaluator = make_evaluator(problem, arrivals, tariffs)

        cur_obj, cur_assign, cur_power, cur_under, total_lp_iters = evaluator(cur_post, cur_orders)
        best_obj = cur_obj
        best_assign = copy.deepcopy(cur_assign)
        best_power = cur_power.copy()
        best_under = cur_under.copy()
        best_post = list(cur_post)
        best_orders = [list(o) for o in cur_orders]

        history: List[float] = [best_obj]
        temp = t_init
        accepted_moves = 0

        for it in range(1, max_iter + 1):
            if temp < t_min:
                temp = t_min
            cand_post, cand_orders = self._mutate_state(rng, cur_post, cur_orders, n_posts)
            cand_obj, cand_assign, cand_power, cand_under, lp_it = evaluator(cand_post, cand_orders)
            total_lp_iters += lp_it

            delta = cand_obj - cur_obj
            accept = False
            if delta <= 0:
                accept = True
            elif math.isfinite(cand_obj) and temp > 0:
                prob = math.exp(-min(700.0, delta / temp))
                if rng.random() < prob:
                    accept = True

            if accept:
                cur_post, cur_orders = cand_post, cand_orders
                cur_obj = cand_obj
                accepted_moves += 1
                if cand_obj < best_obj - 1e-9:
                    best_obj = cand_obj
                    best_assign = copy.deepcopy(cand_assign)
                    best_power = cand_power.copy()
                    best_under = cand_under.copy()
                    best_post = list(cand_post)
                    best_orders = [list(o) for o in cand_orders]

            history.append(best_obj)
            temp *= cooling

        elapsed = time.perf_counter() - t0
        notes = [
            f"SA: итераций={max_iter}, принято переходов={accepted_moves}, "
            f"всего итераций симплекс-метода={total_lp_iters}",
            f"Параметры охлаждения: T0={t_init}, cooling={cooling}, Tmin={t_min}",
            f"Итоговые очереди по постам: "
            + "; ".join(
                f"{problem.posts[k].id}: {[problem.buses[bi].id for bi in best_orders[k]]}"
                for k in range(n_posts)
            ),
        ]
        return build_solution_result(
            problem=problem,
            method_name=self.name,
            mode=mode,
            assignment=best_assign,
            power=best_power,
            undercharge=best_under,
            arrivals=arrivals,
            tariffs=tariffs,
            solve_time_sec=elapsed,
            iterations=max_iter,
            seed=seed,
            convergence_history=history,
            notes=notes,
        )
