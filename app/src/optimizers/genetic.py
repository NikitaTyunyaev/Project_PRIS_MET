"""Альтернативный решатель первого этапа: Генетический алгоритм (ГА) + Симплекс-метод.

Демонстрирует расширяемость архитектуры через единый интерфейс Optimizer.solve()
и используется для сопоставления метаэвристик (SA vs GA) при одинаковом бюджете вычислений.
"""

from __future__ import annotations

import copy
import random
import time
from typing import Any, Dict, List, Optional, Tuple

from ..models import DepotProblem, SolutionResult
from .base import Optimizer
from .schedule_builder import build_initial_assignment
from .simulated_annealing import build_post_orders_from_keys, make_evaluator


class GeneticAlgorithmOptimizer(Optimizer):
    """Двухэтапный решатель: Генетический алгоритм (этап 1) + Симплекс-метод (этап 2)."""

    @property
    def name(self) -> str:
        return "Genetic Algorithm + Simplex (альтернативный)"

    def solve(self, problem: DepotProblem, params: Optional[Dict[str, Any]] = None) -> SolutionResult:
        from .hybrid import build_solution_result

        params = params or {}
        mode = str(params.get("mode", "nominal"))
        seed = int(params.get("seed", 42))
        pop_size = int(params.get("pop_size", 18))
        generations = int(params.get("generations", 12))
        mutation_rate = float(params.get("mutation_rate", 0.25))
        arrivals = params.get("arrivals_override") or problem.effective_arrivals(mode)
        tariffs = params.get("tariffs_override") or problem.effective_tariffs(mode)

        t0 = time.perf_counter()
        rng = random.Random(seed)
        n_buses = len(problem.buses)
        n_posts = len(problem.posts)

        evaluator = make_evaluator(problem, arrivals, tariffs)

        # Кодирование особи: (bus_post[i], priority_keys[i])
        def encode_from_orders(bp: List[int], orders: List[List[int]]) -> Tuple[List[int], List[float]]:
            keys = [0.0] * n_buses
            for o in orders:
                for pos, bi in enumerate(o):
                    keys[bi] = (pos + 0.5) / max(1, len(o))
            return list(bp), keys

        def random_individual() -> Tuple[List[int], List[float]]:
            return (
                [rng.randrange(n_posts) for _ in range(n_buses)],
                [rng.random() for _ in range(n_buses)],
            )

        init_post, init_orders = build_initial_assignment(problem, arrivals)
        population: List[Tuple[List[int], List[float]]] = [encode_from_orders(init_post, init_orders)]
        while len(population) < pop_size:
            population.append(random_individual())

        def eval_ind(ind: Tuple[List[int], List[float]]):
            bp, keys = ind
            orders = build_post_orders_from_keys(bp, n_posts, keys)
            return evaluator(bp, orders)

        total_lp_iters = 0
        best_val = None
        best_orders: List[List[int]] = init_orders
        history: List[float] = []

        for gen in range(generations):
            scored = []
            for ind in population:
                val = eval_ind(ind)
                total_lp_iters += val[4]
                scored.append((val[0], ind, val))
            scored.sort(key=lambda item: item[0])

            if best_val is None or scored[0][0] < best_val[0] - 1e-9:
                best_val = scored[0][2]
                best_orders = build_post_orders_from_keys(scored[0][1][0], n_posts, scored[0][1][1])
            history.append(best_val[0])

            # Элитизм: 2 лучшие особи переходят без изменений
            next_pop: List[Tuple[List[int], List[float]]] = [
                (list(scored[0][1][0]), list(scored[0][1][1])),
                (list(scored[1][1][0]), list(scored[1][1][1])),
            ]

            def tournament() -> Tuple[List[int], List[float]]:
                a, b = rng.sample(scored, 2)
                return a[1] if a[0] <= b[0] else b[1]

            while len(next_pop) < pop_size:
                p1 = tournament()
                p2 = tournament()
                # Однородный кроссовер
                child_post = [p1[0][i] if rng.random() < 0.5 else p2[0][i] for i in range(n_buses)]
                child_keys = [
                    p1[1][i] if rng.random() < 0.5 else p2[1][i] for i in range(n_buses)
                ]
                # Мутация
                for i in range(n_buses):
                    if rng.random() < mutation_rate:
                        if n_posts > 1 and rng.random() < 0.5:
                            child_post[i] = rng.randrange(n_posts)
                        else:
                            child_keys[i] = rng.random()
                next_pop.append((child_post, child_keys))
            population = next_pop

        elapsed = time.perf_counter() - t0
        _, best_assign, best_power, best_under, _ = best_val
        notes = [
            f"GA: поколений={generations}, популяция={pop_size}, мутация={mutation_rate}, "
            f"всего итераций симплекс-метода={total_lp_iters}",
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
            assignment=copy.deepcopy(best_assign),
            power=best_power.copy(),
            undercharge=best_under.copy(),
            arrivals=arrivals,
            tariffs=tariffs,
            solve_time_sec=elapsed,
            iterations=generations * pop_size,
            seed=seed,
            convergence_history=history,
            notes=notes,
        )
