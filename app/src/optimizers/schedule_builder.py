"""Декодирование дискретного состояния (пост, порядок, сдвиг) в допустимое расписание окон."""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

from ..models import DepotProblem, ScheduleAssignment


def min_required_slots(problem: DepotProblem, bus_idx: int, post_idx: int) -> int:
    """Минимальное число слотов, необходимое электробусу для полного заряда на данном посту."""
    bus = problem.buses[bus_idx]
    post = problem.posts[post_idx]
    p_lim = min(bus.max_power_kw, post.max_power_kw, problem.substation_max_power_kw)
    energy_per_slot = p_lim * bus.efficiency * problem.dt_hours
    if energy_per_slot <= 1e-12:
        return problem.num_slots
    return max(1, int(math.ceil(bus.required_energy_kwh / energy_per_slot - 1e-9)))


def decode_schedule(
    problem: DepotProblem,
    bus_post: Sequence[int],
    post_orders: Sequence[Sequence[int]],
    arrivals: Sequence[int],
    tariffs: Sequence[float],
    prefer_slack_to_cheapest: bool = True,
) -> ScheduleAssignment:
    """Преобразовать назначение на посты и порядок обслуживания в непересекающиеся окна.

    Для каждого поста k автобусы из очереди `post_orders[k]` получают непрерывные
    непересекающиеся окна [start, end) внутри [arrival_i, departure_i).
    Свободные слоты между соседними автобусами расширяют окна так, чтобы у этапа 2
    (симплекс-метода) был максимальный простор для выбора дешёвых ночных слотов.
    """
    n_buses = len(problem.buses)
    n_slots = problem.num_slots
    bus_windows: List[Tuple[int, int]] = [(0, 0)] * n_buses
    availability: List[List[int]] = [[0] * n_slots for _ in range(n_buses)]

    for k, order in enumerate(post_orders):
        if not order:
            continue
        # 1. Прямой проход: назначаем минимально необходимые окна как можно раньше
        m = len(order)
        min_durs = [min_required_slots(problem, bi, k) for bi in order]
        # Желаемая "щедрая" длительность (минимально + запас 2 слота для гибкости ЛП)
        starts = [0] * m
        ends = [0] * m
        cur = 0
        for idx, bi in enumerate(order):
            arr = arrivals[bi]
            dep = problem.buses[bi].departure_slot
            dur = min_durs[idx]
            s = max(arr, cur)
            # Если окно не помещается в [arr, dep), всё равно оставляем максимально возможное
            e = min(dep, s + dur)
            if e <= s:
                s = max(0, min(arr, dep - 1))
                e = min(n_slots, max(dep, s + 1))
            starts[idx] = s
            ends[idx] = e
            cur = e

        # 2. Обратный проход: сдвигаем окна назад, если следующий автобус не помещается
        for idx in range(m - 1, -1, -1):
            bi = order[idx]
            arr = arrivals[bi]
            dep = problem.buses[bi].departure_slot
            dur = min_durs[idx]
            right_lim = dep if idx == m - 1 else min(dep, starts[idx + 1])
            if ends[idx] > right_lim:
                ends[idx] = max(arr, right_lim)
                starts[idx] = max(arr, ends[idx] - dur)

        # 3. Расширение окон на свободные слоты между соседними автобусами
        #    (позволяет ЛП выбирать самые дешёвые слоты без конфликта на посту).
        for idx in range(m):
            bi = order[idx]
            arr = arrivals[bi]
            dep = problem.buses[bi].departure_slot
            # Левая граница расширения
            left_bound = arr if idx == 0 else max(arr, ends[idx - 1])
            if left_bound < starts[idx]:
                if prefer_slack_to_cheapest and idx > 0:
                    prev_bi = order[idx - 1]
                    prev_dep = problem.buses[prev_bi].departure_slot
                    # Разделяем общий зазор [ends[idx-1], starts[idx])
                    gap_start = ends[idx - 1]
                    gap_end = starts[idx]
                    for slot in range(gap_start, gap_end):
                        can_prev = slot < prev_dep
                        can_cur = slot >= arr
                        if can_prev and can_cur:
                            # Отдаём слот автобусу с более коротким окном или более высоким расходом
                            prev_len = ends[idx - 1] - starts[idx - 1]
                            cur_len = ends[idx] - starts[idx]
                            if cur_len < prev_len:
                                starts[idx] = min(starts[idx], slot)
                            else:
                                ends[idx - 1] = max(ends[idx - 1], slot + 1)
                        elif can_cur:
                            starts[idx] = min(starts[idx], slot)
                        elif can_prev:
                            ends[idx - 1] = max(ends[idx - 1], slot + 1)
                else:
                    starts[idx] = left_bound

        # Расширяем самый последний автобус вправо до его departure
        last_idx = m - 1
        last_bi = order[last_idx]
        ends[last_idx] = max(ends[last_idx], problem.buses[last_bi].departure_slot)
        # И первый автобус влево до его arrival
        first_bi = order[0]
        starts[0] = min(starts[0], arrivals[first_bi])

        # Защита от пересечения после расширения (разрешаем на стыке)
        for idx in range(m - 1):
            if ends[idx] > starts[idx + 1]:
                mid = max(starts[idx], min(starts[idx + 1], ends[idx]))
                ends[idx] = mid
                starts[idx + 1] = mid

        # Финальная дополнительная проверка и запись в матрицу доступности
        for idx, bi in enumerate(order):
            arr = arrivals[bi]
            dep = problem.buses[bi].departure_slot
            s = max(arr, min(starts[idx], dep))
            e = max(s, min(ends[idx], dep))
            # На всякий случай уберём перекрытие с предыдущим
            if idx > 0:
                prev_e = bus_windows[order[idx - 1]][1]
                if s < prev_e:
                    s = prev_e
                    e = max(s, e)
            bus_windows[bi] = (s, e)
            for t in range(s, e):
                availability[bi][t] = 1

    return ScheduleAssignment(
        bus_post=list(bus_post),
        bus_windows=bus_windows,
        availability=availability,
    )


def build_initial_assignment(
    problem: DepotProblem,
    arrivals: Sequence[int],
) -> Tuple[List[int], List[List[int]]]:
    """Жадное начальное назначение (EDF — earliest departure first) по постам."""
    n_posts = len(problem.posts)
    post_orders: List[List[int]] = [[] for _ in range(n_posts)]
    post_free_time = [0] * n_posts
    bus_post = [0] * len(problem.buses)

    sorted_buses = sorted(
        range(len(problem.buses)),
        key=lambda i: (problem.buses[i].departure_slot, arrivals[i]),
    )
    for bi in sorted_buses:
        # Выбираем пост, который освободится раньше (при равенстве — более мощный)
        best_k = min(
            range(n_posts),
            key=lambda k: (max(post_free_time[k], arrivals[bi]), -problem.posts[k].max_power_kw),
        )
        bus_post[bi] = best_k
        post_orders[best_k].append(bi)
        dur = min_required_slots(problem, bi, best_k)
        post_free_time[best_k] = max(post_free_time[best_k], arrivals[bi]) + dur

    return bus_post, post_orders
