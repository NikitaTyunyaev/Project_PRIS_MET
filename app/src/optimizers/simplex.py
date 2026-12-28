"""Собственная реализация двухфазного симплекс-метода с ограниченными переменными.

Решает задачу линейного программирования вида:
    min  c^T x
    s.t. A x = b
         0 <= x_j <= u_j,  j = 0..n-1

Без обращения к сторонним оптимизаторам (scipy.optimize.linprog используется
только в модульных тестах и для независимой перекрёстной проверки).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple
import numpy as np


@dataclass
class LPResult:
    """Результат решения задачи ЛП симплекс-методом."""

    success: bool
    status: str
    x: np.ndarray
    fun: float
    iterations: int


def _bounded_simplex_phase(
    A: np.ndarray,
    b: np.ndarray,
    c: np.ndarray,
    upper: np.ndarray,
    basis: List[int],
    at_upper: np.ndarray,
    max_iter: int = 10000,
    tol: float = 1e-9,
) -> Tuple[bool, str, np.ndarray, List[int], np.ndarray, int]:
    """Итерации симплекс-метода с неявным учётом верхних границ 0 <= x_j <= u_j.

    Базисные переменные хранятся в `basis` (длина m). Небазисные переменные
    находятся либо на нижней границе 0 (`at_upper[j] == False`), либо на
    верхней границе u_j (`at_upper[j] == True`).
    """
    m, n = A.shape
    basis = list(basis)
    at_upper = at_upper.copy()
    basis_set = set(basis)

    # Начальное базисное решение: x_N at 0 or u, B x_B = b - sum_{j in U} A_j u_j
    def compute_xB(B_mat: np.ndarray, cur_basis: List[int], cur_upper_flags: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        b_set = set(cur_basis)
        rhs = b.copy()
        for j in range(n):
            if j not in b_set and cur_upper_flags[j]:
                rhs -= A[:, j] * upper[j]
        xB = np.linalg.solve(B_mat, rhs)
        return xB, rhs

    B = A[:, basis].copy()
    try:
        xB, _ = compute_xB(B, basis, at_upper)
    except np.linalg.LinAlgError:
        return False, "singular_basis", np.zeros(n), basis, at_upper, 0

    stall_count = 0
    prev_obj = np.inf

    for it in range(1, max_iter + 1):
        # Регулярная пересборка базиса против накопления погрешности
        if it % 50 == 0:
            B = A[:, basis].copy()
            xB, _ = compute_xB(B, basis, at_upper)

        cB = c[basis]
        # Двойственные переменные: B^T y = cB
        try:
            y = np.linalg.solve(B.T, cB)
        except np.linalg.LinAlgError:
            return False, "singular_basis", np.zeros(n), basis, at_upper, it

        # Текущее значение целевой функции
        cur_obj = float(np.dot(cB, xB))
        for j in range(n):
            if j not in basis_set and at_upper[j]:
                cur_obj += float(c[j] * upper[j])

        if abs(cur_obj - prev_obj) < 1e-12:
            stall_count += 1
        else:
            stall_count = 0
            prev_obj = cur_obj

        use_bland = stall_count >= 15

        # Выбор входящей небазисной переменной
        # При x_j = 0: можно увеличивать, если r_j = c_j - y^T A_j < -tol
        # При x_j = u_j: можно уменьшать, если r_j = c_j - y^T A_j > +tol
        rc = c - y @ A
        entering = -1
        entering_dir = 0  # +1: увеличиваем с 0, -1: уменьшаем с u_j
        best_score = 0.0

        for j in range(n):
            if j in basis_set:
                continue
            r = rc[j]
            if not at_upper[j] and r < -tol:
                if use_bland:
                    entering = j
                    entering_dir = 1
                    break
                if -r > best_score:
                    best_score = -r
                    entering = j
                    entering_dir = 1
            elif at_upper[j] and r > tol:
                if use_bland:
                    entering = j
                    entering_dir = -1
                    break
                if r > best_score:
                    best_score = r
                    entering = j
                    entering_dir = -1

        if entering == -1:
            # Оптимум достигнут!
            x = np.zeros(n, dtype=float)
            for j in range(n):
                if j not in basis_set and at_upper[j]:
                    x[j] = upper[j]
            for i, bi in enumerate(basis):
                x[bi] = xB[i]
            # Подчистим микроскопический шум на границах
            x = np.where(np.abs(x) < 1e-11, 0.0, x)
            x = np.where((np.isfinite(upper)) & (np.abs(x - upper) < 1e-11), upper, x)
            return True, "optimal", x, basis, at_upper, it

        # Направление изменения базиса: d = B^{-1} A_e
        # Если entering_dir == +1: x_e = theta,    x_B(theta) = x_B - theta * d
        # Если entering_dir == -1: x_e = u_e - theta, x_B(theta) = x_B + theta * d
        d = np.linalg.solve(B, A[:, entering])
        delta = -d if entering_dir == 1 else d  # x_B(theta) = x_B + theta * delta

        # Ratio test (включая перескок entering на противоположную границу!)
        theta = upper[entering] if np.isfinite(upper[entering]) else np.inf
        leaving_pos = -1  # -1 означает flip самой входящей переменной
        leaving_to_upper = False

        for i in range(m):
            bi = basis[i]
            di = delta[i]
            if di < -tol:
                cand = max(0.0, xB[i]) / (-di)
                if cand < theta - 1e-12 or (
                    abs(cand - theta) <= 1e-12
                    and (leaving_pos == -1 or (use_bland and bi < basis[leaving_pos]))
                ):
                    theta = cand
                    leaving_pos = i
                    leaving_to_upper = False
            elif di > tol and np.isfinite(upper[bi]):
                cand = max(0.0, upper[bi] - xB[i]) / di
                if cand < theta - 1e-12 or (
                    abs(cand - theta) <= 1e-12
                    and (leaving_pos == -1 or (use_bland and bi < basis[leaving_pos]))
                ):
                    theta = cand
                    leaving_pos = i
                    leaving_to_upper = True

        if not np.isfinite(theta):
            x = np.zeros(n, dtype=float)
            return False, "unbounded", x, basis, at_upper, it

        if leaving_pos == -1:
            # Переменная entering просто переходит на противоположную границу
            at_upper[entering] = not at_upper[entering]
            xB = xB + theta * delta
        else:
            leaving_var = basis[leaving_pos]
            new_xB = xB + theta * delta
            if entering_dir == 1:
                new_xB[leaving_pos] = theta
            else:
                new_xB[leaving_pos] = upper[entering] - theta

            # Обновление базиса
            basis_set.remove(leaving_var)
            basis_set.add(entering)
            basis[leaving_pos] = entering
            at_upper[entering] = False
            at_upper[leaving_var] = leaving_to_upper
            B[:, leaving_pos] = A[:, entering]
            xB = new_xB

    return False, "max_iter", np.zeros(n), basis, at_upper, max_iter


def solve_bounded_lp(
    c: Sequence[float],
    A_eq: np.ndarray,
    b_eq: Sequence[float],
    upper: Sequence[float],
    initial_basis: Optional[List[int]] = None,
    max_iter: int = 10000,
    tol: float = 1e-9,
) -> LPResult:
    """Решить задачу ЛП: min c^T x при A_eq x = b_eq, 0 <= x <= upper.

    Если задан допустимый `initial_basis` (с x_N = 0), Фаза I пропускается.
    В противном случае выполняется полная Фаза I с искусственными переменными.
    """
    c_arr = np.asarray(c, dtype=float)
    A_arr = np.asarray(A_eq, dtype=float).copy()
    b_arr = np.asarray(b_eq, dtype=float).copy()
    u_arr = np.asarray(upper, dtype=float).copy()
    m, n = A_arr.shape

    # Приводим правую часть к b_i >= 0
    for i in range(m):
        if b_arr[i] < 0:
            A_arr[i, :] *= -1.0
            b_arr[i] *= -1.0

    # Быстрый путь: передан заведомо допустимый начальный базис
    if initial_basis is not None:
        B0 = A_arr[:, initial_basis]
        xB0 = np.linalg.solve(B0, b_arr)
        feasible_start = True
        for i, bi in enumerate(initial_basis):
            if xB0[i] < -tol or (np.isfinite(u_arr[bi]) and xB0[i] > u_arr[bi] + tol):
                feasible_start = False
                break
        if feasible_start:
            at_upper = np.zeros(n, dtype=bool)
            ok, status, x, _, _, it = _bounded_simplex_phase(
                A_arr, b_arr, c_arr, u_arr, initial_basis, at_upper, max_iter=max_iter, tol=tol
            )
            return LPResult(
                success=ok,
                status=status,
                x=x,
                fun=float(np.dot(c_arr, x)) if ok else float("inf"),
                iterations=it,
            )

    # Полная Фаза I: добавляем искусственные переменные w_0 .. w_{m-1} >= 0
    A_p1 = np.hstack([A_arr, np.eye(m, dtype=float)])
    c_p1 = np.concatenate([np.zeros(n, dtype=float), np.ones(m, dtype=float)])
    u_p1 = np.concatenate([u_arr, np.full(m, np.inf, dtype=float)])
    basis_p1 = list(range(n, n + m))
    at_upper_p1 = np.zeros(n + m, dtype=bool)

    ok1, status1, x1, basis_p1, at_upper_p1, it1 = _bounded_simplex_phase(
        A_p1, b_arr, c_p1, u_p1, basis_p1, at_upper_p1, max_iter=max_iter, tol=tol
    )
    if not ok1:
        return LPResult(False, f"phase1_{status1}", np.zeros(n), float("inf"), it1)

    art_sum = float(np.sum(x1[n:]))
    if art_sum > 1e-6:
        return LPResult(False, "infeasible", np.zeros(n), float("inf"), it1)

    # Удаляем искусственные переменные из базиса (вырожденные строки при необходимости)
    basis_set = set(basis_p1)
    keep_rows: List[int] = []
    B_cur = A_p1[:, basis_p1].copy()
    for pos in range(m):
        var = basis_p1[pos]
        if var < n:
            keep_rows.append(pos)
            continue
        # Ищем небазисную реальную переменную для замены искусственной
        try:
            row_inv = np.linalg.solve(B_cur.T, np.eye(m)[pos])
        except np.linalg.LinAlgError:
            continue
        replaced = False
        for j in range(n):
            if j in basis_set:
                continue
            piv = float(np.dot(row_inv, A_arr[:, j]))
            if abs(piv) > 1e-8:
                basis_set.remove(var)
                basis_set.add(j)
                basis_p1[pos] = j
                B_cur[:, pos] = A_arr[:, j]
                keep_rows.append(pos)
                replaced = True
                break
        if not replaced:
            # Линейно зависимая строка — исключаем
            pass

    if len(keep_rows) < m:
        # Пересобираем уменьшенную систему только из независимых ограничений
        rem_basis = [basis_p1[pos] for pos in keep_rows]
        # Выбираем независимые строки матрицы A_arr[:, rem_basis]
        A_red = A_arr[keep_rows, :]
        b_red = b_arr[keep_rows]
        # На всякий случай проверим ранг: если строки не совпали с индексами, возьмём все строки по QR
        if np.linalg.matrix_rank(A_red[:, rem_basis]) < len(rem_basis):
            _, _, pivs = _qr_row_pivots(A_arr)
            rk = np.linalg.matrix_rank(A_arr)
            A_red = A_arr[pivs[:rk], :]
            b_red = b_arr[pivs[:rk]]
            # Перезапуск без избыточных строк
            return solve_bounded_lp(c_arr, A_red, b_red, u_arr, max_iter=max_iter, tol=tol)
        basis_p2 = rem_basis
    else:
        A_red = A_arr
        b_red = b_arr
        basis_p2 = basis_p1

    at_upper_p2 = at_upper_p1[:n].copy()
    ok2, status2, x2, _, _, it2 = _bounded_simplex_phase(
        A_red, b_red, c_arr, u_arr, basis_p2, at_upper_p2, max_iter=max_iter, tol=tol
    )
    return LPResult(
        success=ok2,
        status=status2,
        x=x2,
        fun=float(np.dot(c_arr, x2)) if ok2 else float("inf"),
        iterations=it1 + it2,
    )


def _qr_row_pivots(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Простой выбор независимых строк через ортогонализацию (резервный путь)."""
    m = A.shape[0]
    selected: List[int] = []
    basis_vecs: List[np.ndarray] = []
    for i in range(m):
        v = A[i, :].astype(float).copy()
        for q in basis_vecs:
            v -= np.dot(v, q) * q
        norm = np.linalg.norm(v)
        if norm > 1e-10:
            basis_vecs.append(v / norm)
            selected.append(i)
    rest = [i for i in range(m) if i not in selected]
    return A, np.array([]), np.array(selected + rest, dtype=int)


def solve_power_allocation_lp(
    availability: Sequence[Sequence[int]],
    bus_post: Sequence[int],
    post_max_kw: Sequence[float],
    bus_max_kw: Sequence[float],
    bus_efficiency: Sequence[float],
    bus_req_energy_kwh: Sequence[float],
    substation_max_kw: float,
    tariffs_rub_per_kwh: Sequence[float],
    dt_hours: float,
    penalty_rub_per_kwh: float,
    max_iter: int = 10000,
) -> Tuple[LPResult, np.ndarray, np.ndarray]:
    """Сформировать и решить задачу ЛП распределения мощностей при фиксированном расписании.

    Возвращает: (LPResult, power_matrix[N, H], undercharge_vector[N]).
    """
    n_buses = len(bus_post)
    n_slots = len(tariffs_rub_per_kwh)

    # Активные переменные мощности p_{i,t} (только там, где y_{i,t} == 1)
    active_pairs: List[Tuple[int, int]] = []
    upper_p: List[float] = []
    cost_p: List[float] = []
    active_slots_set = set()

    for i in range(n_buses):
        post_lim = post_max_kw[bus_post[i]]
        p_lim = min(bus_max_kw[i], post_lim, substation_max_kw)
        for t in range(n_slots):
            if availability[i][t] == 1 and p_lim > 1e-12:
                active_pairs.append((i, t))
                upper_p.append(p_lim)
                cost_p.append(tariffs_rub_per_kwh[t] * dt_hours)
                active_slots_set.add(t)

    active_slots = sorted(active_slots_set)
    slot_to_row = {t: idx for idx, t in enumerate(active_slots)}

    n_p = len(active_pairs)
    n_u = n_buses       # недозаряд u_i >= 0
    n_e = n_buses       # избыток энергии e_i >= 0 (превращает >= в =)
    n_s = len(active_slots)  # резерв мощности подстанции s_t >= 0
    n_vars = n_p + n_u + n_e + n_s
    n_rows = n_buses + len(active_slots)

    A = np.zeros((n_rows, n_vars), dtype=float)
    b = np.zeros(n_rows, dtype=float)
    c = np.zeros(n_vars, dtype=float)
    u = np.full(n_vars, np.inf, dtype=float)

    # Стоимость и верхние границы для p_{i,t}
    for j, (i, t) in enumerate(active_pairs):
        c[j] = cost_p[j]
        u[j] = upper_p[j]
        # Энергетический баланс для автобуса i
        A[i, j] = bus_efficiency[i] * dt_hours
        # Ограничение подстанции в слоте t
        A[n_buses + slot_to_row[t], j] = 1.0

    # Ограничения энергии: sum_t eta_i * dt * p_{i,t} + u_i - e_i = E_i^req
    for i in range(n_buses):
        u_idx = n_p + i
        e_idx = n_p + n_u + i
        A[i, u_idx] = 1.0
        A[i, e_idx] = -1.0
        c[u_idx] = penalty_rub_per_kwh
        b[i] = bus_req_energy_kwh[i]

    # Ограничения подстанции: sum_i p_{i,t} + s_t = P^sub
    for row_off, t in enumerate(active_slots):
        s_idx = n_p + n_u + n_e + row_off
        A[n_buses + row_off, s_idx] = 1.0
        b[n_buses + row_off] = substation_max_kw

    # Начальный базис (заведомо допустимый!): u_i = E_i^req, s_t = P^sub, все p = 0, e = 0
    init_basis = [n_p + i for i in range(n_buses)] + [
        n_p + n_u + n_e + row_off for row_off in range(len(active_slots))
    ]

    res = solve_bounded_lp(c, A, b, u, initial_basis=init_basis, max_iter=max_iter)

    power = np.zeros((n_buses, n_slots), dtype=float)
    undercharge = np.zeros(n_buses, dtype=float)
    if res.success:
        for j, (i, t) in enumerate(active_pairs):
            power[i, t] = res.x[j]
        for i in range(n_buses):
            undercharge[i] = res.x[n_p + i]
    else:
        undercharge[:] = bus_req_energy_kwh

    return res, power, undercharge
