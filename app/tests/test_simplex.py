"""Модульные тесты собственного двухфазного симплекс-метода."""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog

from src.optimizers.simplex import solve_bounded_lp


def test_simplex_classic_lp_matches_scipy():
    # min -3x1 - 5x2
    # s.t. x1 + s1 = 4
    #      2x2 + s2 = 12
    #      3x1 + 2x2 + s3 = 18
    #      x1, x2, s1, s2, s3 >= 0
    # Известный точный оптимум: x1=2, x2=6, F=-36
    c = [-3.0, -5.0, 0.0, 0.0, 0.0]
    A = np.array([
        [1.0, 0.0, 1.0, 0.0, 0.0],
        [0.0, 2.0, 0.0, 1.0, 0.0],
        [3.0, 2.0, 0.0, 0.0, 1.0],
    ])
    b = [4.0, 12.0, 18.0]
    u = [np.inf] * 5

    res = solve_bounded_lp(c, A, b, u)
    sp = linprog(c, A_eq=A, b_eq=b, bounds=(0, None), method="highs")

    assert res.success
    assert abs(res.fun - (-36.0)) < 1e-7
    assert abs(res.fun - sp.fun) < 1e-7
    assert abs(res.x[0] - 2.0) < 1e-7
    assert abs(res.x[1] - 6.0) < 1e-7


def test_simplex_bounded_variables_phase1_phase2():
    # min 2x1 + 1x2 + 4x3
    # s.t. x1 + x2 + x3 = 10
    #      0 <= x1 <= 4, 0 <= x2 <= 5, 0 <= x3 <= 6
    # Оптимум: x2=5, x1=4, x3=1 -> 2*4 + 1*5 + 4*1 = 17
    c = [2.0, 1.0, 4.0]
    A = np.array([[1.0, 1.0, 1.0]])
    b = [10.0]
    u = [4.0, 5.0, 6.0]

    res = solve_bounded_lp(c, A, b, u)
    sp = linprog(c, A_eq=A, b_eq=b, bounds=[(0, 4), (0, 5), (0, 6)], method="highs")

    assert res.success
    assert abs(res.fun - 17.0) < 1e-7
    assert abs(res.fun - sp.fun) < 1e-7
    assert np.allclose(res.x, [4.0, 5.0, 1.0], atol=1e-7)


def test_simplex_infeasible_detected():
    # x1 + x2 = 10 при 0 <= x1, x2 <= 3 — недопустимо
    res = solve_bounded_lp([1.0, 1.0], np.array([[1.0, 1.0]]), [10.0], [3.0, 3.0])
    assert not res.success
    assert res.status == "infeasible"
