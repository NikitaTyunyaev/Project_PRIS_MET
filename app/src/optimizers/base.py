"""Единый интерфейс решателей задачи оптимизации (паттерн Strategy)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional

from ..models import DepotProblem, SolutionResult


class Optimizer(ABC):
    """Абстрактный базовый класс для всех оптимизационных алгоритмов системы.

    Позволяет подключать новые алгоритмы (например, ACO, Tabu Search, MILP)
    без изменения вызывающего кода и пользовательского интерфейса.
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Человекочитаемое наименование метода."""

    @abstractmethod
    def solve(self, problem: DepotProblem, params: Optional[Dict[str, Any]] = None) -> SolutionResult:
        """Решить задачу оптимизации и вернуть стандартизированный результат.

        Parameters
        ----------
        problem : DepotProblem
            Провалидированная постановка задачи депо.
        params : dict, optional
            Гиперпараметры алгоритма (seed, max_iter, mode и т. п.).
        """
