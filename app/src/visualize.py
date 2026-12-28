"""Генерация наглядных графиков результатов оптимизации (matplotlib)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from .models import DepotProblem, SolutionResult


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": "#334155",
    "axes.linewidth": 0.9,
    "grid.color": "#cbd5e1",
    "grid.linestyle": "--",
    "grid.linewidth": 0.6,
})

PALETTE = [
    "#2563eb", "#0891b2", "#059669", "#d97706",
    "#dc2626", "#7c3aed", "#db2777", "#4f46e5",
    "#0d9488", "#ea580c", "#65a30d", "#9333ea",
]


def plot_gantt_schedule(problem: DepotProblem, result: SolutionResult, out_path: str | Path) -> Path:
    """Диаграмма Ганта загрузки зарядных постов (активная зарядка + окно ожидания)."""
    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=160)
    n_posts = len(problem.posts)
    post_labels = [f"{p.id}\n(≤{int(p.max_power_kw)} кВт)" for p in problem.posts]

    # Фоновая подсветка дешёвых ночных слотов
    min_tar = min(result.effective_tariffs)
    for t, tar in enumerate(result.effective_tariffs):
        if tar <= min_tar * 1.35:
            ax.axvspan(t, t + 1, color="#dcfce7", alpha=0.55, zorder=0)

    for i, b in enumerate(problem.buses):
        k = result.assignment.bus_post[i]
        color = PALETTE[i % len(PALETTE)]
        ws, we = result.assignment.bus_windows[i]
        # Окно назначения на посту (светлая рамка)
        if we > ws:
            rect_win = mpatches.Rectangle(
                (ws, k - 0.34), we - ws, 0.68,
                facecolor=color, alpha=0.14, edgecolor=color, linestyle="--", linewidth=0.9, zorder=2
            )
            ax.add_patch(rect_win)
        # Фактические слоты активной зарядки (интенсивность зависит от мощности)
        p_lim = min(b.max_power_kw, problem.posts[k].max_power_kw)
        first_active = None
        last_active = None
        for t in range(problem.num_slots):
            p = result.power_schedule[i][t]
            if p > 1.0:
                alpha = 0.45 + 0.5 * min(1.0, p / max(1.0, p_lim))
                rect = mpatches.Rectangle(
                    (t, k - 0.28), 1.0, 0.56,
                    facecolor=color, alpha=alpha, edgecolor="white", linewidth=0.6, zorder=3
                )
                ax.add_patch(rect)
                if first_active is None:
                    first_active = t
                last_active = t + 1
        label_x = (ws + we) / 2.0
        ax.text(
            label_x, k, b.id,
            ha="center", va="center", fontsize=7.5, fontweight="bold",
            color="#0f172a", zorder=5,
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.82, edgecolor="none"),
        )

    ticks = list(range(0, problem.num_slots + 1, 2))
    ax.set_xticks(ticks)
    ax.set_xticklabels([problem.slot_to_time(t) for t in ticks], rotation=30, fontsize=8.5)
    ax.set_yticks(range(n_posts))
    ax.set_yticklabels(post_labels, fontsize=9)
    ax.set_xlim(0, problem.num_slots)
    ax.set_ylim(-0.6, n_posts - 0.4)
    ax.invert_yaxis()
    ax.grid(axis="x", zorder=1)
    ax.set_xlabel("Время суток", fontsize=10)
    legend_handles = [
        mpatches.Patch(facecolor="#dcfce7", edgecolor="#86efac", label="Зона минимального тарифа"),
        mpatches.Patch(facecolor="#2563eb", alpha=0.16, edgecolor="#2563eb", linestyle="--", label="Закреплённое окно на посту"),
        mpatches.Patch(facecolor="#2563eb", alpha=0.85, label="Активная зарядка (насыщенность ~ мощность)"),
    ]
    ax.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, fontsize=8.2, framealpha=0.95)
    ax.set_title(
        f"Расписание зарядки по постам ({result.method_name}, режим: {result.mode})\n"
        f"Стоимость: {result.energy_cost_rub:,.2f} руб. | Недозаряд: {result.total_undercharge_kwh:.2f} кВт·ч".replace(",", " "),
        fontsize=11, fontweight="bold", pad=30,
    )
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_power_and_tariff(problem: DepotProblem, result: SolutionResult, out_path: str | Path) -> Path:
    """Суммарный профиль мощности подстанции и тарифная кривая."""
    fig, ax1 = plt.subplots(figsize=(11, 4.4), dpi=160)
    slots = np.arange(problem.num_slots)
    power = np.array(result.total_power_by_slot)
    tariff = np.array(result.effective_tariffs)

    bars = ax1.bar(slots + 0.5, power, width=0.85, color="#2563eb", alpha=0.78, label="Суммарная мощность, кВт", zorder=3)
    ax1.axhline(
        problem.substation_max_power_kw, color="#dc2626", linestyle="--", linewidth=1.8,
        label=f"Лимит подстанции ({problem.substation_max_power_kw:.0f} кВт)", zorder=4,
    )
    ax1.set_xlabel("Время суток", fontsize=10)
    ax1.set_ylabel("Мощность, кВт", fontsize=10, color="#1e3a8a")
    ax1.set_ylim(0, problem.substation_max_power_kw * 1.18)
    ticks = list(range(0, problem.num_slots + 1, 2))
    ax1.set_xticks(ticks)
    ax1.set_xticklabels([problem.slot_to_time(t) for t in ticks], rotation=30, fontsize=8.5)
    ax1.set_xlim(0, problem.num_slots)
    ax1.grid(axis="y", zorder=0)

    ax2 = ax1.twinx()
    ax2.step(np.append(slots, problem.num_slots), np.append(tariff, tariff[-1]),
             where="post", color="#d97706", linewidth=2.2, label="Тариф, руб/(кВт·ч)", zorder=5)
    ax2.set_ylabel("Тариф, руб/(кВт·ч)", fontsize=10, color="#b45309")
    ax2.set_ylim(0, max(tariff) * 1.25)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper center", ncol=3, fontsize=8.5, framealpha=0.95)
    ax1.set_title("Загрузка подстанции депо и почасовой тариф электроэнергии", fontsize=11, fontweight="bold", pad=12)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_convergence(
    sa_history: Sequence[float],
    ga_history: Sequence[float] | None,
    out_path: str | Path,
) -> Path:
    """Траектория сходимости имитации отжига (и сравнение с ГА)."""
    fig, ax = plt.subplots(figsize=(9.2, 4.1), dpi=160)
    ax.plot(range(len(sa_history)), sa_history, color="#2563eb", linewidth=2.2, label="Simulated Annealing + Simplex")
    if ga_history is not None and len(ga_history) > 1:
        x_ga = np.linspace(0, len(sa_history) - 1, len(ga_history))
        ax.plot(x_ga, ga_history, color="#059669", linewidth=2.2, linestyle="--", marker="o", markersize=4, label="Genetic Algorithm + Simplex")
    ax.set_xlabel("Итерация алгоритма этапа 1", fontsize=10)
    ax.set_ylabel("Лучшее значение F(x), руб.", fontsize=10)
    ax.set_title("Сходимость двухэтапных алгоритмов оптимизации (одинаковый бюджет расчётов)", fontsize=11, fontweight="bold")
    ax.grid(True)
    ax.legend(fontsize=9)
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_stochastic_comparison(stoch_data: Dict[str, Any], out_path: str | Path) -> Path:
    """Сравнение трёх принципов работы со случайностью на out-of-sample сценариях."""
    labels = ["Среднее\nзначение", "Мат. ожидание\nE[F(x, ξ)] (SAA)", "Гарантированный\nрезультат (минимакс)"]
    keys = ["mean", "expected", "minimax"]
    mean_costs = [stoch_data["modes"][k]["mc"]["mean_energy_cost_rub"] for k in keys]
    risks = [stoch_data["modes"][k]["mc"]["undercharge_risk_pct"] for k in keys]
    avg_under = [stoch_data["modes"][k]["mc"]["mean_undercharge_kwh"] for k in keys]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), dpi=160)
    colors = ["#0891b2", "#059669", "#dc2626"]
    x = np.arange(len(labels))

    b1 = ax1.bar(x, mean_costs, color=colors, width=0.58, alpha=0.88, edgecolor="#1e293b", linewidth=0.7)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.set_ylabel("Средняя стоимость энергии, руб.", fontsize=10)
    ax1.set_title("Ожидаемые затраты на электроэнергию", fontsize=10.5, fontweight="bold")
    ax1.set_ylim(0, max(mean_costs) * 1.25)
    ax1.grid(axis="y")
    for bar, val in zip(b1, mean_costs):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + max(mean_costs) * 0.03, f"{val:,.0f}".replace(",", " "),
                 ha="center", va="bottom", fontsize=8.8, fontweight="bold")

    b2 = ax2.bar(x, risks, color=colors, width=0.58, alpha=0.88, edgecolor="#1e293b", linewidth=0.7)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_ylabel("Вероятность недозаряда, %", fontsize=10)
    ax2.set_title(f"Риск недозаряда ({stoch_data['mc_scenarios']} сценариев)", fontsize=10.5, fontweight="bold")
    ax2.set_ylim(0, max(max(risks), 1.0) * 1.32)
    ax2.grid(axis="y")
    for bar, r, u in zip(b2, risks, avg_under):
        ax2.text(bar.get_x() + bar.get_width() / 2, r + max(max(risks), 1.0) * 0.04,
                 f"{r:.1f}%\n({u:.1f} кВт·ч)", ha="center", va="bottom", fontsize=8.2, fontweight="bold")

    fig.suptitle("Сопоставление подходов к учёту случайного времени прибытия и тарифа", fontsize=12, fontweight="bold")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out


def plot_sensitivity(sens_data: Dict[str, Any], out_path: str | Path) -> Path:
    """Анализ чувствительности по лимиту подстанции и целевому SoC."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2), dpi=160)

    sub = sens_data["substation_sweep"]
    xs1 = [r["substation_kw"] for r in sub]
    ys1 = [r["energy_cost_rub"] for r in sub]
    ax1.plot(xs1, ys1, color="#2563eb", marker="o", linewidth=2.2, markersize=6)
    for x, y, r in zip(xs1, ys1, sub):
        tag = f"{y:,.0f}".replace(",", " ") + ("" if r["feasible"] else "*")
        ax1.annotate(tag, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax1.set_xlabel("Лимит мощности подстанции P_sub, кВт", fontsize=9.5)
    ax1.set_ylabel("Стоимость электроэнергии, руб.", fontsize=9.5)
    ax1.set_title("Чувствительность к мощности подстанции", fontsize=10.5, fontweight="bold")
    ax1.grid(True)

    soc = sens_data["soc_sweep"]
    xs2 = [r["required_soc"] * 100 for r in soc]
    ys2 = [r["energy_cost_rub"] for r in soc]
    ax2.plot(xs2, ys2, color="#059669", marker="s", linewidth=2.2, markersize=6)
    for x, y, r in zip(xs2, ys2, soc):
        tag = f"{y:,.0f}".replace(",", " ") + ("" if r["feasible"] else "*")
        ax2.annotate(tag, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=8)
    ax2.set_xlabel("Целевой уровень заряда SoC к выезду, %", fontsize=9.5)
    ax2.set_ylabel("Стоимость электроэнергии, руб.", fontsize=9.5)
    ax2.set_title("Чувствительность к требуемому SoC", fontsize=10.5, fontweight="bold")
    ax2.grid(True)

    fig.suptitle("Анализ чувствительности оптимального плана (* — зафиксирован недозаряд)", fontsize=11.5, fontweight="bold")
    fig.tight_layout()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=160)
    plt.close(fig)
    return out
