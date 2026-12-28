"""Интерфейс командной строки (CLI) для ElectroDepot Optimizer."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .io_utils import format_run_log, save_result_json, save_schedule_csv
from .models import ValidationError, load_problem
from .optimizers.hybrid import (
    get_optimizer,
    run_sensitivity_analysis,
    run_stochastic_comparison,
)
from .visualize import (
    plot_convergence,
    plot_gantt_schedule,
    plot_power_and_tariff,
    plot_sensitivity,
    plot_stochastic_comparison,
)


def _cmd_validate(args: argparse.Namespace) -> int:
    problem = load_problem(args.input)
    print(f"OK: сценарий '{problem.name}' корректен.")
    print(f"  Электробусов: {len(problem.buses)}, постов: {len(problem.posts)}, слотов: {problem.num_slots} (Δt={problem.dt_hours} ч)")
    print(f"  Лимит подстанции: {problem.substation_max_power_kw:.1f} кВт")
    total_req = sum(b.required_energy_kwh for b in problem.buses)
    print(f"  Суммарная требуемая энергия (в батареи): {total_req:.2f} кВт·ч")
    return 0


def _cmd_solve(args: argparse.Namespace) -> int:
    problem = load_problem(args.input)
    opt = get_optimizer(args.method)
    params = {"mode": args.mode, "seed": args.seed, "max_iter": args.max_iter}
    if args.method == "ga":
        params["pop_size"] = 18
        params["generations"] = max(4, args.max_iter // 18)

    result = opt.solve(problem, params)
    print(format_run_log(problem, result))

    if args.output:
        p = save_result_json(problem, result, args.output)
        print(f"JSON-отчёт сохранён: {p}")
    if args.csv:
        p = save_schedule_csv(problem, result, args.csv)
        print(f"CSV-расписание сохранено: {p}")
    if args.plots_dir:
        pd = Path(args.plots_dir)
        plot_gantt_schedule(problem, result, pd / "example_gantt.png")
        plot_power_and_tariff(problem, result, pd / "example_power.png")
        plot_convergence(result.convergence_history, None, pd / "example_convergence.png")
        print(f"Графики сохранены в: {pd}")
    return 0 if result.feasible else 2


def _cmd_compare(args: argparse.Namespace) -> int:
    problem = load_problem(args.input)
    sa = get_optimizer("sa")
    ga = get_optimizer("ga")

    res_sa = sa.solve(problem, {"mode": args.mode, "seed": args.seed, "max_iter": 216})
    res_ga = ga.solve(problem, {"mode": args.mode, "seed": args.seed, "pop_size": 18, "generations": 12})

    print("=== СРАВНЕНИЕ SA + Simplex vs GA + Simplex ===")
    print(f"{'Метод':<46} {'Стоимость, руб.':>16} {'Недозар., кВт·ч':>16} {'Время, с':>10} {'Допуст.':>8}")
    for r in (res_sa, res_ga):
        print(f"{r.method_name:<46} {r.energy_cost_rub:>16.2f} {r.total_undercharge_kwh:>16.4f} {r.solve_time_sec:>10.4f} {'ДА' if r.feasible else 'НЕТ':>8}")

    if args.plots_dir:
        pd = Path(args.plots_dir)
        plot_convergence(res_sa.convergence_history, res_ga.convergence_history, pd / "example_convergence.png")
        print(f"График сходимости сохранён: {pd / 'example_convergence.png'}")
    if args.output:
        payload = {
            "sa": {
                "cost_rub": round(res_sa.energy_cost_rub, 2),
                "objective_rub": round(res_sa.objective_value, 2),
                "undercharge_kwh": round(res_sa.total_undercharge_kwh, 4),
                "feasible": res_sa.feasible,
                "time_sec": round(res_sa.solve_time_sec, 4),
                "scipy_diff": round(res_sa.simplex_reference_diff or 0.0, 8),
            },
            "ga": {
                "cost_rub": round(res_ga.energy_cost_rub, 2),
                "objective_rub": round(res_ga.objective_value, 2),
                "undercharge_kwh": round(res_ga.total_undercharge_kwh, 4),
                "feasible": res_ga.feasible,
                "time_sec": round(res_ga.solve_time_sec, 4),
                "scipy_diff": round(res_ga.simplex_reference_diff or 0.0, 8),
            },
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _cmd_stochastic(args: argparse.Namespace) -> int:
    problem = load_problem(args.input)
    data = run_stochastic_comparison(problem, seed=args.seed, sa_iter=200)
    print(f"=== СРАВНЕНИЕ ПРИНЦИПОВ РАБОТЫ СО СЛУЧАЙНОСТЬЮ ({data['mc_scenarios']} сценариев) ===")
    print(f"{'Режим':<12} {'План, руб.':>12} {'Ср. MC, руб.':>14} {'P95, руб.':>12} {'Риск, %':>10} {'Ср. недоз., кВт·ч':>18}")
    for mode in ("mean", "expected", "minimax"):
        plan = data["modes"][mode]["plan"]
        mc = data["modes"][mode]["mc"]
        print(
            f"{mode:<12} {plan.energy_cost_rub:>12.2f} {mc['mean_energy_cost_rub']:>14.2f} "
            f"{mc['p95_energy_cost_rub']:>12.2f} {mc['undercharge_risk_pct']:>10.1f} {mc['mean_undercharge_kwh']:>18.2f}"
        )
    if args.plots_dir:
        out = Path(args.plots_dir) / "example_stochastic_cmp.png"
        plot_stochastic_comparison(data, out)
        print(f"График сохранён: {out}")
    if args.output:
        serializable = {
            "mc_scenarios": data["mc_scenarios"],
            "modes": {
                k: {
                    "plan_cost_rub": round(v["plan"].energy_cost_rub, 2),
                    "plan_undercharge_kwh": round(v["plan"].total_undercharge_kwh, 4),
                    "mc": {mk: round(mv, 4) for mk, mv in v["mc"].items()},
                }
                for k, v in data["modes"].items()
            },
        }
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def _cmd_sensitivity(args: argparse.Namespace) -> int:
    problem = load_problem(args.input)
    sub_vals = [360.0, 420.0, 480.0, 540.0, 620.0]
    soc_vals = [0.75, 0.80, 0.85, 0.90, 0.95]
    data = run_sensitivity_analysis(problem, sub_vals, soc_vals, seed=args.seed, sa_iter=160)
    print("=== ЧУВСТВИТЕЛЬНОСТЬ К ЛИМИТУ ПОДСТАНЦИИ ===")
    for r in data["substation_sweep"]:
        print(f"  P_sub={r['substation_kw']:.0f} кВт -> стоимость={r['energy_cost_rub']:.2f} руб., недозаряд={r['undercharge_kwh']:.3f} кВт·ч, допуст.={r['feasible']}")
    print("=== ЧУВСТВИТЕЛЬНОСТЬ К ЦЕЛЕВОМУ SoC ===")
    for r in data["soc_sweep"]:
        print(f"  SoC_req={r['required_soc']*100:.0f}% ({r['total_req_kwh']:.0f} кВт·ч) -> стоимость={r['energy_cost_rub']:.2f} руб., недозаряд={r['undercharge_kwh']:.3f} кВт·ч, допуст.={r['feasible']}")
    if args.plots_dir:
        out = Path(args.plots_dir) / "example_sensitivity.png"
        plot_sensitivity(data, out)
        print(f"График сохранён: {out}")
    if args.output:
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="electrodepot",
        description="ElectroDepot Optimizer — двухэтапная оптимизация зарядки электробусов (SA/GA + Симплекс-метод).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_val = sub.add_parser("validate", help="Проверить входной JSON-файл сценария")
    p_val.add_argument("--input", required=True, help="Путь к JSON-сценарию")
    p_val.set_defaults(func=_cmd_validate)

    p_solve = sub.add_parser("solve", help="Решить задачу зарядки депо")
    p_solve.add_argument("--input", required=True, help="Путь к JSON-сценарию")
    p_solve.add_argument("--method", choices=["sa", "ga"], default="sa", help="Алгоритм этапа 1 (по умолчанию: sa)")
    p_solve.add_argument("--mode", choices=["nominal", "mean", "minimax"], default="nominal", help="Принцип учёта случайных факторов")
    p_solve.add_argument("--seed", type=int, default=42, help="Зерно генератора случайных чисел")
    p_solve.add_argument("--max-iter", type=int, default=220, help="Число итераций этапа 1")
    p_solve.add_argument("--output", help="Путь для сохранения JSON-отчёта")
    p_solve.add_argument("--csv", help="Путь для экспорта расписания в CSV")
    p_solve.add_argument("--plots-dir", help="Каталог для сохранения графиков PNG")
    p_solve.set_defaults(func=_cmd_solve)

    p_cmp = sub.add_parser("compare", help="Сравнить SA+Simplex и GA+Simplex")
    p_cmp.add_argument("--input", required=True)
    p_cmp.add_argument("--mode", choices=["nominal", "mean", "minimax"], default="nominal")
    p_cmp.add_argument("--seed", type=int, default=42)
    p_cmp.add_argument("--plots-dir")
    p_cmp.add_argument("--output")
    p_cmp.set_defaults(func=_cmd_compare)

    p_st = sub.add_parser("stochastic", help="Сравнить режимы mean / expected (SAA) / minimax")
    p_st.add_argument("--input", required=True)
    p_st.add_argument("--seed", type=int, default=42)
    p_st.add_argument("--plots-dir")
    p_st.add_argument("--output")
    p_st.set_defaults(func=_cmd_stochastic)

    p_se = sub.add_parser("sensitivity", help="Выполнить анализ чувствительности")
    p_se.add_argument("--input", required=True)
    p_se.add_argument("--seed", type=int, default=42)
    p_se.add_argument("--plots-dir")
    p_se.add_argument("--output")
    p_se.set_defaults(func=_cmd_sensitivity)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except ValidationError as exc:
        print(f"[ОШИБКА ВАЛИДАЦИИ] {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ОШИБКА ВЫПОЛНЕНИЯ] {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    raise SystemExit(main())
