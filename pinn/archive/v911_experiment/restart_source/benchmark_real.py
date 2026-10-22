from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .data import load_all_field_sweeps
from .run_benchmark import (add_training_arguments, benchmark_tasks, compare_spectrum, loss_table, report_header,
                            preprocessing_table, save_figure, selection_row, tail_table, timestamp,
                            validate_arguments, write_report)
from .train import MODEL_VERSION, shape_metrics


def normalized(values):
    return values / max(float(np.max(np.abs(values))), 1e-15)


def save_real_summary(args, start, names, rows, status):
    """Refresh BOTH report and summary figure at startup and after every case."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    temps = [r["temperature_K"] for r in rows]
    for method, color, style in (("tikhonov", "C1", "o--"), ("pinn", "C0", "o-")):
        axes[0].plot(temps, [r[f"{method}_rmse"] for r in rows], style, color=color, label=method)
        axes[1].plot(temps, [r[f"{method}_test_rmse"] for r in rows], style, color=color, label=method)
    axes[0].set(title="Full-data fit (visualization)", ylabel="RMSE")
    axes[1].set(title="Original TEST points: train+validation refit", ylabel="Test RMSE")
    for axis in axes:
        axis.set_xlabel("Temperature, K")
        axis.grid(alpha=.25)
        axis.legend()
    fig.suptitle(f"v{MODEL_VERSION} | {len(rows)}/{len(names)} completed | seed={args.seed} | updated {timestamp()}", fontsize=9)
    fig.tight_layout()
    save_figure(fig, args.output / "rmse_by_temperature.png")
    lines = report_header("PINN vs Тихонов: реальные спектры", args, start, names,
                          [r["name"] for r in rows], status)
    lines += ["", "Одна архитектура и один алгоритм для всех температур. Температура используется "
              "только как подпись/порядок и прежний идентификатор seed для сохранения TEST-масок. "
              "Нет порога T, warm/cold режимов или температурных весов. Параметры выбираются из "
              "одних кандидатов по TRAIN/CV/VALIDATION; TEST в выборе не участвует."]
    if rows:
        wins = sum(r["pinn_test_rmse"] < r["tikhonov_test_rmse"] for r in rows)
        lines += [f"PINN лучше по тестовому RMSE в {wins}/{len(rows)} случаев.", "",
                  f"Средний тестовый RMSE: Тихонов {np.mean([r['tikhonov_test_rmse'] for r in rows]):.5f}, "
                  f"PINN {np.mean([r['pinn_test_rmse'] for r in rows]):.5f}.", "",
                  f"Средний полный Fit RMSE: Тихонов {np.mean([r['tikhonov_rmse'] for r in rows]):.5f}, "
                  f"PINN {np.mean([r['pinn_rmse'] for r in rows]):.5f}.", "",
                  f"Численный нижний ориентир полного RMSE для произвольного неотрицательного f и c "
                  f"с тем же дискретным ядром: {np.mean([r['positive_fit_floor'] for r in rows]):.5f}. "
                  "Это подгонка ВСЕХ точек без регуляризации, не тестовая оценка и не физическая истина.", ""]
    lines += ["| T, K | Fit RMSE: Тихонов | Fit RMSE: PINN | Test RMSE: Тихонов | Test RMSE: PINN | Модель |",
              "|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['temperature_K']:.2f} | {r['tikhonov_rmse']:.5f} | {r['pinn_rmse']:.5f} | "
                     f"{r['tikhonov_test_rmse']:.5f} | {r['pinn_test_rmse']:.5f} | {r['representation']} |")
    if rows:
        lines += loss_table(rows)
        lines += preprocessing_table(rows)
        lines += tail_table(rows)
        lines += ["", "## TEST: центр, плечи и фон", "",
                  "Области определяются координатами, не интенсивностями. Центр: |B−BL|<0.01 Тл; "
                  "плечи: 0.01≤|B−BL|<0.05; фон: остальное. Число TEST-точек мало: сравнение диагностическое.", "",
                  "| T, K | TEST точек центр/плечи/фон | PINN центр | PINN плечи | PINN фон | Тихонов центр | Тихонов плечи | Тихонов фон |",
                  "|---:|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            def display(value):
                return "—" if not np.isfinite(value) else f"{value:.5g}"
            counts = "/".join(str(r.get(f"test_{region}_points",0)) for region in ("center","shoulders","background"))
            values = [display(r.get(f"{method}_test_{region}_rmse",np.nan))
                      for method in ("pinn","tikhonov") for region in ("center","shoulders","background")]
            lines.append(f"| {r['temperature_K']:.2f} | {counts} | " + " | ".join(values) + " |")
        lines += ["", "## Гладкость локального распределения", "",
                  "Энергия кривизны нормирована на mean(q²) и сравнивается на одинаковых 70 узлах; "
                  "это диагностика, не дополнительный штраф в Loss. Сеть внутри Loss использует плотную сетку. "
                  "Кривизна растёт и у корректного узкого одиночного пика: по одному этому числу нельзя "
                  "объявить распределение шумным. На отдельных PNG показаны полный refit, отдельный "
                  "train+validation спектр и его ошибки именно на выделенных исходных TEST-точках.", "",
                  "| T, K | Кривизна: Тихонов | Кривизна: PINN | Минимум g_hat | Фон c |",
                  "|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['temperature_K']:.2f} | {r['tikhonov_roughness']:.2f} | {r['pinn_roughness']:.2f} | "
                         f"{r['minimum_prediction']:.5f} | {r['pinn_background']:.5f} |")
    lines += ["", "Истинное распределение реальных локальных полей неизвестно. Гладкость и малый RMSE "
              "не доказывают физическую правильность. Сеть обучается отдельно для каждой температуры. "
              "Фон PINN теперь неотрицателен; фон оригинального Тихонова оставлен свободным, как в дипломе.",
              "", "Сохраняются только PNG и report.md. Этот отчёт и общая картинка обновляются после каждого спектра."]
    write_report(args.output, lines)


def _benchmark_item(item, args):
    grid = np.linspace(1e-6, .2, 70)
    rows = []
    name = f"{item.temperature:.2f}K"
    print(name, flush=True)
    seed = args.seed + int(round(100 * item.temperature))
    target = normalized(item.intensity)
    tik, tik_density, pinn, tests = compare_spectrum(
        item.field, target, grid, args.output, name, seed, args,
    )
    tik_shape, pinn_shape = shape_metrics(tik_density, grid), shape_metrics(pinn.checkpoint["benchmark_grid_distribution"], grid)
    rows.append({"name": name, "temperature_K": item.temperature, "points": len(item.field),
                 "tikhonov_rmse": float(np.sqrt(np.mean((tik.spectrum - target)**2))),
                 "pinn_rmse": float(np.sqrt(np.mean((pinn.spectrum - target)**2))),
                 "pinn_background": pinn.background, "minimum_prediction": float(pinn.spectrum.min()),
                 **tests, "tikhonov_roughness": tik_shape["roughness"],
                 "pinn_roughness": pinn_shape["roughness"], **selection_row(pinn), "seed": seed})
    return rows[0]


def main():
    parser = argparse.ArgumentParser(description="Positive inverse model vs diploma Tikhonov: real FieldSweep")
    parser.add_argument("--data", type=Path, default=Path("test_data"))
    parser.add_argument("--output", type=Path, default=Path("pinn/results_real"))
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--temperatures", nargs="+", type=float, default=None)
    add_training_arguments(parser, adam_steps=1200, lbfgs_steps=120,
                           integration_points=70, quadrature="cell")
    args = parser.parse_args()
    validate_arguments(parser, args)
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    spectra = load_all_field_sweeps(args.data)
    if args.temperatures:
        spectra = [s for s in spectra if np.any(np.isclose(s.temperature, args.temperatures))]
        # Scheduling only: honour an explicitly requested diagnostic order.
        spectra.sort(key=lambda s:next(i for i,t in enumerate(args.temperatures) if np.isclose(s.temperature,t)))
    if args.limit:
        spectra = spectra[:args.limit]
    if not spectra:
        parser.error("No experimental spectra matched the requested temperatures")
    args.output.mkdir(parents=True, exist_ok=True)
    grid = np.linspace(1e-6, .2, 70)
    rows, start = [], timestamp()
    names = [f"{s.temperature:.2f}K" for s in spectra]
    save_real_summary(args, start, names, rows, "выполняется")
    try:
        for row in benchmark_tasks(_benchmark_item, spectra, args):
            rows.append(row)
            rows.sort(key=lambda row:row["temperature_K"])
            save_real_summary(args, start, names, rows, "выполняется")
    except BaseException as error:
        save_real_summary(args, start, names, rows, f"прерван: {type(error).__name__}")
        raise
    save_real_summary(args, start, names, rows, "завершён")
    print(f"Results written to {args.output}", flush=True)


if __name__ == "__main__":
    main()
