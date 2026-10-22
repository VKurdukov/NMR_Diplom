from __future__ import annotations

import argparse
import csv
import re
import shutil
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read_completed_report(path):
    """Read current PNG/report-only benchmarks; never manufacture metric rows."""
    content=path.read_text(encoding="utf-8")
    if "Статус: **завершён**" not in content:
        raise ValueError(f"Incomplete benchmark: {path}")
    version=re.search(r"Версия: \*\*(.*?)\*\*; SHA256 кода при запуске: ([a-f0-9]+)",content)
    if version is None:
        raise ValueError(f"Missing version/hash: {path}")
    rows=[]
    for line in content.splitlines():
        columns=[v.strip() for v in line.strip().strip("|").split("|")]
        if len(columns)==6 and re.fullmatch(r"\d+\.\d+",columns[0]) and columns[5].startswith("MLP"):
            values=list(map(float,columns[:5]))
            rows.append(dict(zip(("temperature_K","tikhonov_rmse","pinn_rmse","tikhonov_test_rmse","pinn_test_rmse"),values),
                             representation=columns[5],source=path))
    if not rows:
        raise ValueError(f"No real-spectrum table: {path}")
    return version.groups(),rows


def merge_completed_reports(reports, output, baseline, expected_count):
    """Publish completed groups as one comparison: PNG + Markdown only."""
    rows=[]; versions=[]
    for path in reports:
        version,group=read_completed_report(path)
        versions.append(version);rows.extend(group)
    if len(set(versions))!=1:
        raise ValueError("Cannot merge different model versions/code hashes")
    rows.sort(key=lambda r:r["temperature_K"])
    if len({r["temperature_K"] for r in rows})!=len(rows) or len(rows)!=expected_count:
        raise ValueError(f"Expected {expected_count} unique temperatures, found {len(rows)} rows / {len({r['temperature_K'] for r in rows})} unique")
    old={} if baseline is None else {r["temperature_K"]:r for r in read_completed_report(baseline)[1]}
    baseline_version="unknown" if baseline is None else read_completed_report(baseline)[0][0]
    if baseline is not None and set(old)!={r["temperature_K"] for r in rows}:
        raise ValueError("Baseline temperatures do not match")
    sources=[(r["source"].parent/f"{r['temperature_K']:.2f}K.png") for r in rows]
    if not all(p.is_file() for p in sources):
        raise ValueError("A completed report is missing its PNG")
    output.mkdir(parents=True,exist_ok=True)
    from .run_benchmark import timestamp, write_report, save_figure
    version,code=versions[0]
    lines=["# Полное восстановление ЯМР-спектров: сравнение версий", "",
           f"Версия: **{version}**; SHA256 кода при запуске: {code}.", "",
           f"Статус: **завершён**. Готово {len(rows)}/{len(rows)}. Обновлено: {timestamp()}.", "",
           "Одна MLP2×32 и один алгоритм для ВСЕХ температур. Никаких температурных ветвей, "
           "заданного числа максимумов или фильтрации распределений после обучения.", "",
           "Полная инверсия использует ВСЕ исходные измерения и точный PCHIP через ВСЕ неизменённые узлы. "
           "Full Fit RMSE — воспроизведение известного спектра. Отдельный Test RMSE получен другим refit "
           "по TRAIN+VALIDATION и его собственному сплайну без TEST; оценивается только на исходных TEST-точках. "
           "Эти два результата не смешиваются. Синие кривые на PNG — полная инверсия, фиолетовые — held-out refit.", "",
           "Предложение нового центра проверяется текущим регуляризованным inverse-teacher и принимается "
           "только при улучшении сверх noise/model-error допуска; иначе остаётся предыдущий центр. "
           "Same-mask путь сильное→выбранное λ сравнивается с fresh при одном финальном λ/Loss: "
           "минимальная кривизна только в явном допуске одновременно по Loss и data MSE. Дополнительный spline-вес не ниже .01. "
           "Исходный Тихонов не изменён. Разбиения, шум и начальные seed совпадают с baseline v9.9.", "",
           "Для этого парного прогона конфигурации и выбранные seed автоматически прочитаны из завершённого "
           "подбора v9.9 через --selection-cache. Это не новый полный поиск гиперпараметров: "
           "проверяется изменение окончательного восстановления при прежних настройках. "
           "Веса окончательных MLP обучены заново. Обычный запуск без cache выполняет подбор самостоятельно.", ""]
    for label,key in (("Full Fit RMSE","pinn_rmse"),("Test RMSE","pinn_test_rmse")):
        mean=np.mean([r[key] for r in rows])
        previous=f"; v{baseline_version}={np.mean([old[r['temperature_K']][key] for r in rows]):.5f}" if old else ""
        lines += [f"Средний {label}: v{version}={mean:.5f}{previous}.", ""]
    wins=sum(r["pinn_test_rmse"]<r["tikhonov_test_rmse"] for r in rows)
    lines += [f"Test RMSE ниже исходного Тихонова в {wins}/{len(rows)} случаях.", "",
              "| T, K | Fit RMSE: Тихонов | Fit RMSE: PINN | Test RMSE: Тихонов | Test RMSE: PINN | Модель |",
              "|---:|---:|---:|---:|---:|---|"]
    for r in rows:
        lines.append(f"| {r['temperature_K']:.2f} | {r['tikhonov_rmse']:.5f} | {r['pinn_rmse']:.5f} | "
                     f"{r['tikhonov_test_rmse']:.5f} | {r['pinn_test_rmse']:.5f} | {r['representation']} |")
    lines += ["", f"## Сравнение с сохранённой v{baseline_version}", "",
              f"| T, K | Fit v{baseline_version} | Fit v{version} | Test v{baseline_version} | Test v{version} | Test Тихонов |",
              "|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        before=old.get(r["temperature_K"],{})
        lines.append(f"| {r['temperature_K']:.2f} | {before.get('pinn_rmse',float('nan')):.5f} | {r['pinn_rmse']:.5f} | "
                     f"{before.get('pinn_test_rmse',float('nan')):.5f} | {r['pinn_test_rmse']:.5f} | {r['tikhonov_test_rmse']:.5f} |")
    lines += ["", "## Полные протоколы обучения", ""]
    for path in reports:
        link=Path(os.path.relpath(path,output)).as_posix()
        lines.append(f"- [{path.parent.name}: параметры, Loss, центры, исходные узлы]({link}).")
    if baseline is not None:
        lines.append(f"- [Архив v{baseline_version}]({Path(os.path.relpath(baseline,output)).as_posix()}).")
    if version=="9.11":
        lines += ["", "## Дополнительное исправление v9.11", "",
            "Проверяется сходимость интеграла ТОЙ ЖЕ непрерывной MLP с замороженными A/c/нормировкой. "
            "Если численная ошибка превышает max(model_error,3*sigma_current), выполняется новый путь λ "
            "на уточнённой сетке. Разные λ сравниваются по общему fidelity без λ₂R, с выбором меньшей "
            "кривизны в noise²+model_error² допуске. Число пиков и температура не участвуют. "
            "Если исходная квадратура достаточно точна, прежний результат сохраняется."]
    lines += ["", "## Ограничения", "",
              "Гладкость и малый RMSE измеряемого g не доказывают истинность распределения f. "
              "Для реальных данных истинное f неизвестно. Точная интерполяция сохраняет исходный шум, "
              "а не создаёт новые независимые измерения. Этот набор уже использован при разработке и не является blind test.", "",
              "В этой папке сохраняются только картинки и данный сравнительный отчёт."]
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    temps=[r["temperature_K"] for r in rows]
    for ax,key in zip(axes,("pinn_rmse","pinn_test_rmse")):
        ax.plot(temps,[r[key] for r in rows],"o-",label=f"v{version}")
        if old: ax.plot(temps,[old[t][key] for t in temps],"o--",label=f"v{baseline_version}")
        tik_key="tikhonov_rmse" if key=="pinn_rmse" else "tikhonov_test_rmse"
        ax.plot(temps,[r[tik_key] for r in rows],"o:",label="Tikhonov (original)")
        ax.set(xlabel="Temperature, K",ylabel="RMSE",title="ALL measurements: reconstruction" if key=="pinn_rmse" else "Original held-out TEST")
        ax.grid(alpha=.25);ax.legend()
    fig.suptitle(f"v{version} [{code}]: {len(rows)} temperatures, common algorithm")
    fig.tight_layout()
    save_figure(fig,output/"rmse_by_temperature.png");plt.close(fig)
    for source in sources:
        if source.resolve()!=(output/source.name).resolve(): shutil.copyfile(source,output/source.name)
    write_report(output,lines)
    print(f"Published {len(rows)} completed temperatures to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge grouped experimental PINN results")
    parser.add_argument("--input", type=Path, default=Path("pinn/results_real_v3"))
    parser.add_argument("--reports",type=Path,nargs="+",help="Merge completed modern Markdown benchmark groups, no CSV")
    parser.add_argument("--output",type=Path,default=Path("pinn/results_real"))
    parser.add_argument("--baseline",type=Path)
    parser.add_argument("--expected-count",type=int,default=22)
    args = parser.parse_args()
    if args.reports:
        merge_completed_reports(args.reports,args.output,args.baseline,args.expected_count)
        return
    rows: list[dict[str, str]] = []
    for path in args.input.glob("group_*/metrics.csv"):
        with path.open(encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise FileNotFoundError(f"No group metrics in {args.input}")
    rows.sort(key=lambda row: float(row["temperature_K"]))
    fields = list(rows[0])
    with (args.input / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    temperature = np.asarray([float(row["temperature_K"]) for row in rows])
    tikhonov = np.asarray([float(row["tikhonov_rmse"]) for row in rows])
    pinn = np.asarray([float(row["pinn_rmse"]) for row in rows])
    relative_gain = 100 * (tikhonov - pinn) / tikhonov
    figure, axis = plt.subplots(figsize=(8.5, 5))
    axis.plot(temperature, tikhonov, "o--", label="Tikhonov (diploma)")
    axis.plot(temperature, pinn, "o-", label="PINN")
    axis.set(xlabel="Temperature, K", ylabel="RMSE of normalized spectrum", title="Experimental FieldSweep reconstruction")
    axis.grid(alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(args.input / "rmse_by_temperature.png", dpi=180)
    plt.close(figure)

    report = [
        "# FieldSweep: PINN vs diploma Tikhonov",
        "",
        "All 22 spectra in `test_data` were fitted independently after normalization by each spectrum's maximum intensity.",
        "The Tikhonov baseline exactly reproduces `reconstruct_field_distribution.py`: 70 nodes from 1e-6 to 0.2 T, unweighted kernel, its N×N second-difference penalty, non-negativity, free background, and its GCV rule over 1…1e10.",
        "PINN uses the same no-convolution NMR kernel, but represents a positive normalized density and evaluates the integral with quadrature. Its singular first numerical node is fixed to zero because the analytical kernel contains 1/B_loc there.",
        "",
        f"PINN has lower in-sample spectral RMSE in {np.sum(pinn < tikhonov)} of {len(rows)} temperatures.",
        f"Mean relative RMSE reduction: {np.mean(relative_gain):.2f}%; median: {np.median(relative_gain):.2f}%.",
        "This is an in-sample fit comparison, not evidence by itself that PINN recovers the physically true distribution; synthetic and held-out tests remain necessary.",
        "",
        "| T, K | points | Tikhonov RMSE | PINN RMSE | reduction | lambda |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    report.extend(
        f"| {float(row['temperature_K']):.2f} | {row['points']} | {float(row['tikhonov_rmse']):.5f} | {float(row['pinn_rmse']):.5f} | {100 * (float(row['tikhonov_rmse']) - float(row['pinn_rmse'])) / float(row['tikhonov_rmse']):.2f}% | {float(row['tikhonov_lambda']):.3e} |"
        for row in rows
    )
    (args.input / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Merged {len(rows)} temperatures into {args.input}")


if __name__ == "__main__":
    main()

