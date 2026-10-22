from __future__ import annotations

import argparse
import csv
import re
import os
import shutil
from pathlib import Path


def read_completed_report(path):
    content=path.read_text(encoding="utf-8")
    if "Статус: **завершён**" not in content:
        raise ValueError(f"Incomplete benchmark: {path}")
    version=re.search(r"Версия: \*\*(.*?)\*\*; SHA256 кода при запуске: ([a-f0-9]+)",content)
    if version is None: raise ValueError("Missing version/hash")
    metrics={};shape={}
    for line in content.splitlines():
        if not line.startswith("| "): continue
        p=[v.strip() for v in line.strip().strip("|").split("|")]
        if len(p)==7 and p[1] in ("PINN","Tikhonov (diploma)"):
            metrics[p[0],p[1]]=list(map(float,p[2:]))
        if len(p)==8 and p[1] in ("PINN","Tikhonov (diploma)"):
            shape[p[0],p[1]]=list(map(float,p[2:]))
    if not metrics: raise ValueError("Missing synthetic metrics")
    return version.groups(),metrics,shape


def publish_comparison(report, baseline, output):
    from .synthetic import SYNTHETIC_KINDS
    from .run_benchmark import write_report,timestamp
    (version,code),new,shape=read_completed_report(report)
    (baseline_version,_),old,_=read_completed_report(baseline)
    names=list(SYNTHETIC_KINDS)
    for name in names:
        for method in ("PINN","Tikhonov (diploma)"):
            if (name,method) not in new or (name,method) not in old:
                raise ValueError(f"Missing matched case {name}/{method}")
        if not (report.parent/f"{name}.png").is_file(): raise ValueError(f"Missing PNG {name}")
    output.mkdir(parents=True,exist_ok=True)
    lines=["# PINN vs Тихонов: симуляционные спектры", "",
           f"Версия: **{version}**; SHA256 кода при запуске: {code}.", "",
           f"Статус: **завершён**. Готово {len(names)}/{len(names)}. Обновлено: {timestamp()}.", "",
           "Один алгоритм и MLP2×32 для всех профилей; нет ограничений числа максимумов. "
           "Полная инверсия использует ВСЕ исходные точки и точный PCHIP без smoothing/clipping. "
           "Loss сохраняет отдельную ошибку на исходных наблюдениях. Плотные spline-точки — ориентир, не новые независимые измерения.", "",
           "Шум σ=.005; исходные noise/split seed сохранены. Конфигурации/начальные seed взяты "
           "из завершённого подбора v9.9, не из истинных f или TEST. Test RMSE — отдельная "
           "held-out проверка с собственным сплайном без TEST-интенсивностей.", "",
           "| Профиль | Метод | f, rel. L2 | Fit RMSE | Clean RMSE | Test RMSE | Кривизна (70 узлов) |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for name in names:
        for method in ("Tikhonov (diploma)","PINN"):
            v=new[name,method]
            lines.append(f"| {name} | {method} | {v[0]:.4f} | {v[1]:.5f} | {v[2]:.5f} | {v[3]:.5f} | {v[4]:.2f} |")
    lines += ["", f"## Сравнение с v{baseline_version}", "",
              f"| Профиль | f L2 v{baseline_version} | f L2 v{version} | Test v{baseline_version} | Test v{version} |",
              "|---|---:|---:|---:|---:|"]
    for name in names:
        a,b=old[name,"PINN"],new[name,"PINN"]
        lines.append(f"| {name} | {a[0]:.4f} | {b[0]:.4f} | {a[3]:.5f} | {b[3]:.5f} |")
    for method in ("PINN","Tikhonov (diploma)"):
        mean=lambda index:sum(new[name,method][index] for name in names)/len(names)
        lines += ["", f"{method}: средний Test RMSE={mean(3):.5f}; средняя относительная L2-ошибка f={mean(0):.4f}."]
    lines += ["", "## Качество формы известного f (НЕ используется для подбора)", "",
              "| Профиль | Метод | W1, Тл | Ошибка центра пика, Тл | Ошибка FWHM, Тл | Лишних пиков | Пропущенных пиков | Ошибка tail mass |",
              "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name in names:
        for method in ("Tikhonov (diploma)","PINN"):
            v=shape[name,method]
            lines.append(f"| {name} | {method} | {v[0]:.7g} | {v[1]:.7g} | {v[2]:.7g} | {int(v[3])} | {int(v[4])} | {v[5]:.7g} |")
    lines += ["", "## Ограничения и протокол", "",
              "Дельта — узкий пик на конечной сетке, не буквальное распределение Дирака. "
              "Сглаживание округляет ступени и может расширять узкие пики. "
              "Генерация и инверсия используют одну трапецеидальную70-точечную дискретизацию (inverse crime): "
              "это НЕ независимая проверка точности физического оператора. Один шумовой seed не даёт статистической гарантии.", "",
              f"[Полный протокол]({Path(os.path.relpath(report,output)).as_posix()}), "
              f"[сопоставимая v{baseline_version}]({Path(os.path.relpath(baseline,output)).as_posix()}).", "",
              "В папке только PNG и сравнительный report.md."]
    for name in names:
        source=report.parent/f"{name}.png"
        if source.resolve()!=(output/source.name).resolve(): shutil.copyfile(source,output/source.name)
    write_report(output,lines)
    print(f"Published {len(names)} synthetic cases to {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Merge one-case synthetic benchmark reports")
    parser.add_argument("--input", type=Path, default=Path("pinn/results_v2"))
    parser.add_argument("--report",type=Path)
    parser.add_argument("--baseline",type=Path,default=Path("pinn/archive/v99_experiment/uniform_synthetic/report.md"))
    parser.add_argument("--output",type=Path,default=Path("pinn/results"))
    args = parser.parse_args()
    if args.report:
        publish_comparison(args.report,args.baseline,args.output)
        return
    rows: list[dict[str, str]] = []
    for path in args.input.glob("*/metrics.csv"):
        with path.open(encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    if not rows:
        raise FileNotFoundError(f"No one-case metrics under {args.input}")
    order = ["gaussian", "lorentzian", "mixture", "double_gaussian", "edge_peak", "step", "delta"]
    rows.sort(key=lambda row: (order.index(row["case"]), row["method"]))
    with (args.input / "metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = [
        "# Expanded synthetic benchmark: PINN vs diploma Tikhonov",
        "",
        "Gaussian noise standard deviation: 0.005 of the normalized spectral amplitude.",
        "Tikhonov reproduces the exact discrete implementation in `reconstruct_field_distribution.py`.",
        "",
        "| Case | Method | distribution rel. L2 | spectrum RMSE, clean | W1, T |",
        "|---|---|---:|---:|---:|",
    ]
    report.extend(
        f"| {row['case']} | {row['method']} | {float(row['distribution_rel_l2']):.4f} | {float(row['spectrum_rmse_clean']):.5f} | {float(row['wasserstein_1_tesla']):.6f} |"
        for row in rows
    )
    report.extend([
        "",
        "PINN has lower distribution error for the discontinuous step and a marginally lower distribution L2 error for the delta peak; on the delta spectrum Tikhonov has a slightly lower forward RMSE. Tikhonov is superior for the smooth Gaussian, Lorentzian, mixture, double-Gaussian and edge-peak cases in this single-spectrum formulation.",
        "This indicates that the present value of PINN is not a universally better single-spectrum regularizer. Its intended advantage must be tested in the next version: one shared f(B_loc, T) model across temperatures.",
    ])
    (args.input / "report.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Merged {len(rows)} rows into {args.input}")


if __name__ == "__main__":
    main()
