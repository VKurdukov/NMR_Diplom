from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import lsq_linear

from .kernel import build_cell_integrated_matrix, build_forward_matrix, nmr_kernel, trapezoid_weights
from .config import COMMON_DEFAULTS, ENTRY_DEFAULTS, CONFIG_REVISION, SOLVER, launch_defaults
from .diagnostics import TRAINING_DIAGNOSTIC_FIELDS, ENSEMBLE_FIELDS, validate_diagnostic_options
from .synthetic import all_cases, SYNTHETIC_KINDS
from .tikhonov import solve_tikhonov_diploma
from .train import (ARCHITECTURE_CANDIDATES, CURVATURE_CANDIDATES,
                    LEARNING_RATE_CANDIDATES, TAIL_CANDIDATES, MODEL_VERSION,
                    SPLINE_WEIGHT_CANDIDATES, STABLE_ARCHITECTURES, STABLE_CURVATURE_CANDIDATES, STABLE_SPLINE_WEIGHT_CANDIDATES,
                    TrainingConfig, fit_with_validation, shape_metrics, density_wasserstein, checkpoint_density)
from .train import RESOLUTION_CURVATURE_CANDIDATES, TV2_CURVATURE_CANDIDATES, LOG_MASS_CURVATURE_CANDIDATES


def relative_l2(truth, estimate, weights) -> float:
    return float(np.sqrt(np.sum((truth - estimate)**2 * weights) / np.sum(truth**2 * weights)))


def wasserstein_1(truth, estimate, grid) -> float:
    return density_wasserstein(truth, estimate, grid)


def distribution_features(values, grid):
    """Resolution-dependent diagnostics, NOT proof that a real peak is physical."""
    from scipy.signal import find_peaks
    values = np.maximum(np.asarray(values,dtype=float),0.)
    weights = trapezoid_weights(grid)
    mass = max(float(values@weights),1e-20)
    density = values/mass
    peaks,_ = find_peaks(density,prominence=.05*float(density.max()))
    dominant = int(np.argmax(density))
    half = density[dominant]/2
    left = dominant
    while left>0 and density[left]>=half:
        left -= 1
    right = dominant
    while right<len(grid)-1 and density[right]>=half:
        right += 1
    width = np.nan
    if density[left]<half and density[right]<half:
        lower = np.interp(half,density[left:left+2],grid[left:left+2])
        upper = np.interp(half,density[right-1:right+1][::-1],grid[right-1:right+1][::-1])
        width = float(upper-lower)
    mean = float((density*grid)@weights)
    return {"peak_count":len(peaks),"peak_position":float(grid[dominant]),
            "peak_width":width,
            "mean_field":mean,"std_field":float(np.sqrt((density*(grid-mean)**2)@weights)),
            "peaks":np.asarray(grid)[peaks].tolist()}


def timestamp():
    return datetime.now(timezone(timedelta(hours=3))).isoformat(timespec="seconds")


def source_fingerprint():
    folder = Path(__file__).resolve().parent
    digest = sha256()
    for name in ("config.py", "diagnostics.py", "model.py", "train.py", "kernel.py", "tikhonov.py", "synthetic.py", "data.py",
                 "run_benchmark.py", "benchmark_real.py"):
        digest.update(name.encode())
        digest.update((folder / name).read_bytes())
    return digest.hexdigest()[:12]


def write_report(output, lines):
    # Atomic replacement prevents a half-written report on interruption.
    path = output / "report.md"
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    temporary.replace(path)


def save_figure(figure, path):
    temporary = path.with_suffix(".png.tmp")
    figure.savefig(temporary, format="png", dpi=160)
    temporary.replace(path)
    plt.close(figure)


def model_label(pinn):
    cfg = pinn.config
    coordinate = getattr(cfg, "coordinate", "linear")
    return f"MLP ({cfg.depth} x {cfg.hidden}, {cfg.activation}, {coordinate} input, {cfg.output} output)"


def density_summary(density, grid):
    """Fixed-domain diagnostics, not an assertion that all tail mass is wrong."""
    weights = trapezoid_weights(grid)
    mass = float(np.dot(density, weights))
    if mass <= 0:
        return {"moment2": np.nan, "tail_mass": np.nan, "terminal_value": float(density[-1])}
    x = (grid - grid[0]) / (grid[-1] - grid[0])
    probability = density * weights / mass
    return {"moment2": float(np.dot(x**2, probability)),
            "tail_mass": float(probability[x >= .5].sum()),
            "terminal_value": float(density[-1])}


def positive_fit_floor(forward, target):
    """Full-data lower bound for this positive kernel, NOT a test score."""
    matrix = np.column_stack([forward, np.ones(len(target))])
    # TRF can stop without convergence for this dense, underdetermined matrix.
    # A feasible iterate is NOT an optimum or a lower bound on other fits.
    solution = lsq_linear(matrix, target, bounds=(0., np.inf), method="bvls",
                          tol=1e-12, max_iter=1000)
    if not solution.success or not np.isfinite(solution.x).all():
        raise RuntimeError("Nonnegative full-fit diagnostic did not converge")
    return float(np.sqrt(np.mean((matrix @ solution.x - target)**2)))


def cached_selection(path):
    """Reuse validated DATA-selected settings, not hand-written temperature rules."""
    import re
    content=Path(path).read_text(encoding="utf-8")
    if "Статус: **завершён**" not in content:
        raise ValueError("Selection cache must be a completed benchmark report")
    result={}
    seeds={}
    for line in content.splitlines():
        if not line.startswith("| "): continue
        p=[v.strip() for v in line.strip().strip("|").split("|")]
        if len(p)==7 and p[1].startswith("MLP ("):
            shape=re.search(r"MLP \((\d+) x (\d+), (tanh|silu), (linear|log) input",p[1])
            if shape is None or float(p[5])!=0.:
                raise ValueError("Cache requires plain MLP and zero tail penalty")
            depth,hidden,activation,coordinate=shape.groups()
            result[p[0]]=dict(depth=int(depth),hidden=int(hidden),activation=activation,coordinate=coordinate,
                              learning_rate=float(p[3]),smooth_weight=float(p[4]),tail_weight=0.,spline_weight=float(p[6]))
        if len(p)==5 and p[1].isdigit() and p[2].isdigit():
            seeds[p[0]]=int(p[2])
    if not result or set(result)!=set(seeds):
        raise ValueError("Cache is missing configurations or selected initialization seeds")
    return {name:dict(cfg,selected_seed=seeds[name]) for name,cfg in result.items()}


def compare_spectrum(field, target, grid, output, name, seed, args, truth=None, clean=None):
    """Both methods retain the original unbroadened physical kernel."""
    if getattr(args,"selection_cache",None):
        from argparse import Namespace
        if args.refit_policy not in ("consistent","resolved"):
            raise ValueError("Cached selection requires the independent consistent refit")
        record=cached_selection(args.selection_cache)[name]
        args=Namespace(**vars(args))
        for key,value in record.items():
            if key!="selected_seed": setattr(args,key,value)
        args.curvature_candidates=None
        args.init_seed=record["selected_seed"]-(seed-args.seed)
        args.restarts=1
        print(f"{name}: reusing validated configuration/seed from {args.selection_cache}",flush=True)
    kernel = nmr_kernel(field, grid)
    pinn_grid = np.linspace(grid[0], grid[-1], args.integration_points)
    operator = build_cell_integrated_matrix if args.quadrature == "cell" else build_forward_matrix
    forward = operator(field, pinn_grid)
    tik = solve_tikhonov_diploma(kernel, target)
    print(f"{name}: positive inverse model; architecture/loss validation", flush=True)
    offset = seed - args.seed
    split_seed = seed if args.split_seed is None else args.split_seed + offset
    init_seed = seed if args.init_seed is None else args.init_seed + offset
    pinn, held_prediction, (_, _, test) = fit_with_validation(
        forward, target, pinn_grid, seed, args.adam_steps, args.lbfgs_steps,
        smooth_weight=args.smooth_weight, tail_weight=args.tail_weight,
        hidden=args.hidden, depth=args.depth, activation=args.activation,
        learning_rate=args.learning_rate, field=field, anchor_center=args.anchor_center,
        spline_weight=args.spline_weight, spline_points=args.spline_points,
        spline_smoothing=args.spline_smoothing, pretrain_steps=args.pretrain_steps,
        split_seed=split_seed, init_seed=init_seed, restarts=args.restarts,
        coordinate=args.coordinate, coordinate_scale=args.coordinate_scale,
        selection=getattr(args,"selection","legacy"),cv_folds=getattr(args,"cv_folds",3),
        stability_samples=getattr(args,"stability_samples",3),
        adaptive_curvature=getattr(args,"adaptive_curvature",False),adaptive_floor=getattr(args,"adaptive_floor",.2),
        refit_pretrain_steps=getattr(args,"refit_pretrain_steps",1000),
        noise_std=getattr(args,"measurement_noise",None) if getattr(args,"measurement_noise",None) is not None else getattr(args,"noise",None),
        mesh_check=getattr(args,"mesh_check",True),grid_forward_builder=lambda values,local:operator(values,local),
        forward_builder=lambda values: operator(values, pinn_grid),
        curvature_method=getattr(args,"curvature_method","finite_difference"),
        model_error=getattr(args,"model_error",0.),center_bound=getattr(args,"center_bound",0.),
        center_prior_std=getattr(args,"center_prior_std",.0015),
        shift_forward_builder=lambda values,local,shift:operator(values,local,.72525+shift),
        curvature_candidates=getattr(args,"curvature_candidates",None),
        center_mode=getattr(args,"center_mode","legacy"),continuation=getattr(args,"continuation",False),
        candidate_validation=getattr(args,"candidate_validation",False),
        output=getattr(args,"output_activation","softplus"),
        cv_discrepancy=getattr(args,"cv_discrepancy",False),
        reliability=getattr(args,"reliability",False),
        curvature_penalty=getattr(args,"curvature_penalty","l2"),curvature_epsilon=getattr(args,"curvature_epsilon",1.),
        regularization_coordinate=getattr(args,"regularization_coordinate","physical"),
        full_regularization_grid=getattr(args,"full_regularization_grid",False),
        selection_rule=getattr(args,"selection_rule","fidelity"),
        spectrum_curvature_weight=getattr(args,"spectrum_curvature_weight",0.),
        discrepancy_factor=getattr(args,"discrepancy_factor",3.),
        refit_policy=getattr(args,"refit_policy","legacy"),
        full_spline_weight=getattr(args,"full_spline_weight",.01),
        diagnostics={key:getattr(args,key) for key in (*TRAINING_DIAGNOSTIC_FIELDS,*ENSEMBLE_FIELDS)
                     if hasattr(args,key)},
    )
    held_tik = solve_tikhonov_diploma(kernel[~test], target[~test])
    tik_held_prediction = kernel @ held_tik.distribution + held_tik.background
    tik_density = tik.distribution / np.dot(tik.distribution, trapezoid_weights(grid))
    pinn_common = checkpoint_density(pinn.checkpoint,grid)
    pinn.checkpoint["benchmark_grid_distribution"] = pinn_common
    pinn.checkpoint["quadrature"] = args.quadrature
    # The diagnostic must use the actual calibrated kernel, not silently compare
    # a shifted MLP with a lower bound for the nominal (different) operator.
    fitted_forward = operator(field, pinn.checkpoint["local_field"], .72525 + pinn.config.field_shift)
    errors = {
        "pinn_test_rmse": float(np.sqrt(np.mean((held_prediction[test] - target[test])**2))),
        "tikhonov_test_rmse": float(np.sqrt(np.mean((tik_held_prediction[test] - target[test])**2))),
        "positive_fit_floor": positive_fit_floor(fitted_forward, target),
        "nominal_positive_fit_floor": positive_fit_floor(forward, target),
        **{f"tikhonov_{key}": value for key, value in density_summary(tik_density, grid).items()},
    }
    for region, mask in (("center",abs(field-.72525)<.01),
                         ("shoulders",(abs(field-.72525)>=.01)&(abs(field-.72525)<.05)),
                         ("background",abs(field-.72525)>=.05)):
        selected = test & mask
        errors[f"test_{region}_points"] = int(selected.sum())
        for method,prediction in (("pinn",held_prediction),("tikhonov",tik_held_prediction)):
            errors[f"{method}_test_{region}_rmse"] = float(np.sqrt(np.mean((prediction[selected]-target[selected])**2))) if selected.any() else np.nan
    features = distribution_features(pinn.dense_distribution,pinn.dense_grid)
    pinn.checkpoint["distribution_features"] = features
    errors.update({f"pinn_{key}":value for key,value in features.items() if key != "peaks"})
    # Preprocessing is a diagnostic, never a substitute for the physical
    # prediction scored on untouched original held-out measurements.
    spline = pinn.checkpoint.get("spline")
    if spline is not None:
        spline_original = spline.get("original_prediction")
        if spline_original is None:
            spline_original = np.interp(field, spline["field"], spline["intensity"])
        errors["spline_fit_rmse"] = float(np.sqrt(np.mean((spline_original - target)**2)))
        if clean is not None:
            errors["spline_clean_rmse"] = float(np.sqrt(np.mean((spline_original - clean)**2)))
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    if truth is not None:
        axes[0, 0].plot(grid, truth, "k-", lw=1.5, label="Truth")
    axes[0, 0].plot(grid, tik_density, "C1--", label="Tikhonov (diploma)")
    density_label = f"Density {model_label(pinn)} (full refit)"
    axes[0, 0].plot(pinn.dense_grid, pinn.dense_distribution, "C0-", label=density_label)
    held_checkpoint=pinn.checkpoint.get("heldout_model")
    if held_checkpoint is not None:
        held_density=checkpoint_density(held_checkpoint,pinn.dense_grid)
        axes[0,0].plot(pinn.dense_grid,held_density,"C4--",lw=1.,label="Density MLP (train+validation; TEST excluded)")
        pinn.checkpoint["held_distribution_features"]=distribution_features(held_density,pinn.dense_grid)
    sensitivity = pinn.checkpoint.get("validation",{}).get("sensitivity")
    if sensitivity is not None and not pinn.checkpoint.get("resolution",{}).get("triggered",False):
        axes[0,0].fill_between(sensitivity["grid"],sensitivity["lower"],sensitivity["upper"],
                              color="C4",alpha=.16,label="TRAIN sensitivity (not confidence interval)")
    axes[0, 0].set(xlabel=r"$B_{loc}$, T", ylabel=r"$f(B_{loc})$, 1/T", title=f"{name}: local density (full / held-out refit)")
    # The same PNG includes a fixed-range tail zoom; zero values are not altered.
    # Do not cover the broad component of f with its own tail inset.
    inset = axes[1, 0].inset_axes([.49, .62, .47, .30])
    tail_maximum = 1e-5
    for tail_grid, tail_density, style in ((grid, tik_density, "C1--"),
                                           (pinn.dense_grid, pinn.dense_distribution, "C0-")):
        tail_mask = (tail_grid >= .1) & (tail_grid <= .2)
        tail_values = tail_density[tail_mask]
        if tail_values.size:
            tail_maximum = max(tail_maximum, float(np.max(tail_values)))
        inset.plot(tail_grid[tail_mask], np.where(tail_values > 0, tail_values, np.nan), style, lw=1)
    if truth is not None:
        tail_mask = (grid >= .1) & (grid <= .2)
        tail_values = truth[tail_mask]
        tail_maximum = max(tail_maximum, float(np.max(tail_values)))
        inset.plot(grid[tail_mask], np.where(tail_values > 0, tail_values, np.nan), "k-", lw=.8)
    inset.set(xlim=(.1, .2), yscale="log", ylim=(1e-8, 1.5 * tail_maximum), xlabel="Tail, T")
    inset.set_title("Right tail (log scale)", fontsize=8)
    inset.tick_params(labelsize=7)
    inset.xaxis.label.set_size(7)
    inset.grid(alpha=.2)
    axes[1, 0].text(.49, .38,
                    f"PINN tail mass (x >= 0.5): {pinn.checkpoint['density_metrics']['tail_mass']:.3g}\n"
                    f"f(B_max) = {pinn.checkpoint['density_metrics']['terminal_value']:.3g}",
                    transform=axes[1, 0].transAxes, fontsize=7)
    axes[0, 1].plot(field, target, "k.", ms=3, label="Measurements")
    axes[0, 1].plot(field[test], target[test], "o", ms=5, mfc="none", mec="C3",
                    label="Original TEST points")
    if clean is not None:
        axes[0, 1].plot(field, clean, color=".5", label="Clean")
    if spline is not None:
        axes[0, 1].plot(spline["field"], spline["intensity"], color="C2", alpha=.65, lw=1,
                        label="PCHIP (ALL original knots)" if pinn.config.interpolate_spline else "Adaptive preprocessing + PCHIP (full-data)")
    physics = pinn.checkpoint.get("physics")
    axes[0, 1].plot(field, tik.spectrum, "C1--", label="Tikhonov: full refit")
    if physics is not None and len(physics.get("field", [])):
        axes[0, 1].plot(physics["field"], physics["prediction"], "C0-", label="PINN: full refit")
        axes[0, 1].plot(field, pinn.spectrum, "C0.", ms=2)
    else:
        axes[0, 1].plot(field, pinn.spectrum, "C0-", label="PINN: full refit")
    held_physics = pinn.checkpoint.get("heldout_model", {}).get("physics", {})
    if len(held_physics.get("field", [])):
        axes[0, 1].plot(held_physics["field"], held_physics["prediction"], "C4--", lw=1.2,
                        label="PINN: train+validation refit")
    else:
        axes[0, 1].plot(field, held_prediction, "C4--", lw=1.2,
                        label="PINN: train+validation refit")
    axes[0, 1].plot(field, tik_held_prediction, color="C1", ls=":", lw=1,
                    label="Tikhonov: train+validation refit")
    axes[0, 1].set(xlabel=r"$B$, T", ylabel="Normalized intensity",
                   title="Full refit vs held-out prediction (physical integral)")
    axes[1, 0].plot(grid, np.gradient(tik_density, grid), "C1--", label="Tikhonov")
    axes[1, 0].plot(pinn.dense_grid, np.gradient(pinn.dense_distribution, pinn.dense_grid), "C0-", label="PINN (dense rendering)")
    axes[1, 0].set(xlabel=r"$B_{loc}$, T", ylabel=r"$df/dB_{loc}$, 1/T$^2$",
                   title="Full-refit derivative (sharp peak is not necessarily noise)")
    axes[1, 1].plot(field, tik.spectrum - target, "C1--", label="Tikhonov: full refit")
    axes[1, 1].plot(field, pinn.spectrum - target, "C0-", label="PINN: full refit")
    axes[1, 1].plot(field[test], held_prediction[test] - target[test], "C3x", ms=5,
                    label="PINN held(TEST) errors")
    axes[1, 1].plot(field[test], tik_held_prediction[test] - target[test], "C1+", ms=5,
                    label="Tikhonov held(TEST) errors")
    axes[1, 1].set(xlabel=r"$B$, T", ylabel="Prediction minus data",
                   title="Full-fit residuals and original TEST errors")
    for axis in axes.flat:
        axis.grid(alpha=.25)
        axis.legend(fontsize=7)
    axes[1,0].legend(fontsize=7,loc="lower right")
    selected_seed = pinn.checkpoint.get("validation", {}).get("selected_restart_seed", init_seed)
    figure.suptitle(f"v{MODEL_VERSION} [{getattr(args,'source_hash','local')}] | {model_label(pinn)} | split={split_seed}; init={selected_seed}", fontsize=9)
    figure.tight_layout()
    save_figure(figure, output / f"{name}.png")
    if pinn.checkpoint.get("gradient_diagnostics") or pinn.checkpoint.get("ensemble"):
        errors["experiment"] = save_experiment_diagnostics(pinn, output, name)
    print(f"{name}: test RMSE PINN={errors['pinn_test_rmse']:.5f}, "
          f"Tikhonov={errors['tikhonov_test_rmse']:.5f}", flush=True)
    return tik, tik_density, pinn, errors


def save_experiment_diagnostics(pinn, output, name):
    """One intentional PNG per case; arrays stay in memory, not CSV/JSON files."""
    figure, axes = plt.subplots(2, 3, figsize=(16, 8))
    summary = {}
    checkpoints = (("full", pinn.checkpoint), ("held", pinn.checkpoint.get("heldout_model", {})))
    for column, (mask_name, checkpoint) in enumerate(checkpoints):
        summary[mask_name] = {}
        gradient = checkpoint.get("gradient_diagnostics")
        axis = axes[0, column]
        if gradient:
            history = gradient["history"]
            for term in history[-1]["terms"]:
                values = [entry["terms"][term]["weighted_norm"] for entry in history]
                if max(values) > 0:
                    axis.semilogy([entry["step"] for entry in history], np.maximum(values,1e-30), label=term)
            axis.legend(fontsize=7)
            summary[mask_name]["gradient"] = dict(
                balance_mode=gradient["balance_mode"], anneal_steps=gradient["anneal_steps"],
                final=history[-1], initial=history[0], final_objective=gradient["final_objective"],
                multiplier_range={term:(min(entry["multipliers"][term] for entry in history),
                                        max(entry["multipliers"][term] for entry in history))
                                  for term in history[-1]["terms"]})
        axis.set(title=f"{mask_name}: weighted gradient L2", xlabel="Adam / final step", ylabel="fit-normalized units")
        axis.grid(alpha=.25)
        ensemble = checkpoint.get("ensemble")
        axis = axes[1, column]
        if ensemble:
            axis.plot(ensemble["grid"], ensemble["baseline"], "k-", label="Selected single MLP")
            groups = {}
            for group, color in (("seed","C0"),("noise","C2")):
                if group not in ensemble["groups"]:
                    continue
                data = ensemble["groups"][group]
                for profile in data["profiles"]:
                    axis.plot(ensemble["grid"], profile, color=color, alpha=.25, lw=.7)
                axis.fill_between(ensemble["grid"], data["lower"], data["upper"],
                                  color=color, alpha=.18, label=f"{group}: min/max sensitivity")
                groups[group] = dict(count=len(data["members"]), members=data["members"],
                                     peak_support=data["peak_support"].tolist(),
                                     reference_peaks=ensemble["reference_peaks"].tolist(),
                                     mean_w1=float(np.mean([row["w1"] for row in data["members"]])))
            summary[mask_name]["ensemble"] = dict(source_points=ensemble["source_points"],
                                                  sigma=ensemble["sigma"], settings=ensemble["settings"], groups=groups)
            axis.legend(fontsize=7)
        axis.set(title=f"{mask_name}: conditional sensitivity (NOT confidence)", xlabel="Local field, T", ylabel="Density, 1/T")
        axis.grid(alpha=.25)
    gradient = pinn.checkpoint.get("gradient_diagnostics")
    if gradient:
        history = gradient["history"]
        for term in history[-1]["terms"]:
            if term not in ("data", "center"):
                axes[0,2].plot([entry["step"] for entry in history],
                               [entry["multipliers"][term] for entry in history], label=term)
        axes[0,2].legend(fontsize=7)
    axes[0,2].set(title="Full: temporary prior multipliers", xlabel="Adam / final step", ylabel="Multiplier (final = 1)")
    axes[0,2].grid(alpha=.25)
    for mask_name, marker in (("full","o"),("held","x")):
        ensemble = summary.get(mask_name,{}).get("ensemble",{})
        for group, data in ensemble.get("groups",{}).items():
            axes[1,2].plot(data["reference_peaks"],data["peak_support"],marker,
                           label=f"{mask_name}/{group}")
    axes[1,2].set(title="Reference-peak persistence (diagnostic only)",
                  xlabel="Local field, T", ylabel="Matched fraction", ylim=(-.05,1.05))
    if axes[1,2].lines:
        positions = np.concatenate([line.get_xdata() for line in axes[1,2].lines])
        if len(positions):
            axes[1,2].set_xlim(max(0.,float(positions.min())-.005),float(positions.max())+.005)
        from matplotlib.ticker import MaxNLocator, FormatStrFormatter
        axes[1,2].xaxis.set_major_locator(MaxNLocator(4))
        axes[1,2].xaxis.set_major_formatter(FormatStrFormatter("%.4f"))
        axes[1,2].legend(fontsize=7)
    axes[1,2].grid(alpha=.25)
    figure.suptitle(f"v{MODEL_VERSION}: {name} | fixed final Loss; independent seed/noise groups", fontsize=10)
    figure.tight_layout()
    save_figure(figure, output / f"{name}_diagnostics.png")
    return summary


def experiment_table(rows):
    selected = [row for row in rows if row.get("experiment")]
    if not selected:
        return []
    lines = ["", "## v9.12: градиенты Loss и временная балансировка", "",
             "L2-нормы относятся к весам MLP и включают chain rule через проекцию A,c. "
             "Доля = норма слагаемого / сумма отдельных норм; при конфликтующих направлениях "
             "она НЕ является долей итогового обновления. Cos<0 означает конфликт с data-градиентом. "
             "Center-prior постоянен по весам MLP: его нулевой градиент ожидаем. "
             "Anneal меняет prior-множители только в начале Adam; финальные веса исходные, "
             "L-BFGS и отбор используют один фиксированный Loss.", "",
             "| Спектр | Набор | Loss | Исходный вес | Финальная норма | Доля норм | Cos с data | Диапазон множителя |",
             "|---|---|---|---:|---:|---:|---:|---|"]
    for row in selected:
        for mask_name, record in row["experiment"].items():
            gradient = record.get("gradient")
            if gradient:
                for term, statistics in gradient["final"]["terms"].items():
                    cosine = statistics["cosine_data"]
                    cosine_text = "—" if cosine is None else f"{cosine:.3f}"
                    low,high = gradient["multiplier_range"][term]
                    lines.append(f"| {row['name']} | {mask_name} | {term} | {statistics['coefficient']:.3g} | "
                                 f"{statistics['weighted_norm']:.4g} | {statistics['norm_share']:.3f} | "
                                 f"{cosine_text} | {low:.3g}…{high:.3g} |")
    lines += ["", "## v9.12: повторяемость распределений и пиков", "",
              "Фиксированы выбранные архитектура/λ/центр/интегральная сетка. Seed-группа использует "
              "те же наблюдения и разные fresh-init. Noise-группа добавляет Gaussian-возмущения "
              "только разрешённым наблюдениям при одном init. Гиперпараметры не подбираются заново. "
              "Для held ни sigma, ни perturbation, ни обучение не используют TEST-интенсивности. "
              "Full использует все данные и НЕ называется held-out оценкой. "
              "Показаны условная чувствительность и min/max, НЕ доверительные интервалы; "
              "добавленный шум не удаляет исходный. Среднее ансамбля не заменяет итоговую MLP. "
              "Неповторяющиеся/новые пики не запрещаются и не фильтруются.", "",
              "| Спектр | Набор | Группа | Fit-ов | Sigma наблюдений | Множитель шума | Средний W1, Тл | Диапазон числа пиков | Повторяемость reference-пиков (Тл: доля) |",
              "|---|---|---|---:|---:|---:|---:|---|---|"]
    for row in selected:
        for mask_name, record in row["experiment"].items():
            ensemble = record.get("ensemble",{})
            for group, data in ensemble.get("groups",{}).items():
                counts = [len(member["peaks"]) for member in data["members"]]
                peaks = "; ".join(f"{position:.4f}: {support:.2f}" for position,support
                                  in zip(data["reference_peaks"],data["peak_support"])) or "нет reference-пиков"
                lines.append(f"| {row['name']} | {mask_name} | {group} | {data['count']} | "
                             f"{ensemble['sigma']:.4g} | {ensemble['settings']['ensemble_noise_scale'] if group=='noise' else 0:g} | {data['mean_w1']:.4g} | "
                             f"{min(counts)}…{max(counts)} | {peaks} |")
    lines += ["", "### Участники диагностических ансамблей (не отбор по TEST)", "",
              "Fit RMSE здесь считается только по разрешённым исходным наблюдениям, "
              "не по TEST. Позиции всех обнаруженных пиков сохраняются независимо от совпадения "
              "с reference; низкая matched-доля может означать сдвиг пика, а не его исчезновение.", "",
              "| Спектр | Набор | Группа | Init seed | Noise seed | Fit RMSE исходных | Fit RMSE возмущённых | W1, Тл | Все позиции пиков, Тл |",
              "|---|---|---|---:|---|---:|---:|---:|---|"]
    for row in selected:
        for mask_name, record in row["experiment"].items():
            for group, data in record.get("ensemble",{}).get("groups",{}).items():
                for member in data["members"]:
                    positions = ", ".join(f"{v:.5f}" for v in member["peaks"]) or "нет"
                    noise_seed = member["noise_seed"] if member["noise_seed"] is not None else "—"
                    lines.append(f"| {row['name']} | {mask_name} | {group} | {member['seed']} | {noise_seed} | "
                                 f"{member['fit_rmse']:.5g} | {member['perturbed_fit_rmse']:.5g} | "
                                 f"{member['w1']:.5g} | {positions} |")
    return lines


def add_training_arguments(parser, adam_steps=None, lbfgs_steps=None,
                           integration_points=None, quadrature=None, *,
                           kind="synthetic", profile="cli"):
    existing_options = {action.dest for action in parser._actions}
    parser.add_argument("--workers",type=int,help="Independent benchmark processes; 1 is sequential")
    parser.add_argument("--selection",choices=("stable","legacy"),
                        help="v8 stability-first radial-CV selection; legacy retains the old bounded search")
    parser.add_argument("--cv-folds",type=int)
    parser.add_argument("--stability-samples",type=int,
                        help="TRAIN-only noise sensitivity after hyperparameter selection; 0 skips it")
    adaptive = parser.add_mutually_exclusive_group()
    adaptive.add_argument("--adaptive-curvature",action="store_true",dest="adaptive_curvature")
    adaptive.add_argument("--no-adaptive-curvature",action="store_false",dest="adaptive_curvature")
    parser.add_argument("--curvature-method",choices=("autodiff","finite_difference"))
    parser.add_argument("--curvature-penalty",choices=("l2","tv2"),
                        help="TV2 penalizes unnecessary bends without prescribing a number of peaks; l2 is v9.7 control")
    parser.add_argument("--curvature-epsilon",type=float,help="Positive smooth-TV2 transition in dimensionless q curvature")
    parser.add_argument("--regularization-coordinate",choices=("physical","log_mass"),
                        help="Curvature of physical q(x), or probability density r(u)=q(x(u))*dx/du in log field")
    parser.add_argument("--refinement-grid",choices=("full","neighbors"),
                        help="Compare ALL proposed lambda levels at equal final budget; neighbors is v9.7 ablation")
    parser.add_argument("--selection-rule",choices=("discrepancy","fidelity"),
                        help="Noise-sized TRAIN guard + one-SE held-out/stability gates; fidelity is v9.6 control")
    parser.add_argument("--spectrum-curvature-weight",type=float,
                        help="Curvature prior on physical Qf at original B coordinates; 0 disables it")
    parser.add_argument("--discrepancy-factor",type=float,
                        help="Allowed TRAIN RMSE factor above best residual/noise floor; common for all spectra")
    parser.add_argument("--model-error",type=float,
                        help="Explicit model-discrepancy allowance as a fraction of TRAIN peak; not estimated from TEST")
    parser.add_argument("--center-bound",type=float,
                        help="Bounded effective reference-field correction in T; 0 preserves nominal operator")
    parser.add_argument("--center-prior-std",type=float,
                        help="Center correction prior scale in T; variance weight from TRAIN observation noise")
    parser.add_argument("--center-mode",choices=("compatible","legacy"),
                        help="Keep nominal center when positive TRAIN fit meets the fixed model-error tolerance")
    parser.add_argument("--no-continuation",action="store_false",dest="continuation",
                        help="Disable descending-lambda within-fold warm continuation")
    parser.add_argument("--no-candidate-validation",action="store_false",dest="candidate_validation",
                        help="Diagnostic: restore the old CV-only hyperparameter choice")
    parser.add_argument("--refit-policy",choices=("resolved","consistent","legacy"),
                        help="Recalibrate and continue on each refit mask with exact PCHIP; legacy reproduces v9.9 refits")
    parser.add_argument("--full-spline-weight",type=float,
                        help="Minimum exact-PCHIP loss weight at consistent refits, common to every spectrum")
    parser.add_argument("--selection-cache",type=Path,
                        help="Reuse hyperparameters and selected seed from a COMPLETED benchmark; no temperature rules")
    parser.add_argument("--no-cv-discrepancy",action="store_false",dest="cv_discrepancy",
                        help="Ablation: old TRAIN-fit gate; default calibrates its tolerance from inner TRAIN-CV")
    parser.add_argument("--no-reliability",action="store_false",dest="reliability",
                        help="Diagnostic: disable fit-first selection and equal-budget refinement")
    parser.add_argument("--adaptive-floor",type=float,
                        help="Minimum local curvature weight, frozen from a smooth TRAIN-only pilot")
    parser.add_argument("--refit-pretrain-steps",type=int,
                        help="Maximum TRAIN-only teacher steps at EVERY stage (historical option name)")
    parser.add_argument("--no-mesh-check",action="store_false",dest="mesh_check")
    parser.add_argument("--measurement-noise",type=float,
                        help="Known observation noise std in target intensity units; otherwise TRAIN-only estimate. Simulation uses --noise.")
    parser.add_argument("--adam-steps", type=int)
    parser.add_argument("--lbfgs-steps", type=int)
    parser.add_argument("--smooth-weight", type=float,
                        help="Fix v5 curvature weight in lambda2*A^2*mean(q''^2), not the v4 weight")
    parser.add_argument("--curvature-candidates", nargs="+", type=float,
                        help="Explicit positive unique lambda2 grid for stable TRAIN-CV selection")
    parser.add_argument("--tail-weight", type=float,
                        help="Fix second-moment penalty weight in training-normalized intensity units")
    parser.add_argument("--spline-weight", type=float,
                        help="TRAIN-CV selects 0/.01/.1 by default; fixing 0 disables the spline prior")
    parser.add_argument("--spline-points", type=int,
                        help="Smoothing-spline sampling grid; changing its density does not multiply the loss weight")
    parser.add_argument("--spline-smoothing", type=float,
                        help="Fix v7 dimensionless adaptive knot-smoothing strength; 0 is nonnegative raw-knot PCHIP")
    parser.add_argument("--pretrain-steps", type=int,
                        help="MLP pretraining steps on a deterministic train-only nonnegative inverse teacher")
    parser.add_argument("--restarts", type=int,
                        help="Repeat shortlisted model initialization; select by original validation, never test")
    parser.add_argument("--hidden", type=int, help="MLP width; v9 controls use fixed 2x32")
    parser.add_argument("--depth", type=int, help="Number of hidden MLP layers")
    parser.add_argument("--activation", choices=("tanh", "silu"))
    parser.add_argument("--output-activation", choices=("softplus", "exp"),
                        help="exp represents a normalized log-density by ONE plain MLP; softplus is the old model")
    parser.add_argument("--coordinate", choices=("auto", "linear", "log"),
                        help="Choose linear/log local-field input by original validation, or fix one mapping")
    parser.add_argument("--coordinate-scale", type=float,
                        help="Positive dimensionless x-scale in log1p(x/scale)/log1p(1/scale)")
    parser.add_argument("--learning-rate", type=float,
                        help="Fix Adam learning rate instead of automatic search")
    parser.add_argument("--no-center-anchor", action="store_false", dest="anchor_center",
                        help="Use the original v5.0 train/validation split without a physical-center training anchor")
    parser.add_argument("--integration-points", type=int,
                        help="PINN quadrature nodes; original Tikhonov always retains 70")
    parser.add_argument("--quadrature", choices=("trapezoid", "cell"),
                        help="cell integrates the thresholded kernel over each linear-density cell")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--split-seed", type=int,
                        help="Override data-split base seed independently of noise and optimization seeds")
    parser.add_argument("--init-seed", type=int,
                        help="Override optimizer initialization base seed without changing data splits or noise")
    parser.add_argument("--gradient-diagnostics", action="store_true", dest="gradient_diagnostics", help="Record per-loss gradient norms/cosines")
    parser.add_argument("--no-gradient-diagnostics", action="store_false", dest="gradient_diagnostics")
    parser.add_argument("--loss-balance", choices=("off","anneal"), help="anneal: временная балансировка Adam; off: исходные веса.")
    parser.add_argument("--balance-interval", type=int, help="Период диагностики и изменения множителей, шаги Adam.")
    parser.add_argument("--balance-ema", type=float, help="Доля прошлого множителя в EMA; ближе к 1 = медленнее.")
    parser.add_argument("--balance-min", type=float, help="Нижняя граница множителя ненулевого prior-веса.")
    parser.add_argument("--balance-max", type=float, help="Верхняя граница множителя prior; нулевые веса не включаются.")
    parser.add_argument("--balance-fraction", type=float, help="Доля Adam с anneal; затем исходные веса и фиксированный L-BFGS.")
    parser.add_argument("--gradient-epsilon", type=float, help="Защита отношения норм; практически нулевые градиенты не усиливаются.")
    parser.add_argument("--ensemble-seed-members", type=int, help="Fresh-fit на тех же данных с независимыми seed; 0 выключает.")
    parser.add_argument("--ensemble-noise-members", type=int, help="Шумовые возмущения разрешённых наблюдений при фиксированном init; 0 выключает.")
    parser.add_argument("--ensemble-noise-scale", type=float, help="Множитель sigma добавляемого Gaussian-шума; исходный шум уже остаётся.")
    parser.add_argument("--ensemble-points", type=int, help="Общая сетка диагностики плотности/CDF, не узлы обучения.")
    parser.add_argument("--peak-prominence", type=float, help="Относительная prominence для диагностики пиков, не ограничение обучения.")
    parser.add_argument("--peak-match-tolerance", type=float, help="Допуск сопоставления пиков в теслах, только диагностика.")
    defaults = launch_defaults(kind, profile)
    training_options = {action.dest for action in parser._actions} - existing_options
    if training_options != set(COMMON_DEFAULTS):
        raise ValueError("config.py COMMON_DEFAULTS does not match CLI options: "
                         f"{sorted(training_options ^ set(COMMON_DEFAULTS))}")
    for name, value in (("adam_steps", adam_steps), ("lbfgs_steps", lbfgs_steps),
                        ("integration_points", integration_points), ("quadrature", quadrature)):
        if value is not None:
            defaults[name] = value
    # Only training options here: retain this public helper's old namespace.
    parser.set_defaults(**{key: defaults[key] for key in COMMON_DEFAULTS})


def build_argument_parser(kind="synthetic", profile="cli"):
    """CLI schema only. Every default value comes from config.py."""
    parser = argparse.ArgumentParser(description="PINN v9.11 vs diploma Tikhonov")
    parser.add_argument("--profile", choices=("cli", "desktop"))
    parser.add_argument("--show-config", action="store_true",
                        help="Print effective settings and exit WITHOUT training or writing results")
    parser.add_argument("--output", type=Path)
    if kind == "real":
        parser.add_argument("--data", type=Path)
        parser.add_argument("--limit", type=int)
        parser.add_argument("--temperatures", nargs="+", type=float)
    elif kind == "synthetic":
        parser.add_argument("--noise", type=float)
        parser.add_argument("--cases", nargs="+")
    else:
        raise ValueError(f"Unknown benchmark kind: {kind}")
    add_training_arguments(parser, kind=kind, profile=profile)
    parser.set_defaults(**ENTRY_DEFAULTS[kind], profile=profile, show_config=False)
    return parser


def parse_benchmark_arguments(kind="synthetic", argv=None):
    """Profile first, explicit CLI last; no data loading or output writes here."""
    preliminary = argparse.ArgumentParser(add_help=False)
    preliminary.add_argument("--profile", choices=("cli", "desktop"), default="cli")
    profile = preliminary.parse_known_args(argv)[0].profile
    parser = build_argument_parser(kind, profile)
    args = parser.parse_args(argv)
    for action in parser._actions:
        value = getattr(args, action.dest, None)
        if action.choices is not None and value is not None and value not in action.choices:
            parser.error(f"Invalid config.py value for {action.dest}: {value!r}")
    validate_arguments(parser, args)
    if kind == "synthetic" and (not np.isfinite(args.noise) or args.noise < 0):
        parser.error("--noise must be finite and non-negative")
    if kind == "real" and args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.show_config:
        import json
        from dataclasses import asdict
        print(json.dumps(dict(algorithm_version=MODEL_VERSION, config_revision=CONFIG_REVISION,
                             source_sha256=source_fingerprint(), kind=kind,
                             arguments=vars(args), solver=asdict(SOLVER),
                             training_api_defaults=asdict(TrainingConfig())),
                         indent=2, ensure_ascii=False, default=str))
        parser.exit()
    return parser, args


def validate_arguments(parser, args):
    diagnostic_options = {key:getattr(args,key) for key in (*TRAINING_DIAGNOSTIC_FIELDS,*ENSEMBLE_FIELDS)}
    try:
        validated = validate_diagnostic_options(diagnostic_options)
    except ValueError as error:
        parser.error(str(error))
    if args.selection != "stable" and (validated["gradient_diagnostics"] or validated["loss_balance"] != "off"
            or validated["ensemble_seed_members"] or validated["ensemble_noise_members"]):
        parser.error("v9.12 diagnostics require --selection stable; disable diagnostics/balancing/ensembles for legacy")
    if not np.isfinite(args.full_spline_weight) or args.full_spline_weight<0:
        parser.error("--full-spline-weight must be finite and nonnegative")
    args.full_regularization_grid = args.refinement_grid == "full"
    if args.workers < 1:
        parser.error("--workers must be positive")
    curves = getattr(args,"curvature_candidates",None)
    if curves is not None:
        if (not curves or any(not np.isfinite(v) or v <= 0 for v in curves)
                or len(set(curves)) != len(curves)):
            parser.error("--curvature-candidates must be unique, positive and finite")
        if args.selection != "stable" or args.smooth_weight is not None:
            parser.error("--curvature-candidates requires --selection stable and no --smooth-weight")
    elif args.selection == "stable" and args.smooth_weight is None:
        args.curvature_candidates = list(TV2_CURVATURE_CANDIDATES if args.curvature_penalty=="tv2" else
                                        LOG_MASS_CURVATURE_CANDIDATES if args.regularization_coordinate=="log_mass" else
                                        RESOLUTION_CURVATURE_CANDIDATES)
    if not np.isfinite(args.curvature_epsilon) or args.curvature_epsilon<=0:
        parser.error("--curvature-epsilon must be finite and positive")
    if not np.isfinite(args.spectrum_curvature_weight) or args.spectrum_curvature_weight<0:
        parser.error("--spectrum-curvature-weight must be finite and nonnegative")
    if not np.isfinite(args.discrepancy_factor) or args.discrepancy_factor<1:
        parser.error("--discrepancy-factor must be finite and >=1")
    if args.regularization_coordinate == "log_mass" and args.curvature_method != "autodiff":
        parser.error("--regularization-coordinate log_mass requires --curvature-method autodiff")
    if (not np.isfinite(args.model_error) or args.model_error<0 or not np.isfinite(args.center_bound)
            or not 0<=args.center_bound<=.01 or not np.isfinite(args.center_prior_std) or args.center_prior_std<=0):
        parser.error("--model-error >=0; --center-bound in [0,.01] T; --center-prior-std >0 required")
    if args.measurement_noise is not None and (not np.isfinite(args.measurement_noise) or args.measurement_noise<0):
        parser.error("--measurement-noise must be finite and nonnegative")
    if args.cv_folds < 2 or args.stability_samples < 0 or args.refit_pretrain_steps < 0:
        parser.error("--cv-folds >=2, --stability-samples and --refit-pretrain-steps >=0 required")
    if not np.isfinite(args.adaptive_floor) or not 0 < args.adaptive_floor <= 1:
        parser.error("--adaptive-floor must be in (0,1]")
    if args.adam_steps < 0 or args.lbfgs_steps < 0 or args.pretrain_steps < 0:
        parser.error("Training step counts must be non-negative")
    if args.restarts < 1:
        parser.error("--restarts must be positive")
    for name in ("hidden", "depth"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name} must be positive")
    if args.integration_points < 20:
        parser.error("--integration-points must be >=20")
    if args.spline_points < 5:
        parser.error("--spline-points must be >=5")
    if args.learning_rate is not None and (not np.isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("--learning-rate must be finite and positive")
    if not np.isfinite(args.coordinate_scale) or args.coordinate_scale <= 0:
        parser.error("--coordinate-scale must be finite and positive")
    for name in ("smooth_weight", "tail_weight", "spline_weight", "spline_smoothing"):
        value = getattr(args, name)
        if value is not None and (not np.isfinite(value) or value < 0):
            parser.error(f"--{name.replace('_', '-')} must be finite and non-negative")


METHODOLOGY = (
    "Единственная обычная MLP задаёт локальную плотность f; Fourier-признаков, гауссиан и сплайнового базиса f нет. "
    "Физический прогноз g_hat=A*Q*f+c всегда вычисляется исходным интегральным ядром K: "
    "f>=0, A>=0, c>=0, sum(w*f)=1. Физика задана жёстко преобразованием, отдельная сеть спектра не обучается. "
    "Loss = MSE_train(g_hat,g) + lambda_spline*sum(v*(g_hat(B_spline)-S_train)^2) "
    "+ lambda2*A^2*mean(q''^2) + lambda_tail*integral(x^2*q dx). "
    "Сумма spline-весов v равна 1: это квадратурная аппроксимация усреднённой непрерывной ошибки, "
    "а не трактовка интерполированных точек как новых независимых измерений. "
    "Spline-Loss — prior согласования ФИЗИЧЕСКОГО прогноза со сглаженной функцией, не новый физический закон или PDE. "
    "При lambda_spline=0 prior выключен, но исходная физическая MSE остаётся. "
    "A,c выбираются точной неотрицательной проекцией объединённых train- и spline-строк с весами "
    "1/N_train и lambda_spline*v. При нормировании общей суммы весов ridge="
    "lambda2*curvature/(1+lambda_spline); исходный Loss не делится на эту сумму. "
    "Положительный выход плотности умножается на "
    "x*(1-x)^2 перед нормировкой: f(B_min)=f(B_max)=0. Нулевой край — выбранное априорное условие, "
    "а не установленный экспериментом закон. x=(B_loc-B_min)/span, q=span*f. "
    "Штрафа первой производной НЕТ. "
    "Вторая производная считается на плотной сетке с делением на h^2; производная на графике — диагностика. "
    "Смысл lambda2 изменён относительно v4: штрафуется амплитудная плотность A*q, а не только q. "
    "Значения lambda2 из разных версий напрямую не сравниваются. Хвостовой момент штрафует массу "
    "в больших локальных полях, а не доказывает, что вся эта масса ошибочна; обычный L1(f) при нормировке "
    "был бы константой. Архитектура, lr и веса выбираются по валидации (~60/20/20), "
    "без тестовых точек и без истинного f. В v7.1 дополнительно сравниваются линейная координата x "
    "и u=log1p(x/s)/log1p(1/s), s>0; обычная MLP принимает 2u-1. Логарифмическая координата "
    "увеличивает разрешение узких профилей при малых локальных полях без Fourier-признаков. "
    "Ядро, нормировка, кривизна и хвостовой момент по-прежнему считаются в ФИЗИЧЕСКОЙ координате x, "
    "а не в u. Среди кандидатов в пределах 1 SE и максимум 5% "
    "от лучшего валидационного MSE предпочитаются меньшая амплитудная кривизна A²·R, "
    "затем второй момент и число параметров. Затем отдельный refit "
    "на train+validation даёт тестовый RMSE, а refit на всех точках — графики. "
    "Spline при подборе строится ТОЛЬКО по train; при test-refit — по train+validation. "
    "Детерминированный неотрицательный inverse-teacher строится при новой инициализации только "
    "по строкам текущего обучения и нужен для предобучения MLP, не для подмены нейросетевого прогноза. "
    "Для warm-start дополнительное предобучение пропускается. "
    "В финальном выборе по исходной validation сохранён warm-finalist из подбора и "
    "добавлены свежие инициализации: уже найденное хорошее решение не отбрасывается. "
    "Повторные инициализации оцениваются по исходной validation, не по test; "
    "фиксированная test-маска одинакова у методов и всех restarts. "
    "Для каждого окончательного refit сравниваются warm-start и свежий train-only teacher-start "
    "на ТЕКУЩЕМ обучающем наборе; выбирается меньший полный TRAIN Loss, не ошибка test. "
    "Test RMSE считается по ФИЗИЧЕСКОМУ g_hat на исходных, несглаженных test-точках. "
    "На PNG локальная плотность, spline и сплошные спектральные кривые — полный refit; "
    "отдельная пунктирная спектральная кривая показывает train+validation refit. "
    "Исходные test-точки выделены; крестики residuals показывают именно held-out ошибки, "
    "а не более оптимистичные ошибки полного обучения. "
    "Spline-точки зависимы и не являются новыми измерениями; сгущение сетки не добавляет физической информации "
    "и не гарантирует лучшего восстановления. "
    "Тест оценивает интерполяцию по B, не перенос на новые температуры. "
    "Тихонов ТОЧНО сохранён из диплома, в том числе свободный фон и GCV. "
    "Уширение отключено у обоих методов."
)


STABLE_METHODOLOGY = (
    "v9.7 legacy selection: одна положительная MLP и жёсткий физический интеграл g_hat=A*Q(BL+delta)*f+c. "
    "При exp сеть задаёт логарифм плотности: f=taper*exp(h(z)-h(0))/Z; старый softplus доступен явно. "
    "Loss=MSE_original+lambda_spline*L_spline+lambda2*A^2*integral(omega*q''^2)+lambda_tail*moment2+lambda_center*(delta/s_center)^2. "
    "Первой производной в Loss, второй MLP, Fourier и Gaussian/RBF базиса нет. "
    "Автодифференцирование q'' учитывает taper и linear/log chain rule: 560 детерминированных "
    "Gauss-Legendre точек, независимо от сетки интегрирования. Конечные разности доступны как ablation. "
    "По умолчанию omega=1; опциональные локальные веса фиксированы по TRAIN-only пилоту, не по текущим NN-пикам. "
    "Используется общий широкий список lambda2=1e-12..1e-3; пользовательский legacy-список 1e-5..1e-1 сохранён отдельно. "
    "--curvature-candidates заменяет список. Узкому нормированному пику R2 растёт как ширина^-5; "
    "жёсткий большой минимум lambda2 может систематически расширять физически узкое распределение. "
    "Явный --smooth-weight фиксирует один вес. Температурных режимов нет. "
    "compatible центр: сначала положительный TRAIN-fit без R2 при delta=0, endpoints f=0. "
    "Если MSE<=model_error^2, центр остаётся номинальным (при model_error=0 допуск=sigma_TRAIN^2); иначе TRAIN-only calibration с "
    "lambda_pilot=1e-9..1e-5 независимо от NN-grid. Это эвристический допуск модели; sigma_TRAIN^2 задаёт prior сдвига. "
    "Continuation: screening около lambda2=1e-5, затем последовательно более слабые веса в ТОМ ЖЕ fold. "
    "После CV shortlist гиперпараметры проверяются на исходном TRAIN по исходной VALIDATION, "
    "и только затем выбираются restarts. Внешний TEST не используется. "
    "Центр: ограниченная эффективная поправка delta, вложенная TRAIN-only CV линейных пилотов "
    "на фиксированных70узлах: compatible pilot-lambda2=1e-9..1e-5, legacy=1e-5; prior weight=sigma_TRAIN^2. "
    "Это nuisance-калибровка, не доказанная новая физика. Центр заморожен по исходному TRAIN "
    "до restarts и held/full refits. Оригинальный Тихонов сохраняет BL=.72525 и70узлов. "
    "Hyperparameters предварительно выбираются radial CV внутри TRAIN, затем candidate-validation (если включена); "
    "Для exp предобучение может продлеваться до 1000 Adam, если TRAIN teacher relative MSE>0.01; "
    "это TRAIN-only критерий, actual steps сохраняются. "
    "центр не закреплён в обучении внутренних folds. В каждом fold fit-scale, spline/alpha, pilot и initializer "
    "строятся по learn-точкам; общий reference peak и допуск model_error относятся к исходной TRAIN "
    "(включая внутренние held-подчасти), не к внешнему TEST. Warm-start допускается только внутри того же fold. "
    "Общее правило: допустимая ошибка -> устойчивая CDF -> минимальная физическая кривизна; "
    "оно действует при screening, подборе весов, restarts и окончательных refits. "
    "Допуск model_error^2 явно разрешает ухудшение подгонки относительно лучшего кандидата "
    "из-за модельной погрешности. model_error — доля исходного TRAIN peak, не оценка по TEST. "
    "CV gate=max(best_CV+SE+model_error^2,noise_floor_with_uncertainty+model_error^2): "
    "В v9.4 TRAIN-gate дополнительно допускает MSE до минимальной внутренней CV-MSE, "
    "а не заставляет все решения приближаться к почти нулевой TRAIN MSE слабого штрафа. "
    "Этот допуск замораживается после уточнения TRAIN-CV для VALIDATION/restarts/refits. "
    "CV-MSE уже содержит шум/расхождение: он НЕ прибавляется повторно к CV/VAL threshold. "
    "Это эвристика предсказуемости при редких наблюдениях, не строгая оценка дисперсии физической ошибки. "
    "--no-cv-discrepancy воспроизводит прежнее правило. "
    "измерительный шум не прибавляется повторно к уже шумной MSE. CDF tolerance фиксирован и не зависит от числа узлов. "
    "По умолчанию TRAIN-CV проверяет lambda_s=0/.01/.1: dense TRAIN-spline prior мягко штрафует отклонения g от TRAIN-интерполяции; "
    "он не задаёт жёсткую границу пика и не добавляет независимые измерения или закон физики. Explicit --spline-weight 0 отключает prior. "
    "Шум симуляции задаётся известным --noise (не истинным f/clean или TEST). "
    "Для real известный --measurement-noise имеет приоритет; иначе TRAIN zero-kernel background MAD "
    "при >=6 точках, затем TRAIN contrasts MAD. "
    "Без заданного sigma его TRAIN MAD является оценкой, не известной экспериментальной погрешностью; "
    "это не строгий Morozov solver или доверительный интервал. "
    "Finalists проверяются TRAIN-only шумовыми возмущениями; внешний TEST не подбирает ничего. "
    "Закрашенная область локального f — min/max этих TRAIN-sensitivity запусков, НЕ posterior/CI "
    "и НЕ неопределённость полного refit. Форма полного refit может отличаться. "
    "Сравнение удвоенной интегральной сетки выполняется только по train+validation и фиксированной "
    "конфигурации как диагностика; его модель не подменяет основную. Для симуляции генератор "
    "остаётся 70/trapezoid: finer replay выявляет mismatch к непрерывному оператору. "
    "Тест считает исходные несглаженные измерения; Тихонов точно сохранён из диплома. "
    "Гладкость и стабильность не доказывают физическую истинность реального f. "
    "Идеи: [SECV](https://doi.org/10.1063/5.0092178), "
    "[UPEN](https://arxiv.org/abs/1609.00324); в статьях другое ядро ЯМР-релаксометрии."
)


RELIABLE_METHODOLOGY = (
    "v9.9: одна свободная tanh/softplus MLP, f>=0, интегральная нормировка и нулевые края. "
    "g_hat=A*Q(BL+delta)*f+c, A,c>=0. Fourier/RBF, второй MLP и штрафа первой производной нет. "
    "Число/знаки экстремумов не заданы; графики после обучения не фильтруются. "
    "Loss=MSE_original+lambda_spline*L_spline+lambda2*A^2*R+lambda_g*A^2*mean((C Qf)²)+lambda_tail*moment2+center_prior. "
    "C — row-normalized локальные контрасты на ИСХОДНЫХ координатах B: C*1=C*B=0. "
    "λ_g сглаживает тот же интегральный прогноз и ограничивает острые экстраполяции в пропущенном центре; "
    "это дополнительный prior наблюдаемой функции, не PDE и не новые измерения. "
    "При physical R=integral(rho(q''(x)))dx; при log_mass u=log(1+x/s)/log(1+1/s), "
    "J=dx/du=log(1+1/s)*(s+x), r(u)=q(x(u))*J и R=integral(rho(r''(u)))du. "
    "Якобиан сохраняет r du=q dx. Это prior относительного разрешения, не новый закон ЯМР. "
    "Default rho(z)=z²; экспериментальный tv2: sqrt(z²+epsilon²)-epsilon. "
    "560 детерминированных Gauss-Legendre точек учитывают taper, нормировку и chain rule. "
    "Короткая continuation только предлагает конфигурации; --refinement-grid full заново сравнивает "
    "ВСЕ предложенные уровни lambda2 в каждой семье fresh TRAIN-only teacher/seed с одинаковым "
    "финальным бюджетом Adam/LBFGS. neighbors — старое ограниченное соседство v9.7. "
    "Spline/architecture поиск остаётся этапным, не полным декартовым. "
    "Default --selection-rule discrepancy: сначала TRAIN_MSE<=tau²*max(min_TRAIN_MSE,sigma_TRAIN²)+model_error²; "
    "tau=--discrepancy-factor, default3, один для всех температур. Best TRAIN residual учитывает возможную модельную ошибку, не только шум фона. "
    "затем CV/VAL_MSE<=max(best_eligible_MSE+min(best_SE,best_MSE),sigma_TRAIN²)+model_error². "
    "Так разброс sparse-CV не подменяется только дисперсией измерительного шума, но грубое "
    "недообучение блокируется отдельным TRAIN-условием. Это эвристика, не доверительный интервал. "
    "fidelity сохраняет v9.6: допуск best_MSE+model_error²+min(best_SE,sigma_TRAIN²*sqrt(2/N)), без TRAIN-guard. "
    "В discrepancy среди допустимых fit выбирается минимальная кривизна; разброс прогнозов и CDF/W1 — "
    "диагностика, не запрет гладкой модели. Расстояние до пула РАЗНЫХ параметров не является uncertainty. "
    "В fidelity сохранены прежние SD_peak/CDF gates. SD_peak² не прибавляется к MSE. "
    "Между folds сравниваются физические g_hat на общих координатах B, но не TEST-интенсивности. "
    "Площадь на1001точке — диагностика; ошибка>2% не отбрасывает точный fit. "
    "После фиксации параметров warm/fresh refit выбирается по минимальному ТОМУ ЖЕ полному Loss. "
    "Шумовая sensitivity измеряется после выбора и не переопределяет параметры. "
    "Центр: отдельный TRAIN-only pilot lambda2=1e-9..1e-5 на70узлах; не наследует сильный NN-prior. "
    "При известном sigma nominal-compatibility учитывает max(model_error²,sigma²): "
    "шум известной амплитуды не должен сам порождать сдвиг. Для неизвестного реального шума "
    "прежнее фиксированное правило центра сохранено. Центр заморожен по TRAIN до final refit. "
    "TRAIN-spline: неотрицательные сглаженные узлы+PCHIP; веса sum=1, lambda_s=0/.01/.1. "
    "Псевдоточки — prior, не независимые измерения. Test RMSE считается по исходным TEST-точкам "
    "отдельного TRAIN+VALIDATION refit. График f и Fit RMSE — full refit, не held-out оценка. "
    "Все температуры используют один алгоритм. Тихонов70/BL=.72525/GCV/свободный фон не изменены. "
    "Гладкость и малый RMSE не доказывают физическую истинность. Это development benchmark, не blind test."
)


def report_header(title, args, start, names, completed, status):
    cfg = TrainingConfig()
    stable = getattr(args,"selection","legacy") == "stable"
    curves = (getattr(args,"curvature_candidates",None) or (STABLE_CURVATURE_CANDIDATES if stable else CURVATURE_CANDIDATES)) if args.smooth_weight is None else (args.smooth_weight,)
    tails = TAIL_CANDIDATES if args.tail_weight is None else (args.tail_weight,)
    architectures = sorted({(args.hidden if args.hidden is not None else width,
                             args.depth if args.depth is not None else depth)
                            for width, depth in (STABLE_ARCHITECTURES if stable else ARCHITECTURE_CANDIDATES)})
    rates = LEARNING_RATE_CANDIDATES if args.learning_rate is None else (args.learning_rate,)
    spline_weights = (STABLE_SPLINE_WEIGHT_CANDIDATES if stable else SPLINE_WEIGHT_CANDIDATES) if args.spline_weight is None else (args.spline_weight,)
    if not hasattr(args, "source_hash"):
        args.source_hash = source_fingerprint()  # fingerprint ONCE, not while files may be edited.
    images = [name+".png" for name in completed]
    diagnostic_images = (getattr(args,"gradient_diagnostics",False)
                         or getattr(args,"loss_balance","off") != "off"
                         or getattr(args,"ensemble_seed_members",0)
                         or getattr(args,"ensemble_noise_members",0))
    images += [name+"_diagnostics.png" for name in completed
               if diagnostic_images and (args.output/(name+"_diagnostics.png")).is_file()]
    lines = [f"# {title}", "", f"Версия: **{MODEL_VERSION}**; SHA256 кода при запуске: {args.source_hash}.", "",
            f"Организация кода: {CONFIG_REVISION}; профиль запуска: {getattr(args, 'profile', 'API')}; настройки: pinn/config.py.",
            f"Начало: {start}; обновлено: {timestamp()} (UTC+03:00, Москва).",
            f"Статус: **{status}**. Готово {len(completed)}/{len(names)}.",
            "Текущий запуск: " + ", ".join(names) + ".",
            "Обновлённые PNG: " + (", ".join(images) or "пока нет") + ".",
            "PNG вне этого списка могут относиться к предыдущему запуску; они не удаляются.", "",
            f"seed={args.seed} (шум симуляции); базовый split_seed="
            f"{args.seed if args.split_seed is None else args.split_seed}; базовый init_seed="
            f"{args.seed if args.init_seed is None else args.init_seed}; restarts={args.restarts}. "
            "К базовым seed добавляется прежний постоянный offset конкретного спектра. "
            "--init-seed не меняет шум или разбиение; --split-seed явно меняет разбиение.",
            f"Финальные refit: Adam {args.adam_steps}; L-BFGS до {args.lbfgs_steps}; CPU, float64. "
            f"Отдельное предобучение новой MLP: {args.pretrain_steps} Adam и "
            f"{min(SOLVER.pretrain_lbfgs, args.lbfgs_steps) if args.pretrain_steps else 0} L-BFGS; "
            f"при relative teacher MSE>0.01 единый cap Adam={max(args.pretrain_steps,args.refit_pretrain_steps)} "
            "на каждом этапе; warm-start пропускает предобучение.",
            f"Только MLP (одна сеть): (hidden, depth)={architectures}; активация {args.activation}; положительный выход {getattr(args,'output_activation','softplus')}; "
            f"кандидаты lr={rates}.",
            f"Штраф кривизны: {getattr(args,'curvature_penalty','l2')}; epsilon={getattr(args,'curvature_epsilon',1.):g}. "
            f"Координата регуляризации: {getattr(args,'regularization_coordinate','physical')}. "
            "Не задаётся число максимумов; Raw R2 — квадрат кривизны в указанной координате.",
            f"Дополнительный prior измеряемого спектра: lambda_g={getattr(args,'spectrum_curvature_weight',0.):g}; mean((C*g_hat)²) на исходных координатах B, без TEST-интенсивностей.",
            f"Refit policy: {getattr(args,'refit_policy','legacy')}; minimum exact-spline weight={getattr(args,'full_spline_weight',.01):g}. "
            "При consistent full refit: точный PCHIP по ВСЕМ исходным узлам, без clipping/сглаживания; центр повторно калибруется по ВСЕМ данным; "
            "путь strong-to-selected lambda строится заново на том же полном наборе. Held refit — отдельная проверка: всё то же только по train+validation, TEST не используется. "
            "Свежий refit и same-mask путь сравниваются при одном выбранном lambda, без подсчёта пиков. "
            "Калибровка — предложение: обновлённый центр принимается только при улучшении текущего регуляризованного teacher-objective сверх noise/model-error допуска; иначе сохраняется TRAIN-центр.",
            f"Selection cache: {getattr(args,'selection_cache',None)}. При наличии — повторно используются проверенные параметры/seed "
            "из завершённого отчёта; они не подбираются вручную по температуре. Refits независимы от старых TRAIN-весов. "
            "Свежий refit и same-mask путь сравниваются по кривизне только в пределах допуска noise²+model_error² "
            "одновременно по полному Loss и data MSE. TEST при отборе held не используется.",
            f"Входная координата: {args.coordinate}; log-scale s={args.coordinate_scale:g}. "
            "При auto линейный и логарифмический вход сравниваются по исходной validation. "
            "При linear масштаб s не влияет на вход; физическое ядро и производные не меняются.",
            f"Тихонов: 70 узлов; PINN: начальная сетка {args.integration_points} узлов [1e-6, 0.2] Тл, квадратура {args.quadrature}; "
            f"сетка кривизны: {cfg.dense_points}; B_L=0.72525 Тл.",
            f"Поиск lambda2={curves}; lambda_tail={tails}; lambda_spline={spline_weights}. "
            "Вес исходной физической MSE=1. "
            "Сетка lambda_tail указана в нормированных единицах интенсивности.",
            f"Сетка spline B: {args.spline_points}; dimensionless adaptive smoothing strength α: "
            f"{args.spline_smoothing if args.spline_smoothing is not None else 'train/validation auto'}. "
            "α v7 не равен глобальному cubic-spline λ v6; данные не заменяются spline-значениями.",
            ("Центральный training anchor включён: ближайшая к B_L=0.72525 Тл точка среди НЕ-test "
             "резервируется для train. Если она была validation, меняется местами с ближайшей прежней train-точкой. "
             "Числа train/validation и исходная test-маска сохранены. Правило использует только координаты B, "
             "не интенсивности; test-точки не переносятся в train. Единственная MLP принимает локальное поле b."
             if args.anchor_center else
             "Центральный training anchor выключен (--no-center-anchor): исходное разбиение v5.0; test-маска неизменна."),
            "Поиск этапный: короткая проверка архитектур/lr, поиск весов для лучших вариантов, "
            "уточнение финалистов и повторные инициализации с сохранением warm-finalist. "
            "Каждый полный/held-out refit сравнивает warm и fresh-start по TRAIN Loss. Это не полный декартов поиск "
            "всех архитектур, весов и seed. Фактические сетки и validation-результаты restarts приведены ниже; "
            "test не используется для выбора ни одного параметра.",
            "Если квадратура или число узлов отличаются от исходных, это сравнение улучшенного интегрального "
            "решателя с оригинальным дипломным baseline, а не доказательство превосходства архитектуры сети.",
            "", METHODOLOGY, ""]
    if stable:
        method = RELIABLE_METHODOLOGY if getattr(args,"reliability",False) else STABLE_METHODOLOGY
        if getattr(args,"refit_policy","legacy") in ("consistent", "resolved"):
            method = method.replace("v9.9:",f"v{MODEL_VERSION}:").replace(
                "Центр заморожен по TRAIN до final refit.",
                "Центр подбора TRAIN-only; при refit предложение новой калибровки проверяется текущим регуляризованным inverse-teacher, без TEST для held.").replace(
                "После фиксации параметров warm/fresh refit выбирается по минимальному ТОМУ ЖЕ полному Loss.",
                "При refit сравниваются fresh и same-mask путь при одном финальном lambda: min curvature только в noise/model-error допуске по data MSE и полному Loss.")
            method += " v9.10 refit: EXACT PCHIP по всем текущим исходным узлам, без smoothing/clipping, включая каждый узел в collocation; min lambda_s задаётся --full-spline-weight. Дополнительный same-mask continuation идёт до выбранного lambda, затем сравнивается с fresh по кривизне в явном шумовом допуске. Старые TRAIN-веса не переносятся. Полная инверсия использует ВСЕ измерения; held-out benchmark — отдельная проверка без TEST-интенсивностей. Центр-кандидат сравнивается со старым по дискретному teacher при финальном lambda и том же точном сплайне; допуск noise²+model_error². Это surrogate, не доказательство глобального NN-минимума."
        lines = [method if line == METHODOLOGY else
                 "Поиск: внутренние radial CV folds; согласованный fit/stability/smoothness отбор, не минимум TRAIN Loss. "
                 "Это ограниченный этапный поиск, не полный декартов перебор." if line.startswith("Поиск этапный:") else
                 line.replace("по исходной validation", "по внутренней TRAIN-CV, затем по исходной VALIDATION"
                              if getattr(args,"candidate_validation",False) else "по внутренней TRAIN-CV").replace("train/validation auto","вложенный TRAIN-only auto")
                 for line in lines]
        lines += [f"Stable настройки: cv_folds={args.cv_folds}; stability_samples={args.stability_samples}; "
                  f"adaptive={args.adaptive_curvature}; omega_min={args.adaptive_floor:g}; "
                  f"extended pretrain={args.refit_pretrain_steps}; mesh_check={args.mesh_check}.", ""]
        lines += [f"Selection controls: rule={getattr(args,'selection_rule','fidelity')}; tau={getattr(args,'discrepancy_factor',3.):g}; refinement_grid={getattr(args,'refinement_grid','neighbors')}; reliability={getattr(args,'reliability',False)}; cv_discrepancy={getattr(args,'cv_discrepancy',False)}; curvature_method={getattr(args,'curvature_method','finite_difference')}; "
                  f"model_error={getattr(args,'model_error',0.):g} от TRAIN peak; "
                  f"center_bound={getattr(args,'center_bound',0.):g} Тл; "
                  f"center_prior_std={getattr(args,'center_prior_std',.0015):g} Тл; "
                  f"center_mode={getattr(args,'center_mode','legacy')}; "
                  f"continuation={getattr(args,'continuation',False)}; "
                  f"candidate_validation={getattr(args,'candidate_validation',False)}. "
                  "Графики f и Fit относятся к full refit; Test RMSE — отдельный train+validation refit.", ""]
    return lines


def selection_row(pinn):
    validation = pinn.checkpoint["validation"]
    chosen = validation["chosen"]
    terms = pinn.checkpoint["loss_terms"]
    spline = pinn.checkpoint.get("spline")
    physics = pinn.checkpoint.get("physics")
    return {"representation": model_label(pinn), "smooth_weight": pinn.config.smooth_weight,
            "selection_strategy":validation.get("strategy","legacy"),
            "field_shift":pinn.config.field_shift,"center_prior_std":pinn.config.center_prior_std,
            "training_field_shift":validation.get("field_shift",pinn.config.field_shift),
            "held_field_shift":validation.get("held_field_shift",pinn.config.field_shift),
            "refit_policy":validation.get("refit_policy","legacy"),
            "refit_center_guard":pinn.checkpoint.get("refit_center_guard",[]),
            "resolution":pinn.checkpoint.get("resolution",{}),
            "held_resolution":pinn.checkpoint.get("heldout_model",{}).get("resolution",{}),
            "actual_integration_points":len(pinn.checkpoint["local_field"]),
            "curvature_method":pinn.config.curvature_method,
            "spectrum_curvature_weight":pinn.config.spectrum_curvature_weight,
            "collocation_points":pinn.checkpoint["regularization"].get("collocation_points",0),
            "center_candidates":validation.get("center_candidates",[]),
            "curvature_scan":validation.get("curvature_scan",[]),
            "center_mode":validation.get("center_mode","legacy"),
            "continuation":validation.get("continuation",False),
            "candidate_validation":validation.get("candidate_validation",[]),
            "candidate_validation_decision":validation.get("candidate_validation_decision",{}),
            "model_error":validation.get("model_error",0.),
            "cv_rmse":float(np.sqrt(chosen.get("cv_mse",np.nan)))*validation["training_scale"],
            "noise_std":validation.get("noise_std",np.nan),
            "noise_source":validation.get("noise_source",""),
            "cv_discrepancy":validation.get("cv_discrepancy",False),
            "reliability":validation.get("reliability",False),
            "prediction_spread":validation.get("prediction_spread",np.nan),
            "density_mass_error":validation.get("density_mass_error",np.nan),
            "cv_discrepancy_rmse":np.sqrt(validation.get("cv_train_fit_floor",0.)),
            "noise_fit_available":validation.get("selection_decision",{}).get("noise_fit_available"),
            "train_compatibility_rmse":np.sqrt(validation.get("selection_decision",{}).get("train_threshold",np.nan))*validation["training_scale"],
            "fold_w1":chosen.get("fold_stability",np.nan)*np.ptp(pinn.checkpoint["local_field"]),
            "perturbation_w1":chosen.get("perturbation_w1",np.nan)*np.ptp(pinn.checkpoint["local_field"]),
            "stability_samples":validation.get("sensitivity",{}).get("samples",0),
            "mesh_check":validation.get("mesh_check",{}),
            "adaptive_curvature":pinn.config.adaptive_curvature,
            "adaptive_min":float(np.min(pinn.checkpoint["regularization"]["weights"])),
            "shape_curvature":pinn.checkpoint["regularization"]["unweighted_curvature"],
            "shape_features":pinn.checkpoint.get("distribution_features",{}),
            "held_shape_features":pinn.checkpoint.get("held_distribution_features",{}),
            "tail_weight": pinn.config.tail_weight, "parameters": pinn.checkpoint["parameter_count"],
            "spline_weight": getattr(pinn.config, "spline_weight", 0.),
            "learning_rate": pinn.config.learning_rate,
            "search_grids": validation["search_grids"],
            "architecture_candidates": validation["architecture_candidates"],
            "validation_rmse": np.sqrt(chosen["validation_mse"]) * validation["training_scale"],
            "prediction_grid_points": len(physics.get("field", [])) if physics is not None else 0,
            "split_seed": validation.get("split_seed"), "init_seed": validation.get("init_seed"),
            "restart_candidates": validation.get("restart_candidates", []),
            "selected_restart_seed": validation.get("selected_restart_seed"),
            "selection_candidates": validation.get("selection_candidates", []),
            "selected_candidate_kind": validation.get("selected_candidate_kind", ""),
            "refit_selection": pinn.checkpoint.get("refit_selection", []),
            "selected_refit_kind": pinn.checkpoint.get("selected_refit_kind", ""),
            "held_refit_selection": validation.get("held_refit_selection", []),
            "held_refit_kind": validation.get("held_refit_kind", ""),
            "coordinate": getattr(pinn.config, "coordinate", "linear"),
            "coordinate_scale": getattr(pinn.config, "coordinate_scale", .05),
            "pretrain_steps": getattr(pinn.config, "pretrain_steps", 0),
            "initialization": pinn.checkpoint.get("initialization", {}),
            "spline_smoothing": spline["smoothing"] if spline is not None else None,
            "spline_source_points": spline["source_points"] if spline is not None else 0,
            "spline_grid_points": len(spline["field"]) if spline is not None else 0,
            "spline_clipped_points": spline.get("clipped_points", 0) if spline is not None else 0,
            "spline_noise_std": spline.get("noise_std") if spline is not None else None,
            "spline_protected_points": spline.get("protected_points", 0) if spline is not None else 0,
            "spline_smoothing_method": spline.get("smoothing_method", "") if spline is not None else "",
            "spline_validation_candidates": validation.get("spline_smoothing_candidates", []),
            "training_scale": validation["training_scale"],
            **pinn.checkpoint["density_metrics"],
            **terms,
            "data_mse": terms.get("data_mse", terms["physical_mse"]),
            "spline_mse": terms.get("spline_mse", 0.),
            "weighted_spline": terms.get("weighted_spline", 0.), "total_loss": pinn.final_loss}


def loss_table(rows):
    lines = ["", "## Выбранные модели и фактические вклады в Loss (полный refit)", "",
             "λ₂ не меняется при масштабировании интенсивности, поскольку кривизна умножена на A². "
             "λ_tail указан после умножения на квадрат training_scale. Значения вкладов приведены "
             "в исходных единицах интенсивности и суммируются в Loss. Малый λ сам по себе не означает малого штрафа.", "",
             "Physical MSE и L_data теперь одна и та же ошибка A·Q·f+c на исходных точках: "
             "она входит в Loss ровно один раз. Дополнительный spline prior сравнивает тот же "
             "интегральный прогноз со сглаженной TRAIN-функцией.", "",
             "| Спектр | Одна MLP | Параметры f | lr | λ₂ | λ_tail | λ_spline |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['representation']} | {row['parameters']} | "
                     f"{row['learning_rate']:.3g} | {row['smooth_weight']:.2e} | {row['tail_weight']:.2e} | "
                     f"{row.get('spline_weight', 0.):.3g} |")
    lines += ["", "| Спектр | Physical data MSE | λ_spline·L_spline | λ₂·A²·curvature | λ_g·curvature(g) | λ_tail·moment2 | Center prior | Loss |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        total = row.get("total_loss", sum(row.get(key, 0.) for key in
                    ("physical_mse", "weighted_spline", "weighted_curvature", "weighted_spectrum_curvature", "weighted_tail", "weighted_center")))
        lines.append(f"| {row['name']} | {row['physical_mse']:.3e} | "
                     f"{row.get('weighted_spline', 0.):.3e} | {row['weighted_curvature']:.3e} | "
                     f"{row.get('weighted_spectrum_curvature',0.):.3e} | "
                     f"{row['weighted_tail']:.3e} | {row.get('weighted_center',0.):.3e} | {total:.3e} |")
    if any(row.get("curvature_scan") for row in rows):
        lines += ["", "### Проверка заданной сетки λ₂ (исходный TRAIN, внутренние folds)", "",
                  "OOF здесь не является TEST; по этим значениям и устойчивости выбирается конфигурация. "
                  "Поиск этапный, не полный декартов перебор. "
                  "При расширенном поиске показаны фактические бюджеты, не полный fit для screening.", "",
                  "| Спектр | λ₂ | OOF RMSE | TRAIN RMSE | Raw R2 | W1/span | Adam/LBFGS |",
                  "|---|---:|---:|---:|---:|---:|---|"]
        for row in rows:
            for candidate in row.get("curvature_scan",[]):
                scale = row["training_scale"]
                lines.append(f"| {row['name']} | {candidate['smooth_weight']:.0e} | "
                             f"{np.sqrt(candidate['fit_mse'])*scale:.5g} | {np.sqrt(candidate['train_mse'])*scale:.5g} | "
                             f"{candidate['shape_curvature']:.4g} | {candidate['stability']:.4g} | "
                             f"{candidate['adam_steps']}/{candidate['lbfgs_steps']} |")
        lines += ["", "### Поправка центра и метод кривизны", "",
                  "При consistent предложение нового центра проверяется на текущем регуляризованном inverse-teacher; смена допускается только при значимом улучшении. При legacy центр заморожен по TRAIN. "
                  "Достижение границы допустимого сдвига — предупреждение, не подтверждение физического центра.", "",
                  "| Спектр | δ TRAIN, Тл | δ held, Тл | δ full, Тл | BL full, Тл | Кривизна | Collocation | model_error |",
                  "|---|---:|---:|---:|---:|---|---:|---:|"]
        for row in rows:
            shift = row.get("field_shift",0.)
            lines.append(f"| {row['name']} | {row.get('training_field_shift',shift):.5g} | {row.get('held_field_shift',shift):.5g} | {shift:.5g} | {.72525+shift:.5g} | "
                         f"{row.get('curvature_method','finite_difference')} | {row.get('collocation_points',0)} | "
                         f"{row.get('model_error',0.):.4g} |")
        if any(r.get("refit_center_guard") for r in rows):
            lines += ["", "### Проверка центра полной инверсии", "",
                      "Один текущий набор данных, один финальный λ и точный PCHIP. Ни TEST-оценка held, ни число пиков не используются.", "",
                      "| Спектр | δ кандидат, Тл | Текущий regularized teacher objective | Выбранный δ full, Тл |",
                      "|---|---:|---:|---:|"]
            for row in rows:
                for candidate in row.get("refit_center_guard",[]):
                    lines.append(f"| {row['name']} | {candidate['shift']:.5g} | {candidate['regularized_teacher_objective']:.7g} | {row['field_shift']:.5g} |")
    if rows:
        checked = [r for r in rows if r.get("candidate_validation")]
        if checked:
            lines += ["", "### Гиперпараметры: исходная VALIDATION после CV shortlist", "",
                      "Каждая строка обучена только на исходном TRAIN. VALIDATION пересматривает "
                      "вход и lambda2, а не только seed одной CV-конфигурации. Бюджет одинаковый "
                      "для всех проверяемых строк; warm/fresh — разные инициализации, не ансамбль. "
                      "TEST не участвует. Сначала fit/stability/smoothness отбор этих строк, затем "
                      "полные restarts выбранной конфигурации.", "",
                      "| Спектр | Вход | lambda2 | Инициализация | TRAIN RMSE | VAL RMSE | R2 | Adam/LBFGS |",
                      "|---|---|---:|---|---:|---:|---:|---|"]
            for row in checked:
                scale = row["training_scale"]
                for candidate in row["candidate_validation"]:
                    lines.append(f"| {row['name']} | {candidate['coordinate']} | {candidate['smooth_weight']:.0e} | "
                                 f"{candidate['kind']} | {np.sqrt(candidate['train_mse'])*scale:.5g} | "
                                 f"{np.sqrt(candidate['val_mse'])*scale:.5g} | {candidate['shape_curvature']:.4g} | "
                                 f"{candidate['adam_steps']}/{candidate['lbfgs_steps']} |")
        lines += ["", "### Фактически проверенные сетки весов", "",
                  "λ_tail здесь указан до пересчёта масштаба интенсивности. Поиск использует только train/validation.", "",
                  "| Спектр | hidden | depth | Вход | lr | Кандидаты λ₂ | Кандидаты λ_tail | Кандидаты λ_spline |",
                  "|---|---:|---:|---|---:|---|---|---|"]
        for row in rows:
            for grid in row.get("search_grids", []):
                curves = ", ".join(f"{v:.6g}" for v in grid["curvature_candidates"])
                tails = ", ".join(f"{v:.6g}" for v in grid["tail_candidates"])
                spline_weights = ", ".join(f"{v:.6g}" for v in grid.get("spline_candidates", [])) or "—"
                lines.append(f"| {row['name']} | {grid['hidden']} | {grid['depth']} | {grid.get('coordinate', 'linear')} | {grid['learning_rate']:.3g} | "
                             f"{curves} | {tails} | {spline_weights} |")
    lines += restart_table(rows)
    lines += refit_table(rows)
    resolved_rows=[r for r in rows if r.get("resolution")]
    if resolved_rows:
        lines += ["", "### v9.11: сходимость интеграла и повторный выбор гладкости", "",
            "Замороженная MLP/A/c проверяется на уточняемых сетках без TEST-интенсивностей. "
            "При RMS-разнице больше max(model_error,3*sigma_current) выполняется новый same-mask путь. "
            "Между разными lambda сравнивается physical data MSE исходных измерений, не сумма prior-членов. "
            "Предел=max(best_fine_fidelity,previous_current_mask_fidelity)+noise²+model_error²; "
            "в нём выбирается минимальная кривизна. Previous fidelity — целевой уровень сохранения "
            "подгонки, не статистическая оценка шума. Число пиков не проверяется. "
            "При уточнении сетки старая TRAIN sensitivity не рисуется как неопределённость новой модели.", "",
            "| Спектр | Refit | Уточнение | Узлов | Исходная ошибка интеграла | Допуск | Итоговый lambda2 |",
            "|---|---|---|---:|---:|---:|---:|"]
        for r in resolved_rows:
            for label,key in (("full","resolution"),("held","held_resolution")):
                d=r.get(key,{})
                if not d: continue
                lines.append(f"| {r['name']} | {label} | {d['triggered']} | {d.get('points',d['initial_points'])} | "
                    f"{d['initial_check']['initial_replay_difference']:.6g} | {d['acceptance_tolerance']:.6g} | "
                    f"{d.get('selected_lambda',r['smooth_weight']):.6g} |")
        lines += ["", "#### Кандидаты на уточнённой сетке (все исходные точки текущей маски)", "",
            "| Спектр | Refit | lambda2 | data MSE | Raw R | Ошибка квадратуры | Допущен | Выбран | Старт |",
            "|---|---|---:|---:|---:|---:|---|---|---|"]
        for r in resolved_rows:
            for label,key in (("full","resolution"),("held","held_resolution")):
                d=r.get(key,{})
                for index,c in enumerate(d.get('candidates',[])):
                    lines.append(f"| {r['name']} | {label} | {c['lambda2']:g} | {c['data_mse']:.8g} | "
                        f"{c['shape_curvature']:.8g} | {c['quadrature']['history'][0]['rms_difference']:.8g} | "
                        f"{index in d['decision']['eligible']} | {c['lambda2']==d['selected_lambda']} | {c.get('restart_kind','continuation')} |")
    lines += stability_table(rows)
    reliable = [row for row in rows if row.get("reliability")]
    if reliable:
        lines += ["", "### Устойчивость физического прогноза и согласованность плотности", "",
                  "SD_peak — максимальный по B разброс прогнозов внутренних TRAIN-folds/возмущений; "
                  "это не ошибка по TEST и не доверительный интервал. Mass error — отклонение площади "
                  "непрерывного full-refit f от1 на1001точке. >2% означает недостаточное разрешение интегральной сетки.", "",
                  "| Спектр | SD_peak, исходные единицы | Ошибка массы full f |",
                  "|---|---:|---:|"]
        for row in reliable:
            lines.append(f"| {row['name']} | {row['prediction_spread']:.5g} | {row['density_mass_error']:.5g} |")
    return lines + experiment_table(rows)


def stability_table(rows):
    selected = [r for r in rows if r.get("selection_strategy") == "stable"]
    if not selected:
        return []
    def show(v):
        return "—" if v is None or not np.isfinite(v) else f"{v:.5g}"
    lines = ["", "## Устойчивость формы f: CV, возмущения и сетка", "",
             "W1 в теслах: меньшие значения означают меньшее перемещение массы, не доказанную истинность. "
             "CV_W1 сравнивает модели разных внутренних folds; perturb_W1 — TRAIN-only возмущения. "
             "Шум оценён по TRAIN, истинное f и TEST для отбора не используются. "
             "R2 ниже НЕ нормирована на mean(q²), считается в выбранной координате регуляризации на плотной сетке. "
             "Пики выделены с prominence=5% максимума, это диагностический порог, не физическое число компонент.", "",
             "| Спектр | OOF RMSE | σ TRAIN | CV W1, Тл | perturb W1, Тл | samples | ω min | R2(q) | Пики |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in selected:
        lines.append(f"| {r['name']} | {show(r['cv_rmse'])} | {show(r['noise_std'])} | {show(r['fold_w1'])} | "
                     f"{show(r['perturbation_w1'])} | {r['stability_samples']} | {show(r['adaptive_min'])} | "
                     f"{show(r['shape_curvature'])} | {r['shape_features'].get('peak_count','—')} |")
    lines += ["", "### Согласование TRAIN с шумом", "",
              "Для симуляции σ известна из условий эксперимента, не из f/clean/TEST. "
              "При неизвестном σ estimator может быть смещён; False ниже означает, что текущие кандидаты "
              "не достигли шумового floor. Это не доказательство ошибки физики: возможны нехватка оптимизации, "
              "аппроксимации, шумовой модели или самого ядра.", "",
              "| Спектр | Источник σ | Шумовой floor достижим | TRAIN RMSE limit |",
              "|---|---|---|---:|"]
    for r in selected:
        lines.append(f"| {r['name']} | {r['noise_source']} | {r['noise_fit_available']} | {show(r['train_compatibility_rmse'])} |")
    lines += ["", "### Удвоенная интегральная сетка — только диагностика", "",
              "Replay сохраняет ту же MLP/A/c; finer refit обучается только на train+validation. "
              "TEST не выбирает сетку или веса; finer модель НЕ подставляется в основные Fit/Test. "
              "Изменение после refit включает также эффект оптимизации, не только квадратуры.", "",
              "| Спектр | Узлы fine | W1 coarse/fine, Тл | Replay TRAIN RMSE | Fine refit TRAIN RMSE |",
              "|---|---:|---:|---:|---:|"]
    for r in selected:
        m = r['mesh_check']
        lines.append(f"| {r['name']} | {m.get('points','—')} | {show(m.get('w1'))} | "
                     f"{show(m.get('replay_train_rmse'))} | {show(m.get('refit_train_rmse'))} |")
    return lines


def restart_table(rows):
    selected = [row for row in rows if row.get("selection_candidates") or row.get("restart_candidates")]
    if not selected:
        return []
    lines = ["", "### Warm-finalist и повторные инициализации", "",
             "Разбиение и исходные test-точки фиксированы; меняются только веса инициализации MLP. "
             "Warm-finalist из этапного подбора сохраняется в пуле вместе со свежими restarts. "
             "В legacy выбор — минимальный MSE исходной validation. В stable — fit/noise gate, "
             "CDF stability gate и минимальная физическая кривизна; Test RMSE не участвует. "
             "Значения ниже относятся к подбору по TRAIN, до окончательного refit. "
             "Несколько проверенных seed не являются гарантией глобального минимума или устойчивости ко всем инициализациям.", "",
             "| Спектр | split seed | Выбранный init seed | Выбранный кандидат | Проверенные кандидаты: Validation RMSE |",
             "|---|---:|---:|---|---|"]
    for row in selected:
        trials = []
        candidates = row.get("selection_candidates") or row["restart_candidates"]
        for candidate in candidates:
            mse = candidate.get("val_mse", candidate.get("validation_mse"))
            value = "—" if mse is None else f"{np.sqrt(mse) * row.get('training_scale', 1.):.5g}"
            kind = candidate.get("kind", "fresh_restart")
            trials.append(f"{kind}/{candidate['seed']}: {value}")
        lines.append(f"| {row['name']} | {row.get('split_seed', '—')} | "
                     f"{row.get('selected_restart_seed', '—')} | {row.get('selected_candidate_kind', '—')} | {'; '.join(trials)} |")
    return lines


def refit_table(rows):
    selected = [row for row in rows if row.get("refit_selection") or row.get("held_refit_selection")]
    if not selected:
        return []
    lines = ["", "### Выбор инициализации окончательного refit", "",
             "На каждом ТЕКУЩЕМ наборе обучения сравниваются warm-start выбранной модели и "
             "fresh-start с заново построенным только по этому набору inverse-teacher. "
             "В legacy выбирается минимальный полный TRAIN Loss. В consistent свежий старт и same-mask путь "
             "сравниваются при одном λ/Loss: минимальная кривизна только в пределах noise²+model_error² по Loss И data MSE. "
             "Масса остаётся диагностикой. "
             "Тестовые ошибки не используются. Для held-out refit TRAIN означает train+validation, "
             "для полного refit — все исходные точки (этот fit служит визуализации, не test-оценке). "
             "Вклады ниже уже приведены в исходных единицах интенсивности.", "",
             "| Спектр | Refit | Выбранный start | Кандидаты: TRAIN Loss / data MSE |",
             "|---|---|---|---|"]
    for row in selected:
        for label, trials_key, chosen_key in (
                ("train+validation (TEST excluded)", "held_refit_selection", "held_refit_kind"),
                ("full (visualization)", "refit_selection", "selected_refit_kind")):
            trials = row.get(trials_key, [])
            if not trials:
                continue
            values = [f"{trial.get('kind', '—')}: {trial['loss']:.5g} / {trial['data_mse']:.5g}"
                      for trial in trials]
            lines.append(f"| {row['name']} | {label} | {row.get(chosen_key, '—')} | {'; '.join(values)} |")
    return lines


def preprocessing_table(rows):
    selected = [row for row in rows if row.get("spline_grid_points", 0)]
    if not selected:
        return []
    lines = ["", "## Адаптивная предобработка + PCHIP (полный refit)", "",
             "Здесь spline и MLP построены по ВСЕМ исходным точкам для визуализации. "
             "Эти ошибки не являются held-out Test RMSE. Интерполированные точки зависимы "
             "и не добавляют новых измерений. Для реальных данных меньшая spline Fit RMSE "
             "не доказывает лучшее подавление шума.", "",
             "В v7 сначала решается выпуклая задача неотрицательных узлов: "
             "mean((z-y)^2) + α·mean(w·(Cz)^2), z>=0. C — нормированные локальные контрасты "
             "кривизны на неравномерной TRAIN-сетке, обнуляющие линейную функцию. "
             "MAD этих контрастов оценивает масштаб шума; значимая локальная кривизна ослабляет "
             "штраф через w, чтобы не сглаживать пики/края так же сильно, как плоские участки. "
             "Это численный noise-adaptive prior, не установленный закон ЯМР и не гарантия сохранения каждого пика. "
             "α безразмерен и не равен глобальному cubic-spline λ v6. "
             "При α=0 используются исходные узлы с неотрицательным clipping. "
             "Затем PCHIP не допускает межузлового overshoot и экстраполяции: он C1, но не обязательно C2. "
             "Исходные интенсивности и файлы данных не меняются.", "",
             "| Спектр | Исходных узлов | Spline-сетка | α | Оценка σ | Защищённых контрастов | "
             "Spline Fit RMSE | Spline Clean RMSE |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def display(value):
        return "—" if value is None or not np.isfinite(value) else f"{value:.5g}"
    if all(row.get("spline_smoothing_method","")=="exact_all_current_knots_pchip_v910" for row in selected):
        lines = ["", "## Точный PCHIP по ВСЕМ исходным измерениям (полная инверсия)", "",
                 "Ни один исходный узел не исключён или изменён. S(B_i)=g_i, без сглаживания узлов и без clipping отрицательного шума. "
                 "Collocation содержит все исходные координаты и дополнительные точки внутри интервалов. Веса интегральные, sum=1. "
                 "Шум оценивается отдельно; он не меняет исходные интенсивности. Это непрерывный ориентир, не новые независимые измерения. "
                 "Spline Fit RMSE здесь почти ноль по определению интерполяции и не означает подавления шума. "
                 "Held-out проверка строит другой PCHIP только по train+validation, не используя TEST.", "",
                 "| Спектр | Исходных узлов | Spline-сетка | α | Оценка σ | Защищённых контрастов | Spline Fit RMSE | Spline Clean RMSE |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in selected:
        lines.append(f"| {row['name']} | {row['spline_source_points']} | {row['spline_grid_points']} | "
                     f"{display(row.get('spline_smoothing'))} | {display(row.get('spline_noise_std'))} | "
                     f"{row.get('spline_protected_points', 0)} | {display(row.get('spline_fit_rmse'))} | "
                     f"{display(row.get('spline_clean_rmse'))} |")
    lines += ["", "Оценка σ и число защищённых контрастов здесь относятся к полному refit, "
              "не к истинному шуму и не к тестовой выборке. Число защищённых контрастов "
              "не равно числу физических пиков. Метод: "
              + ", ".join(sorted({row.get("spline_smoothing_method", "") for row in selected})), "",
              "### Подбор α: в legacy исходная validation, в stable вложенный TRAIN-only holdout", "",
              "Spline строится только по обучающим узлам: legacy использует исходную validation, "
              "stable использует отдельный holdout внутри текущего TRAIN, не внешние OOF/VAL/TEST. "
              "Интерполированная функция оценивается на отложенных исходных точках "
              "внутри TRAIN-диапазона. Test-интенсивности и истинное f не используются. "
              "Если внутри диапазона нет validation-точек, используется α=0 без выдуманной оценки.", "",
              "| Спектр | Validation-точек внутри TRAIN-диапазона | Кандидаты α: Validation RMSE |",
              "|---|---:|---|"]
    for row in selected:
        candidates = row.get("spline_validation_candidates", [])
        trials = []
        for candidate in candidates:
            mse = candidate.get("val_mse")
            rmse = None if mse is None else np.sqrt(mse) * row.get("training_scale", 1.)
            trials.append(f"{display(candidate['smoothing'])}: {display(rmse)}")
        points = candidates[0]["val_points"] if candidates else "—"
        text = "; ".join(trials) or f"α={display(row.get('spline_smoothing'))} задан вручную"
        lines.append(f"| {row['name']} | {points} | {text} |")
    return lines


def tail_table(rows):
    lines = ["", "## Хвосты локального распределения", "",
             "moment2 = integral(x²*q dx). Tail mass — доля массы на x>=0.5, то есть приблизительно "
             "B_loc>=0.1 Тл. Метрики рассчитаны с весами на собственной физической сетке каждого метода. "
             "Меньшая масса здесь не обязательно физически правильнее: широкий профиль может иметь настоящий хвост. "
             "Нулевое значение одного крайнего узла не доказывает отсутствие внутреннего хвоста.", "",
             "| Спектр | moment2: Тихонов | moment2: PINN | Tail mass: Тихонов | Tail mass: PINN | f(B_max): Тихонов | f(B_max): PINN |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['name']} | {row['tikhonov_moment2']:.3e} | {row['moment2']:.3e} | "
                     f"{row['tikhonov_tail_mass']:.3e} | {row['tail_mass']:.3e} | "
                     f"{row['tikhonov_terminal_value']:.3e} | {row['terminal_value']:.3e} |")
    return lines


def save_synthetic_report(args, start, names, rows, status):
    completed = [r["case"] for r in rows if r["method"] == "PINN"]
    lines = report_header("PINN vs Тихонов: симуляционные спектры", args, start, names, completed, status)
    lines += [f"Аддитивный шум σ={args.noise:g}. Исходные измерения и тестовые интенсивности сохранены. "
              "Spline добавляет отдельный prior, не заменяет их сглаженными значениями.", "",
              "| Профиль | Метод | f, rel. L2 | Fit RMSE | Clean RMSE | Test RMSE | Кривизна (70 узлов) |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        lines.append(f"| {r['case']} | {r['method']} | {r['distribution_rel_l2']:.4f} | {r['spectrum_rmse_noisy']:.5f} | "
                     f"{r['spectrum_rmse_clean']:.5f} | {r['test_rmse']:.5f} | {r['roughness']:.2f} |")
    if rows:
        lines += ["", "## Качество формы известного f (НЕ используется для подбора)", "",
                  "W1 в теслах измеряет перемещение вероятностной массы. Peak/FWHM относятся к доминирующему "
                  "пику на сетке генератора; для многопиковых профилей дополнительно показано число пиков. "
                  "Точность отдельного пика и глобальная ошибка — разные характеристики. Delta — конечный grid-resolved пик.", "",
             "| Профиль | Метод | W1, Тл | Ошибка центра пика, Тл | Ошибка FWHM, Тл | Лишних пиков | Пропущенных пиков | Ошибка tail mass |",
                  "|---|---|---:|---:|---:|---:|---:|---:|"]
        for r in rows:
            lines.append(f"| {r['case']} | {r['method']} | {r.get('distribution_w1',np.nan):.5g} | "
                         f"{r.get('peak_position_error',np.nan):.5g} | {r.get('peak_width_error',np.nan):.5g} | "
                         f"{r.get('extra_peaks','—')} | {r.get('missing_peaks','—')} | {r.get('tail_mass_error',np.nan):.5g} |")
        for method in ("Tikhonov (diploma)", "PINN"):
            selected = [r for r in rows if r["method"] == method]
            lines += ["", f"{method}: средний тестовый RMSE = {np.mean([r['test_rmse'] for r in selected]):.5f}; "
                      f"средняя относительная L2-ошибка f = {np.mean([r['distribution_rel_l2'] for r in selected]):.4f}."]
        lines += loss_table([r for r in rows if r["method"] == "PINN"])
        lines += preprocessing_table([r for r in rows if r["method"] == "PINN"])
        lines += tail_table([r for r in rows if r["method"] == "PINN"])
    simulation_operator = (
        "Генерация и оба метода инверсии используют одинаковую 70-точечную трапецеидальную дискретизацию "
        "(inverse crime)." if args.integration_points == 70 and args.quadrature == "trapezoid" else
        "Генерация и Тихонов используют исходную 70-точечную трапецеидальную дискретизацию; "
        "PINN использует указанную выше другую сетку/квадратуру. Это также проверка расхождения дискретизаций."
    )
    lines += ["", "Сглаживание может расширять дельта-пики и округлять ступени. Дельта здесь — узкий пик "
              "на конечной сетке. " + simulation_operator +
              " Физическое расхождение модели здесь не проверяется. Один seed не даёт статистической гарантии.",
              "", "Сохраняются только PNG и report.md. Отчёт обновляется после каждого спектра."]
    write_report(args.output, lines)


def benchmark_tasks(function, items, args):
    """Independent processes; parent alone updates the common report."""
    if args.workers == 1:
        for index,item in enumerate(items,1):
            print(f"[{index}/{len(items)}] {getattr(item,'name',getattr(item,'temperature','spectrum'))}",flush=True)
            yield function(item,args)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            futures = {executor.submit(function,item,args):item for item in items}
            for future in as_completed(futures):
                yield future.result()


def _benchmark_case(case, args):
    rows = []
    seed = args.seed + SYNTHETIC_KINDS.index(case.name)
    tik, tik_density, pinn, errors = compare_spectrum(
        case.field, case.noisy_spectrum, case.local_field, args.output, case.name,
        seed, args, case.distribution, case.clean_spectrum,
    )
    for method, density, prediction in (("Tikhonov (diploma)", tik_density, tik.spectrum),
                                        ("PINN", pinn.checkpoint["benchmark_grid_distribution"], pinn.spectrum)):
        is_pinn = method == "PINN"
        features = distribution_features(density,case.local_field)
        true_features = distribution_features(case.distribution,case.local_field)
        true_tail = density_summary(case.distribution,case.local_field)["tail_mass"]
        predicted_tail = density_summary(density,case.local_field)["tail_mass"]
        rows.append({"case": case.name, "name": case.name, "method": method,
                     "distribution_w1":wasserstein_1(case.distribution,density,case.local_field),
                     "peak_position_error":abs(features["peak_position"]-true_features["peak_position"]),
                     "peak_width_error":abs(features["peak_width"]-true_features["peak_width"]),
                     "extra_peaks":max(0,features["peak_count"]-true_features["peak_count"]),
                     "missing_peaks":max(0,true_features["peak_count"]-features["peak_count"]),
                     "tail_mass_error":abs(predicted_tail-true_tail),
                     "distribution_rel_l2": relative_l2(case.distribution, density, trapezoid_weights(case.local_field)),
                     "spectrum_rmse_noisy": float(np.sqrt(np.mean((prediction - case.noisy_spectrum)**2))),
                     "spectrum_rmse_clean": float(np.sqrt(np.mean((prediction - case.clean_spectrum)**2))),
                     "test_rmse": errors["pinn_test_rmse" if is_pinn else "tikhonov_test_rmse"],
                     **shape_metrics(density, case.local_field),
                     **({key: value for key, value in errors.items()
                         if key in ("tikhonov_moment2", "tikhonov_tail_mass", "tikhonov_terminal_value",
                                    "spline_fit_rmse", "spline_clean_rmse")}
                        if is_pinn else {}),
                     **({"experiment":errors["experiment"]} if is_pinn and "experiment" in errors else {}),
                     **(selection_row(pinn) if is_pinn else {}), "seed": seed})
    return rows


def main():
    parser, args = parse_benchmark_arguments("synthetic")
    cases = all_cases(args.seed, args.noise)
    if args.cases:
        unknown = set(args.cases) - {case.name for case in cases}
        if unknown:
            parser.error(f"Unknown cases: {sorted(unknown)}")
        cases = [case for case in cases if case.name in args.cases]
    args.output.mkdir(parents=True, exist_ok=True)
    rows, start, names = [], timestamp(), [c.name for c in cases]
    save_synthetic_report(args, start, names, rows, "выполняется")
    try:
        for result in benchmark_tasks(_benchmark_case, cases, args):
            rows.extend(result)
            rows.sort(key=lambda row:(names.index(row["case"]),row["method"]=="PINN"))
            save_synthetic_report(args, start, names, rows, "выполняется")
    except BaseException as error:
        save_synthetic_report(args, start, names, rows, f"прерван: {type(error).__name__}")
        raise
    save_synthetic_report(args, start, names, rows, "завершён")
    print(f"Results written to {args.output}", flush=True)


if __name__ == "__main__":
    main()

