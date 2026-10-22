"""v9.12 experiments: gradient accounting and conditional inverse sensitivity.

These diagnostics never select on TEST, prescribe a number of peaks, or replace
the reported single-network solution with an ensemble average.
"""
from __future__ import annotations

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.signal import find_peaks

from .kernel import trapezoid_weights


LOSS_NAMES = ("data", "spline", "curvature", "spectrum_curvature", "tail", "center")
TRAINING_DIAGNOSTIC_FIELDS = (
    "gradient_diagnostics", "loss_balance", "balance_interval", "balance_ema",
    "balance_min", "balance_max", "balance_fraction", "gradient_epsilon",
)
ENSEMBLE_FIELDS = (
    "ensemble_seed_members", "ensemble_noise_members", "ensemble_noise_scale",
    "ensemble_points", "peak_prominence", "peak_match_tolerance",
)


def validate_diagnostic_options(options):
    """Validate settings from CLI OR direct API before an expensive fit."""
    from .config import TrainingConfig
    defaults = {key: getattr(TrainingConfig(), key) for key in TRAINING_DIAGNOSTIC_FIELDS}
    defaults.update(ensemble_seed_members=0, ensemble_noise_members=0,
                    ensemble_noise_scale=1., ensemble_points=1001,
                    peak_prominence=.05, peak_match_tolerance=.005)
    unknown = set(options or {}) - set(defaults)
    if unknown:
        raise ValueError(f"Unknown diagnostic options: {sorted(unknown)}")
    values = {**defaults, **(options or {})}
    if values["loss_balance"] not in ("off", "anneal"):
        raise ValueError("loss_balance must be off or anneal")
    if not isinstance(values["gradient_diagnostics"], (bool, np.bool_)):
        raise ValueError("gradient_diagnostics must be boolean")
    for key, minimum in (("balance_interval", 1), ("ensemble_seed_members", 0),
                         ("ensemble_noise_members", 0), ("ensemble_points", 5)):
        value = values[key]
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < minimum:
            raise ValueError(f"{key} must be an integer >= {minimum}")
    for key in ("balance_ema", "balance_min", "balance_max", "balance_fraction",
                "gradient_epsilon", "ensemble_noise_scale", "peak_prominence", "peak_match_tolerance"):
        if not np.isfinite(values[key]):
            raise ValueError(f"{key} must be finite")
    if not (0 <= values["balance_ema"] < 1 and 0 < values["balance_min"] <= 1 <= values["balance_max"]
            and 0 <= values["balance_fraction"] < 1 and values["gradient_epsilon"] > 0
            and values["ensemble_noise_scale"] >= 0 and 0 < values["peak_prominence"] <= 1
            and values["peak_match_tolerance"] > 0):
        raise ValueError("Invalid balance, noise or peak-diagnostic bounds")
    return values


def loss_gradient_statistics(terms, coefficients, parameters, epsilon=1e-12):
    """L2 norms/cosines of each FULL chain-rule gradient, without touching .grad.

    A,c remain differentiable through their constrained variable projection.
    Values/norms use the current fit's intensity units. norm_share divides by
    the SUM of norms, not by the norm of their potentially cancelling sum.
    """
    parameters = tuple(parameters)
    reference = parameters[0]
    vectors, rows = {}, {}
    for name in LOSS_NAMES:
        term = terms[name]
        gradients = (torch.autograd.grad(term, parameters, retain_graph=True, allow_unused=True)
                     if term.requires_grad else (None,)*len(parameters))
        vector = torch.cat([(torch.zeros_like(p) if g is None else g).detach().reshape(-1)
                            for p, g in zip(parameters, gradients)])
        coefficient = float(coefficients[name])
        vectors[name] = coefficient*vector
        rows[name] = dict(raw_value=float(term.detach().cpu()), coefficient=coefficient,
                          value=float(term.detach().cpu())*coefficient,
                          raw_norm=float(torch.linalg.vector_norm(vector).cpu()),
                          weighted_norm=float(torch.linalg.vector_norm(vectors[name]).cpu()))
    data = vectors["data"]
    data_norm = rows["data"]["weighted_norm"]
    norm_sum = sum(row["weighted_norm"] for row in rows.values())
    for name, row in rows.items():
        denominator = row["weighted_norm"]*data_norm
        row["cosine_data"] = (float(np.clip(float(torch.dot(vectors[name], data).cpu())/denominator,-1.,1.))
                              if denominator > epsilon**2 else None)
        row["norm_share"] = row["weighted_norm"]/norm_sum if norm_sum > epsilon else 0.
    total = sum(vectors.values(), torch.zeros_like(data, device=reference.device))
    return dict(terms=rows, total_norm=float(torch.linalg.vector_norm(total).cpu()))


def balanced_multipliers(statistics, current, cfg):
    """Bounded EMA gradient-ratio annealing; data weight is ALWAYS one.

    Inspired by Wang et al., not a verbatim reproduction of their PDE method.
    Only nonzero, differentiable priors can change. All multipliers are reset
    before the fixed-objective Adam tail and every L-BFGS call.
    """
    updated = dict(current)
    reference = statistics["terms"]["data"]["weighted_norm"]
    if reference <= cfg.gradient_epsilon:
        return updated
    for name in LOSS_NAMES[1:]:
        row = statistics["terms"][name]
        norm = row["weighted_norm"]
        if row["coefficient"] == 0 or norm <= cfg.gradient_epsilon:
            continue
        target = np.clip(current[name]*reference/norm, cfg.balance_min, cfg.balance_max)
        updated[name] = float(np.clip(cfg.balance_ema*current[name]+(1-cfg.balance_ema)*target,
                                     cfg.balance_min, cfg.balance_max))
    updated["data"] = 1.
    return updated


def diagnostic_peaks(density, grid, prominence):
    values = np.asarray(density)
    indices = find_peaks(values, prominence=prominence*max(float(values.max()), 1e-20))[0]
    return np.asarray(grid)[indices]


def match_peaks(reference, observed, tolerance):
    """One-to-one proximity matching, used ONLY after all fits are complete."""
    reference, observed = np.asarray(reference), np.asarray(observed)
    positions = np.full(len(reference), np.nan)
    if len(reference) and len(observed):
        distance = abs(reference[:, None]-observed[None, :])
        # Ineligible pairs must not consume a closer eligible assignment.
        cost = np.where(distance <= tolerance, distance, tolerance*(len(reference)+len(observed)+1))
        rows, cols = linear_sum_assignment(cost)
        for i, j in zip(rows, cols):
            if distance[i, j] <= tolerance:
                positions[i] = observed[j]
    return positions


def stability_ensemble(base, fit_member, target, mask, sigma, seed, options):
    """Fresh conditional fits at FIXED selected architecture/lambda/center/grid.

    fit_member(values, seed) returns (PinnResult, intensity_scale).
    TEST labels are zeroed BEFORE the callback, not merely ignored in a metric.
    Hyperparameter/calibration uncertainty and grid uncertainty are not sampled.
    Noisy members add perturbations to already noisy observations: sensitivity,
    not a calibrated bootstrap posterior or a confidence interval.
    """
    from .train import checkpoint_density, density_wasserstein
    options = validate_diagnostic_options(options)
    target, mask = np.asarray(target, dtype=float), np.asarray(mask, dtype=bool)
    if mask.shape != target.shape or mask.sum() < 4 or not np.isfinite(sigma) or sigma < 0:
        raise ValueError("Valid observation mask and finite nonnegative sigma required")
    grid = np.linspace(base.checkpoint["local_field"][0], base.checkpoint["local_field"][-1],
                       options["ensemble_points"])
    baseline = checkpoint_density(base.checkpoint, grid)
    reference = diagnostic_peaks(baseline, grid, options["peak_prominence"])
    safe_values = np.where(mask, target, 0.)
    result = dict(grid=grid, baseline=baseline, reference_peaks=reference, sigma=float(sigma),
                  source_points=int(mask.sum()), mask=mask.copy(), groups={},
                  interpretation="conditional seed/noise sensitivity; NOT a confidence interval; no averaging for prediction")
    for group, count in (("seed", options["ensemble_seed_members"]), ("noise", options["ensemble_noise_members"])):
        profiles, rows, matches = [], [], []
        for index in range(count):
            values = safe_values.copy()
            member_seed = seed+100000+index if group == "seed" else seed
            noise_seed = seed+200000+index if group == "noise" else None
            if group == "noise":
                values[mask] += np.random.default_rng(noise_seed).normal(
                    0., sigma*options["ensemble_noise_scale"], int(mask.sum()))
            fitted, scale = fit_member(values, member_seed)
            density = checkpoint_density(fitted.checkpoint, grid)
            positions = diagnostic_peaks(density, grid, options["peak_prominence"])
            profiles.append(density)
            matches.append(match_peaks(reference, positions, options["peak_match_tolerance"]))
            rows.append(dict(seed=member_seed, noise_seed=noise_seed, peaks=positions.tolist(),
                             fit_rmse=float(np.sqrt(np.mean((fitted.spectrum[mask]*scale-target[mask])**2))),
                             perturbed_fit_rmse=float(np.sqrt(np.mean((fitted.spectrum[mask]*scale-values[mask])**2))),
                             w1=density_wasserstein(baseline, density, grid),
                             mass_error=abs(float(density@trapezoid_weights(grid))-1.)))
        if profiles:
            profiles, matches = np.asarray(profiles), np.asarray(matches)
            result["groups"][group] = dict(
                profiles=profiles, lower=profiles.min(axis=0), upper=profiles.max(axis=0),
                mean=profiles.mean(axis=0), std=profiles.std(axis=0), members=rows,
                peak_support=np.isfinite(matches).mean(axis=0), matched_positions=matches)
    return result
