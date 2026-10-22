"""Training engine: single-fit objective, selection, and final refits.

User-editable values live in config.py. The sections below separate the
continuous-density math, one-network optimization, and model-selection policy.
TrainingConfig and old search constants are re-exported for API compatibility.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .kernel import as_torch, build_forward_matrix, trapezoid_weights
from .data import prepare_spline_spectrum, select_spline_smoothing
from .model import DistributionNet
from .diagnostics import (LOSS_NAMES, TRAINING_DIAGNOSTIC_FIELDS,
                          balanced_multipliers, loss_gradient_statistics,
                          stability_ensemble, validate_diagnostic_options)


from .config import (
    MODEL_VERSION, LARMOR_FIELD, TrainingConfig, SOLVER,
    CURVATURE_CANDIDATES, TAIL_CANDIDATES, ARCHITECTURE_CANDIDATES,
    LEARNING_RATE_CANDIDATES, SPLINE_WEIGHT_CANDIDATES, COORDINATE_CANDIDATES,
    STABLE_CURVATURE_CANDIDATES, RESOLUTION_CURVATURE_CANDIDATES,
    TV2_CURVATURE_CANDIDATES, LOG_MASS_CURVATURE_CANDIDATES,
    CENTER_CURVATURE_CANDIDATES, STABLE_ARCHITECTURES,
    STABLE_SPLINE_WEIGHT_CANDIDATES,
)


# --- Continuous density and differentiable physical objective -----------------
@lru_cache(maxsize=16)
def curvature_sites(count):
    # Preserve the total collocation budget, but spend all sites on a
    # high-order deterministic rule instead of a noisy half-jitter estimate.
    gauss, gauss_weights = np.polynomial.legendre.leggauss(2*count)
    return (gauss+1)/2, gauss_weights/2


def continuous_curvature(model, normalizer, span, cfg, local_weights):
    """Continuous curvature of q(x) or r(u), with taper/Jacobian/chain rule.

    A deterministic high-order Gauss-Legendre quadrature
    is independent of integration nodes and initialization. No first derivative
    enters the loss; it is only an intermediate autograd operation. The original
    density normalizer remains differentiable with respect to NN parameters, but
    is independent of the collocation coordinates being differentiated.
    """
    coordinates, quadrature = curvature_sites(cfg.dense_points - 1)
    with torch.enable_grad():
        site = as_torch(coordinates, next(model.parameters()).device).requires_grad_(True)
        if cfg.regularization_coordinate == "log_mass":
            length = np.log1p(1/cfg.coordinate_scale)
            x = cfg.coordinate_scale*torch.expm1(length*site)
            jacobian = length*(cfg.coordinate_scale+x)
        else:
            x = site
            jacobian = 1.
        if cfg.coordinate == "linear":
            u = x
        elif cfg.coordinate_scale < 1e-150:
            u = (torch.log(x+cfg.coordinate_scale)-np.log(cfg.coordinate_scale))/(np.log1p(cfg.coordinate_scale)-np.log(cfg.coordinate_scale))
        else:
            u = torch.log1p(x/cfg.coordinate_scale)/np.log1p(1/cfg.coordinate_scale)
        q = model((2*u-1)[:, None])*x*(1-x)**2*span/normalizer
        regularized_density = q*jacobian
        first = torch.autograd.grad(regularized_density.sum(), site, create_graph=True)[0]
        second = torch.autograd.grad(first.sum(), site, create_graph=True)[0]
        pilot_x = np.linspace(0., 1., cfg.dense_points)[1:-1]
        omega = np.interp(x.detach().cpu().numpy(), pilot_x, local_weights)
        w = as_torch(quadrature, site.device)
        raw = (w*second.square()).sum()
        energy = curvature_energy(second,cfg)
        weighted = (w*as_torch(omega, x.device)*energy).sum()
    return weighted, raw


def curvature_energy(second, cfg):
    """Smooth TV of the first derivative, NOT a penalty on its magnitude.

    No modes, sign constraints, peak positions or widths are prescribed.
    The rational form avoids cancellation around zero. R scales as width^-2
    for a narrow unit-mass peak, versus width^-5 for squared curvature.
    """
    if cfg.curvature_penalty == "l2":
        return second.square()
    if cfg.curvature_penalty != "tv2":
        raise ValueError("curvature_penalty must be l2 or tv2")
    epsilon = cfg.curvature_epsilon
    return second.square()/(torch.sqrt(second.square()+epsilon**2)+epsilon)


def regularization_grid(x, cfg):
    """Coordinates and Jacobian for the SAME probability measure q dx=r du."""
    if cfg.regularization_coordinate == "log_mass":
        length=np.log1p(1/cfg.coordinate_scale)
        return np.log1p(x/cfg.coordinate_scale)/length,length*(cfg.coordinate_scale+x)
    return x,np.ones_like(x)


def make_model(cfg: TrainingConfig, grid_points: int):
    return DistributionNet(cfg.hidden, cfg.depth, cfg.activation, cfg.output)


def network_coordinate(x: np.ndarray, cfg: TrainingConfig) -> np.ndarray:
    """Rescale one input, without changing the physical density/penalty grid.

    Log expands the narrow low-field region. It is still ONE scalar input,
    not a Fourier encoding or a basis representation of the density.
    """
    if cfg.coordinate not in COORDINATE_CANDIDATES:
        raise ValueError("coordinate must be linear or log")
    if not np.isfinite(cfg.coordinate_scale) or cfg.coordinate_scale <= 0:
        raise ValueError("coordinate_scale must be finite and positive")
    x = np.asarray(x, dtype=float)
    if cfg.coordinate == "linear":
        coordinate = x
    elif cfg.coordinate_scale < 1e-150:
        # Avoid overflow in x/scale for tiny positive subnormal scales.
        coordinate = (np.log(x + cfg.coordinate_scale) - np.log(cfg.coordinate_scale)) / (np.log1p(cfg.coordinate_scale) - np.log(cfg.coordinate_scale))
    else:
        coordinate = np.log1p(x / cfg.coordinate_scale) / np.log1p(1 / cfg.coordinate_scale)
    return 2 * coordinate - 1


def positive_affine_projection(signal: torch.Tensor, target: torch.Tensor,
                               ridge: torch.Tensor | float = 0.,
                               weights: torch.Tensor | None = None):
    """Exact variable projection: min sum(w*(A*s+c-y)^2)+ridge*A^2.

    Enumerating the interior and two boundaries gives a piecewise differentiable
    variable projection, without clipping the resulting spectrum after fitting.
    """
    if weights is None:
        weights = torch.ones_like(signal) / signal.numel()
    else:
        if (weights.shape != signal.shape or not torch.isfinite(weights).all()
                or torch.any(weights < 0) or weights.sum() <= 0):
            raise ValueError("Projection weights must be finite, nonnegative and nonzero")
        weights = weights / weights.sum()
    signal_mean, target_mean = (weights * signal).sum(), (weights * target).sum()
    centered = signal - signal_mean
    amplitude = (weights * centered * (target - target_mean)).sum() / ((weights * centered.square()).sum() + ridge).clamp_min(1e-20)
    background = target_mean - amplitude * signal_mean
    zero = signal.new_zeros(())
    candidates = torch.stack([
        torch.stack([amplitude.clamp_min(0), background.clamp_min(0)]),
        torch.stack([(weights * signal * target).sum().clamp_min(0) / ((weights * signal.square()).sum() + ridge).clamp_min(1e-20), zero]),
        torch.stack([zero, target_mean.clamp_min(0)]),
    ])
    errors = ((weights * (candidates[:, :1] * signal + candidates[:, 1:] - target).square()).sum(dim=1)
              + ridge * candidates[:, 0].square())
    return candidates[torch.argmin(errors)].unbind()


@dataclass
class PinnResult:
    distribution: np.ndarray
    spectrum: np.ndarray
    background: float
    amplitude: float
    final_loss: float
    dense_grid: np.ndarray
    dense_distribution: np.ndarray
    roughness: float
    config: TrainingConfig
    checkpoint: dict
    history: list[dict[str, float]]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.checkpoint, path)


def derivative_penalties(q: torch.Tensor, spacing: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Return mean squared slope and curvature on a uniform dimensionless grid.

    Slope is retained only as a diagnostic; ONLY curvature enters the objective.
    """
    if q.ndim != 1 or q.numel() < 3:
        raise ValueError("Derivative penalties require at least three density samples")
    if not np.isfinite(spacing) or spacing <= 0:
        raise ValueError("Derivative spacing must be finite and positive")
    slope = (q[1:] - q[:-1]) / spacing
    curvature = (q[2:] - 2 * q[1:-1] + q[:-2]) / spacing**2
    return slope.square().mean(), curvature.square().mean()


def validate_inputs(forward: np.ndarray, spectrum: np.ndarray, local_field: np.ndarray) -> None:
    if forward.shape != (len(spectrum), len(local_field)):
        raise ValueError("Forward matrix and grids have incompatible shapes")
    if len(local_field) < 4 or np.any(np.diff(local_field) <= 0):
        raise ValueError("Local field grid must be strictly increasing, with >= 4 points")
    if not all(np.isfinite(v).all() for v in (forward, spectrum, local_field)):
        raise ValueError("Input contains non-finite values")


def spectrum_contrast_matrix(field):
    """Geometry-only, row-normalized curvature contrasts; C@1=C@B=0.

    Uses ORIGINAL measurement coordinates, never spline grid density or labels.
    For independent noise sigma, each contrast has noise variance sigma².
    It regularizes the SAME Qf prediction, not a second neural network.
    """
    field=np.asarray(field,dtype=float)
    if field.ndim!=1 or len(field)<3 or not np.isfinite(field).all() or np.any(np.diff(field)<=0):
        raise ValueError("Spectrum curvature requires >=3 increasing finite coordinates")
    left,right=np.diff(field)[:-1],np.diff(field)[1:]
    a,b=right/(left+right),left/(left+right)
    norm=np.sqrt(a*a+1+b*b)
    result=np.zeros((len(field)-2,len(field)))
    rows=np.arange(len(field)-2)
    result[rows,rows]=a/norm
    result[rows,rows+1]=-1/norm
    result[rows,rows+2]=b/norm
    return result


def _initial_density(forward, spectrum, local_field, mask, cfg, spline=None, spline_forward=None,
                     curvature_weights=None, spectrum_contrast=None, return_score=False):
    """Deterministic nonnegative inverse solution, ONLY an initialization.

    Unknown p=A*q, q=span*f. The convex teacher uses data+spline+curvature
    on the integration grid. The final MLP uses its own dense curvature and
    moment prior; no teacher is used at inference or on held-out intensities.
    """
    from scipy.optimize import lsq_linear

    if cfg.curvature_penalty == "tv2":
        # A TRAIN-only IRLS initializer, not a frozen pilot prior or inference
        # substitute. The final NN differentiates its OWN TV2 functional.
        base = replace(cfg,curvature_penalty="l2")
        q = _initial_density(forward,spectrum,local_field,mask,
                             replace(base,smooth_weight=min(cfg.smooth_weight,1e-8)),spline,spline_forward,
                             spectrum_contrast=spectrum_contrast)
        x = (local_field-local_field[0])/np.ptp(local_field)
        for _ in range(8):
            coordinate,jacobian=regularization_grid(x,cfg)
            slopes = np.diff(q*jacobian)/np.diff(coordinate)
            second = 2*np.diff(slopes)/(coordinate[2:]-coordinate[:-2])
            weights = .5/np.sqrt(second**2+cfg.curvature_epsilon**2)
            if curvature_weights is not None:
                weights *= curvature_weights
            trial = _initial_density(forward,spectrum,local_field,mask,base,spline,spline_forward,weights,
                                     spectrum_contrast=spectrum_contrast)
            delta = np.linalg.norm(trial-q)/max(np.linalg.norm(q),1e-15)
            q = trial
            if delta<1e-4:
                break
        return q

    span = float(local_field[-1] - local_field[0])
    x = (local_field - local_field[0]) / span
    regularization_x,jacobian = regularization_grid(x,cfg)
    n = len(x)
    design = np.column_stack((forward[mask, 1:-1] / span, np.ones(mask.sum())))
    design /= np.sqrt(mask.sum())
    observed = spectrum[mask] / np.sqrt(mask.sum())
    if cfg.spectrum_curvature_weight:
        contrast=(spectrum_contrast if spectrum_contrast is not None
                  else spectrum_contrast_matrix(np.arange(len(spectrum))))
        penalty=np.column_stack((contrast@forward[:,1:-1]/span,np.zeros(len(contrast))))
        design=np.vstack((design,np.sqrt(cfg.spectrum_curvature_weight/len(contrast))*penalty))
        observed=np.r_[observed,np.zeros(len(contrast))]
    if spline is not None and cfg.spline_weight:
        root_w = np.sqrt(cfg.spline_weight * spline.weights)
        design = np.vstack((design, np.column_stack((spline_forward[:, 1:-1] / span,
                                                     np.ones(len(root_w)))) * root_w[:, None]))
        observed = np.concatenate((observed, spline.intensity * root_w))
    # Nonuniform-grid D2; endpoints of p are fixed to zero, as in the MLP.
    d2 = np.zeros((n - 2, n))
    for j in range(1, n - 1):
        left, right = regularization_x[j] - regularization_x[j - 1], regularization_x[j + 1] - regularization_x[j]
        d2[j - 1, j - 1:j + 2] = (2 / (left * (left + right)),
                                  -2 / (left * right),
                                  2 / (right * (left + right)))
    d2 *= jacobian[None,:]
    if cfg.smooth_weight:
        penalty = np.column_stack((d2[:, 1:-1], np.zeros(n - 2)))
        if curvature_weights is not None:
            penalty *= np.sqrt(np.asarray(curvature_weights))[:, None]
        if cfg.regularization_coordinate == "log_mass":
            site_weights=.5*(regularization_x[2:]-regularization_x[:-2])
        else:
            site_weights=np.full(n-2,1/(n-2))
        design = np.vstack((design, np.sqrt(cfg.smooth_weight*site_weights)[:,None] * penalty))
        observed = np.concatenate((observed, np.zeros(n - 2)))
    column_scale = np.maximum(np.linalg.norm(design, axis=0), 1e-15)
    fitted = lsq_linear(design / column_scale, observed, bounds=(0., np.inf),
                        method="bvls", tol=1e-9, max_iter=1000)
    if not fitted.success or not np.isfinite(fitted.x).all():
        # A safe broad initialization, never silently accept a failed solver.
        p = x * (1 - x)**2
    else:
        p = np.r_[0., fitted.x[:-1] / column_scale[:-1], 0.]
        # Active-set arithmetic may leave tiny negative roundoff at a bound.
        if float(p.min()) < -1e-8*max(float(p.max()),1.):
            raise RuntimeError("Inverse initializer violated its positivity bounds")
        p = np.maximum(p,0.)
    mass = float(p @ (trapezoid_weights(local_field) / span))
    if mass <= 1e-15:
        p = x * (1 - x)**2
        mass = float(p @ (trapezoid_weights(local_field) / span))
    q = p / mass
    if return_score:
        objective=float(np.sum((design / column_scale @ fitted.x-observed)**2)) if fitted.success and np.isfinite(fitted.x).all() else np.inf
        return q,objective
    return q


def select_refit_center(field,target,grid,mask,cfg,builder,previous,proposed,variance,prior_weight):
    """Guard a proposed recalibration using the CURRENT regularized inverse.

    This is a discrete-teacher surrogate, not a claimed global NN optimum.
    Keep the previous centre unless the improvement exceeds current-data
    discrepancy. All comparisons use the same actual spline and lambda.
    """
    if previous == proposed:
        return previous,[]
    prior=prepare_spline_spectrum(field,target,mask,cfg.spline_points,0.,interpolate=True)
    contrast=spectrum_contrast_matrix(field)
    rows=[]
    for shift in (previous,proposed):
        matrix=builder(field,grid,shift)
        spline_matrix=builder(prior.field,grid,shift)
        actual=replace(cfg,curvature_penalty="l2")
        weights=local_curvature_weights(matrix,target,grid,mask,actual)
        x=(grid-grid[0])/np.ptp(grid)
        weights=np.interp(x[1:-1],np.linspace(0,1,cfg.dense_points)[1:-1],weights)
        _,score=_initial_density(matrix,target,grid,mask,actual,prior,spline_matrix,weights,
                                 spectrum_contrast=contrast,return_score=True)
        score += prior_weight*(shift/cfg.center_prior_std)**2
        rows.append({"shift":shift,"regularized_teacher_objective":score})
    accepted=rows[1]["regularized_teacher_objective"] < rows[0]["regularized_teacher_objective"]-variance
    return (proposed if accepted else previous),rows


def local_curvature_weights(forward, target, grid, mask, cfg):
    """Frozen bounded weights from a TRAIN-only convex smooth pilot, not the NN.

    UPEN-inspired, not the published UPEN iteration or its convergence theorem.
    Even a protected pilot peak retains at least adaptive_floor of the penalty.
    """
    if not 0 < cfg.adaptive_floor <= 1 or not np.isfinite(cfg.adaptive_floor):
        raise ValueError("adaptive_floor must be finite and in (0,1]")
    if cfg.adaptive_pilot_weight <= 0 or not np.isfinite(cfg.adaptive_pilot_weight):
        raise ValueError("adaptive_pilot_weight must be finite and positive")
    dense_x = np.linspace(0., 1., cfg.dense_points)
    if not cfg.adaptive_curvature:
        return np.ones(cfg.dense_points - 2)
    pilot_cfg = replace(cfg, smooth_weight=cfg.adaptive_pilot_weight, spline_weight=0.,
                        adaptive_curvature=False)
    pilot = _initial_density(forward, target, grid, mask, pilot_cfg)
    x = (grid - grid[0]) / np.ptp(grid)
    values = np.interp(dense_x, x, pilot)
    values = np.convolve(np.pad(values, (2,2), mode="edge"), np.ones(5)/5, mode="valid")
    feature = np.abs(np.diff(values, n=2))
    protection = feature / max(float(feature.max()), 1e-15)
    return 1 - (1 - cfg.adaptive_floor)*protection


# --- Optimize ONE network on ONE permitted observation mask ------------------
def train_pinn(
    forward: np.ndarray, spectrum: np.ndarray, local_field: np.ndarray,
    seed: int = 16, adam_steps: int | None = None, lbfgs_steps: int | None = None,
    smooth_weight: float | None = None, tail_weight: float | None = None,
    device: str = "cpu", config: TrainingConfig | None = None,
    train_mask: np.ndarray | None = None, initial_state: dict | None = None,
    field: np.ndarray | None = None, forward_builder=None,
    initial_density: np.ndarray | None = None,
    local_weights_override: np.ndarray | None = None,
) -> PinnResult:
    """One positive MLP, exact physical integral, optional TRAIN-only spline prior.

    L = MSE(A*Q*f+c, y) + lambda_s * integral((A*Qs*f+c-S_train)^2)
        + lambda_2*A^2*R_f + lambda_g*A^2*mean((C*Q*f)^2)
        + lambda_tail*integral(x^2*q).
    A,c>=0 are projected against the COMPLETE quadratic part of this loss.
    No second network, Fourier encoding, Gaussian basis or slope penalty.
    """
    validate_inputs(forward, spectrum, local_field)
    cfg = config or TrainingConfig()
    overrides = {k: v for k, v in (("adam_steps", adam_steps), ("lbfgs_steps", lbfgs_steps),
                                  ("smooth_weight", smooth_weight), ("tail_weight", tail_weight)) if v is not None}
    cfg = replace(cfg, **overrides)
    validate_diagnostic_options({key:getattr(cfg,key) for key in TRAINING_DIAGNOSTIC_FIELDS})
    network_coordinate(np.array([0., 1.]), cfg)
    if cfg.curvature_method not in ("finite_difference", "autodiff"):
        raise ValueError("Unknown curvature method")
    if cfg.curvature_penalty not in ("l2","tv2") or not np.isfinite(cfg.curvature_epsilon) or cfg.curvature_epsilon<=0:
        raise ValueError("Valid curvature penalty and positive finite epsilon required")
    if cfg.regularization_coordinate not in ("physical","log_mass"):
        raise ValueError("regularization_coordinate must be physical or log_mass")
    if cfg.regularization_coordinate == "log_mass" and cfg.curvature_method != "autodiff":
        raise ValueError("log_mass regularization requires autodiff")
    if (not np.isfinite(cfg.field_shift) or not np.isfinite(cfg.center_prior_std) or cfg.center_prior_std <= 0
            or not np.isfinite(cfg.center_prior_weight) or cfg.center_prior_weight < 0):
        raise ValueError("Finite shift, positive center prior std and nonnegative weight required")
    if not all(np.isfinite(v) and v >= 0 for v in
               (cfg.smooth_weight, cfg.tail_weight, cfg.spline_weight, cfg.spline_smoothing)):
        raise ValueError("Penalty weights and spline smoothing must be finite and non-negative")
    counts = (cfg.adam_steps, cfg.lbfgs_steps, cfg.pretrain_steps, cfg.pretrain_max_steps, cfg.dense_points, cfg.spline_points)
    if any(isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) for v in counts):
        raise ValueError("Training steps and grid counts must be integers")
    if min(cfg.adam_steps, cfg.lbfgs_steps, cfg.pretrain_steps) < 0 or cfg.dense_points < 3 or cfg.spline_points < 5:
        raise ValueError("Non-negative steps, >=3 derivative points, >=5 spline points required")
    if cfg.pretrain_max_steps < 0 or not np.isfinite(cfg.pretrain_tolerance) or cfg.pretrain_tolerance < 0:
        raise ValueError("Pretraining cap and tolerance must be finite and nonnegative")
    if not np.isfinite(cfg.learning_rate) or cfg.learning_rate <= 0:
        raise ValueError("Learning rate must be finite and positive")
    if np.any(forward < 0):
        raise ValueError("Nonnegative spectra require a nonnegative physical kernel")
    if not np.isfinite(cfg.spectrum_curvature_weight) or cfg.spectrum_curvature_weight<0:
        raise ValueError("spectrum_curvature_weight must be finite and nonnegative")
    mask_array = np.ones(len(spectrum), dtype=bool) if train_mask is None else np.asarray(train_mask, dtype=bool)
    if mask_array.shape != spectrum.shape or mask_array.sum() < 4:
        raise ValueError("Training mask must select at least four spectral points")

    spline, spline_forward = None, None
    builder = forward_builder or (lambda b: build_forward_matrix(b, local_field))
    if field is not None:
        field = np.asarray(field, dtype=float)
        if field.shape != spectrum.shape:
            raise ValueError("Field and spectrum must have matching shapes")
        supplied = np.asarray(builder(field))
        if supplied.shape != forward.shape or not np.allclose(supplied, forward, rtol=1e-10, atol=1e-12):
            raise ValueError("forward_builder must reproduce the supplied physical forward matrix")
        spline = prepare_spline_spectrum(field, spectrum, mask_array, cfg.spline_points, cfg.spline_smoothing,
                                         interpolate=cfg.interpolate_spline)
        spline_forward = np.asarray(builder(spline.field))
        validate_inputs(spline_forward, spline.intensity, local_field)
        if np.any(spline_forward < 0):
            raise ValueError("Spline forward kernel must be nonnegative")
    elif cfg.spline_weight:
        raise ValueError("A spline prior requires field coordinates")

    torch.manual_seed(seed)
    torch.set_num_threads(1)
    model = make_model(cfg, len(local_field)).to(device=device, dtype=torch.float64)
    if initial_state is not None:
        model.load_state_dict(initial_state)
    matrix, target = as_torch(forward, device), as_torch(spectrum, device)
    spectrum_contrast=spectrum_contrast_matrix(field if field is not None else np.arange(len(spectrum)))
    spectrum_contrast_tensor=as_torch(spectrum_contrast,device)
    weights = as_torch(trapezoid_weights(local_field), device)
    span = float(local_field[-1] - local_field[0])
    x = (local_field - local_field[0]) / span
    dense_x = np.linspace(0, 1, cfg.dense_points)
    grid_input = as_torch(network_coordinate(x, cfg)[:, None], device)
    dense_input = as_torch(network_coordinate(dense_x, cfg)[:, None], device)
    taper, dense_taper = as_torch(x*(1-x)**2, device), as_torch(dense_x*(1-dense_x)**2, device)
    normalized_weights = weights / span
    x_tensor = as_torch(x, device)
    mask = torch.as_tensor(mask_array, device=device)
    data_weights = target[mask].new_full((int(mask_array.sum()),), 1 / mask_array.sum())
    if spline is not None:
        spline_matrix = as_torch(spline_forward, device)
        spline_target = as_torch(spline.intensity, device)
        spline_weights = as_torch(spline.weights, device)
    h = 1 / (cfg.dense_points - 1)
    local_weights = (local_curvature_weights(forward, spectrum, local_field, mask_array, cfg)
                     if local_weights_override is None else np.asarray(local_weights_override,dtype=float))
    if (local_weights.shape != (cfg.dense_points-2,) or not np.isfinite(local_weights).all()
            or np.any(local_weights<=0) or np.any(local_weights>1)):
        raise ValueError("Local curvature weights must be finite, positive, bounded and match D2")
    curvature_weights = as_torch(local_weights, device)

    def density_values():
        raw = model(grid_input)*taper
        norm = (raw*weights).sum().clamp_min(1e-15)
        return raw/norm, model(dense_input)*dense_taper/norm, norm

    pretrain_initial, pretrain_final, pretrain_actual = None, None, 0
    if initial_state is None and cfg.pretrain_steps:
        if initial_density is None:
            interior_x = x[1:-1]
            teacher_weights = np.interp(interior_x, dense_x[1:-1], local_weights)
            initial_density = _initial_density(forward, spectrum, local_field, mask_array, cfg, spline,
                                               spline_forward, teacher_weights,spectrum_contrast=spectrum_contrast)
        teacher = as_torch(np.asarray(initial_density), device)
        if teacher.shape != weights.shape or not torch.isfinite(teacher).all() or torch.any(teacher < 0):
            raise ValueError("Initialization density must be a finite nonnegative grid vector")
        teacher = teacher / (teacher * normalized_weights).sum().clamp_min(1e-15)
        teacher_scale = (teacher.square()*normalized_weights).sum().clamp_min(1e-15)
        def pretrain_loss():
            density, _, _ = density_values()
            return (((density*span-teacher).square()*normalized_weights).sum() / teacher_scale)
        pretrain_initial = float(pretrain_loss().detach().cpu())
        pre_optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
        for _ in range(cfg.pretrain_steps):
            pre_optimizer.zero_grad(set_to_none=True)
            pretrain_loss().backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), SOLVER.gradient_clip)
            pre_optimizer.step()
        pretrain_actual = cfg.pretrain_steps
        if cfg.lbfgs_steps:
            pre_lbfgs = torch.optim.LBFGS(model.parameters(), max_iter=min(SOLVER.pretrain_lbfgs,cfg.lbfgs_steps),
                                        line_search_fn="strong_wolfe", tolerance_change=SOLVER.pretrain_tolerance_change)
            def pre_closure():
                pre_lbfgs.zero_grad(set_to_none=True)
                loss = pretrain_loss()
                loss.backward()
                return loss
            pre_lbfgs.step(pre_closure)
        pretrain_final = float(pretrain_loss().detach().cpu())
        # Narrow teachers can remain poorly represented after 200 steps. Refine
        # only against THIS TRAIN-only teacher; no validation/test feedback.
        if pretrain_final > cfg.pretrain_tolerance:
            for step in range(cfg.pretrain_steps,cfg.pretrain_max_steps):
                pre_optimizer.zero_grad(set_to_none=True)
                pretrain_loss().backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),SOLVER.gradient_clip)
                pre_optimizer.step()
                pretrain_actual = step+1
                if pretrain_actual%100 == 0 and float(pretrain_loss().detach()) <= cfg.pretrain_tolerance:
                    break
            if cfg.lbfgs_steps and pretrain_actual>cfg.pretrain_steps:
                pre_lbfgs = torch.optim.LBFGS(model.parameters(),max_iter=min(SOLVER.extended_pretrain_lbfgs,cfg.lbfgs_steps),
                                             line_search_fn="strong_wolfe",tolerance_change=SOLVER.pretrain_tolerance_change)
                pre_lbfgs.step(pre_closure)
            pretrain_final = float(pretrain_loss().detach().cpu())

    multipliers = {name:1. for name in LOSS_NAMES}
    gradient_history = []
    anneal_steps = int(cfg.adam_steps*cfg.balance_fraction) if cfg.loss_balance == "anneal" else 0

    def coefficients():
        return dict(data=1., spline=cfg.spline_weight*multipliers["spline"],
                    curvature=cfg.smooth_weight*multipliers["curvature"],
                    spectrum_curvature=cfg.spectrum_curvature_weight*multipliers["spectrum_curvature"],
                    tail=cfg.tail_weight*multipliers["tail"], center=cfg.center_prior_weight)

    def evaluate():
        coefficient = coefficients()
        density, dense_density, norm = density_values()
        if cfg.curvature_method == "autodiff":
            curvature, _ = continuous_curvature(model, norm, span, cfg, local_weights)
        else:
            differences = torch.diff(dense_density*span, n=2) / h**2
            curvature = (curvature_weights*curvature_energy(differences,cfg)).mean()
        moment = (normalized_weights*x_tensor.square()*density*span).sum()
        signal = matrix @ density
        spectrum_curvature=(spectrum_contrast_tensor@signal).square().mean()
        projected_signal, projected_target, projection_weights = signal[mask], target[mask], data_weights
        if spline is not None and coefficient["spline"]:
            spline_signal = spline_matrix @ density
            projected_signal = torch.cat((projected_signal, spline_signal))
            projected_target = torch.cat((projected_target, spline_target))
            projection_weights = torch.cat((data_weights, coefficient["spline"]*spline_weights))
        # Projection normalizes its weights. The ridge MUST divide by their
        # original sum to retain exactly the same complete objective.
        amplitude, background = positive_affine_projection(
            projected_signal, projected_target,
            (coefficient["curvature"]*curvature+coefficient["spectrum_curvature"]*spectrum_curvature) / projection_weights.sum(),
            weights=projection_weights)
        prediction = amplitude*signal+background
        data_mse = (prediction[mask]-target[mask]).square().mean()
        spline_mse = target.new_zeros(())
        if spline is not None:
            spline_mse = (spline_weights*(amplitude*(spline_matrix@density)+background-spline_target).square()).sum()
        loss = (data_mse+coefficient["spline"]*spline_mse+coefficient["curvature"]*amplitude.square()*curvature
                +coefficient["spectrum_curvature"]*amplitude.square()*spectrum_curvature
                +coefficient["tail"]*moment+coefficient["center"]*(cfg.field_shift/cfg.center_prior_std)**2)
        return prediction, density, dense_density, amplitude, background, loss, data_mse, curvature, moment, spline_mse,spectrum_curvature

    def diagnose(values, step, phase):
        terms = dict(data=values[6], spline=values[9], curvature=values[3].square()*values[7],
                     spectrum_curvature=values[3].square()*values[10], tail=values[8],
                     center=target.new_tensor((cfg.field_shift/cfg.center_prior_std)**2))
        statistics = loss_gradient_statistics(terms, coefficients(), model.parameters(), cfg.gradient_epsilon)
        gradient_history.append(dict(step=step, phase=phase, multipliers=dict(multipliers), **statistics))
        return statistics

    history, best_state, best_loss = [], None, np.inf
    def remember(step):
        nonlocal best_state, best_loss
        with torch.no_grad():
            v = evaluate()
            loss = float(v[5].cpu())
            if np.isfinite(loss) and loss < best_loss:
                best_loss = loss
                best_state = {k: t.detach().clone() for k,t in model.state_dict().items()}
            if step % 100 == 0 or step in (cfg.adam_steps, cfg.adam_steps+cfg.lbfgs_steps):
                history.append({"step": step, "loss": loss, "data_mse": float(v[6].cpu()),
                                "curvature": float(v[7].detach().cpu()), "moment2": float(v[8].cpu()),
                                "weighted_curvature": cfg.smooth_weight*float(v[3].cpu())**2*float(v[7].detach().cpu()),
                                "weighted_tail": cfg.tail_weight*float(v[8].cpu()),
                                "spline_mse": float(v[9].cpu()), "weighted_spline": cfg.spline_weight*float(v[9].cpu()),
                                "spectrum_curvature":float(v[10].cpu()),
                                "weighted_spectrum_curvature":cfg.spectrum_curvature_weight*float(v[3].cpu())**2*float(v[10].cpu()),
                                "weighted_center":cfg.center_prior_weight*(cfg.field_shift/cfg.center_prior_std)**2})
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.learning_rate)
    remember(0)
    for step in range(cfg.adam_steps):
        if step == anneal_steps:
            # Restore the SAME fixed objective for all candidates and L-BFGS.
            multipliers = {name:1. for name in LOSS_NAMES}
            if anneal_steps:
                remember(step)
        optimizer.zero_grad(set_to_none=True)
        values = evaluate()
        loss = values[5]
        update = None
        if ((cfg.gradient_diagnostics or step < anneal_steps)
                and (step % cfg.balance_interval == 0 or step == anneal_steps)):
            statistics = diagnose(values, step, "anneal" if step < anneal_steps else "fixed_adam")
            if step < anneal_steps:
                update = balanced_multipliers(statistics, multipliers, cfg)
        if not torch.isfinite(loss):
            raise RuntimeError("Non-finite training loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), SOLVER.gradient_clip)
        optimizer.step()
        if update is not None:
            multipliers = update
        if (step+1)%20 == 0 and step+1 > anneal_steps:
            remember(step+1)
    multipliers = {name:1. for name in LOSS_NAMES}
    if cfg.adam_steps%20:
        remember(cfg.adam_steps)
    model.load_state_dict(best_state)
    if cfg.lbfgs_steps:
        optimizer_lbfgs = torch.optim.LBFGS(model.parameters(), lr=SOLVER.lbfgs_rate, max_iter=cfg.lbfgs_steps,
                                          tolerance_grad=SOLVER.lbfgs_tolerance_grad,
                                          tolerance_change=SOLVER.lbfgs_tolerance_change, line_search_fn="strong_wolfe")
        def closure():
            optimizer_lbfgs.zero_grad(set_to_none=True)
            loss = evaluate()[5]
            loss.backward()
            return loss
        optimizer_lbfgs.step(closure)
        remember(cfg.adam_steps+cfg.lbfgs_steps)
    model.load_state_dict(best_state)
    if cfg.gradient_diagnostics or cfg.loss_balance != "off":
        diagnose(evaluate(), cfg.adam_steps+cfg.lbfgs_steps, "final_fixed")
    with torch.no_grad():
        pred, density, dense_density, amplitude, background, loss, data_mse, curvature, moment, spline_mse,spectrum_curvature = evaluate()
        if cfg.curvature_method == "autodiff":
            _, raw_curvature = continuous_curvature(model, (model(grid_input)*taper*weights).sum().clamp_min(1e-15),
                                                    span, cfg, local_weights)
            raw_curvature = float(raw_curvature.detach().cpu())
        else:
            raw_curvature = float(np.mean((np.diff(dense_density.cpu().numpy()*span,n=2)/h**2)**2))
    checkpoint = {
        "version": MODEL_VERSION, "architecture": "mlp", "config": asdict(cfg),
        "state_dict": {k:v.detach().cpu().clone() for k,v in model.state_dict().items()},
        "local_field": local_field.copy(), "amplitude": float(amplitude.cpu()),
        "background": float(background.cpu()), "endpoint_taper": "x*(1-x)^2", "history": history,
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "initialization": {"method": "train_only_nonnegative_inverse_pretraining" if pretrain_initial is not None else "warm_state" if initial_state is not None else "random",
                           "seed": seed, "pretrain_steps": pretrain_actual,
                           "initial_relative_mse": pretrain_initial, "final_relative_mse": pretrain_final},
        "loss_terms": {"physical_mse": float(data_mse.cpu()), "data_mse": float(data_mse.cpu()),
                       "spline_mse": float(spline_mse.cpu()), "weighted_spline": cfg.spline_weight*float(spline_mse.cpu()),
                       "weighted_curvature": cfg.smooth_weight*float(amplitude.cpu())**2*float(curvature.detach().cpu()),
                       "weighted_spectrum_curvature":cfg.spectrum_curvature_weight*float(amplitude.cpu())**2*float(spectrum_curvature.cpu()),
                       "weighted_tail": cfg.tail_weight*float(moment.cpu()),
                       "weighted_center": cfg.center_prior_weight*(cfg.field_shift/cfg.center_prior_std)**2,
                       "physics_mse": 0., "weighted_physics": 0.},
        "density_metrics": {"moment2": float(moment.cpu()),
                            "tail_mass": float((weights[x_tensor>=.5]*density[x_tensor>=.5]).sum().cpu()),
                            "terminal_value": float(density[-1].cpu())},
        "physics": {"mode": "hard_integral", "gap_rmse": 0., "field_shift": cfg.field_shift,
                    "effective_larmor_field": LARMOR_FIELD+cfg.field_shift},
        "regularization": {"adaptive": cfg.adaptive_curvature, "floor": cfg.adaptive_floor,
                           "weights": local_weights.copy(), "coordinate": "physical_x",
                           "unweighted_curvature": raw_curvature, "method": cfg.curvature_method,
                           "penalty":cfg.curvature_penalty,"epsilon":cfg.curvature_epsilon,
                           "measure_coordinate":cfg.regularization_coordinate,
                           "collocation_points": 2*(cfg.dense_points-1) if cfg.curvature_method == "autodiff" else cfg.dense_points-2,
                           "pilot_weight": cfg.adaptive_pilot_weight, "source": "current_training_mask_only"},
    }
    if cfg.gradient_diagnostics or cfg.loss_balance != "off":
        checkpoint["gradient_diagnostics"] = dict(
            history=gradient_history, balance_mode=cfg.loss_balance, anneal_steps=anneal_steps,
            final_multipliers=dict(multipliers), final_objective="original_fixed_weights",
            units="current fit intensity squared; gradients include variable projection",
            interpretation="norm_share uses sum of individual norms, not cancellation-adjusted total")
    if spline is not None:
        checkpoint["spline"] = {name:getattr(spline,name) for name in (
            "field","intensity","weights","smoothing","validation_mse","source_points","source_min","source_max",
            "clipped_points","noise_std","protected_points","curvature_weights","smoothing_method",
            "source_field","source_intensity","smoothed_knots")}
        checkpoint["spline"]["original_prediction"] = spline.interpolator(field)
        # A dense rendering of the SAME physical prediction, not a second MLP.
        display_field = np.unique(np.r_[field, np.linspace(field[0],field[-1],cfg.spline_points)])
        checkpoint["physics"].update(field=display_field, prediction=np.asarray(builder(display_field))@density.cpu().numpy()*float(amplitude.cpu())+float(background.cpu()))
    return PinnResult(density.cpu().numpy(), pred.cpu().numpy(), float(background.cpu()), float(amplitude.cpu()),
                      float(loss.cpu()), local_field[0]+dense_x*span, dense_density.cpu().numpy(),
                      float(curvature.detach().cpu()), cfg, checkpoint, history)


def warm_state(fit: PinnResult) -> dict:
    """Reuse the sole density MLP in staged tuning and refits."""
    return fit.checkpoint["state_dict"]


def load_density(path: Path, local_field: np.ndarray | None = None):
    """Read trusted compatible plain-MLP checkpoints; archived bases need their own code."""
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("version") not in ("5.0", "5.1", "6.0", "7.0", "7.1", "8.0", "8.1", "9.0", "9.1", "9.2", "9.3", "9.4", "9.5", "9.6", "9.7", "9.9", "9.10", "9.11", "9.12") or saved.get("architecture") != "mlp":
        raise ValueError("Checkpoint architecture/version requires its matching archived model code")
    training_grid = np.asarray(saved["local_field"])
    grid = training_grid if local_field is None else np.asarray(local_field)
    span = training_grid[-1] - training_grid[0]
    x_train = (training_grid - training_grid[0]) / span
    x = (grid - training_grid[0]) / span
    if np.any(x < 0) or np.any(x > 1):
        raise ValueError("Requested grid lies outside the training domain")
    config_values = {k: v for k, v in saved["config"].items() if k in TrainingConfig.__dataclass_fields__}
    cfg = TrainingConfig(**config_values)
    model = make_model(cfg, len(training_grid)).double()
    model.load_state_dict(saved["state_dict"])
    model.eval()
    with torch.no_grad():
        training_raw = model(as_torch(network_coordinate(x_train, cfg)[:, None])).numpy()
        raw = model(as_torch(network_coordinate(x, cfg)[:, None])).numpy()
    training_raw *= x_train * (1 - x_train)**2
    raw *= x * (1 - x)**2
    normalizer = float(training_raw @ trapezoid_weights(training_grid))
    return grid, raw / normalizer, float(saved["amplitude"]), float(saved["background"])


def shape_metrics(density: np.ndarray, grid: np.ndarray) -> dict[str, float]:
    """Dimensionless derivative energies on the same grid for both methods."""
    x = (grid - grid[0]) / (grid[-1] - grid[0])
    q = density * (grid[-1] - grid[0])
    slope = np.diff(q) / np.diff(x)
    curvature = np.diff(slope) / ((np.diff(x)[1:] + np.diff(x)[:-1]) / 2)
    scale = max(float(np.mean(q**2)), 1e-20)
    return {"slope_energy": float(np.mean(slope**2) / scale),
            "roughness": float(np.mean(curvature**2) / scale)}


# --- Data splitting and legacy/stable model-selection entrypoint -------------
def split_spectrum(n: int, seed: int = 2026, field: np.ndarray | None = None):
    """Index-stratified test, optionally with a physical training-center anchor.

    Test membership NEVER changes. Using coordinates only, swap the closest
    non-test point to B_L into training if needed; preserve all split counts.
    No measured intensity or true density participates in this policy.
    """
    if n < 15:
        raise ValueError("At least 15 field points required for training/validation/test")
    rng = np.random.default_rng(seed)
    validation, test = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    for start in range(0, n - 4, 5):
        indices = rng.permutation(np.arange(start, start + 5))
        validation[indices[0]], test[indices[1]] = True, True
    training = ~(validation | test)
    if field is not None:
        field = np.asarray(field, dtype=float)
        if (field.shape != (n,) or not np.isfinite(field).all() or
                np.any(field <= 0) or np.any(np.diff(field) <= 0)):
            raise ValueError("Field coordinates must be finite, positive, increasing and match spectrum length")
        available = np.flatnonzero(~test)
        center = available[np.argmin(np.abs(field[available] - LARMOR_FIELD))]
        if validation[center]:
            train_indices = np.flatnonzero(training)
            replacement = train_indices[np.argmin(np.abs(field[train_indices] - LARMOR_FIELD))]
            training[center], validation[center] = True, False
            training[replacement], validation[replacement] = False, True
    return training, validation, test


def fit_with_validation(forward: np.ndarray, target: np.ndarray, grid: np.ndarray,
                        seed: int, adam_steps: int, lbfgs_steps: int,
                        smooth_weight: float | None = None, tail_weight: float | None = None,
                        hidden: int | None = None, depth: int | None = None,
                        activation: str = "tanh", learning_rate: float | None = None,
                        field: np.ndarray | None = None, anchor_center: bool = True,
                        spline_weight: float | None = None, spline_smoothing: float | None = None,
                        spline_points: int = 281, forward_builder=None,
                        pretrain_steps: int = 200, split_seed: int | None = None,
                        init_seed: int | None = None, restarts: int = 3,
                        coordinate: str = "linear", coordinate_scale: float = .05,
                        selection: str = "legacy", cv_folds: int = 3,
                        stability_samples: int = 3, adaptive_curvature: bool = False,
                        adaptive_floor: float = .2, refit_pretrain_steps: int = 1000,
                        grid_forward_builder=None, mesh_check: bool = True, noise_std: float | None = None,
                        curvature_method: str = "finite_difference", model_error: float = 0.,
                        center_bound: float = 0., center_prior_std: float = .0015,
                        shift_forward_builder=None, curvature_candidates=None,
                        center_mode: str = "legacy", continuation: bool = False,
                        candidate_validation: bool = False, output: str = "softplus",
                        cv_discrepancy: bool = False, reliability: bool = False,
                        curvature_penalty: str = "l2", curvature_epsilon: float = 1.,
                        regularization_coordinate: str = "physical", full_regularization_grid: bool = False,
                        selection_rule: str = "fidelity", spectrum_curvature_weight: float = 0.,
                        discrepancy_factor: float = 3., refit_policy: str = "legacy",
                        full_spline_weight: float = .01, diagnostics: dict | None = None):
    """Bounded TRAIN/VAL search; test never selects preprocessing or a network.

    Random initialization, measurement noise and data split have separate seeds.
    After tuning, fresh restarts of the selected configuration are scored ONLY
    on validation. One winner (not an ensemble) is refitted for evaluation.
    """
    diagnostics = validate_diagnostic_options(diagnostics)
    active_diagnostics = (diagnostics["gradient_diagnostics"] or diagnostics["loss_balance"] != "off"
                          or diagnostics["ensemble_seed_members"] or diagnostics["ensemble_noise_members"])
    if selection != "stable" and active_diagnostics:
        raise ValueError("v9.12 diagnostics require selection='stable'; disable them for legacy control")
    if isinstance(restarts, (bool, np.bool_)) or not isinstance(restarts, (int, np.integer)) or restarts < 1:
        raise ValueError("restarts must be a positive integer")
    if hidden is not None and hidden < 1 or depth is not None and depth < 1:
        raise ValueError("hidden and depth must be positive")
    coordinates = COORDINATE_CANDIDATES if coordinate == "auto" else (coordinate,)
    for value in coordinates:
        network_coordinate(np.array([0., 1.]), TrainingConfig(coordinate=value, coordinate_scale=coordinate_scale))
    if selection not in ("legacy", "stable"):
        raise ValueError("selection must be legacy or stable")
    if refit_policy not in ("legacy", "consistent", "resolved") or not np.isfinite(full_spline_weight) or full_spline_weight < 0:
        raise ValueError("Valid refit policy and finite nonnegative full_spline_weight required")
    if selection_rule not in ("fidelity", "discrepancy"):
        raise ValueError("selection_rule must be fidelity or discrepancy")
    if not np.isfinite(discrepancy_factor) or discrepancy_factor<1:
        raise ValueError("discrepancy_factor must be finite and >=1")
    if curvature_candidates is not None:
        curvature_candidates = tuple(curvature_candidates)
        if (not curvature_candidates or any(not np.isfinite(v) or v <= 0 for v in curvature_candidates)
                or len(set(curvature_candidates)) != len(curvature_candidates)):
            raise ValueError("curvature_candidates must contain unique positive finite weights")
        if selection != "stable" or smooth_weight is not None:
            raise ValueError("curvature_candidates requires stable selection and no fixed smooth_weight")
    if selection == "stable":
        return _fit_stable(forward, target, grid, seed, adam_steps, lbfgs_steps,
                           hidden=hidden, depth=depth, activation=activation, learning_rate=learning_rate,
                           smooth_weight=smooth_weight, tail_weight=tail_weight, spline_weight=spline_weight,
                           field=field, anchor_center=anchor_center, spline_points=spline_points,
                           spline_smoothing=spline_smoothing, forward_builder=forward_builder,
                           pretrain_steps=pretrain_steps, split_seed=split_seed, init_seed=init_seed,
                           restarts=restarts, coordinate=coordinate, coordinate_scale=coordinate_scale,
                           cv_folds=cv_folds, stability_samples=stability_samples,
                           adaptive_curvature=adaptive_curvature, adaptive_floor=adaptive_floor,
                           refit_pretrain_steps=refit_pretrain_steps, grid_forward_builder=grid_forward_builder,
                           mesh_check=mesh_check,noise_std=noise_std,curvature_method=curvature_method,
                           model_error=model_error,center_bound=center_bound,center_prior_std=center_prior_std,
                           shift_forward_builder=shift_forward_builder,curvature_candidates=curvature_candidates,
                           center_mode=center_mode,continuation=continuation,candidate_validation=candidate_validation,
                           output=output,cv_discrepancy=cv_discrepancy,reliability=reliability,
                           curvature_penalty=curvature_penalty,curvature_epsilon=curvature_epsilon,
                           regularization_coordinate=regularization_coordinate,full_regularization_grid=full_regularization_grid,
                           selection_rule=selection_rule,spectrum_curvature_weight=spectrum_curvature_weight,
                           discrepancy_factor=discrepancy_factor,refit_policy=refit_policy,
                           full_spline_weight=full_spline_weight, diagnostics=diagnostics)
    split_seed = seed if split_seed is None else split_seed
    init_seed = seed if init_seed is None else init_seed
    training, validation, test = split_spectrum(len(target), split_seed, field if anchor_center else None)
    scale = max(float(np.max(np.abs(target[training]))), 1e-15)
    scaled = target / scale
    curvatures = CURVATURE_CANDIDATES if smooth_weight is None else (smooth_weight,)
    tails = TAIL_CANDIDATES if tail_weight is None else (tail_weight,)
    architectures = tuple(dict.fromkeys((hidden or width, depth or layers)
                                         for width,layers in ARCHITECTURE_CANDIDATES))
    rates = LEARNING_RATE_CANDIDATES if learning_rate is None else (learning_rate,)
    spline_weights = (SPLINE_WEIGHT_CANDIDATES if spline_weight is None else (spline_weight,)) if field is not None else (0.,)
    if field is None and spline_weight not in (None,0.):
        raise ValueError("A spline prior requires field coordinates")
    smoothing_rows = []
    selected_smoothing = 0. if spline_smoothing is None else spline_smoothing
    if field is not None:
        if spline_smoothing is None:
            prepared,smoothing_rows = select_spline_smoothing(field,scaled,training,validation,n_points=spline_points)
            selected_smoothing = prepared.smoothing
        else:
            prepare_spline_spectrum(field,scaled,training,spline_points,selected_smoothing)
    base_spline = 0. if spline_weight is None else spline_weights[0]
    teacher_cache = {}
    builder = forward_builder or (lambda b: build_forward_matrix(b,grid))
    def fit_model(cfg,mask,state=None,model_seed=init_seed):
        teacher = None
        if state is None and cfg.pretrain_steps:
            key = (cfg.smooth_weight,cfg.spline_weight,cfg.spline_smoothing,np.asarray(mask).tobytes())
            if key not in teacher_cache:
                prior = None if field is None else prepare_spline_spectrum(field,scaled,mask,cfg.spline_points,cfg.spline_smoothing)
                prior_matrix = None if prior is None else np.asarray(builder(prior.field))
                teacher_cache[key] = _initial_density(forward,scaled,grid,mask,cfg,prior,prior_matrix)
            teacher = teacher_cache[key]
        return train_pinn(forward,scaled,grid,seed=model_seed,config=cfg,train_mask=mask,
                          initial_state=state,field=field,forward_builder=forward_builder,initial_density=teacher)

    def validation_row(fit):
        errors = (fit.spectrum[validation]-scaled[validation])**2
        cfg = fit.config
        return {"hidden":cfg.hidden,"depth":cfg.depth,"activation":cfg.activation,"learning_rate":cfg.learning_rate,
                "coordinate":cfg.coordinate,"coordinate_scale":cfg.coordinate_scale,
                "smooth_weight":cfg.smooth_weight,"tail_weight":cfg.tail_weight,"spline_weight":cfg.spline_weight,
                "spline_smoothing":cfg.spline_smoothing,"validation_mse":float(errors.mean()),
                "validation_se":float(errors.std(ddof=1)/np.sqrt(len(errors))),
                "dense_roughness":fit.roughness,"parameters":fit.checkpoint["parameter_count"],
                "amplitude":fit.amplitude,"observable_curvature":fit.amplitude**2 * fit.roughness,
                **fit.checkpoint["density_metrics"],**shape_metrics(fit.distribution,grid)}

    architecture_rows,architecture_fits = [],[]
    for coordinate_kind in coordinates:
        for width,layers in architectures:
            for rate in rates:
                print(f"  screen: MLP {layers}x{width}, {activation}, lr={rate:g}, coordinate={coordinate_kind}",flush=True)
                cfg = TrainingConfig(hidden=width,depth=layers,activation=activation,learning_rate=rate,
                                     output=output,curvature_penalty=curvature_penalty,curvature_epsilon=curvature_epsilon,
                                     spectrum_curvature_weight=spectrum_curvature_weight,
                                     regularization_coordinate=regularization_coordinate,
                                     coordinate=coordinate_kind,coordinate_scale=coordinate_scale,
                                     smooth_weight=1e-8 if smooth_weight is None else smooth_weight,
                                     tail_weight=1e-4 if tail_weight is None else tail_weight,
                                     spline_weight=base_spline,spline_smoothing=selected_smoothing,spline_points=spline_points,
                                     pretrain_steps=pretrain_steps,adam_steps=min(adam_steps,300),lbfgs_steps=min(lbfgs_steps,60))
                warm = fit_model(cfg,training)
                architecture_rows.append(validation_row(warm))
                architecture_fits.append(warm)
    screened = sorted(range(len(architecture_rows)),key=lambda i:architecture_rows[i]["validation_mse"])[:2]
    candidates,fits,search_grids = [],[],[]
    for index in screened:
        warm = architecture_fits[index]
        base = warm.config
        search_grids.append({"hidden":base.hidden,"depth":base.depth,"learning_rate":base.learning_rate,"coordinate":base.coordinate,
                             "curvature_candidates":curvatures,"tail_candidates":tails,"spline_candidates":spline_weights})
        print(f"  tune: {base.depth}x{base.hidden}, lr={base.learning_rate:g}; {len(curvatures)*len(tails)} priors",flush=True)
        for second in curvatures:
            for tail in tails:
                cfg = replace(base,smooth_weight=second,tail_weight=tail,
                              adam_steps=min(adam_steps,60),lbfgs_steps=min(lbfgs_steps,40))
                fit = fit_model(cfg,training,warm_state(warm))
                candidates.append(validation_row(fit)); fits.append(fit)
    # Staged rather than Cartesian: tune spline strength for the best two
    # density-prior candidates. Every candidate uses the original TRAIN rows.
    if len(spline_weights)>1:
        seeds = sorted(range(len(candidates)),key=lambda i:candidates[i]["validation_mse"])[:2]
        for index in seeds:
            warm = fits[index]
            for weight in spline_weights:
                cfg = replace(warm.config,spline_weight=weight,
                              adam_steps=min(adam_steps,150),lbfgs_steps=min(lbfgs_steps,60))
                fit = fit_model(cfg,training,warm_state(warm))
                candidates.append(validation_row(fit)); fits.append(fit)
    shortlist = sorted(range(len(candidates)),key=lambda i:candidates[i]["validation_mse"])[:3]
    for index in shortlist:
        fit = fits[index]
        refined = fit_model(replace(fit.config,adam_steps=min(adam_steps,400),lbfgs_steps=min(lbfgs_steps,100)),
                            training,warm_state(fit))
        candidates[index].update(validation_row(refined)); fits[index] = refined
    best = min((candidates[i] for i in shortlist),key=lambda row:row["validation_mse"])
    threshold = best["validation_mse"]+min(best["validation_se"],.05*best["validation_mse"])
    eligible = [i for i in shortlist if candidates[i]["validation_mse"]<=threshold]
    chosen_index = min(eligible,key=lambda i:(candidates[i]["observable_curvature"],candidates[i]["moment2"],candidates[i]["parameters"],candidates[i]["validation_mse"]))
    chosen = candidates[chosen_index]
    cfg = replace(fits[chosen_index].config,adam_steps=adam_steps,lbfgs_steps=lbfgs_steps)
    print(f"  selected: {cfg.depth}x{cfg.hidden}, lr={cfg.learning_rate:g}, lambda2={cfg.smooth_weight:g}, "
          f"tail={cfg.tail_weight:g}, spline={cfg.spline_weight:g}; {restarts} fresh restarts",flush=True)
    restart_rows,restart_fits = [],[]
    for i in range(restarts):
        restart_seed = int(init_seed+i)
        fitted = fit_model(cfg,training,model_seed=restart_seed)
        row = validation_row(fitted)
        restart_rows.append({"seed":restart_seed,"val_mse":row["validation_mse"],
                             "moment2":row["moment2"],"tail_mass":row["tail_mass"],
                             "roughness":row["roughness"]})
        restart_fits.append(fitted)
    # Never discard a good refined HPO state solely to perform fresh restarts.
    # All candidates are fitted to TRAIN and scored on original validation.
    warm_finalist = fit_model(cfg,training,warm_state(fits[chosen_index]),int(init_seed))
    warm_row = validation_row(warm_finalist)
    selection_rows = [dict(row,kind="fresh_restart") for row in restart_rows] + [
        {"kind":"warm_finalist","seed":int(init_seed),"val_mse":warm_row["validation_mse"],
         "moment2":warm_row["moment2"],"tail_mass":warm_row["tail_mass"],"roughness":warm_row["roughness"]}]
    selection_fits = restart_fits+[warm_finalist]
    winner = min(range(len(selection_rows)),key=lambda i:(selection_rows[i]["val_mse"],selection_rows[i]["seed"],selection_rows[i]["kind"]))
    selected_fit = selection_fits[winner]
    selected_seed = selection_rows[winner]["seed"]

    def refit(mask):
        # A fresh teacher must use THIS refit mask. Keeping only a warm state
        # can trap a narrow peak in a poorer minimum after new rows are added.
        warm = fit_model(cfg,mask,warm_state(selected_fit),selected_seed)
        fresh = fit_model(cfg,mask,model_seed=selected_seed)
        choices = [warm,fresh]
        decisions = [{"kind":kind,"loss":fit.final_loss,"data_mse":fit.checkpoint["loss_terms"]["data_mse"]}
                     for kind,fit in zip(("warm","fresh"),choices)]
        index = min(range(2),key=lambda j:(decisions[j]["loss"],decisions[j]["kind"]))
        fitted = choices[index]
        fitted.checkpoint["refit_selection"] = decisions
        fitted.checkpoint["selected_refit_kind"] = decisions[index]["kind"]
        return fitted

    held = refit(~test)
    full = refit(np.ones(len(target),dtype=bool))
    for result in (full,held):
        result.config = replace(cfg,tail_weight=cfg.tail_weight*scale**2)
        result.spectrum *= scale
        result.amplitude *= scale
        result.background *= scale
        result.final_loss *= scale**2
        result.checkpoint["config"] = asdict(result.config)
        result.checkpoint["amplitude"] *= scale
        result.checkpoint["background"] *= scale
        result.checkpoint["loss_terms"] = {k:v*scale**2 for k,v in result.checkpoint["loss_terms"].items()}
        result.history = [{k:v if k in ("step","curvature","moment2","spectrum_curvature") else v*scale**2
                           for k,v in row.items()} for row in result.history]
        result.checkpoint["history"] = result.history
        result.checkpoint["refit_selection"] = [{**row,"loss":row["loss"]*scale**2,"data_mse":row["data_mse"]*scale**2}
                                                for row in result.checkpoint["refit_selection"]]
        if "spline" in result.checkpoint:
            prior = result.checkpoint["spline"]
            for name in ("intensity","original_prediction","source_intensity","smoothed_knots"):
                prior[name] *= scale
            prior["noise_std"] *= scale
            if prior["validation_mse"] is not None:
                prior["validation_mse"] *= scale**2
            prior["validation_candidates"] = smoothing_rows
            result.checkpoint["physics"]["prediction"] *= scale
    full.checkpoint["validation"] = {
        "seed":seed,"split_seed":split_seed,"init_seed":init_seed,"restarts":restarts,
        "restart_candidates":restart_rows,"selection_candidates":selection_rows,"selected_candidate_kind":selection_rows[winner]["kind"],
        "selected_restart_seed":selected_seed,"training_scale":scale,
        "candidates":candidates,"chosen":chosen,"architecture_candidates":architecture_rows,"search_grids":search_grids,
        "shortlist_indices":shortlist,"eligible_indices":eligible,"coordinate_candidates":coordinates,
        "center_anchor":bool(anchor_center and field is not None),"spline_candidates":spline_weights,
        "spline_smoothing_candidates":smoothing_rows,"selected_spline_smoothing":selected_smoothing,
        "held_loss_terms":held.checkpoint["loss_terms"],"held_physics_gap_rmse":0.,
        "held_refit_selection":held.checkpoint["refit_selection"],"held_refit_kind":held.checkpoint["selected_refit_kind"],
        "training":training,"validation":validation,"test":test}
    full.checkpoint["heldout_model"] = held.checkpoint
    return full,held.spectrum,(training,validation,test)


def radial_cv_masks(field, training, folds=3):
    """Coordinate-only inner folds; even the nearest available center is held out.

    Outer TEST/VAL never participate. Every TRAIN point is predicted exactly once.
    """
    if isinstance(folds, bool) or not isinstance(folds, (int,np.integer)) or folds < 2:
        raise ValueError("cv_folds must be an integer >=2")
    indices = np.flatnonzero(training)
    if len(indices) - int(np.ceil(len(indices)/folds)) < 5 or folds > len(indices):
        raise ValueError("Each inner fold needs >=5 training measurements")
    distance = indices if field is None else np.abs(np.asarray(field)[indices]-LARMOR_FIELD)
    ordered = indices[np.argsort(distance, kind="stable")]
    result = []
    for k in range(folds):
        held = np.zeros(len(training), dtype=bool)
        held[ordered[k::folds]] = True
        result.append((np.asarray(training,dtype=bool)&~held, held))
    return result


def density_cdf(density, grid):
    values = np.maximum(np.asarray(density,dtype=float), 0.)
    mass = float(values @ trapezoid_weights(grid))
    if not np.isfinite(values).all() or mass <= 0:
        raise ValueError("A finite nonnegative nonzero density is required")
    return np.r_[0., np.cumsum((values[1:]+values[:-1])/2*np.diff(grid))]/mass


def density_wasserstein(first, second, grid):
    """One-dimensional W1 in teslas on one common physical grid."""
    return float(np.abs(density_cdf(first,grid)-density_cdf(second,grid)) @ trapezoid_weights(grid))


def nominal_fit_floor(matrix, target, mask):
    """TRAIN-only positive inverse feasibility, with the SAME zero endpoints.

    An unregularized floor diagnoses operator compatibility, not the true density.
    It must not be treated as an achievable smooth-MLP error or a TEST estimate.
    """
    from scipy.optimize import lsq_linear
    design = np.column_stack((matrix[mask,1:-1],np.ones(int(mask.sum()))))
    scales = np.maximum(np.linalg.norm(design,axis=0),1e-15)
    fitted = lsq_linear(design/scales,np.asarray(target)[mask],bounds=(0.,np.inf),
                        method="bvls",tol=1e-12,max_iter=1000)
    if not fitted.success or not np.isfinite(fitted.x).all():
        raise RuntimeError("TRAIN-only positive feasibility solve did not converge")
    return float(np.mean((design/scales@fitted.x-np.asarray(target)[mask])**2))


def calibrate_center(field, target, grid, mask, builder, bound, prior_std, noise_variance,
                     mode="legacy", model_variance=0.):
    """Bounded reference-field correction from nested TRAIN-only linear pilots.

    Same 70-node calibration grid for EVERY integration-grid experiment. Three
    radial folds, nonnegative amplitude/background. Compatible mode first checks
    the nominal TRAIN fit against the fixed model-error tolerance, then jointly
    checks shifts and lambda2=1e-9..1e-5; legacy mode uses lambda2=1e-5 only. The
    center prior weight is observation-noise variance; no TEST/outer VAL intensity
    is consulted. This is nuisance calibration, not identification of new physics.
    """
    if mode not in ("legacy","compatible"):
        raise ValueError("center_mode must be legacy or compatible")
    if bound == 0:
        return 0., []
    if builder is None or field is None:
        raise ValueError("Center calibration requires field and shift_forward_builder")
    pilot_grid = np.linspace(grid[0], grid[-1], 70)
    nominal_mse = None
    if mode == "compatible":
        nominal_mse = nominal_fit_floor(builder(field,pilot_grid,0.),target,mask)
        # A fixed reference-operator tolerance, NOT a temperature/noise class.
        # Adding a large MAD variance here admitted sharp, unphysical nominal
        # inverse fits on sparse broad spectra. Noise still weights the shift prior.
        threshold = model_variance if model_variance > 0 else noise_variance
        if nominal_mse <= max(threshold,1e-16):
            return 0., [{"shift":0.,"cv_mse":None,"score":None,"prior":0.,
                         "nominal_mse":nominal_mse,"compatibility_threshold":threshold,
                         "source":"nominal positive TRAIN fit meets reference-operator tolerance"}]
    span = np.ptp(pilot_grid)
    spacing = 1/(len(pilot_grid)-1)
    folds = radial_cv_masks(field, mask, 3)
    # Calibration is a different inverse problem. Do not inherit a deliberately
    # strong neural-density prior and compensate its broadening by shifting BL.
    pilot_curves = CENTER_CURVATURE_CANDIDATES if mode == "compatible" else (1e-5,)
    rows = []
    for shift in np.linspace(-bound, bound, 13):
        matrix = builder(field, pilot_grid, float(shift))
        for curve in pilot_curves:
            cfg = TrainingConfig(smooth_weight=curve,adaptive_curvature=False)
            errors = []
            for learn, held in folds:
                q = _initial_density(matrix, target, pilot_grid, learn, cfg)
                curvature = float(np.mean((np.diff(q, n=2)/spacing**2)**2))
                signal = matrix@(q/span)
                a, c = positive_affine_projection(as_torch(signal[learn]), as_torch(target[learn]),
                                                  ridge=cfg.smooth_weight*curvature)
                prediction = float(a)*signal+float(c)
                errors.extend(((prediction[held]-target[held])**2).tolist())
            prior = noise_variance*(float(shift)/prior_std)**2
            rows.append({"shift":float(shift),"pilot_weight":curve,"cv_mse":float(np.mean(errors)),"prior":prior,
                         "score":float(np.mean(errors))+prior})
            if nominal_mse is not None:
                rows[-1].update(nominal_mse=nominal_mse,compatibility_threshold=threshold)
    winner = min(rows,key=lambda r:(r["score"],abs(r["shift"])))
    return winner["shift"], rows


def smooth_selection(rows, noise_variance=0., fit_key="fit_mse", resolution=1e-3,
                     model_variance=0., train_fit_floor=0.):
    """Fit uncertainty gate -> stability gate -> physical shape smoothness.

    No arbitrary weighted sum; SE is a heuristic, not a confidence interval.
    All stages use the same rule; outer TEST never supplies any row.
    """
    valid = [i for i,r in enumerate(rows) if np.isfinite(r[fit_key])]
    if not valid:
        raise RuntimeError("No finite selection candidate")
    # v8.0 could select an easy, biased smoother despite incompatible TRAIN fit.
    # Gate against the best achieved TRAIN fit AND a calibrated noise floor.
    train_decision = {}
    if all("train_mse" in rows[i] for i in valid):
        first = min(valid,key=lambda i:rows[i]["train_mse"])
        uncertainty = noise_variance*np.sqrt(2/max(rows[first].get("train_points",1),1))
        limit = max(rows[first]["train_mse"]+model_variance,noise_variance+model_variance,
                    train_fit_floor)+max(rows[first].get("train_se",0.),uncertainty)
        valid = [i for i in valid if rows[i]["train_mse"] <= limit]
        train_decision = {"train_threshold":limit,"train_eligible":valid.copy(),
                          "noise_fit_available":rows[first]["train_mse"]<=noise_variance+uncertainty}
    best = min(valid,key=lambda i:rows[i][fit_key])
    # CV error already includes observation noise; do not add its variance twice.
    floor = noise_variance*(1+np.sqrt(2/max(rows[best].get("fit_points",1),1)))+model_variance
    threshold = max(rows[best][fit_key]+rows[best].get("fit_se",0.)+model_variance,floor,1e-16)
    eligible = [i for i in valid if rows[i][fit_key] <= threshold]
    minimum = min(rows[i].get("stability",0.) for i in eligible)
    stable = [i for i in eligible if rows[i].get("stability",0.) <= minimum+resolution]
    winner = min(stable,key=lambda i:(rows[i]["shape_curvature"],rows[i].get("parameters",0),
                                    rows[i][fit_key],i))
    return winner, {**train_decision,"fit_threshold":threshold,"fit_eligible":eligible,"stable_eligible":stable,
                    "stability_threshold":minimum+resolution,"model_variance":model_variance,
                    "train_fit_floor":train_fit_floor,
                    "rule":"fit_gate_stability_gate_min_physical_curvature"}


def prediction_spread(profiles):
    """Worst coordinate SD of physical predictions; no observed labels needed."""
    values = np.asarray(profiles,dtype=float)
    if values.ndim != 2 or not len(values) or not np.isfinite(values).all():
        raise ValueError("Finite nonempty prediction profiles required")
    return float(np.max(np.std(values,axis=0)))


def density_mass_error(density, grid):
    return abs(float(np.asarray(density)@trapezoid_weights(np.asarray(grid)))-1.)


def reliable_selection(rows, noise_variance=0., model_variance=0., resolution=1e-3):
    """Held-out fidelity first; stability may only break noise-sized ties.

    Worst-coordinate variance is diagnostic, not an additive data-error cost.
    A small quadrature-mass mismatch must not reject a much better data fit.
    The uncertainty cap is a heuristic, not a calibrated confidence interval.
    """
    valid = [i for i,r in enumerate(rows) if np.isfinite(r["fit_mse"])
             and np.isfinite(r.get("prediction_spread",0.))
             and np.isfinite(r.get("mass_error",0.))]
    if not valid:
        raise RuntimeError("No finite selection candidate")
    scores = {i:rows[i]["fit_mse"] for i in valid}
    best = min(valid,key=lambda i:scores[i])
    noise_se = noise_variance*np.sqrt(2/max(rows[best].get("fit_points",1),1))
    tolerance = model_variance+min(max(rows[best].get("fit_se",0.),0.),noise_se)
    threshold = scores[best]+tolerance+max(1e-16,abs(scores[best])*1e-12)
    eligible = [i for i in valid if scores[i]<=threshold]
    minimum_spread = min(rows[i].get("prediction_spread",0.) for i in eligible)
    spread_threshold = minimum_spread+np.sqrt(noise_variance+model_variance)
    predictable = [i for i in eligible if rows[i].get("prediction_spread",0.)<=spread_threshold]
    minimum = min(rows[i].get("stability",0.) for i in predictable)
    stable = [i for i in predictable if rows[i].get("stability",0.)<=minimum+resolution]
    winner = min(stable,key=lambda i:(rows[i]["shape_curvature"],scores[i],rows[i].get("parameters",0),i))
    return winner,{"fit_threshold":threshold,"fit_eligible":eligible,"stable_eligible":stable,
                   "stability_threshold":minimum+resolution,"scores":scores,
                   "prediction_eligible":predictable,"prediction_threshold":spread_threshold,
                   "mass_resolved":rows[winner].get("mass_error",0.)<=.02,"mass_threshold":.02,
                   "rule":"fit_first_noise_capped_stability_shape"}


def refit_selection(rows):
    """Same frozen objective: never choose a worse local optimum for smoothness."""
    valid = [i for i,r in enumerate(rows) if np.isfinite(r["loss"])]
    if not valid:
        raise RuntimeError("No finite refit candidate")
    winner = min(valid,key=lambda i:(rows[i]["loss"],i))
    return winner,{"rule":"minimum_fixed_objective_loss","fit_eligible":valid,
                   "mass_resolved":rows[winner].get("mass_error",0.)<=.02,"loss":rows[winner]["loss"]}


# --- v9.11 refit acceptance and frozen-network quadrature checks --------------
def resolved_path_selection(rows, variance, reference_fidelity=None):
    """Compare DIFFERENT lambdas by their common fidelity, never total Loss.

    Only current-mask observations enter these rows. Curvature is the prior,
    not a prescribed number of extrema. Unresolved quadratures are ineligible.
    """
    valid=[i for i,r in enumerate(rows) if r["resolved"] and np.isfinite(r["fidelity"])
           and np.isfinite(r["shape_curvature"])]
    if not valid or not np.isfinite(variance) or variance < 0:
        raise ValueError("No converged finite candidate or invalid discrepancy")
    best=min(rows[i]["fidelity"] for i in valid)
    if reference_fidelity is not None and (not np.isfinite(reference_fidelity) or reference_fidelity<0):
        raise ValueError("Reference fidelity must be finite and nonnegative")
    # This is a preservation target, NOT an estimated statistical noise floor:
    # do not spend all new quadrature resolution on fitting finer structure
    # than the previous satisfactory current-mask reconstruction required.
    limit=max(best,best if reference_fidelity is None else reference_fidelity)+variance
    eligible=[i for i in valid if rows[i]["fidelity"] <= limit+1e-16]
    selected=min(eligible,key=lambda i:(rows[i]["shape_curvature"],rows[i]["fidelity"]))
    return selected,dict(rule="resolved_common_fidelity_discrepancy",eligible=eligible,
                         fidelity_limit=limit,discrepancy_variance=variance,reference_fidelity=reference_fidelity)


def refit_restart_needed(data_mse, reference_mse, variance):
    """An underfit continuation must not eliminate an otherwise useful prior."""
    return not np.isfinite(data_mse) or data_mse > reference_mse+variance


def quadrature_replay(result, field, mask, builder, tolerance, max_points=SOLVER.quadrature_max_points):
    """Frozen NN/A/c/normalization; refine only the SAME physical integral.

    Return the coarser member of the first converged pair, with explicit
    convergence diagnostics. No intensity (including TEST) is needed here.
    """
    grid=np.asarray(result.checkpoint["local_field"])
    def prediction(local):
        return result.amplitude*(builder(field,local)@checkpoint_density(result.checkpoint,local))+result.background
    previous=prediction(grid)
    initial=previous.copy(); history=[]
    while True:
        finer=np.linspace(grid[0],grid[-1],2*len(grid)-1)
        replay=prediction(finer)
        error=float(np.sqrt(np.mean((replay[mask]-previous[mask])**2)))
        history.append(dict(points=len(grid),reference_points=len(finer),rms_difference=error))
        if error <= tolerance or len(grid)>=max_points:
            return grid,dict(converged=error<=tolerance,history=history,
                initial_replay_difference=float(np.sqrt(np.mean((replay[mask]-initial[mask])**2))),
                final_difference=error,tolerance=tolerance)
        grid=finer;previous=replay


def noise_compatible_refit_selection(rows, variance):
    """Prefer regularity only within an explicit current-data error allowance.

    All rows MUST have exactly the same final lambda and COMPLETE objective.
    No peak count, outer TEST values, or temperature participates.
    """
    valid=[i for i,r in enumerate(rows) if np.isfinite(r["loss"]) and np.isfinite(r["data_mse"])
           and np.isfinite(r["shape_curvature"])]
    if not valid or not np.isfinite(variance) or variance<0:
        raise ValueError("Finite refits and nonnegative discrepancy variance required")
    best=min(rows[i]["loss"] for i in valid)
    data_best=min(rows[i]["data_mse"] for i in valid)
    tolerance=variance+max(1e-16,abs(best)*1e-12)
    eligible=[i for i in valid if rows[i]["loss"]<=best+tolerance and rows[i]["data_mse"]<=data_best+tolerance]
    if not eligible:
        # Conflicting terms cannot license an arbitrary change of objective.
        return refit_selection(rows)
    winner=min(eligible,key=lambda i:(rows[i]["shape_curvature"],rows[i]["loss"],i))
    return winner,{"rule":"same_objective_noise_compatible_curvature","eligible":eligible,
                   "loss_threshold":best+tolerance,"data_threshold":data_best+tolerance,
                   "discrepancy_variance":variance,"loss":rows[winner]["loss"]}


def discrepancy_selection(rows, noise_variance=0., model_variance=0., resolution=1e-3, discrepancy_factor=3.):
    """Minimum curvature subject to TRAIN and held-out discrepancy guards.

    The v9.6 noise cap on CV SE ignored uncertainty from sparse peak sampling
    and calibration. Simply removing it can underfit. A separate TRAIN guard
    bounds TRAIN RMSE by a common factor of the best residual/noise floor,
    plus stated model discrepancy. Neither gate uses outer TEST labels.
    This is a regularization heuristic, not a calibrated confidence interval.
    """
    valid = [i for i,r in enumerate(rows) if np.isfinite(r["fit_mse"])
             and np.isfinite(r.get("train_mse",np.nan))
             and np.isfinite(r.get("prediction_spread",0.))
             and np.isfinite(r.get("mass_error",0.))]
    if not valid:
        raise RuntimeError("No finite discrepancy-selection candidate")
    train_best=min(rows[i]["train_mse"] for i in valid)
    if not np.isfinite(discrepancy_factor) or discrepancy_factor<1:
        raise ValueError("discrepancy_factor must be finite and >=1")
    # Real residuals can include operator error, not just background noise.
    # A tiny background MAD must not demand near-optimal resubstitution fit.
    train_limit=discrepancy_factor**2*max(train_best,noise_variance)+model_variance+max(1e-16,abs(train_best)*1e-12)
    train_eligible=[i for i in valid if rows[i]["train_mse"]<=train_limit]
    best=min(train_eligible,key=lambda i:rows[i]["fit_mse"])
    # The cap excludes absurdly wide intervals; an unrelated, noisy CV model
    # cannot license an arbitrary many-fold increase in data error.
    uncertainty=min(max(rows[best].get("fit_se",0.),0.),max(rows[best]["fit_mse"],0.))
    fit_limit=max(rows[best]["fit_mse"]+uncertainty,noise_variance)+model_variance+max(1e-16,abs(rows[best]["fit_mse"])*1e-12)
    eligible=[i for i in train_eligible if rows[i]["fit_mse"]<=fit_limit]
    spread=min(rows[i].get("prediction_spread",0.) for i in eligible)
    spread_limit=spread+np.sqrt(noise_variance+model_variance)
    predictable=[i for i in eligible if rows[i].get("prediction_spread",0.)<=spread_limit]
    stability=min(rows[i].get("stability",0.) for i in predictable)
    # Prediction/CDF spread is still REPORTED, but is not a hard veto. With a
    # sparse centre, nuisance-calibration spread can reject a smooth solution
    # and leave only a wildly oscillatory one. The mean W1 to all *different*
    # hyperparameters in a validation pool is not repeated-fit uncertainty.
    # Within both fidelity guards use the explicit regularity objective itself.
    stable=eligible.copy()
    winner=min(eligible,key=lambda i:(rows[i]["shape_curvature"],rows[i]["fit_mse"],rows[i].get("parameters",0),i))
    return winner,{"rule":"train_noise_and_one_se_discrepancy_min_curvature",
                   "train_threshold":train_limit,"train_eligible":train_eligible,
                   "fit_threshold":fit_limit,"fit_eligible":eligible,"stable_eligible":stable,
                   "prediction_eligible":predictable,"prediction_threshold":spread_limit,
                   "stability_threshold":stability+resolution,
                   "stability_is_diagnostic":True,
                   "discrepancy_factor":discrepancy_factor,
                   "noise_fit_available":train_best<=noise_variance+model_variance,
                   "mass_resolved":rows[winner].get("mass_error",0.)<=.02,"mass_threshold":.02}


def regularization_refinement_indices(rows, full_grid=False):
    """Cover all lambda levels, or a neighboring-lambda control in EACH family.

    Coarse continuation is only a proposal. Every returned configuration must be
    rescored from a fresh TRAIN-only teacher at the FINAL optimization budget.
    At an endpoint use the next two levels; elsewhere bracket the coarse winner.
    Tail/spline duplicates cannot consume another lambda's comparison slot.
    """
    families = {}
    for i, row in enumerate(rows):
        if not np.isfinite(row["fit_mse"]):
            continue
        family = tuple(row[k] for k in ("hidden", "depth", "coordinate", "learning_rate"))
        levels = families.setdefault(family,{})
        lam = row["smooth_weight"]
        if lam not in levels or row["fit_mse"] < rows[levels[lam]]["fit_mse"]:
            levels[lam] = i
    result = []
    for levels in families.values():
        ordered = [levels[lam] for lam in sorted(levels)]
        best = min(range(len(ordered)),key=lambda k:rows[ordered[k]]["fit_mse"])
        start = max(0,min(best-1,len(ordered)-3))
        result.extend(ordered if full_grid else ordered[start:start+3])
    if not result:
        raise RuntimeError("No finite regularization proposal")
    return result


def checkpoint_density(checkpoint, grid):
    """Evaluate a trusted in-memory MLP with its ORIGINAL integration normalization."""
    cfg = TrainingConfig(**{k:v for k,v in checkpoint["config"].items()
                            if k in TrainingConfig.__dataclass_fields__})
    original = np.asarray(checkpoint["local_field"])
    span = np.ptp(original)
    x = (np.asarray(grid)-original[0])/span
    if np.any(x < 0) or np.any(x > 1):
        raise ValueError("Density evaluation outside its physical domain")
    model = make_model(cfg,len(original)).double()
    model.load_state_dict(checkpoint["state_dict"])
    with torch.no_grad():
        original_x = (original-original[0])/span
        raw = model(as_torch(network_coordinate(original_x,cfg)[:,None]))*as_torch(original_x*(1-original_x)**2)
        norm = float((raw*as_torch(trapezoid_weights(original))).sum())
        values = model(as_torch(network_coordinate(x,cfg)[:,None]))*as_torch(x*(1-x)**2)/max(norm,1e-15)
    return values.numpy()


# --- Common policy for ALL spectra: CV -> VALIDATION -> held/full refits -------
def _fit_stable(forward, target, grid, seed, adam_steps, lbfgs_steps, **o):
    """v8: inner radial CV, bounded local R2, common gates and shape sensitivity.

    Independent fold scales/priors/pilots/initializers. Warm tuning is ONLY
    within the SAME fold. Simulation truth and TEST intensities are never scored.
    """
    validate_inputs(forward,target,grid)
    if o["center_mode"] not in ("legacy","compatible"):
        raise ValueError("center_mode must be legacy or compatible")
    target = np.asarray(target,dtype=float)
    if (not np.isfinite(o["model_error"]) or o["model_error"]<0 or not np.isfinite(o["center_bound"])
            or not 0<=o["center_bound"]<=.01 or not np.isfinite(o["center_prior_std"]) or o["center_prior_std"]<=0):
        raise ValueError("Nonnegative model error, center bound in [0,.01] T and positive center prior std required")
    field = None if o["field"] is None else np.asarray(o["field"],dtype=float)
    if field is None and (o["diagnostics"]["ensemble_seed_members"] or o["diagnostics"]["ensemble_noise_members"]):
        raise ValueError("Sensitivity ensembles require measured field coordinates")
    split_seed = seed if o["split_seed"] is None else o["split_seed"]
    init_seed = seed if o["init_seed"] is None else o["init_seed"]
    def announce(message):
        print(f"  [split={split_seed}] {message}",flush=True)
    samples = o["stability_samples"]
    if isinstance(samples,bool) or not isinstance(samples,(int,np.integer)) or samples < 0:
        raise ValueError("stability_samples must be a nonnegative integer")
    if (isinstance(o["refit_pretrain_steps"],bool) or not isinstance(o["refit_pretrain_steps"],(int,np.integer))
            or o["refit_pretrain_steps"] < 0):
        raise ValueError("refit_pretrain_steps must be a nonnegative integer")
    training, validation, test = split_spectrum(len(target),split_seed,field if o["anchor_center"] else None)
    folds = radial_cv_masks(field,training,o["cv_folds"])
    scale = max(float(np.max(np.abs(target[training]))),1e-15)
    supplied_noise = o["noise_std"]
    if supplied_noise is not None and (not np.isfinite(supplied_noise) or supplied_noise < 0):
        raise ValueError("noise_std must be finite and nonnegative")
    span = np.ptp(grid)
    resolution = 1e-3  # Fixed CDF tolerance; integration-node count must NOT change selection gates.
    common = np.linspace(grid[0],grid[-1],1001)
    builder = o["forward_builder"] or (lambda b:build_forward_matrix(b,grid))
    weight_cache,teacher_cache,center_cache = {},{},{}
    frozen_shift = None

    def preprocessing(mask, values, points):
        if field is None:
            # No external coordinates: adjacent TRAIN differences only, conservative diagnostic.
            sigma = float(np.median(np.abs(np.diff(values[mask])-np.median(np.diff(values[mask]))))/.6744897501960817/np.sqrt(2))
            return 0.,sigma,[]
        alpha = o["spline_smoothing"]
        trials = []
        if alpha is None:
            indices = np.flatnonzero(mask)
            inner_val = np.zeros(len(mask),dtype=bool)
            inner_val[indices[2::4]] = True
            inner_train = mask & ~inner_val
            if inner_train.sum() >= 5 and inner_val.any():
                prepared,trials = select_spline_smoothing(field,values,inner_train,inner_val,n_points=points)
                alpha = prepared.smoothing
            else:
                alpha = 0.
        prepared = prepare_spline_spectrum(field,values,mask,points,alpha)
        return float(alpha),float(prepared.noise_std),trials

    alpha,noise,smoothing_rows = preprocessing(training,target/scale,o["spline_points"])
    noise_source = "TRAIN_MAD_nonuniform_contrasts"
    def calibrated_noise(mask,estimated):
        if supplied_noise is not None:
            return float(supplied_noise)/scale,"provided_measurement_metadata"
        # Geometry supplies zero-signal rows; only TRAIN values estimate their constant background noise.
        background = mask & (np.max(np.abs(forward),axis=1)==0)
        if background.sum() >= 6:
            values = target[background]/scale
            return float(np.median(abs(values-np.median(values)))/.6744897501960817),"TRAIN_zero_kernel_rows_MAD"
        return estimated,"TRAIN_MAD_nonuniform_contrasts"
    noise,noise_source = calibrated_noise(training,noise)
    noise_variance = noise**2
    model_variance = o["model_error"]**2  # Explicit discrepancy fraction of ORIGINAL TRAIN peak, not TEST/global max.
    cv_fit_floor = 0.
    def select(rows, variance=noise_variance):
        if o["reliability"]:
            if o["selection_rule"]=="discrepancy":
                return discrepancy_selection(rows,variance,model_variance,resolution,o["discrepancy_factor"])
            return reliable_selection(rows,variance,model_variance,resolution)
        # Predictability, not the smallest resubstitution error, sets the TRAIN
        # tolerance. This includes CV noise/discrepancy ONCE; it is NOT added to
        # the CV/VAL gate itself. Only inner original-TRAIN labels calibrate it.
        floor = 0.
        if o["cv_discrepancy"]:
            estimates = [r["cv_mse"] for r in rows if np.isfinite(r.get("cv_mse",np.nan))]
            floor = min(estimates) if estimates else cv_fit_floor
        return smooth_selection(rows,variance,resolution=resolution,model_variance=model_variance,
                                train_fit_floor=floor)
    def center(mask, values):
        key = (mask.tobytes(), values[mask].tobytes())
        if key not in center_cache:
            _, estimated, _ = preprocessing(mask, values/scale, o["spline_points"])
            estimated, _ = calibrated_noise(mask, estimated)
            # Known measurement noise is not operator mismatch. The old fixed
            # .002 tolerance could invent a shift on a sigma=.005 simulation
            # generated with the EXACT nominal operator. Do not use a possibly
            # inflated real-data MAD to silently revise its historical center.
            compatibility_variance=max(model_variance,estimated**2) if supplied_noise is not None else model_variance
            center_cache[key] = calibrate_center(field,values/scale,grid,mask,o["shift_forward_builder"],
                                                o["center_bound"],o["center_prior_std"],estimated**2,
                                                mode=o["center_mode"],model_variance=compatibility_variance)
        return center_cache[key]
    def fit(mask, cfg, model_seed, state=None, values=target, matrix=forward, local=grid, local_builder=builder, refitting=False, refit_shift=None):
        current_scale = max(float(np.max(np.abs(values[mask]))),1e-15)
        normalized = values/current_scale
        a,_,_ = preprocessing(mask,normalized,cfg.spline_points)
        consistent = refitting and o["refit_policy"] in ("consistent", "resolved")
        if consistent:
            a = 0.
        # tail weight is in OUTER TRAIN-normalized units; preserve its physical strength per fold/refit.
        shift = center(mask,values)[0] if frozen_shift is None or consistent else frozen_shift
        if consistent and refit_shift is not None:
            shift = refit_shift
        if o["center_bound"]:
            matrix = o["shift_forward_builder"](field,local,shift)
            local_builder = lambda b:o["shift_forward_builder"](b,local,shift)
        actual = replace(cfg,spline_smoothing=a,interpolate_spline=consistent,
                         spline_weight=max(cfg.spline_weight,o["full_spline_weight"]) if consistent else cfg.spline_weight,
                         tail_weight=cfg.tail_weight*(scale/current_scale)**2,
                         field_shift=shift,center_prior_std=o["center_prior_std"],
                         center_prior_weight=noise_variance*(scale/current_scale)**2 if o["center_bound"] else 0.)
        if refitting:
            actual = replace(actual, **{key:o["diagnostics"][key] for key in TRAINING_DIAGNOSTIC_FIELDS})
        key = (mask.tobytes(),values[mask].tobytes(),local.tobytes(),cfg.dense_points,
               cfg.adaptive_curvature,cfg.adaptive_floor,cfg.adaptive_pilot_weight,shift)
        if key not in weight_cache:
            weight_cache[key] = local_curvature_weights(matrix,normalized,local,mask,actual)
        local_weights = weight_cache[key]
        teacher = None
        if state is None and cfg.pretrain_steps:
            teacher_key = (key,cfg.smooth_weight,actual.spline_weight,a,cfg.spline_points,consistent,
                           cfg.curvature_penalty,cfg.curvature_epsilon,cfg.regularization_coordinate,cfg.spectrum_curvature_weight)
            if teacher_key not in teacher_cache:
                prior = None if field is None else prepare_spline_spectrum(field,normalized,mask,cfg.spline_points,a,
                                                                          interpolate=consistent)
                prior_matrix = None if prior is None else local_builder(prior.field)
                x = (local-local[0])/np.ptp(local)
                w = np.interp(x[1:-1],np.linspace(0,1,cfg.dense_points)[1:-1],local_weights)
                contrast=spectrum_contrast_matrix(field if field is not None else np.arange(len(values)))
                teacher_cache[teacher_key] = _initial_density(matrix,normalized,local,mask,actual,prior,prior_matrix,w,
                                                               spectrum_contrast=contrast)
            teacher = teacher_cache[teacher_key]
        result = train_pinn(matrix,normalized,local,seed=model_seed,config=actual,train_mask=mask,
                            initial_state=state,field=field,forward_builder=local_builder,
                            initial_density=teacher,local_weights_override=local_weights)
        return result,current_scale

    def shape(fitted):
        return checkpoint_density(fitted.checkpoint,common)

    def curvature(fitted):
        return fitted.checkpoint["regularization"]["unweighted_curvature"]

    def config_row(cfg):
        return {"hidden":cfg.hidden,"depth":cfg.depth,"activation":cfg.activation,
                "output":cfg.output,
                "learning_rate":cfg.learning_rate,"coordinate":cfg.coordinate,"coordinate_scale":cfg.coordinate_scale,
                "smooth_weight":cfg.smooth_weight,"tail_weight":cfg.tail_weight,"spline_weight":cfg.spline_weight,
                "spline_smoothing":cfg.spline_smoothing,"adaptive_curvature":cfg.adaptive_curvature,
                "adam_steps":cfg.adam_steps,"lbfgs_steps":cfg.lbfgs_steps}

    def cv(cfg, warm=None):
        fits,errors,train_errors,shapes,details,predictions = [],[],[],[],[],[]
        for k,(learn,held) in enumerate(folds):
            model, current_scale = fit(learn,cfg,init_seed+100*k,None if warm is None else warm_state(warm[k]))
            e = (model.spectrum[held]*current_scale-target[held])**2/scale**2
            errors.extend(e.tolist()); shapes.append(shape(model)); fits.append(model)
            predictions.append(model.spectrum*current_scale/scale)
            train_errors.extend(((model.spectrum[learn]*current_scale-target[learn])**2/scale**2).tolist())
            details.append({"fold":k,"training":np.flatnonzero(learn).tolist(),"held":np.flatnonzero(held).tolist(),
                            "scale":current_scale,"smoothing":model.config.spline_smoothing,
                            "field_shift":model.config.field_shift,
                            "train_mse":model.checkpoint["loss_terms"]["data_mse"]*current_scale**2/scale**2,
                            "initialization":model.checkpoint["initialization"],
                            "mse":float(e.mean()),"points":int(held.sum())})
        pair = [density_wasserstein(shapes[i],shapes[j],common)/span
                for i in range(len(shapes)) for j in range(i)]
        row = {**config_row(cfg),"fit_mse":float(np.mean(errors)),
               "fit_se":float(np.std(errors,ddof=1)/np.sqrt(len(errors))),
               "cv_mse":float(np.mean(errors)),"cv_se":float(np.std(errors,ddof=1)/np.sqrt(len(errors))),
               "train_mse":float(np.mean(train_errors)),
               "train_se":float(np.std(train_errors,ddof=1)/np.sqrt(min(learn.sum() for learn,_ in folds))),
               "train_points":int(min(learn.sum() for learn,_ in folds)),"fit_points":len(errors),
               "shape_curvature":float(np.mean([curvature(f) for f in fits])),
               "stability":float(np.mean(pair)),"fold_stability":float(np.mean(pair)),
               "prediction_spread":prediction_spread(predictions),
               "mass_error":max(density_mass_error(p,common) for p in shapes),
               "parameters":fits[0].checkpoint["parameter_count"],"folds":details}
        return row,fits

    architectures = tuple(dict.fromkeys((o["hidden"] or w,o["depth"] or d) for w,d in STABLE_ARCHITECTURES))
    coordinates = COORDINATE_CANDIDATES if o["coordinate"] == "auto" else (o["coordinate"],)
    rates = LEARNING_RATE_CANDIDATES if o["learning_rate"] is None else (o["learning_rate"],)
    curves = (o.get("curvature_candidates") or STABLE_CURVATURE_CANDIDATES) if o["smooth_weight"] is None else (o["smooth_weight"],)
    tails = TAIL_CANDIDATES if o["tail_weight"] is None else (o["tail_weight"],)
    spline_weights = (STABLE_SPLINE_WEIGHT_CANDIDATES if o["spline_weight"] is None else (o["spline_weight"],)) if field is not None else (0.,)
    if field is None and o["spline_weight"] not in (None,0.):
        raise ValueError("Spline prior requires field coordinates")
    screens,screen_fits,screen_cfgs = [],[],[]
    announce(f"stable: {len(folds)} radial inner folds; TRAIN noise sigma={noise*scale:.5g}")
    for c in coordinates:
        for w,d in architectures:
            for rate in rates:
                cfg = TrainingConfig(hidden=w,depth=d,activation=o["activation"],coordinate=c,coordinate_scale=o["coordinate_scale"],
                        output=o["output"],curvature_penalty=o["curvature_penalty"],curvature_epsilon=o["curvature_epsilon"],
                        spectrum_curvature_weight=o["spectrum_curvature_weight"],
                        regularization_coordinate=o["regularization_coordinate"],
                        learning_rate=rate,smooth_weight=(min(curves,key=lambda v:abs(np.log10(v)-np.log10(1e-5)))
                                                        if o["continuation"] else curves[0]),
                        tail_weight=1e-3 if o["tail_weight"] is None else o["tail_weight"],spline_weight=spline_weights[0],
                        spline_smoothing=alpha,spline_points=o["spline_points"],pretrain_steps=o["pretrain_steps"],
                        pretrain_max_steps=max(o["pretrain_steps"],o["refit_pretrain_steps"]),
                        adaptive_curvature=o["adaptive_curvature"],adaptive_floor=o["adaptive_floor"],
                        curvature_method=o["curvature_method"],
                        adam_steps=min(adam_steps,SOLVER.screen_adam),lbfgs_steps=min(lbfgs_steps,SOLVER.screen_lbfgs))
                announce(f"CV screen: {d}x{w} {c}, lr={rate:g}")
                row,fits = cv(cfg)
                screens.append(row);screen_fits.append(fits);screen_cfgs.append(cfg)
    def shortlist(rows,n):
        remaining = list(range(len(rows)))
        selected = []
        while remaining and len(selected)<n:
            i,_ = select([rows[j] for j in remaining])
            selected.append(remaining.pop(i))
        return selected
    candidates, candidate_fits, configs,search_grids = [],[],[],[]
    for i in shortlist(screens,min(2,len(screens))):
        base = screen_cfgs[i]
        search_grids.append({"hidden":base.hidden,"depth":base.depth,"learning_rate":base.learning_rate,
                            "coordinate":base.coordinate,"curvature_candidates":curves,"tail_candidates":tails,
                            "spline_candidates":spline_weights})
        announce(f"CV priors: {base.depth}x{base.hidden} {base.coordinate}, {len(curves)*len(tails)} candidates")
        preceding = screen_fits[i]
        for lam in (sorted(curves,reverse=True) if o["continuation"] else curves):
            for tail in tails:
                cfg = replace(base,smooth_weight=lam,tail_weight=tail,
                              adam_steps=min(adam_steps,SOLVER.priors_adam),lbfgs_steps=min(lbfgs_steps,SOLVER.priors_lbfgs))
                start = preceding if o["continuation"] and lam <= base.smooth_weight else screen_fits[i]
                row,fits = cv(cfg,start)
                if o["continuation"] and lam <= base.smooth_weight:
                    preceding = fits
                candidates.append(row);candidate_fits.append(fits);configs.append(cfg)
    if len(spline_weights)>1:
        for i in shortlist(candidates,min(2,len(candidates))):
            for weight in spline_weights[1:]:
                cfg = replace(configs[i],spline_weight=weight,
                              adam_steps=min(adam_steps,SOLVER.spline_adam),lbfgs_steps=min(lbfgs_steps,SOLVER.spline_lbfgs))
                row,fits = cv(cfg,candidate_fits[i])
                candidates.append(row);candidate_fits.append(fits);configs.append(cfg)
    # Audit different objectives before final selection; don't refine only three
    # near-duplicate overly smooth prior settings. Selection still uses common gates.
    audit = [min(range(len(candidates)),key=lambda i:candidates[i]["fit_mse"]),
             min(range(len(candidates)),key=lambda i:candidates[i]["train_mse"]),
             *shortlist(candidates,min(3,len(candidates)))]
    finalists = list(range(len(candidates))) if len(candidates)<=4 else list(dict.fromkeys(audit))[:3]
    if o["candidate_validation"]:
        families = {(r["hidden"],r["depth"],r["coordinate"],r["learning_rate"]) for r in candidates}
        train_audit = [min((i for i,r in enumerate(candidates)
                           if (r["hidden"],r["depth"],r["coordinate"],r["learning_rate"]) == family),
                          key=lambda i:candidates[i]["train_mse"]) for family in sorted(families)]
        finalists = list(dict.fromkeys([*train_audit,*audit]))[:6]
    if o["reliability"]:
        finalists = regularization_refinement_indices(candidates,o["full_regularization_grid"])
    sensitivity = {}
    for i in finalists:
        cfg = replace(configs[i],adam_steps=adam_steps if o["reliability"] else min(adam_steps,400),
                      lbfgs_steps=lbfgs_steps if o["reliability"] else min(lbfgs_steps,100))
        announce(f"CV final budget: {cfg.coordinate}, lambda2={cfg.smooth_weight:g}, "
                 f"Adam={cfg.adam_steps}, LBFGS={cfg.lbfgs_steps}")
        row,fits = cv(cfg,None if o["reliability"] else candidate_fits[i])
        row["refinement_protocol"] = "fresh_final_budget" if o["reliability"] else "warm_short_budget"
        candidates[i],candidate_fits[i],configs[i] = row,fits,cfg
        if o["reliability"]:
            # Fold sensitivity already used comparable FINAL-budget fits. Noise
            # sensitivity is measured AFTER hyperparameter choice, not on a
            # mixture of short-trained and fully trained candidates.
            continue
        reference,reference_scale = fit(training,cfg,init_seed,warm_state(fits[0]))
        profiles = [shape(reference)]
        predictions = [reference.spectrum*reference_scale/scale]
        for k in range(samples):
            perturbed = target.copy()
            rng = np.random.default_rng(split_seed+50000+k)
            perturbed[training] += rng.normal(0.,noise*scale,int(training.sum()))
            trial,trial_scale = fit(training,cfg,init_seed+800+k,warm_state(reference),values=perturbed)
            profiles.append(shape(trial))
            predictions.append(trial.spectrum*trial_scale/scale)
        distance = [density_wasserstein(profiles[0],p,common)/span for p in profiles[1:]]
        row["perturbation_w1"] = float(np.mean(distance)) if distance else 0.
        row["stability"] = max(row["fold_stability"],row["perturbation_w1"])
        row["prediction_spread"] = max(row["prediction_spread"],prediction_spread(predictions))
        row["mass_error"] = max(row["mass_error"],max(density_mass_error(p,common) for p in profiles))
        sensitivity[i] = {"grid":common.copy(),"lower":np.min(profiles,axis=0),"upper":np.max(profiles,axis=0),
                          "profiles":np.asarray(profiles),"samples":samples,"noise_std":noise*scale,
                          "source":"TRAIN-only sensitivity, NOT a confidence interval"}
    cv_fit_floor = min(candidates[i]["cv_mse"] for i in finalists)
    position,decision = select([candidates[i] for i in finalists])
    chosen_index = finalists[position]
    cfg = replace(configs[chosen_index],adam_steps=adam_steps,lbfgs_steps=lbfgs_steps)
    # Freeze calibration BEFORE restarts/final refits. Full-data rendering cannot
    # revise this hyperparameter using TEST; held/full use the SAME TRAIN center.
    frozen_shift, center_rows = center(training,target)
    announce(f"selected stable: {cfg.depth}x{cfg.hidden} {cfg.coordinate}, lambda2={cfg.smooth_weight:g}, tail={cfg.tail_weight:g}")

    def selection_row(fitted,current_scale, mask, model_seed, kind):
        e = (fitted.spectrum[mask]*current_scale-target[mask])**2/scale**2
        train_mask = training if np.array_equal(mask,validation) else mask
        te = (fitted.spectrum[train_mask]*current_scale-target[train_mask])**2/scale**2
        return {"seed":int(model_seed),"kind":kind,"val_mse":float(e.mean()),"fit_mse":float(e.mean()),
                "train_mse":float(te.mean()),"train_se":float(te.std(ddof=1)/np.sqrt(len(te))) if len(te)>1 else 0.,
                "train_points":len(te),"fit_points":len(e),
                "fit_se":float(e.std(ddof=1)/np.sqrt(len(e))) if len(e)>1 else 0.,"stability":0.,
                "shape_curvature":curvature(fitted),"roughness":shape_metrics(fitted.distribution,grid)["roughness"],
                "parameters":fitted.checkpoint["parameter_count"],**fitted.checkpoint["density_metrics"]}
    validation_candidates,validation_decision = [],{}
    validated_model = None
    if o["candidate_validation"]:
        checked_models,checked_indices = [],[]
        # A fold-0 model has different data AND potentially a different centre.
        # It is not a continuation path on the original TRAIN. In discrepancy
        # mode build such a path at the FULL budget, strong -> weak lambda,
        # and retain a fresh-start control at every level. Only TRAIN objective
        # chooses the state propagated to the next lambda (never VAL or TEST).
        validation_path = {}
        ordered_finalists = (sorted(finalists,key=lambda i:(configs[i].hidden,configs[i].depth,
                             configs[i].coordinate,configs[i].learning_rate,-configs[i].smooth_weight))
                             if o["selection_rule"]=="discrepancy" else finalists)
        for index in ordered_finalists:
            actual = replace(configs[index],adam_steps=adam_steps if o["reliability"] else min(adam_steps,600),
                             lbfgs_steps=lbfgs_steps if o["reliability"] else min(lbfgs_steps,100))
            family=(actual.hidden,actual.depth,actual.coordinate,actual.learning_rate)
            state=validation_path.get(family,warm_state(candidate_fits[index][0]))
            path_choices=[]
            for kind,state in (("warm_candidate",state),("fresh_candidate",None)):
                model,current_scale = fit(training,actual,init_seed,state)
                row = selection_row(model,current_scale,validation,init_seed,kind)
                row.update(candidate_index=index,**config_row(actual))
                row.update(prediction_spread=candidates[index]["prediction_spread"],
                           mass_error=density_mass_error(shape(model),common))
                validation_candidates.append(row);checked_models.append(model);checked_indices.append(index)
                path_choices.append(model)
            if o["selection_rule"]=="discrepancy":
                validation_path[family]=warm_state(min(path_choices,key=lambda model:model.final_loss))
        profiles = [shape(model) for model in checked_models]
        for i,row in enumerate(validation_candidates):
            row["stability"] = float(np.mean([density_wasserstein(profiles[i],p,common)/span
                                              for j,p in enumerate(profiles) if j != i])) if len(profiles)>1 else 0.
        selected_index,validation_decision = select(validation_candidates)
        chosen_index = checked_indices[selected_index]
        validated_model = checked_models[selected_index]
        cfg = replace(configs[chosen_index],adam_steps=adam_steps,lbfgs_steps=lbfgs_steps)
        announce(f"VALIDATION hyperparameters: {cfg.coordinate}, lambda2={cfg.smooth_weight:g}")
    pool,pool_rows,pool_scales = [],[],[]
    for k in range(o["restarts"]+1):
        state = warm_state(validated_model or candidate_fits[chosen_index][0]) if k == o["restarts"] else None
        kind = "warm_finalist" if state is not None else "fresh_restart"
        model_seed = init_seed if state is not None else init_seed+k
        model,current_scale = fit(training,cfg,model_seed,state)
        pool.append(model);pool_scales.append(current_scale)
        pool_rows.append(selection_row(model,current_scale,validation,model_seed,kind))
    profiles = [shape(f) for f in pool]
    pool_predictions = np.asarray([model.spectrum*current_scale/scale for model,current_scale in zip(pool,pool_scales)])
    prediction_median = np.median(pool_predictions,axis=0)
    for k,r in enumerate(pool_rows):
        r.update(prediction_spread=max(candidates[chosen_index]["prediction_spread"],
                                      float(np.max(abs(pool_predictions[k]-prediction_median)))),
                 mass_error=density_mass_error(profiles[k],common))
        r["stability"] = float(np.mean([density_wasserstein(profiles[k],p,common)/span
                                        for j,p in enumerate(profiles) if j != k]))
    winner,restart_decision = select(pool_rows)
    selected,selected_seed = pool[winner],pool_rows[winner]["seed"]
    if o["reliability"]:
        profiles = [shape(selected)]
        for k in range(samples):
            perturbed = target.copy()
            rng = np.random.default_rng(split_seed+50000+k)
            perturbed[training] += rng.normal(0.,noise*scale,int(training.sum()))
            trial,_ = fit(training,cfg,selected_seed,warm_state(selected),values=perturbed)
            profiles.append(shape(trial))
        sensitivity[chosen_index] = {"grid":common.copy(),"lower":np.min(profiles,axis=0),
                        "upper":np.max(profiles,axis=0),"profiles":np.asarray(profiles),
                        "samples":samples,"noise_std":noise*scale,
                        "source":"TRAIN-only final-budget sensitivity after selection, NOT a confidence interval"}
        distances = [density_wasserstein(profiles[0],p,common)/span for p in profiles[1:]]
        candidates[chosen_index]["perturbation_w1"] = float(np.mean(distances)) if distances else 0.

    def refit(mask):
        choices,scales,rows = [],[],[]
        specs = [("warm",cfg,warm_state(selected)),("fresh",cfg,None)]
        path_history = []
        _,local_noise,_ = preprocessing(mask,target/scale,cfg.spline_points)
        local_noise,_ = calibrated_noise(mask,local_noise)
        guarded_shift=None
        center_guard=[]
        if o["refit_policy"] in ("consistent", "resolved"):
            current_scale=max(float(np.max(abs(target[mask]))),1e-15)
            proposed=center(mask,target)[0]
            if field is not None and o["center_bound"]:
                actual=replace(cfg,spline_weight=max(cfg.spline_weight,o["full_spline_weight"]),
                               center_prior_std=o["center_prior_std"])
                guarded_shift,center_guard=select_refit_center(field,target/current_scale,grid,mask,actual,
                    o["shift_forward_builder"],frozen_shift,proposed,
                    (local_noise**2+o["model_error"]**2)*(scale/current_scale)**2,
                    noise_variance*(scale/current_scale)**2)
            # Independent of old TRAIN weights: the final inverse problem is
            # determined by its own observations, selected config and seed.
            specs = [("fresh",cfg,None)]
            # New data mask/centre/objective: a continuation on OLD TRAIN is
            # not a continuation on this inverse problem. No mode counting.
            path_state = None
            ladder=(LOG_MASS_CURVATURE_CANDIDATES if cfg.regularization_coordinate=="log_mass"
                    else TV2_CURVATURE_CANDIDATES if cfg.curvature_penalty=="tv2" else RESOLUTION_CURVATURE_CANDIDATES)
            levels = sorted({cfg.smooth_weight, max(SOLVER.refit_start_lambda,cfg.smooth_weight),
                             *(v for v in ladder if v >= cfg.smooth_weight)},reverse=True)
            for lam in levels:
                path_model,path_scale = fit(mask,replace(cfg,smooth_weight=lam),selected_seed,path_state,refitting=True,refit_shift=guarded_shift)
                path_state = warm_state(path_model)
                path_history.append({"lambda2":lam,"loss":path_model.final_loss*path_scale**2,
                                     "field_shift":path_model.config.field_shift})
            choices.append(path_model);scales.append(path_scale)
            row = selection_row(path_model,path_scale,mask,selected_seed,"same_mask_continuation")
            row.update(loss=path_model.final_loss*path_scale**2,data_mse=row["fit_mse"]*scale**2,
                       pretrain_steps=cfg.pretrain_steps)
            rows.append(row)
        if not o["reliability"] and cfg.pretrain_steps and o["refit_pretrain_steps"]>cfg.pretrain_steps:
            specs.append(("extended_teacher",replace(cfg,pretrain_steps=o["refit_pretrain_steps"]),None))
        for kind,actual,state in specs:
            model,current_scale = fit(mask,actual,selected_seed,state,refitting=True,refit_shift=guarded_shift)
            row = selection_row(model,current_scale,mask,selected_seed,kind)
            row.update(loss=model.final_loss*current_scale**2,data_mse=row["fit_mse"]*scale**2,
                       pretrain_steps=actual.pretrain_steps if state is None else 0)
            choices.append(model);scales.append(current_scale);rows.append(row)
        profiles = [shape(model) for model in choices]
        for j,row in enumerate(rows):
            row["mass_error"] = density_mass_error(profiles[j],common)
            row["stability"] = float(np.mean([density_wasserstein(profiles[j],p,common)/span
                                              for k,p in enumerate(profiles) if k != j]))
        # Validation choice is over. Current-mask fit/noise gate and smoothness,
        # NOT the unconstrained TRAIN-loss minimum or any outer TEST residual.
        if o["refit_policy"] in ("consistent", "resolved"):
            p,d = noise_compatible_refit_selection(rows,(local_noise**2+o["model_error"]**2)*scale**2)
        else:
            p,d = refit_selection(rows) if o["reliability"] else select(rows,local_noise**2)
        result = choices[p]
        result.checkpoint.update(refit_selection=rows,selected_refit_kind=rows[p]["kind"],refit_decision=d,
                                 refit_path=path_history,refit_center_guard=center_guard)
        if o["refit_policy"] == "resolved" and field is not None and o["grid_forward_builder"] is not None:
            # Preserve an already accurate solution; otherwise solve the inverse
            # again on a resolved grid, with a fresh SAME-mask lambda path.
            numerical_tolerance=max(o["model_error"],SOLVER.quadrature_noise_factor*local_noise,
                                    SOLVER.quadrature_min_tolerance)*scale/scales[p]
            physical_builder=(lambda b,g:o["shift_forward_builder"](b,g,result.config.field_shift)) if o["center_bound"] else o["grid_forward_builder"]
            resolved_grid,check=quadrature_replay(result,field,mask,physical_builder,
                                                numerical_tolerance/SOLVER.quadrature_tolerance_divisor)
            trigger=check["initial_replay_difference"] > numerical_tolerance
            resolution=dict(triggered=trigger,initial_points=len(result.checkpoint["local_field"]),
                            initial_check=check,acceptance_tolerance=numerical_tolerance,
                            source="current-mask frozen-density integral, no TEST intensities")
            if trigger:
                # A grid adequate for the OLD density need not resolve every
                # candidate on the new regularization path. Start with eight
                # subdivisions of the original integration cells, common to
                # every spectrum; candidate replay is still checked below.
                resolved_grid=np.linspace(grid[0],grid[-1],
                    max(SOLVER.quadrature_min_subdivisions*(len(grid)-1)+1,len(resolved_grid)))
                announce(f"resolved refit: {int(mask.sum())} observations, {len(grid)} -> {len(resolved_grid)} integration nodes")
                refined=[]; refined_scales=[]; refined_rows=[]; state=None
                baseline_mse=result.checkpoint["loss_terms"]["data_mse"]*scales[p]**2
                discrepancy_variance=(local_noise**2+o["model_error"]**2)*scale**2
                local_builder=lambda b:physical_builder(b,resolved_grid)
                matrix=local_builder(field)
                # The coarse-grid selected lambda is not a lower bound on the
                # resolved inverse problem: its useful range can shift either
                # way. Compare the entire common ladder, not only stronger priors.
                resolved_levels=sorted({*ladder,cfg.smooth_weight,max(SOLVER.refit_start_lambda,cfg.smooth_weight)},reverse=True)
                for lam in resolved_levels:
                    model,current_scale=fit(mask,replace(cfg,smooth_weight=lam),selected_seed,state,
                        matrix=matrix,local=resolved_grid,local_builder=local_builder,refitting=True,
                        refit_shift=result.config.field_shift)
                    restart_kind="continuation"
                    if state is not None and refit_restart_needed(model.checkpoint["loss_terms"]["data_mse"]*current_scale**2,
                                                                  baseline_mse,discrepancy_variance):
                        fresh,fresh_scale=fit(mask,replace(cfg,smooth_weight=lam),selected_seed,None,
                            matrix=matrix,local=resolved_grid,local_builder=local_builder,refitting=True,
                            refit_shift=result.config.field_shift)
                        if fresh.final_loss*fresh_scale**2 < model.final_loss*current_scale**2:
                            model,current_scale=fresh,fresh_scale
                            restart_kind="fresh_rescue"
                    state=warm_state(model)
                    _,replay_check=quadrature_replay(model,field,mask,physical_builder,
                                                   numerical_tolerance/SOLVER.quadrature_tolerance_divisor)
                    terms=model.checkpoint["loss_terms"]
                    # All candidates share these weights. Exclude lambda2*R:
                    # comparing total losses across different lambdas is invalid.
                    fidelity=terms["data_mse"]*current_scale**2
                    refined.append(model);refined_scales.append(current_scale)
                    refined_rows.append(dict(lambda2=lam,fidelity=fidelity,
                        data_mse=fidelity,shape_curvature=curvature(model),restart_kind=restart_kind,
                        common_objective=sum(terms[k] for k in ("data_mse","weighted_spline","weighted_spectrum_curvature",
                                                              "weighted_tail","weighted_center"))*current_scale**2,
                        resolved=replay_check["history"][0]["rms_difference"]<=numerical_tolerance/SOLVER.quadrature_tolerance_divisor,
                        quadrature=replay_check,points=len(resolved_grid)))
                baseline_terms=result.checkpoint["loss_terms"]
                baseline_fidelity=baseline_terms["data_mse"]*scales[p]**2
                chosen_refined,decision_refined=resolved_path_selection(refined_rows,
                    (local_noise**2+o["model_error"]**2)*scale**2,baseline_fidelity)
                selected_model=refined[chosen_refined]
                selected_model.checkpoint.update(refit_selection=rows,selected_refit_kind="resolved_discrepancy_path",
                    refit_decision=d,refit_path=path_history,refit_center_guard=center_guard)
                resolution.update(points=len(resolved_grid),candidates=refined_rows,decision=decision_refined,
                                  selected_lambda=selected_model.config.smooth_weight)
                announce(f"resolved refit selected: lambda2={selected_model.config.smooth_weight:g}")
                result=selected_model;scales[p]=refined_scales[chosen_refined]
            result.checkpoint["resolution"]=resolution
        return result,scales[p]

    held,held_scale = refit(~test)
    mesh = {"available":False}
    grid_builder = o["grid_forward_builder"]
    if o["mesh_check"] and field is not None and grid_builder is not None:
        fine = np.linspace(grid[0],grid[-1],2*len(held.checkpoint["local_field"])-1)
        held_shift = held.config.field_shift
        fine_matrix = o["shift_forward_builder"](field,fine,held_shift) if o["center_bound"] else grid_builder(field,fine)
        fine_builder = (lambda b:o["shift_forward_builder"](b,fine,held_shift)) if o["center_bound"] else (lambda b:grid_builder(b,fine))
        replay = held.amplitude*held_scale*(fine_matrix@checkpoint_density(held.checkpoint,fine))+held.background*held_scale
        model,current_scale = fit(~test,replace(held.config,adam_steps=min(adam_steps,400),lbfgs_steps=min(lbfgs_steps,100)),
                                  selected_seed,warm_state(held),matrix=fine_matrix,local=fine,local_builder=fine_builder,refitting=True,refit_shift=held.config.field_shift)
        mesh = {"available":True,"points":len(fine),
                "w1":density_wasserstein(shape(held),shape(model),common),
                "replay_train_rmse":float(np.sqrt(np.mean((replay[~test]-target[~test])**2))),
                "refit_train_rmse":float(np.sqrt(np.mean((model.spectrum[~test]*current_scale-target[~test])**2))),
                "source":"fixed selected configuration, train+validation only; diagnostic, not model selection"}
    full,full_scale = refit(np.ones(len(target),dtype=bool))
    if o["diagnostics"]["ensemble_seed_members"] or o["diagnostics"]["ensemble_noise_members"]:
        for result,current_scale,mask in ((held,held_scale,~test),
                                         (full,full_scale,np.ones(len(target),dtype=bool))):
            announce(f"sensitivity ensemble: {int(mask.sum())} observations; fixed config/center/grid")
            local = np.asarray(result.checkpoint["local_field"])
            shift = result.config.field_shift
            physical_builder = ((lambda b,g:o["shift_forward_builder"](b,g,shift))
                                if o["center_bound"] else o["grid_forward_builder"])
            if physical_builder is None:
                physical_builder = lambda b,g:build_forward_matrix(b,g)
            local_builder = lambda b:physical_builder(b,local)
            actual_matrix = local_builder(field)
            # fit() takes tail weights in OUTER TRAIN units, not refit units.
            member_cfg = replace(result.config, tail_weight=result.config.tail_weight*(current_scale/scale)**2)
            def fit_member(values,member_seed):
                return fit(mask,member_cfg,member_seed,values=values,matrix=actual_matrix,local=local,
                           local_builder=local_builder,refitting=True,refit_shift=shift)
            _,estimated,_ = preprocessing(mask,target/scale,result.config.spline_points)
            sigma,_ = calibrated_noise(mask,estimated)
            result.checkpoint["ensemble"] = stability_ensemble(
                result,fit_member,target,mask,sigma*scale,selected_seed,o["diagnostics"])
    for result,current_scale in ((held,held_scale),(full,full_scale)):
        result.config = replace(result.config,tail_weight=result.config.tail_weight*current_scale**2,
                                center_prior_weight=result.config.center_prior_weight*current_scale**2)
        result.spectrum *= current_scale;result.amplitude *= current_scale;result.background *= current_scale
        result.final_loss *= current_scale**2
        result.checkpoint["config"] = asdict(result.config)
        result.checkpoint["amplitude"] *= current_scale;result.checkpoint["background"] *= current_scale
        result.checkpoint["loss_terms"] = {k:v*current_scale**2 for k,v in result.checkpoint["loss_terms"].items()}
        result.history = [{k:v if k in ("step","curvature","moment2","spectrum_curvature") else v*current_scale**2 for k,v in r.items()} for r in result.history]
        result.checkpoint["history"] = result.history
        if "gradient_diagnostics" in result.checkpoint:
            result.checkpoint["gradient_diagnostics"]["intensity_scale_to_output"] = current_scale
        if "spline" in result.checkpoint:
            prior = result.checkpoint["spline"]
            for name in ("intensity","original_prediction","source_intensity","smoothed_knots"):
                prior[name] *= current_scale
            prior["noise_std"] *= current_scale
            result.checkpoint["physics"]["prediction"] *= current_scale
    chosen = {**candidates[chosen_index],"validation_mse":pool_rows[winner]["val_mse"]}
    full.checkpoint["validation"] = {
        "strategy":"stable","seed":seed,"split_seed":split_seed,"init_seed":init_seed,"training_scale":scale,
        "model_error":o["model_error"],"center_bound":o["center_bound"],"center_candidates":center_rows,
        "center_mode":o["center_mode"],"continuation":o["continuation"],
        "candidate_validation":validation_candidates,"candidate_validation_decision":validation_decision,
        "field_shift":frozen_shift,"held_field_shift":held.config.field_shift,"full_field_shift":full.config.field_shift,
        "center_source":"current refit mask only" if o["refit_policy"] in ("consistent","resolved") else "original TRAIN only, frozen before final refits",
        "refit_policy":o["refit_policy"],"full_spline_weight":o["full_spline_weight"],
        "curvature_scan":[{k:v for k,v in row.items() if k != "folds"} for row in candidates],
        "training":training,"validation":validation,"test":test,"center_anchor":bool(o["anchor_center"] and field is not None),
        "chosen":chosen,"candidates":candidates,"architecture_candidates":screens,"search_grids":search_grids,
        "spline_smoothing_candidates":smoothing_rows,"selected_spline_smoothing":alpha,"spline_candidates":spline_weights,
        "coordinate_candidates":coordinates,"restart_candidates":pool_rows[:o["restarts"]],"selection_candidates":pool_rows,
        "selected_restart_seed":selected_seed,"selected_candidate_kind":pool_rows[winner]["kind"],"restarts":o["restarts"],
        "held_refit_selection":held.checkpoint["refit_selection"],"held_refit_kind":held.checkpoint["selected_refit_kind"],
        "held_loss_terms":held.checkpoint["loss_terms"],"held_physics_gap_rmse":0.,
        "cv_folds":len(folds),"noise_std":noise*scale,"noise_source":noise_source,"selection_decision":decision,"restart_decision":restart_decision,
        "cv_discrepancy":o["cv_discrepancy"],"cv_train_fit_floor":cv_fit_floor*scale**2 if o["cv_discrepancy"] else 0.,
        "reliability":o["reliability"],"selection_rule":o["selection_rule"],"discrepancy_factor":o["discrepancy_factor"],
        "prediction_spread":candidates[chosen_index]["prediction_spread"]*scale,
        "density_mass_error":density_mass_error(shape(full),common),
        "shortlist_indices":finalists,"eligible_indices":[finalists[j] for j in decision["fit_eligible"]],
        "sensitivity":sensitivity[chosen_index],"mesh_check":mesh,
        "stability_candidates":[{k:v for k,v in candidates[i].items() if k != "folds"} for i in finalists]}
    full.checkpoint["heldout_model"] = held.checkpoint
    return full,held.spectrum,(training,validation,test)

