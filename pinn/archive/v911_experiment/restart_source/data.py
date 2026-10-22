from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import lsq_linear


# v7: dimensionless local smoothing strength, NOT the global cubic-spline
# lambda used by v6. Zero always remains an unsmoothed, shape-preserving control.
SPLINE_SMOOTHING_CANDIDATES = (0., .3, 1., 3., 10., 30.)


@dataclass
class ExperimentalSpectrum:
    temperature: float
    field: np.ndarray
    intensity: np.ndarray
    filename: str


@dataclass(frozen=True)
class SplineSpectrum:
    """Train-only, shape-preserving spectrum on a collocation grid.

    These samples are a preprocessing prior, not independent measurements.
    ``weights`` sum to one so a denser grid does not increase a continuum
    loss merely by adding more interpolated points. The interpolator returns
    NaN outside the training hull: extrapolation is deliberately forbidden.
    """

    field: np.ndarray
    intensity: np.ndarray
    weights: np.ndarray
    smoothing: float
    validation_mse: float | None
    source_points: int
    source_min: float
    source_max: float
    clipped_points: int
    interpolator: PchipInterpolator
    noise_std: float = 0.
    protected_points: int = 0
    curvature_weights: np.ndarray | None = None
    smoothing_method: str = "adaptive_nonnegative_knots_pchip_v7"
    noise_estimator: str = "MAD_nonuniform_linear_residuals"
    source_field: np.ndarray | None = None
    source_intensity: np.ndarray | None = None
    smoothed_knots: np.ndarray | None = None


def _spline_inputs(
    field: np.ndarray, intensity: np.ndarray, train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    field = np.asarray(field, dtype=np.float64)
    intensity = np.asarray(intensity, dtype=np.float64)
    mask = np.asarray(train_mask)
    if field.ndim != 1 or intensity.shape != field.shape or len(field) < 5:
        raise ValueError("Spline spectra require matching one-dimensional arrays with >=5 points")
    if not np.isfinite(field).all() or not np.isfinite(intensity).all():
        raise ValueError("Spline spectra require finite fields and intensities")
    if np.any(np.diff(field) <= 0):
        raise ValueError("Spline fields must be strictly increasing")
    if mask.shape != field.shape or mask.dtype.kind != "b" or np.count_nonzero(mask) < 5:
        raise ValueError("Spline training mask must be boolean and select at least five points")
    return field, intensity, mask


def _adaptive_spline_knots(
    x: np.ndarray, intensity: np.ndarray, strength: float,
) -> tuple[np.ndarray, float, np.ndarray, int, int]:
    """Convex, nonnegative knot smoothing with train-only feature protection.

    C is the irregular-grid second-derivative operator with each row divided
    by its Euclidean norm. It annihilates linear functions and gives equal
    noise variance to each contrast even when adjacent intervals differ.
    The equivalent interpolation residual avoids forming huge 1/h**2 terms.

    With noise sigma, solve
        mean(((z-y)/sigma)**2)
        + strength * mean(w*((C@z)/sigma)**2),  z >= 0.
    The common sigma**2 cancels in this convex objective; sigma still controls
    the LOCAL weights w. It is estimated robustly from C@y, never from held-out
    values. Significant curvature receives less smoothing, including narrow
    peaks and abrupt edges. This is a numerical prior, not an NMR law.
    """
    count = len(x)
    left, right = np.diff(x)[:-1], np.diff(x)[1:]
    a, b = right / (left + right), left / (left + right)
    row_norm = np.sqrt(a*a + 1. + b*b)
    contrast = np.zeros((count - 2, count), dtype=np.float64)
    rows = np.arange(count - 2)
    contrast[rows, rows] = a / row_norm
    contrast[rows, rows + 1] = -1. / row_norm
    contrast[rows, rows + 2] = b / row_norm

    scale = max(float(np.max(np.abs(intensity))), np.finfo(np.float64).tiny)
    y = intensity / scale
    residual = contrast @ y
    noise = float(np.median(np.abs(residual - np.median(residual))) / .6744897501960817)
    significance = np.abs(residual) / max(noise, 32. * np.finfo(np.float64).eps)
    excess = np.maximum(significance - 3., 0.) / 3.
    adaptive_weights = np.maximum(1. / (1. + excess**4), 1e-4)
    protected_points = int(np.count_nonzero(significance > 3.))
    if strength == 0.:
        return (np.maximum(intensity, 0.), noise * scale, adaptive_weights,
                protected_points, int(np.count_nonzero(intensity < 0.)))

    design = np.vstack([
        np.eye(count) / np.sqrt(count),
        np.sqrt(strength * adaptive_weights / (count - 2))[:, None] * contrast,
    ])
    target = np.r_[y / np.sqrt(count), np.zeros(count - 2)]
    fit = lsq_linear(design, target, bounds=(0., np.inf), method="bvls", tol=1e-12)
    if not fit.success or not np.isfinite(fit.x).all():
        raise RuntimeError("Adaptive nonnegative spline knot smoothing failed to converge")
    clipped_points = int(np.count_nonzero(fit.unbounded_sol[0] < 0.))
    knots = np.maximum(fit.x, 0.) * scale
    return knots, noise * scale, adaptive_weights, protected_points, clipped_points


def prepare_spline_spectrum(
    field: np.ndarray,
    intensity: np.ndarray,
    train_mask: np.ndarray,
    n_points: int = 281,
    smoothing: float = 0.,
    interpolate: bool = False,
) -> SplineSpectrum:
    """Locally smooth TRAIN knots, then interpolate them without overshoot.

    interpolate=True is v9.10 exact PCHIP through EVERY current source knot,
    including signed noise; smoothing must be zero. Collocation includes every
    knot. Full inversion calls this with an all-True mask, held-out diagnostics
    with only their allowed observations. No independent data are invented.

    v7 ``smoothing`` is a dimensionless strength for a nonnegative knot fit,
    not the global cubic-spline lambda of v6. Nonuniform curvature contrasts
    estimate noise from TRAIN values and weaken smoothing at significant
    peaks/edges. Zero smoothing uses the original nonnegative-clipped knots.
    Physical field/intensity units do not change the dimensionless procedure.

    PCHIP preserves the resulting knot shape without inter-knot overshoot;
    it cannot invent measurements missing from the original grid. Positivity
    is a preprocessing prior, not a modification of the raw observations.
    Neither validation nor test intensity is used to construct this spline.
    """
    field, intensity, mask = _spline_inputs(field, intensity, train_mask)
    if isinstance(n_points, (bool, np.bool_)) or not isinstance(n_points, (int, np.integer)) or n_points < 5:
        raise ValueError("Spline collocation grid requires an integer number of points >=5")
    if not np.isscalar(smoothing) or not np.isfinite(smoothing) or smoothing < 0:
        raise ValueError("Spline smoothing must be finite and nonnegative")
    smoothing = float(smoothing)
    source_field = field[mask].copy()
    source_intensity = intensity[mask].copy()
    source_min, source_max = float(source_field[0]), float(source_field[-1])
    span = source_max - source_min
    if not np.isfinite(span) or span <= 0:
        raise ValueError("Spline training hull must have a finite positive span")
    x = (source_field - source_min) / span
    knots, noise_std, adaptive_weights, protected_points, clipped_points = _adaptive_spline_knots(
        x, source_intensity, smoothing,
    )
    if interpolate:
        if smoothing != 0.:
            raise ValueError("Exact interpolation requires zero knot smoothing")
        # Observations, including negative measurement noise, are not modified.
        knots = source_intensity.copy()
        clipped_points = 0
    interpolator = PchipInterpolator(source_field, knots, extrapolate=False)
    grid = np.linspace(source_min, source_max, int(n_points), dtype=np.float64)
    if interpolate:
        # Include EVERY source coordinate, then allocate the remaining sites
        # proportionally within original intervals. The target is never refit.
        extra = max(int(n_points), len(source_field))-len(source_field)
        allocation = extra*np.diff(source_field)/span
        subdivisions = 1+np.floor(allocation).astype(int)
        remainder = extra-int(np.floor(allocation).sum())
        order = np.argsort(-(allocation-np.floor(allocation)), kind="stable")
        subdivisions[order[:remainder]] += 1
        grid = np.r_[np.concatenate([np.linspace(a,b,int(n)+1)[:-1]
                     for a,b,n in zip(source_field[:-1],source_field[1:],subdivisions)]), source_field[-1]]
    weights = np.empty_like(grid)
    weights[0] = .5 * (grid[1] - grid[0])
    weights[-1] = .5 * (grid[-1] - grid[-2])
    weights[1:-1] = .5 * (grid[2:] - grid[:-2])
    weights /= weights.sum()
    return SplineSpectrum(
        field=grid,
        intensity=np.asarray(interpolator(grid), dtype=np.float64),
        weights=weights,
        smoothing=smoothing,
        validation_mse=None,
        source_points=len(source_field),
        source_min=source_min,
        source_max=source_max,
        clipped_points=clipped_points,
        interpolator=interpolator,
        noise_std=noise_std,
        protected_points=protected_points,
        curvature_weights=adaptive_weights,
        source_field=source_field,
        source_intensity=source_intensity,
        smoothed_knots=knots,
        smoothing_method="exact_all_current_knots_pchip_v910" if interpolate else "adaptive_nonnegative_knots_pchip_v7",
    )


def select_spline_smoothing(
    field: np.ndarray,
    intensity: np.ndarray,
    train_mask: np.ndarray,
    validation_mask: np.ndarray,
    candidates: tuple[float, ...] = SPLINE_SMOOTHING_CANDIDATES,
    n_points: int = 281,
) -> tuple[SplineSpectrum, list[dict[str, float | int | None]]]:
    """Choose smoothing by ORIGINAL validation points inside the train hull.

    The smoothing spline is never fitted to validation data, and test data
    are never scored. If no validation point lies inside the training hull,
    explicitly use zero smoothing rather than extrapolate or invent a score.
    """
    field, intensity, train_mask = _spline_inputs(field, intensity, train_mask)
    validation_mask = np.asarray(validation_mask)
    if validation_mask.shape != field.shape or validation_mask.dtype.kind != "b":
        raise ValueError("Spline validation mask must be boolean and match the measured grid")
    if np.any(train_mask & validation_mask):
        raise ValueError("Spline training and validation masks must be disjoint")
    candidates = tuple(candidates)
    if not candidates or any(not np.isscalar(value) or not np.isfinite(value) or value < 0
                             for value in candidates):
        raise ValueError("Spline smoothing candidates must be nonempty, finite and nonnegative")
    source_field = field[train_mask]
    eligible = validation_mask & (field >= source_field[0]) & (field <= source_field[-1])
    validation_points = int(np.count_nonzero(eligible))
    if validation_points == 0:
        spectrum = prepare_spline_spectrum(field, intensity, train_mask, n_points, 0.)
        return spectrum, [{"smoothing": 0., "val_mse": None, "val_points": 0}]
    rows: list[dict[str, float | int | None]] = []
    spectra = []
    for value in candidates:
        spectrum = prepare_spline_spectrum(field, intensity, train_mask, n_points, float(value))
        validation_mse = float(np.mean((spectrum.interpolator(field[eligible]) - intensity[eligible])**2))
        rows.append({"smoothing": spectrum.smoothing, "val_mse": validation_mse,
                     "val_points": validation_points})
        spectra.append(spectrum)
    best_index = min(range(len(rows)), key=lambda index: (rows[index]["val_mse"], rows[index]["smoothing"]))
    best = spectra[best_index]
    return replace(best, validation_mse=float(rows[best_index]["val_mse"])), rows


def load_field_sweep(path: Path) -> ExperimentalSpectrum:
    """Read the first two numeric columns of a FieldSweep export."""
    points: list[tuple[float, float]] = []
    number = re.compile(r"^-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?$")
    for line in path.read_text(encoding="utf-8").splitlines():
        columns = line.strip().replace(",", ".").split()
        if len(columns) >= 2 and number.match(columns[0]) and number.match(columns[1]):
            points.append((float(columns[0]), float(columns[1])))
    if len(points) < 5:
        raise ValueError(f"No usable spectral points in {path}")
    data = np.asarray(points, dtype=np.float64)
    order = np.argsort(data[:, 0])
    match = re.search(r"(\d+(?:\.\d+)?)K", path.name)
    if not match:
        raise ValueError(f"Temperature not found in {path.name}")
    return ExperimentalSpectrum(
        temperature=float(match.group(1)),
        field=data[order, 0],
        intensity=data[order, 1],
        filename=path.name,
    )


def load_all_field_sweeps(directory: Path) -> list[ExperimentalSpectrum]:
    spectra = [load_field_sweep(path) for path in directory.glob("FieldSweep *.txt")]
    return sorted(spectra, key=lambda item: item.temperature)
