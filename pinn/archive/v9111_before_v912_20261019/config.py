"""Единый файл настроек PINN v9.11. Численные значения сохранены.

Обычный запуск: DESKTOP_DEFAULTS + ENTRY_DEFAULTS.
python -m ... без --profile: COMMON_DEFAULTS + ENTRY_DEFAULTS (старый CLI).
Приоритет: явный CLI > профиль > COMMON_DEFAULTS.
None означает автоматический подбор/оценку, а не ноль.
TrainingConfig ниже — низкоуровневый API, не профиль запуска.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

CONFIG_REVISION = "9.11.1"  # Организация кода; алгоритм по-прежнему 9.11.

# 1. Настройки запуска. Все имена совпадают с CLI: learning_rate -> --learning-rate.
# Не меняйте сразу несколько групп, если хотите сравнить результат с v9.11.
COMMON_DEFAULTS = {
    # Организация подбора и диагностика устойчивости.
    "workers": 1,
    "selection": "stable",
    "cv_folds": 3,
    "stability_samples": 3,
    "adaptive_curvature": False,
    "curvature_method": "autodiff",
    "curvature_penalty": "l2",
    "curvature_epsilon": 1,
    "regularization_coordinate": "log_mass",
    "refinement_grid": "full",
    "selection_rule": "discrepancy",
    # Веса prior и допуски ошибки, общие для каждого спектра.
    "spectrum_curvature_weight": 0.01,
    "discrepancy_factor": 3,
    "model_error": 0.002,
    "center_bound": 0.003,
    "center_prior_std": 0.0015,
    "center_mode": "compatible",
    "continuation": True,
    "candidate_validation": True,
    "refit_policy": "resolved",
    "full_spline_weight": 0.01,
    "selection_cache": None,
    "cv_discrepancy": False,
    "reliability": True,
    "adaptive_floor": 0.2,
    "refit_pretrain_steps": 1000,
    "mesh_check": True,
    "measurement_noise": None,
    # Бюджет старого CLI; desktop явно заменяет только Adam/L-BFGS.
    "adam_steps": 2500,
    "lbfgs_steps": 250,
    "smooth_weight": None,
    "curvature_candidates": None,
    "tail_weight": 0,
    "spline_weight": None,
    "spline_points": 281,
    "spline_smoothing": None,
    "pretrain_steps": 200,
    "restarts": 3,
    # None для архитектуры = поиск; desktop фиксирует 32×2/log.
    "hidden": None,
    "depth": None,
    "activation": "tanh",
    "output_activation": "softplus",
    "coordinate": "auto",
    "coordinate_scale": 0.05,
    "learning_rate": 0.001,
    "anchor_center": True,
    "integration_points": 70,
    "quadrature": "trapezoid",
    # Независимые базовые seed; постоянные offsets спектров сохранены.
    "seed": 2026,
    "split_seed": None,
    "init_seed": None
}

# BAT-профиль: в точности прежние флаги двойного щелчка.
DESKTOP_DEFAULTS = dict(
    hidden=32, depth=2, coordinate="log", adam_steps=1200, lbfgs_steps=120,
)
ENTRY_DEFAULTS = {
    "synthetic": dict(output=Path("pinn/results"), noise=.005, cases=None),
    "real": dict(data=Path("test_data"), output=Path("pinn/results_real"),
                 limit=None, temperatures=None),
}
CLI_OVERRIDES = {
    "synthetic": {},
    "real": dict(adam_steps=1200, lbfgs_steps=120, quadrature="cell"),
}
DESKTOP_OVERRIDES = {
    "synthetic": dict(workers=3),
    "real": dict(workers=6),
}


def launch_defaults(kind: str, profile: str = "cli") -> dict:
    """Новый независимый словарь; CLI никогда не меняет исходные настройки."""
    if kind not in ENTRY_DEFAULTS:
        raise ValueError(f"Unknown benchmark kind: {kind}")
    if profile not in ("cli", "desktop"):
        raise ValueError(f"Unknown launch profile: {profile}")
    for name, overrides in (("CLI_OVERRIDES", CLI_OVERRIDES[kind]),
                            ("DESKTOP_DEFAULTS", DESKTOP_DEFAULTS),
                            ("DESKTOP_OVERRIDES", DESKTOP_OVERRIDES[kind])):
        unknown = set(overrides) - set(COMMON_DEFAULTS)
        if unknown:
            raise ValueError(f"Unknown settings in {name}: {sorted(unknown)}")
    values = {**COMMON_DEFAULTS, **CLI_OVERRIDES[kind], **ENTRY_DEFAULTS[kind]}
    if profile == "desktop":
        values.update(DESKTOP_DEFAULTS)
        values.update(DESKTOP_OVERRIDES[kind])
    return deepcopy(values)


# 2. Версия, фиксированная физическая константа, сетки автоматического поиска.
# При обычном log_mass/l2 запуске активна LOG_MASS_CURVATURE_CANDIDATES.
# ARCHITECTURE/STABLE_ARCHITECTURES — пары (ширина, число скрытых слоёв).
# Ядро и оригинальный Тихонов намеренно не перенастраиваются этим файлом.
# LARMOR_FIELD должен совпадать с дипломным ядром: это НЕ свободный гиперпараметр.
MODEL_VERSION = "9.11"
LARMOR_FIELD = .72525  # Same fixed field as the diploma kernel, not a fitted peak.
# Edit these grids to change the automatic search; they are printed in reports.
CURVATURE_CANDIDATES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
TAIL_CANDIDATES = (0., 1e-4, 1e-3, 1e-2, 1e-1)
ARCHITECTURE_CANDIDATES = ((32, 2), (64, 2), (32, 3), (64, 3), (64, 4), (96, 3))
LEARNING_RATE_CANDIDATES = (.001, .003)
SPLINE_WEIGHT_CANDIDATES = (0., .01, .1)
COORDINATE_CANDIDATES = ("linear", "log")
STABLE_CURVATURE_CANDIDATES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)
RESOLUTION_CURVATURE_CANDIDATES = (1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3)
TV2_CURVATURE_CANDIDATES = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
LOG_MASS_CURVATURE_CANDIDATES = (1e-12,1e-10,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3)
CENTER_CURVATURE_CANDIDATES = (1e-9, 1e-8, 1e-7, 1e-6, 1e-5)
STABLE_ARCHITECTURES = ((32, 2), (64, 2), (32, 3), (64, 3), (64, 4), (96, 3))
STABLE_SPLINE_WEIGHT_CANDIDATES = (0., .01, .1)


@dataclass(frozen=True)
class TrainingConfig:
    """Конфигурация ОДНОГО fit; CLI/подбор заменяют её поля перед обучением.

    hidden/depth/steps здесь — исторические значения прямого Python API.
    Для запуска BAT правьте DESKTOP_DEFAULTS, а не эти дубли совместимости.
    dense_points и pretrain_tolerance используются также как общие значения
    для fit, если внешний алгоритм не заменяет их явно.
    """
    hidden: int = 64
    depth: int = 3
    activation: str = "tanh"
    output: str = "softplus"
    curvature_penalty: str = "l2"
    curvature_epsilon: float = 1.
    regularization_coordinate: str = "physical"
    coordinate: str = "linear"
    coordinate_scale: float = .05
    smooth_weight: float = 1e-5
    spectrum_curvature_weight: float = 0.
    tail_weight: float = 1e-2
    adam_steps: int = 25000
    lbfgs_steps: int = 2500
    learning_rate: float = 0.0003
    dense_points: int = 281
    pretrain_steps: int = 200
    spline_weight: float = 0.
    spline_points: int = 281
    spline_smoothing: float = 0.
    interpolate_spline: bool = False
    adaptive_curvature: bool = False
    adaptive_floor: float = .2
    adaptive_pilot_weight: float = 1e-7
    pretrain_max_steps: int = 1000
    pretrain_tolerance: float = .01
    curvature_method: str = "finite_difference"  # Direct/legacy API compatibility; CLI stable uses autodiff.
    field_shift: float = 0.
    center_prior_std: float = .0015
    center_prior_weight: float = 0.



# Кандидаты preprocessing при подборе; финальный full-refit использует точный PCHIP.
SPLINE_SMOOTHING_CANDIDATES = (0., .3, 1., 3., 10., 30.)


# 3. Экспертные численные настройки. Значения в точности из принятой v9.11.
# Это не дополнительные регуляризаторы и не температурные ветвления.
@dataclass(frozen=True)
class SolverSettings:
    screen_adam: int = 300
    screen_lbfgs: int = 60
    priors_adam: int = 80
    priors_lbfgs: int = 30
    spline_adam: int = 150
    spline_lbfgs: int = 60
    pretrain_lbfgs: int = 40
    extended_pretrain_lbfgs: int = 100
    pretrain_tolerance_change: float = 1e-12
    gradient_clip: float = 10.
    lbfgs_rate: float = 1.
    lbfgs_tolerance_grad: float = 1e-11
    lbfgs_tolerance_change: float = 1e-13
    quadrature_max_points: int = 1105
    quadrature_min_subdivisions: int = 8
    quadrature_tolerance_divisor: float = 4.
    quadrature_noise_factor: float = 3.
    quadrature_min_tolerance: float = 1e-5
    refit_start_lambda: float = 1e-3


SOLVER = SolverSettings()

