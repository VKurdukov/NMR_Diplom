"""Единый файл настроек экспериментальной PINN v9.12.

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

CONFIG_REVISION = "9.12"  # Градиенты Loss, временная балансировка, устойчивость.

# 1. Настройки запуска. Все имена совпадают с CLI: learning_rate -> --learning-rate.
# Не меняйте сразу несколько групп, если хотите сравнить результат с v9.11.
COMMON_DEFAULTS = {
    # Организация подбора и диагностика устойчивости.
    "workers": 1,  # Число процессов; desktop переопределяет.
    "selection": "stable",  # stable = CV/устойчивость; legacy = исторический подбор.
    "cv_folds": 3,  # Внутренние radial-CV разбиения TRAIN.
    "stability_samples": 3,  # Прежние шумовые проверки внутри TRAIN; 0 выключает.
    "adaptive_curvature": False,  # Локальные веса кривизны; False = равномерный prior.
    "curvature_method": "autodiff",  # autodiff = непрерывная производная MLP; finite_difference = разности.
    "curvature_penalty": "l2",  # l2 = квадрат кривизны; tv2 = сглаженный модуль.
    "curvature_epsilon": 1,  # Порог перехода TV2; для l2 не влияет.
    "regularization_coordinate": "log_mass",  # log_mass = log-плотность с якобианом; physical = плотность в x.
    "refinement_grid": "full",  # full уточняет все предложенные λ равным бюджетом; neighbors = старый режим.
    "selection_rule": "discrepancy",  # discrepancy выбирает гладкость в допуске подгонки; fidelity = старый режим.
    # Веса prior и допуски ошибки, общие для каждого спектра.
    "spectrum_curvature_weight": 0.01,  # λg: гладкость того же физического g_hat, не второй MLP.
    "discrepancy_factor": 3,  # TRAIN RMSE-допуск к лучшему fit/шуму; не вес Loss.
    "model_error": 0.002,  # Допуск ошибки физической модели относительно пика TRAIN.
    "center_bound": 0.003,  # Максимальная поправка центра, Тл; 0 отключает.
    "center_prior_std": 0.0015,  # Априорный масштаб поправки центра, Тл.
    "center_mode": "compatible",  # compatible сохраняет номинальный центр при допустимом fit.
    "continuation": True,  # Strong→weak λ-путь внутри одного набора наблюдений.
    "candidate_validation": True,  # Перепроверять гиперпараметры по исходной VALIDATION.
    "refit_policy": "resolved",  # resolved = проверка интеграла v9.11; consistent/legacy = старые refit.
    "full_spline_weight": 0.01,  # Минимальный λs точного PCHIP при финальном refit.
    "selection_cache": None,  # Path к завершённому отчёту для reuse параметров/seed; None = новый подбор.
    "cv_discrepancy": False,  # Исторический CV-калиброванный TRAIN gate; не основной discrepancy-rule.
    "reliability": True,  # Равнобюджетное уточнение и защита качества fit.
    "adaptive_floor": 0.2,  # Минимальный локальный вес при adaptive_curvature=True.
    "refit_pretrain_steps": 1000,  # Cap teacher-предобучения новой MLP.
    "mesh_check": True,  # Дополнительный held-контроль сетки, помимо resolved-проверки.
    "measurement_noise": None,  # Известный sigma измерений; None = оценка по разрешённым данным.
    # Бюджет старого CLI; desktop явно заменяет только Adam/L-BFGS.
    "adam_steps": 2500,  # Финальные шаги Adam; desktop переопределяет.
    "lbfgs_steps": 250,  # Предел итераций L-BFGS; desktop переопределяет.
    "smooth_weight": None,  # Фиксированная начальная λ₂; None = подбор; fine-refit проверяет всю лестницу.
    "curvature_candidates": None,  # Начальная сетка λ₂; None = по типу регуляризации; refit имеет свою общую лестницу.
    "tail_weight": 0,  # Вес хвостового момента; 0 отключает, но нулевые края остаются.
    "spline_weight": None,  # Вес spline-prior; None = подбор; refit сохраняет минимум full_spline_weight.
    "spline_points": 281,  # Число spline-координат; exact PCHIP всегда сохраняет все исходные узлы.
    "spline_smoothing": None,  # Smoothing при подборе; None = auto; exact-refit не сглаживает.
    "pretrain_steps": 200,  # Начальные Adam-шаги по inverse-teacher; 0 выключает.
    "restarts": 3,  # Количество стартов финалистов, оцениваемых по VALIDATION.
    # None для архитектуры = поиск; desktop фиксирует 32×2/log.
    "hidden": None,  # Нейронов в скрытом слое; None = поиск; desktop фиксирует.
    "depth": None,  # Число скрытых слоёв; None = поиск; desktop фиксирует.
    "activation": "tanh",  # Скрытая активация tanh или silu.
    "output_activation": "softplus",  # Положительный выход softplus или экспериментальный exp.
    "coordinate": "auto",  # Вход linear/log; auto выбирает по VALIDATION.
    "coordinate_scale": 0.05,  # Безразмерный s в log1p(x/s).
    "learning_rate": 0.001,  # Шаг Adam; None = поиск LEARNING_RATE_CANDIDATES.
    "anchor_center": True,  # Резервировать ближайшую к BL не-TEST точку для TRAIN.
    "integration_points": 70,  # Начальные узлы интеграла PINN; Тихонов всегда 70.
    "quadrature": "trapezoid",  # trapezoid = трапеции; cell = интегрирование по ячейкам.
    # Независимые базовые seed; постоянные offsets спектров сохранены.
    "seed": 2026,  # Базовый seed; offsets спектров сохранены.
    "split_seed": None,  # Seed разбиения; None наследует seed.
    "init_seed": None,  # Seed инициализации; None наследует seed.
    # Новые эксперименты: только финальные refit, не CV.
    "gradient_diagnostics": True,  # Измерять нормы и cos градиентов каждого слагаемого Loss.
    "loss_balance": "anneal",  # anneal: временная балансировка Adam; off: исходные веса.
    "balance_interval": 50,  # Период диагностики и изменения множителей, шаги Adam.
    "balance_ema": .9,  # Доля прошлого множителя в EMA; ближе к 1 = медленнее.
    "balance_min": .5,  # Нижняя граница множителя ненулевого prior-веса.
    "balance_max": 2.,  # Верхняя граница множителя prior; нулевые веса не включаются.
    "balance_fraction": .5,  # Доля Adam с anneal; затем исходные веса и фиксированный L-BFGS.
    "gradient_epsilon": 1e-12,  # Защита отношения норм; практически нулевые градиенты не усиливаются.
    "ensemble_seed_members": 3,  # Fresh-fit на тех же данных с независимыми seed; 0 выключает.
    "ensemble_noise_members": 3,  # Шумовые возмущения разрешённых наблюдений при фиксированном init; 0 выключает.
    "ensemble_noise_scale": 1.,  # Множитель sigma добавляемого Gaussian-шума; исходный шум уже остаётся.
    "ensemble_points": 1001,  # Общая сетка диагностики плотности/CDF, не узлы обучения.
    "peak_prominence": .05,  # Относительная prominence для диагностики пиков, не ограничение обучения.
    "peak_match_tolerance": .005,  # Допуск сопоставления пиков в теслах, только диагностика.
}

# BAT-профиль: в точности прежние флаги двойного щелчка.
DESKTOP_DEFAULTS = dict(
    hidden=32,  # Ширина MLP при двойном щелчке.
    depth=2,  # Число скрытых слоёв.
    coordinate="log",  # Координата входа, одинаковая для всех T.
    adam_steps=1200,  # Финальный бюджет Adam.
    lbfgs_steps=120,  # Предел итераций L-BFGS.
)
ENTRY_DEFAULTS = {
    "synthetic": dict(
        output=Path("pinn/results"),  # Папка PNG и report.md.
        noise=.005,  # Sigma шума относительно единичного чистого пика.
        cases=None,  # None = все профили; иначе список имён.
    ),
    "real": dict(
        data=Path("test_data"),  # Папка исходных FieldSweep.
        output=Path("pinn/results_real"),  # Папка реальных PNG и report.md.
        limit=None,  # Максимальное число файлов; None = все.
        temperatures=None,  # Фильтр файлов, не изменение модели по T.
    ),
}
CLI_OVERRIDES = {
    "synthetic": {},  # Исторический synthetic CLI: общие значения.
    "real": dict(
        adam_steps=1200,  # Исторический Adam-бюджет real CLI.
        lbfgs_steps=120,  # Исторический L-BFGS cap real CLI.
        quadrature="cell",  # Real-интеграл по ячейкам.
    ),
}
DESKTOP_OVERRIDES = {
    "synthetic": dict(workers=3),  # Процессы при двойном щелчке: синтетика.
    "real": dict(workers=6),  # Процессы при двойном щелчке: real.
}

# Прямой Python API по умолчанию не запускает дополнительные ансамбли.
ENSEMBLE_API_DEFAULTS = dict(
    ensemble_seed_members=0,  # API: число fresh seed-fit; CLI передаёт своё значение.
    ensemble_noise_members=0,  # API: число шумовых fit; CLI передаёт своё значение.
    ensemble_noise_scale=1.,  # Множитель sigma добавляемого шума.
    ensemble_points=1001,  # Общая диагностическая сетка, не узлы интеграла.
    peak_prominence=.05,  # Относительный порог обнаружения пика, только диагностика.
    peak_match_tolerance=.005,  # Допуск сопоставления пиков, Тл.
)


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
MODEL_VERSION = "9.12"  # Версия алгоритма.
LARMOR_FIELD = .72525  # Номинальное BL диплома, Тл; не свободный параметр.
# Edit these grids to change the automatic search; they are printed in reports.
CURVATURE_CANDIDATES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)  # Legacy λ₂-поиск.
TAIL_CANDIDATES = (0., 1e-4, 1e-3, 1e-2, 1e-1)  # λ хвостового момента при tail_weight=None.
ARCHITECTURE_CANDIDATES = ((32, 2), (64, 2), (32, 3), (64, 3), (64, 4), (96, 3))  # Legacy-пары (ширина, глубина).
LEARNING_RATE_CANDIDATES = (.001, .003)  # Adam-шаги при learning_rate=None.
SPLINE_WEIGHT_CANDIDATES = (0., .01, .1)  # Legacy-кандидаты λs.
COORDINATE_CANDIDATES = ("linear", "log")  # Допустимые отображения входного локального поля.
STABLE_CURVATURE_CANDIDATES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)  # Исторические базовые λ₂ stable API.
RESOLUTION_CURVATURE_CANDIDATES = (1e-12, 1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3)  # Общая λ₂-лестница physical/l2.
TV2_CURVATURE_CANDIDATES = (1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)  # λ₂-лестница TV2.
LOG_MASS_CURVATURE_CANDIDATES = (1e-12,1e-10,1e-9,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3)  # Активная общая log_mass/l2 λ₂-лестница, включая fine-refit.
CENTER_CURVATURE_CANDIDATES = (1e-9, 1e-8, 1e-7, 1e-6, 1e-5)  # Слабые λ₂ пилота калибровки центра.
STABLE_ARCHITECTURES = ((32, 2), (64, 2), (32, 3), (64, 3), (64, 4), (96, 3))  # Stable-пары (ширина, глубина), если запуск не фиксирует.
STABLE_SPLINE_WEIGHT_CANDIDATES = (0., .01, .1)  # Stable-кандидаты λs.


@dataclass(frozen=True)
class TrainingConfig:
    """Конфигурация ОДНОГО fit; CLI/подбор заменяют её поля перед обучением.

    hidden/depth/steps здесь — исторические значения прямого Python API.
    Для запуска BAT правьте DESKTOP_DEFAULTS, а не эти дубли совместимости.
    dense_points и pretrain_tolerance используются также как общие значения
    для fit, если внешний алгоритм не заменяет их явно.
    """
    hidden: int = 64  # Фиксированная ширина ОДНОГО fit; здесь None не допускается.
    depth: int = 3  # Фиксированная глубина ОДНОГО fit; здесь None не допускается.
    activation: str = "tanh"  # Скрытая активация tanh или silu.
    output: str = "softplus"  # Положительный выход единственной MLP.
    curvature_penalty: str = "l2"  # l2 = квадрат кривизны; tv2 = сглаженный модуль.
    curvature_epsilon: float = 1.  # Порог перехода TV2; для l2 не влияет.
    regularization_coordinate: str = "physical"  # log_mass = log-плотность с якобианом; physical = плотность в x.
    coordinate: str = "linear"  # Вход ОДНОГО fit: только linear/log; auto разрешён лишь в запуске.
    coordinate_scale: float = .05  # Безразмерный s в log1p(x/s).
    smooth_weight: float = 1e-5  # Фиксированная λ₂ ОДНОГО fit; None здесь не допускается.
    spectrum_curvature_weight: float = 0.  # λg: гладкость того же физического g_hat, не второй MLP.
    tail_weight: float = 1e-2  # Вес хвостового момента; 0 отключает, но нулевые края остаются.
    adam_steps: int = 25000  # Финальные шаги Adam; desktop переопределяет.
    lbfgs_steps: int = 2500  # Предел итераций L-BFGS; desktop переопределяет.
    learning_rate: float = 0.0003  # Положительный шаг Adam ОДНОГО fit, не None.
    dense_points: int = 281  # Сетка кривизны/рендера; autodiff использует 2*(N−1) Gauss-Legendre узлов.
    pretrain_steps: int = 200  # Начальные Adam-шаги по inverse-teacher; 0 выключает.
    spline_weight: float = 0.  # Фиксированный неотрицательный λs ОДНОГО fit, не None.
    spline_points: int = 281  # Число spline-координат; exact PCHIP всегда сохраняет все исходные узлы.
    spline_smoothing: float = 0.  # Неотрицательная сила smoothing ОДНОГО fit, не None; exact-refit игнорирует.
    interpolate_spline: bool = False  # Точный PCHIP всех разрешённых исходных узлов вместо smoothing.
    adaptive_curvature: bool = False  # Локальные веса кривизны; False = равномерный prior.
    adaptive_floor: float = .2  # Минимальный локальный вес при adaptive_curvature=True.
    adaptive_pilot_weight: float = 1e-7  # λ₂ замороженного пилота локальных весов; неактивна при adaptive=False.
    pretrain_max_steps: int = 1000  # Cap Adam teacher-предобучения.
    pretrain_tolerance: float = .01  # Порог относительной teacher-MSE для завершения предобучения.
    curvature_method: str = "finite_difference"  # autodiff = непрерывная производная MLP; finite_difference = разности.
    field_shift: float = 0.  # Фиксированная в данном fit поправка центра, Тл.
    center_prior_std: float = .0015  # Априорный масштаб поправки центра, Тл.
    center_prior_weight: float = 0.  # Вес prior центра, вычисляемый калибратором.
    gradient_diagnostics: bool = False  # Измерять нормы и cos градиентов каждого слагаемого Loss. Direct API defaults сохраняют v9.11.
    loss_balance: str = "off"  # anneal: временная балансировка Adam; off: исходные веса. Direct API defaults сохраняют v9.11.
    balance_interval: int = 50  # Период диагностики и изменения множителей, шаги Adam. Direct API defaults сохраняют v9.11.
    balance_ema: float = .9  # Доля прошлого множителя в EMA; ближе к 1 = медленнее. Direct API defaults сохраняют v9.11.
    balance_min: float = .5  # Нижняя граница множителя ненулевого prior-веса. Direct API defaults сохраняют v9.11.
    balance_max: float = 2.  # Верхняя граница множителя prior; нулевые веса не включаются. Direct API defaults сохраняют v9.11.
    balance_fraction: float = .5  # Доля Adam с anneal; затем исходные веса и фиксированный L-BFGS. Direct API defaults сохраняют v9.11.
    gradient_epsilon: float = 1e-12  # Защита отношения норм; практически нулевые градиенты не усиливаются. Direct API defaults сохраняют v9.11.



# Кандидаты preprocessing при подборе; финальный full-refit использует точный PCHIP.
SPLINE_SMOOTHING_CANDIDATES = (0., .3, 1., 3., 10., 30.)  # Smoothing при подборе, не при exact-refit.


# 3. Экспертные численные настройки. Значения в точности из принятой v9.11.
# Это не дополнительные регуляризаторы и не температурные ветвления.
@dataclass(frozen=True)
class SolverSettings:
    screen_adam: int = 300  # Cap Adam этапа сравнения архитектур.
    screen_lbfgs: int = 60  # Cap L-BFGS этапа сравнения архитектур.
    priors_adam: int = 80  # Cap Adam предварительного λ-поиска.
    priors_lbfgs: int = 30  # Cap L-BFGS предварительного λ-поиска.
    spline_adam: int = 150  # Cap Adam поиска spline-веса.
    spline_lbfgs: int = 60  # Cap L-BFGS поиска spline-веса.
    pretrain_lbfgs: int = 40  # Первый предел teacher L-BFGS.
    extended_pretrain_lbfgs: int = 100  # Повторный предел teacher L-BFGS при большом остатке.
    pretrain_tolerance_change: float = 1e-12  # Порог изменения teacher Loss для L-BFGS.
    gradient_clip: float = 10.  # Общая L2-норма градиента перед Adam ограничена этим числом.
    lbfgs_rate: float = 1.  # Начальный шаг L-BFGS, line-search strong_wolfe.
    lbfgs_tolerance_grad: float = 1e-11  # Порог градиента для остановки L-BFGS.
    lbfgs_tolerance_change: float = 1e-13  # Порог изменения финального Loss для L-BFGS.
    quadrature_max_points: int = 1105  # Cap coarser-сетки replay; reference-сетка = 2N−1.
    quadrature_min_subdivisions: int = 8  # Минимум подъячеек старого интервала при resolved-refit.
    quadrature_tolerance_divisor: float = 4.  # Запас точности replay каждого кандидата.
    quadrature_noise_factor: float = 3.  # Множитель sigma в допуске ошибки квадратуры.
    quadrature_min_tolerance: float = 1e-5  # Нижний допуск квадратуры в нормированных единицах.
    refit_start_lambda: float = 1e-3  # Минимальная сильная стартовая λ₂ пути refit.


SOLVER = SolverSettings()  # Экземпляр численных лимитов выше.

