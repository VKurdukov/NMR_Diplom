"""Figures for the semester-9 report, based on the archived v9.11 results."""

from pathlib import Path
import re
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
import numpy as np
from scipy.integrate import quad
from scipy.stats import binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from pinn.data import load_all_field_sweeps
from pinn.kernel import build_cell_integrated_matrix, trapezoid_weights

FIGURES = HERE / "figures"
BLUE, RUST, GRAY = "#17617b", "#ad5020", "#52616d"
FIELD = 0.72525
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 12,
    "axes.titlesize": 12, "axes.spines.top": False, "axes.spines.right": False,
    "axes.axisbelow": True, "grid.color": "#dce4e9", "grid.linewidth": 0.7,
    "legend.frameon": False, "legend.fontsize": 11, "pdf.fonttype": 42,
})


def rows(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("|"):
            yield [cell.strip() for cell in line.strip("|").split("|")]


def save(fig, name):
    fig.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.05,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def observations():
    spectra = {item.temperature: item for item in load_all_field_sweeps(ROOT / "test_data")}
    assert len(spectra) == 22 and sum(len(s.field) for s in spectra.values()) == 1133
    fig, ax = plt.subplots(figsize=(5.0, 3.8), layout="constrained")
    for temperature, color, marker in [(3.5, RUST, "s"), (14, BLUE, "o")]:
        item = spectra[temperature]
        ax.plot(1000 * (item.field - FIELD), item.intensity / np.max(np.abs(item.intensity)),
                lw=1.5, marker=marker, ms=3.0, color=color, label=f"{temperature:g} К")
    ax.set(xlabel=r"$B-B_0$, мТл", ylabel="Нормированная интенсивность")
    ax.grid(axis="y")
    ax.legend(loc="upper right")
    save(fig, "observations")


def operator_example():
    # Same specified density perturbation and forward calculation as article/build_figures.py.
    h = np.linspace(1e-6, 0.2, 1801)
    b = FIELD + np.linspace(-0.2, 0.2, 801)
    w = trapezoid_weights(h)
    f = np.exp(-0.5 * ((h - 0.083) / 0.020)**2) * np.sin(np.pi * (h-h[0])/(h[-1]-h[0]))**2
    f /= np.dot(w, f)
    oscillation = np.cos(2 * np.pi * (h - 0.083) / 0.010)
    f_alt = f * (1 + 0.30 * (oscillation - np.dot(w, f * oscillation)))
    assert np.min(f_alt) >= 0 and np.isclose(np.dot(w, f_alt), 1)
    matrix = build_cell_integrated_matrix(b, h)
    g, g_alt = matrix @ f, matrix @ f_alt
    scale = g.max()
    relative = np.linalg.norm(np.sqrt(w) * (f - f_alt)) / np.linalg.norm(np.sqrt(w) * f)
    rms = np.sqrt(np.mean(((g - g_alt) / scale)**2))
    assert np.isclose(relative, 0.212132, atol=1e-6) and np.isclose(rms, 0.00290074, atol=1e-7)

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.5, 3.7), layout="constrained")
    for ax in (left, right):
        ax.grid(axis="y")
    left.plot(1000*h, f, color=BLUE, lw=2, label="Гладкая плотность")
    left.plot(1000*h, f_alt, color=RUST, lw=1.4, ls="--", label="С осцилляциями")
    left.set(xlabel=r"$h$, мТл", ylabel=r"$f(h)$, Тл$^{-1}$", xlim=(0, 160), ylim=(0, 30))
    left.set_title(r"Распределения: относительная ошибка $L^2=0{,}212$")
    left.legend(loc="upper right")
    right.plot(1000*(b-FIELD), g/scale, color=BLUE, lw=2)
    right.plot(1000*(b-FIELD), g_alt/scale, color=RUST, lw=1.4, ls="--")
    right.set(xlabel=r"$B-B_0$, мТл", ylabel="Нормированная интенсивность", xlim=(-155,155))
    right.set_title("Спектры: RMSE = 0,00290")
    save(fig, "operator_smoothing")


def quadrature_control():
    report = ROOT / "pinn/archive/v911_debug14/report.md"
    values = np.asarray(re.findall(r"^\|(\d+)(?: \(обучающая\))?\|(\.\d+)\|$",
                                  report.read_text(encoding="utf-8"), re.M), dtype=float)
    assert values.shape == (12, 2)
    fig, ax = plt.subplots(figsize=(6.2, 3.5), layout="constrained")
    for group, color, marker, training_n in [(values[:7], RUST, "s", 70), (values[7:], BLUE, "o", 561)]:
        nodes, error = group.T
        ax.semilogx(nodes, 1000*error, color=color, marker=marker, lw=1.8,
                    label=f"Обучение: {training_n} узлов")
        ax.scatter(training_n, 1000*error[nodes == training_n][0], color=color, s=60, zorder=4)
    ax.xaxis.set_major_locator(FixedLocator([70,139,281,561,1121,2241,4481]))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel="Узлы при вычислении интеграла", ylabel=r"Full RMSE, $\times 10^3$", ylim=(0,17))
    ax.grid(axis="y")
    ax.legend(loc="center right")
    save(fig, "quadrature")


def log_coordinate():
    x = np.linspace(0, 1, 401)
    s = 0.05
    t = np.log1p(x / s) / np.log1p(1 / s)
    fig, ax = plt.subplots(figsize=(4.9, 3.3), layout="constrained")
    ax.plot(x, t, color=BLUE, lw=2, label=r"$t(x)$, $s=0{,}05$")
    ax.plot(x, x, color=GRAY, ls="--", lw=1.3, label=r"$t=x$")
    x_mark = 0.1
    t_mark = np.log1p(x_mark / s) / np.log1p(1 / s)
    ax.plot([x_mark, x_mark, 0], [0, t_mark, t_mark], color=RUST, ls=":", lw=1.5)
    ax.scatter([x_mark], [t_mark], color=RUST, zorder=3)
    ax.annotate("36,1%", (x_mark, t_mark), xytext=(10, 4), textcoords="offset points", color=RUST)
    ax.set(xlabel=r"Нормированное поле $x$", ylabel=r"Координата $t$", xlim=(0, 1), ylim=(0, 1))
    ax.grid(axis="y")
    ax.legend(loc="lower right")
    save(fig, "log_coordinate")


def curvature_scaling():
    # Analytical illustration using a compactly supported C^2 unit-mass bump.
    t = np.linspace(0, 1, 1601)
    center, w0 = 0.5, 0.2
    def phi(z):
        return (35 / 32) * np.maximum(1 - z**2, 0)**3

    assert np.isclose(quad(phi, -1, 1)[0], 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.8, 3.0), layout="constrained")
    for w, color, label in [(w0, BLUE, r"$w=w_0$"), (w0 / 2, RUST, r"$w=w_0/2$")]:
        density = phi((t - center) / w) / w
        left.plot(t, density, color=color, lw=2, label=label)
        assert np.isclose(density @ trapezoid_weights(t), 1)
    left.set(xlabel=r"Координата $t$", ylabel=r"$r_w(t)$", xlim=(0.2, 0.8), ylim=(0, 12))
    left.set_title("Пики одинаковой массы")
    left.grid(axis="y")
    left.legend(loc="upper right")
    ratio = np.linspace(0.45, 1.5, 200)
    right.loglog(ratio, ratio**-5, color=BLUE, lw=2)
    right.scatter([0.5, 1], [32, 1], color=[RUST, BLUE], zorder=3)
    right.annotate("32", (0.5, 32), xytext=(9, 4), textcoords="offset points", color=RUST)
    right.annotate("1", (1, 1), xytext=(9, 4), textcoords="offset points", color=BLUE)
    right.set(xlabel=r"Относительная ширина $w/w_0$", ylabel=r"$R_2(w)/R_2(w_0)$",
              xlim=(0.43, 1.6), ylim=(0.10, 80))
    right.xaxis.set_major_locator(FixedLocator([0.5, 1, 1.5]))
    right.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    right.xaxis.set_minor_locator(NullLocator())
    right.set_title("Зависимость штрафа от ширины")
    right.grid(axis="y")
    save(fig, "curvature_scaling")


def quadrature_bound():
    # A specified smooth density, not a reconstruction or a training result.
    a, b = 1e-6, 0.2
    span = b - a
    applied_field = FIELD + 0.07
    lower = max(a, abs(applied_field - FIELD))

    def density(h):
        return 2 / span * np.sin(np.pi * (h - a) / span)**2

    def kernel(h):
        return (applied_field**2 + FIELD**2 - h**2) / (h * applied_field**2)

    reference = quad(lambda h: kernel(h) * density(h), lower, b, epsabs=1e-11)[0]
    kernel_norm = quad(lambda h: abs(kernel(h)), lower, b, epsabs=1e-11)[0]
    max_second = 4 * np.pi**2 / span**3
    steps, errors, bounds = [], [], []
    for count in (18, 35, 70, 139, 281, 561, 1121):
        grid = np.linspace(a, b, count)
        step = float(np.diff(grid).max())
        prediction = float((build_cell_integrated_matrix(np.array([applied_field]), grid) @ density(grid))[0])
        error = abs(prediction - reference)
        bound = step**2 / 8 * max_second * kernel_norm
        assert 0 < error <= bound
        steps.append(1000 * step)
        errors.append(error)
        bounds.append(bound)
    fig, ax = plt.subplots(figsize=(5.4, 3.1), layout="constrained")
    ax.loglog(steps, bounds, "s--", color=RUST, ms=4, lw=1.5, label="Верхняя граница")
    ax.loglog(steps, errors, "o-", color=BLUE, ms=4, lw=1.7, label="Ошибка квадратуры")
    ax.set(xlabel=r"Шаг $\Delta$, мТл", ylabel=r"Ошибка интеграла, Тл$^{-1}$")
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    save(fig, "quadrature_bound")


def benchmark():
    real = ROOT / "pinn/results_real/report.md"
    synthetic = ROOT / "pinn/archive/v911_experiment/restart_synthetic/report.md"
    for path in (real, synthetic):
        assert "137f318309fb" in path.read_text(encoding="utf-8")
    data = np.asarray([list(map(float, c[:5])) for c in rows(real)
                       if len(c) == 6 and re.fullmatch(r"\d+\.\d+", c[0])])
    assert data.shape == (22, 5)
    t, full_t, full_n, test_t, test_n = data.T
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 3.5), sharey=True, layout="constrained")
    for ax, title, reference, network in [
        (axes[0], "Test RMSE — отложенные точки", test_t, test_n),
        (axes[1], "Full RMSE — все измерения", full_t, full_n),
    ]:
        ax.plot(t, 1000*reference, "s--", color=RUST, ms=4, lw=1.5, label="Тихонов")
        ax.plot(t, 1000*network, "o-", color=BLUE, ms=4, lw=1.8, label="PINN v9.11")
        ax.set(title=title, xlabel="Температура, К", xticks=[5,10,15,20,25], ylim=(-2,96))
        ax.grid(axis="y")
    worse = test_n > test_t
    axes[0].scatter(t[worse], 1000*test_n[worse], facecolors="none", edgecolors=BLUE, s=80, lw=1.2)
    axes[0].set_ylabel(r"RMSE, $\times 10^3$")
    axes[1].legend(loc="upper right")
    save(fig, "real_rmse")
    wins = int(np.sum(test_n < test_t))
    print("Real means (Test, Full):", test_t.mean(), test_n.mean(), full_t.mean(), full_n.mean())
    print("Real wins / sign p:", wins, binomtest(wins, len(t)).pvalue)
    pairs = [(c[0], float(c[2]), float(c[5])) for c in rows(synthetic)
             if len(c) == 7 and c[1] in ("Tikhonov (diploma)", "PINN") and re.fullmatch(r"\d+\.\d+", c[6])]
    assert len(pairs) == 18 and all(a[0] == b[0] for a,b in zip(pairs[::2], pairs[1::2]))
    ref, net = (np.array([r[1:] for r in group]) for group in (pairs[::2], pairs[1::2]))
    print("Synthetic means (density, Test):", ref.mean(axis=0), net.mean(axis=0))
    print("Synthetic wins:", (net < ref).sum(axis=0))
    assert wins == 19 and np.all(full_n < full_t) and np.all((net < ref).sum(axis=0) == [4,5])
    # Preserve the original reconstruction panel as evidence, without digitizing curves.
    shutil.copyfile(synthetic.parent / "mixture.png", FIGURES / "mixture.png")
    for temperature in ("3.50K", "14.00K"):
        shutil.copyfile(real.parent / f"{temperature}.png", FIGURES / f"density_{temperature}.png")


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    observations()
    operator_example()
    quadrature_control()
    log_coordinate()
    curvature_scaling()
    quadrature_bound()
    benchmark()
