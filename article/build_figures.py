"""Build vector figures from raw sweeps, the forward model, and v9.11 reports."""

from io import StringIO
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator, StrMethodFormatter
import numpy as np
from scipy.stats import binom, binomtest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from pinn.data import load_all_field_sweeps
from pinn.kernel import build_cell_integrated_matrix, trapezoid_weights
from pinn.train import split_spectrum


FIELD = .72525
BLUE, ORANGE, GRAY = '#146287', '#ad5020', '#485763'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 10, 'axes.titlesize': 10.5,
    'axes.titleweight': 'normal', 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.labelcolor': '#152530', 'text.color': '#152530', 'axes.edgecolor': '#8d9ba4',
    'xtick.color': '#152530', 'ytick.color': '#152530', 'grid.color': '#dce4e9',
    'grid.linewidth': .6, 'axes.axisbelow': True, 'legend.frameon': False,
    'legend.fontsize': 8.5, 'svg.hashsalt': 'nmr-article-en',
})
FIG = HERE / 'figures'


def decorate(ax, label, title, *, grid='y'):
    ax.set_title(f'({label})  {title}', loc='left', pad=9)
    ax.grid(axis=grid)


def save(fig, name):
    buffer = StringIO()
    fig.savefig(buffer, format='svg', bbox_inches='tight', pad_inches=.06,
                metadata={'Date': None})
    svg = '\n'.join(line.rstrip() for line in buffer.getvalue().splitlines()) + '\n'
    (FIG / f'{name}.svg').write_text(svg, encoding='utf-8', newline='\n')
    plt.close(fig)


def report_rows(path):
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.startswith('|'):
            yield [cell.strip() for cell in line.strip('|').split('|')]


def report_paired_difference(label, reference, neural):
    differences = np.sort(np.asarray(reference) - np.asarray(neural))
    nonzero = differences[differences != 0]
    wins = np.count_nonzero(nonzero > 0)
    p_value = binomtest(wins, len(nonzero), p=.5).pvalue
    n = len(differences)
    ranks = [k for k in range(1, n // 2 + 1) if 2 * binom.cdf(k - 1, n, .5) <= .05]
    k = max(ranks)
    bounds = differences[k - 1], differences[n - k]
    coverage = 1 - 2 * binom.cdf(k - 1, n, .5)
    print(f'{label}: median={np.median(differences):.5f}, '
          f'interval=[{bounds[0]:.5f}, {bounds[1]:.5f}], '
          f'nominal coverage={coverage:.4f}, sign p={p_value:.8f}')


def observations():
    samples = {item.temperature: item for item in load_all_field_sweeps(ROOT / 'test_data')}
    fig, (left, right) = plt.subplots(1, 2, figsize=(7.1, 2.67), sharey=True, layout='constrained')
    decorate(left, 'a', 'Broad lines')
    decorate(right, 'b', 'Resolved field samples at 14 K')
    for temperature, color, marker in [(3.5, ORANGE, 's'), (9., GRAY, '^')]:
        item = samples[temperature]
        left.plot(1e3 * (item.field - FIELD), item.intensity / np.max(np.abs(item.intensity)),
                  marker=marker, ms=3, lw=.9, color=color, label=f'{temperature:g} K')
    left.legend(loc='upper right')
    item = samples[14.]
    offsets = 1e3 * (item.field - FIELD)
    values = item.intensity / np.max(np.abs(item.intensity))
    _, _, test = split_spectrum(len(values), seed=3426)
    assert test.sum() == 5
    right.plot(offsets, values, color='#acb9c1', lw=1.1, zorder=1)
    right.scatter(offsets[~test], values[~test], s=18, color=BLUE, label='Fit samples', zorder=2)
    right.scatter(offsets[test], values[test], s=30, color=ORANGE, marker='D', label='Held-out samples', zorder=3)
    right.set_xlim(-76, 80)
    right.legend(loc='upper right')
    left.set_ylabel('Normalized intensity')
    for ax in (left, right):
        ax.set_ylim(-.045, 1.06)
        ax.set_xlabel(r'$B-B_0$ (mT)')
        ax.axvline(0, color='#a5b2b9', lw=.7, zorder=0)
    save(fig, 'observations')
    print('Experimental sweeps and sample-count range:', len(samples),
          min(len(item.field) for item in samples.values()), max(len(item.field) for item in samples.values()))
    total = sum(len(item.field) for item in samples.values())
    test_count = sum(len(item.field) // 5 for item in samples.values())
    print('Experimental sample counts [total, train, validation, test]:',
          total, total - 2 * test_count, test_count, test_count)


def operator_example():
    h = np.linspace(1e-6, .2, 1801)
    b = FIELD + np.linspace(-.2, .2, 801)
    w = trapezoid_weights(h)
    f = np.exp(-.5 * ((h - .083)/.020)**2) * np.sin(np.pi * (h-h[0])/(h[-1]-h[0]))**2
    f /= np.dot(w, f)
    oscillation = np.cos(2 * np.pi * (h - .083) / .010)
    f_alt = f * (1 + .30 * (oscillation - np.dot(w, f * oscillation)))
    assert np.min(f_alt) >= 0 and np.isclose(np.dot(w, f_alt), 1)
    matrix = build_cell_integrated_matrix(b, h)
    g, g_alt = matrix @ f, matrix @ f_alt
    scale = g.max()
    rel = np.linalg.norm(np.sqrt(w) * (f - f_alt)) / np.linalg.norm(np.sqrt(w) * f)
    rms = np.sqrt(np.mean(((g - g_alt) / scale)**2))

    fig = plt.figure(figsize=(7.1, 3.2), layout='constrained')
    grid = fig.add_gridspec(2, 2, height_ratios=(2.6, 1))
    density = fig.add_subplot(grid[:, 0])
    spectrum = fig.add_subplot(grid[0, 1])
    residual = fig.add_subplot(grid[1, 1], sharex=spectrum)
    decorate(density, 'a', 'Local-field density')
    decorate(spectrum, 'b', 'Calculated spectrum')
    density.plot(1e3*h, f, color=BLUE, lw=1.8, label='Smooth')
    density.plot(1e3*h, f_alt, color=ORANGE, linestyle='--', lw=1.35, label='Modulated')
    density.set(xlabel=r'Local field $h$ (mT)', ylabel=r'$f(h)$ (T$^{-1}$)', xlim=(0, 160), ylim=(0, 30))
    density.legend(loc='upper right')
    db = 1e3*(b - FIELD)
    spectrum.plot(db, g / scale, color=BLUE, lw=1.8)
    spectrum.plot(db, g_alt / scale, color=ORANGE, linestyle='--', lw=1.35)
    spectrum.set(ylabel='Normalized intensity', xlim=(-155, 155), ylim=(0, 1.08))
    spectrum.tick_params(labelbottom=False)
    residual.axhline(0, color='#9aa8b0', lw=.7)
    residual.plot(db, 1e3 * (g_alt-g)/scale, color=GRAY, lw=1.05)
    residual.set(xlabel=r'$B-B_0$ (mT)', ylabel=r'Difference $\times 10^3$')
    residual.set_yticks([-10, 0, 10])
    save(fig, 'operator_smoothing')
    print('Forward illustration, relative density error and spectral RMS:', rel, rms)


def quadrature_control():
    path = ROOT / 'pinn/archive/v911_debug14/report.md'
    matches = re.findall(r'^\|(\d+)(?: \(обучающая\))?\|(\.\d+)\|$',
                         path.read_text(encoding='utf-8'), re.M)
    assert len(matches) == 12
    first, second = np.asarray(matches, dtype=float)[:7], np.asarray(matches, dtype=float)[7:]
    fig, ax = plt.subplots(figsize=(7.1, 2.32), layout='constrained')
    for group, color, marker, training_n in [(first, ORANGE, 's', 70), (second, BLUE, 'o', 561)]:
        n, rmse = group.T
        ax.semilogx(n, 1000*rmse, marker=marker, ms=4.5, mfc='white', lw=1.5,
                    color=color, label=f'Trained on {training_n} nodes')
        ax.scatter(training_n, 1000*rmse[n == training_n][0], s=46,
                   marker=marker, color=color, zorder=4)
    ax.xaxis.set_major_locator(FixedLocator([70, 139, 281, 561, 1121, 2241, 4481]))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:.0f}'))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set(xlabel='Local-field nodes used for evaluation', ylabel=r'Full-fit RMSE ($\times 10^3$)', ylim=(0, 17))
    ax.grid(axis='y')
    ax.legend(loc='center right')
    save(fig, 'quadrature')


def real_results():
    path = ROOT / 'pinn/results_real/report.md'
    assert '137f318309fb' in path.read_text(encoding='utf-8')
    rows = [list(map(float, c[:5])) for c in report_rows(path)
            if len(c) == 6 and re.fullmatch(r'\d+\.\d+', c[0])]
    assert len(rows) == 22
    t, fit_t, fit_n, test_t, test_n = np.array(rows).T
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.85), sharey=True, layout='constrained')
    for ax, label, title, left, right in zip(
        axes, ('a', 'b'), ('Held-out samples', 'Complete sweeps'), (test_t, fit_t), (test_n, fit_n),
    ):
        decorate(ax, label, title)
        ax.plot(t, 1000*left, 's--', ms=3.2, lw=1.2, color=ORANGE, label='Tikhonov')
        ax.plot(t, 1000*right, 'o-', ms=3.2, lw=1.45, color=BLUE, label='Neural inversion')
        ax.set(xlabel='Temperature (K)', ylim=(-2, 96), xticks=[5, 10, 15, 20, 25])
    losses = test_n > test_t
    axes[0].scatter(t[losses], 1000*test_n[losses], s=57, color=BLUE, facecolors='none', zorder=3)
    axes[0].set_ylabel(r'Spectral RMSE ($\times 10^3$)')
    axes[1].legend(loc='upper right')
    save(fig, 'real_rmse')
    print('Real means [Tikhonov fit, neural fit, Tikhonov test, neural test]:', np.mean(np.array(rows)[:, 1:5], axis=0))
    print('Neural wins [full, held-out]:', (fit_n < fit_t).sum(), (test_n < test_t).sum(), 'higher test errors at', t[losses])
    report_paired_difference('Experimental held-out RMSE', test_t, test_n)


def synthetic_results():
    path = ROOT / 'pinn/archive/v911_experiment/restart_synthetic/report.md'
    assert '137f318309fb' in path.read_text(encoding='utf-8')
    rows = [(c[0], *map(float, (c[2], c[5]))) for c in report_rows(path)
            if len(c) == 7 and c[1] in ('Tikhonov (diploma)', 'PINN') and re.fullmatch(r'\d+\.\d+', c[6])]
    assert len(rows) == 18 and all(a[0] == b[0] for a, b in zip(rows[::2], rows[1::2]))
    tikhonov, neural = (np.array([r[1:] for r in group]) for group in (rows[::2], rows[1::2]))
    labels = ['Gaussian', 'Lorentzian', 'Gaussian + Lorentzian', 'Two peaks', 'Boundary peak',
              'Step', 'Delta-like peak', 'Three peaks', 'Narrow + broad']
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.12), sharey=True, layout='constrained')
    y = np.arange(len(labels))
    for j, (ax, label, title) in enumerate(zip(axes, ('a', 'b'), ('Relative density error', 'Held-out spectral RMSE'))):
        decorate(ax, label, title, grid='y')
        ax.axvline(1, color=GRAY, linestyle='--', lw=1, zorder=0)
        for yi, val in zip(y, neural[:, j] / tikhonov[:, j]):
            color, shape = (BLUE, 'o') if val < 1 else (ORANGE, 's')
            ax.hlines(yi, min(val, 1), max(val, 1), color=color, lw=1.25)
            ax.scatter(val, yi, color=color, marker=shape, s=22, zorder=2)
        ax.set(xlabel='Neural error / Tikhonov error', xlim=(.5, 1.78),
               xticks=[.5, .75, 1, 1.25, 1.5, 1.75])
        ax.xaxis.set_major_formatter(StrMethodFormatter('{x:g}'))
        ax.tick_params(axis='y', length=0)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    save(fig, 'synthetic_errors')
    print('Synthetic means [density L2, spectral RMSE]:', tikhonov.mean(axis=0), neural.mean(axis=0))
    print('Synthetic neural wins [density, spectral]:', (neural < tikhonov).sum(axis=0))
    report_paired_difference('Synthetic density error', tikhonov[:, 0], neural[:, 0])
    report_paired_difference('Synthetic held-out RMSE', tikhonov[:, 1], neural[:, 1])


if __name__ == '__main__':
    FIG.mkdir(exist_ok=True)
    observations()
    operator_example()
    quadrature_control()
    real_results()
    synthetic_results()
