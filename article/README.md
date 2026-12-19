# Powder NMR inversion manuscript

Read the [English manuscript](NMR_PINN_article.pdf) or edit [the Typst source](manuscript.typ). The bibliography is in `references.bib`, and all five figures are SVGs in `figures/`.

From the repository root in PowerShell:

```powershell
.\.venv\Scripts\python.exe -B article/build_figures.py
typst compile article/manuscript.typ article/NMR_PINN_article.pdf
```

The first command uses the project's Python environment. The second requires Typst CLI and Times New Roman, or an available replacement font set in `manuscript.typ`. The checked-in PDF was built with the Typst 0.15.2 engine. Figure generation reads original field sweeps and archived metrics, prints the paired sign tests and median intervals, and calculates one forward-model illustration. It does not retrain the networks.

| Source | Use in the manuscript |
| --- | --- |
| [`test_data/`](../test_data/) and [`Diplom.pdf`](../Diplom.pdf) | Field sweeps, experimental context and original powder geometry |
| [`pinn/results_real/report.md`](../pinn/results_real/report.md) | 22 experimental sweeps, v9.11 |
| [`pinn/archive/v911_experiment/restart_synthetic/report.md`](../pinn/archive/v911_experiment/restart_synthetic/report.md) | Nine simulations, v9.11 |
| [`pinn/archive/v911_experiment/restart_source/`](../pinn/archive/v911_experiment/restart_source/) | Implementation for the reported v9.11 results |
| [`pinn/archive/v911_debug14/report.md`](../pinn/archive/v911_debug14/report.md) | Fixed-profile quadrature control at 14 K |
| [`pinn/archive/v912_experiment/report.md`](../pinn/archive/v912_experiment/report.md) | Exploratory gradient balancing and repeatability controls |

The local course handout `m1p_2026.pdf` informed the structure. In particular, the draft follows the abstract and introduction guidance (pp. 53–54, 70), separates the mathematical problem and internal and external criteria (pp. 77–83), derives the method from its assumptions (pp. 126–137), and describes the experiment and supporting figures (pp. 115–124, 172–175).

For the mathematical exposition, the revision follows the sequence used in works by Grabovoy and Strijov: define the sample, specify the model family and its parameters, state the optimization criterion, then analyze the result in a computational experiment. The papers are examples of exposition and concern separate learning problems. [Probabilistic Interpretation of the Distillation Problem](https://www.mathnet.ru/eng/at15892) · [Ordering the Set of Neural Network Parameters](https://doi.org/10.14357/19922264200208).

In the main v9.11 runs, the neural solver starts with 70 integration nodes, uses a common curvature-weight grid from `1e-12` to `1e-3`, a spectrum-contrast weight of `0.01`, and a minimum exact-spline weight of `0.01` during refitting. The final optimization uses 1,200 Adam steps at a learning rate of `0.001` and up to 120 L-BFGS iterations. The archived reports record the selected settings, seeds, grid refinements and fit budgets.

Before submission, confirm the Latin spelling of the author names, the affiliations, instrument and sample-preparation details, and the data-availability statement. Apply the target journal's template once a venue is selected. The manuscript reports an archived development-series comparison. Its data normalization, reference procedure, and experimental limitations are described in Sections 5 and 6.
