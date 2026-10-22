r"""Reproducible scientific slides. This file NEVER trains or changes pinn models.

Build: .venv\Scripts\python.exe presentation\build_presentation.py
PDF verification requires optional PyMuPDF, not a training dependency:
python presentation\build_presentation.py --verify-only --pdf-tools <directory>
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
PDF = HERE / "NMR_Physics_Informed_Reconstruction.pdf"
DATE = "21.10.2026"
REAL = ROOT / "pinn/results_real/report.md"
SYN = ROOT / "pinn/archive/v911_experiment/restart_synthetic/report.md"
EXP = ROOT / "pinn/archive/v912_experiment/report.md"


def verify_pdf(tools_path=None):
    """Render the actual PDF, check text/page bounds and build contact sheets."""
    if tools_path:
        sys.path.insert(0, str(tools_path))
    import pymupdf
    from PIL import Image, ImageDraw, ImageFont
    doc = pymupdf.open(PDF)
    previews = HERE / "preview"
    previews.mkdir(exist_ok=True)
    extracted, outside = [], []
    for i, page in enumerate(doc):
        extracted.append(page.get_text())
        for block in page.get_text("dict")["blocks"]:
            if "lines" not in block:
                continue
            for line in block["lines"]:
                for span in line["spans"]:
                    box = pymupdf.Rect(span["bbox"])
                    if box.x0 < -1 or box.y0 < -1 or box.x1 > page.rect.width + 1 or box.y1 > page.rect.height + 1:
                        outside.append([i + 1, span["text"], list(box)])
    # Render every page from PDF, not from the source figure.
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = ImageFont.truetype(str(font_path), 20) if font_path.exists() else ImageFont.load_default()
    for start in range(0, len(doc), 9):
        sheet = Image.new("RGB", (1800, 1095), "#dce3eb")
        draw = ImageDraw.Draw(sheet)
        for offset in range(min(9, len(doc) - start)):
            page = doc[start + offset]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(600 / page.rect.width, 600 / page.rect.width), alpha=False)
            im = Image.frombytes("RGB", (pix.width, pix.height), pix.samples)
            col, row = offset % 3, offset // 3
            sheet.paste(im, (600 * col, 365 * row + 25))
            draw.text((600 * col + 12, 365 * row + 2), f"{start + offset + 1:02d}", fill="#14263d", font=font)
        sheet.save(previews / f"contact_{start // 9 + 1:02d}.jpg", quality=92)
    # Full-size raster previews of equation-heavy / result pages for visual QA.
    for page_number in [1, 7, 8, 9, 12, 15, 19, 22, 25, 30, 32, 33, 34, 36, 37, 38]:
        if page_number <= len(doc):
            page = doc[page_number - 1]
            pix = page.get_pixmap(matrix=pymupdf.Matrix(1.25, 1.25), alpha=False)
            pix.save(str(previews / f"slide_{page_number:02d}.png"))
    all_text = "\n".join(extracted)
    assert len(doc) == 38, f"Unexpected page count: {len(doc)}"
    assert len(all_text) > 12000 and all(len(t) > 150 for t in extracted), "Missing text / font extraction problem"
    assert "19/22" in all_text and "0.01523" in all_text and "0.03608" in all_text
    assert "магистер" not in all_text.lower(), "Excluded qualification wording found"
    assert not outside, f"Text outside PDF page: {outside[:5]}"
    # Keep inspection results, not a duplicate full text dump.
    summary = dict(pages=len(doc), page_size_pt=list(doc[0].rect)[2:],
                   extracted_characters=len(all_text), outside_page_spans=len(outside),
                   pdf_bytes=PDF.stat().st_size, sha256=hashlib.sha256(PDF.read_bytes()).hexdigest())
    (HERE / "validation.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if "--verify-only" in sys.argv:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--pdf-tools")
    args = parser.parse_args()
    raise SystemExit(verify_pdf(args.pdf_tools))

sys.path.insert(0, str(ROOT))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
from matplotlib.lines import Line2D
from matplotlib import font_manager
import numpy as np
from scipy.interpolate import PchipInterpolator

from pinn.data import load_all_field_sweeps
from pinn.kernel import build_cell_integrated_matrix, trapezoid_weights
from pinn.train import split_spectrum

NAVY = "#14263d"
TEAL = "#087f8c"
BLUE = "#2377b6"
ORANGE = "#dc7a35"
PURPLE = "#8064ad"
RED = "#c45259"
GRAY = "#576879"
LIGHT = "#e5ebf0"
BG = "#f6f8fb"
WHITE = "#ffffff"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 14,
    "mathtext.fontset": "dejavusans", "pdf.fonttype": 42,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelcolor": NAVY, "axes.edgecolor": "#8b9baa",
    "text.color": NAVY, "xtick.color": GRAY, "ytick.color": GRAY,
    "axes.titleweight": "bold", "axes.titlepad": 15,
    "legend.frameon": False, "savefig.facecolor": WHITE,
})


def report_tables(path):
    content = path.read_text(encoding="utf-8")
    tables, current = [], []
    for line in content.splitlines() + [""]:
        if line.startswith("| ") or line.startswith("|---"):
            current.append([part.strip() for part in line.strip().strip("|").split("|")])
        elif current:
            tables.append(current)
            current = []
    return content, tables


def evidence():
    real_text, real_tables = report_tables(REAL)
    syn_text, syn_tables = report_tables(SYN)
    assert "Версия: **9.11**" in real_text and "137f318309fb" in real_text
    assert "Статус: **завершён**" in real_text and "Selection cache: None" in real_text
    assert "Версия: **9.11**" in syn_text and "137f318309fb" in syn_text
    rtab = next(t for t in real_tables if t[0][0] == "T, K")
    real = np.array([[float(s) for s in row[:5]] for row in rtab[2:]])
    stab = next(t for t in syn_tables if t[0][:2] == ["Профиль", "Метод"] and "f, rel. L2" in t[0])
    synthetic = {}
    for row in stab[2:]:
        synthetic.setdefault(row[0], {})[row[1]] = np.array([float(v) for v in row[2:]])
    loss_table = next(t for t in real_tables if t[0][1] == "Physical data MSE")
    loss = {row[0]: np.array([float(v) for v in row[1:]]) for row in loss_table[2:]}
    assert len(real) == 22 and len(synthetic) == 9
    assert int((real[:, 4] < real[:, 3]).sum()) == 19
    return real, synthetic, loss


def style_axis(ax, xlabel=None, ylabel=None, title=None):
    if xlabel:
        ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel)
    if title:
        ax.set_title(title, fontsize=16, loc="left")
    ax.grid(alpha=.18, color="#7e91a5")
    ax.set_axisbelow(True)
    ax.tick_params(labelsize=12)


def save_asset(fig, name):
    path = HERE / "figures" / f"{name}.png"
    fig.savefig(path, dpi=190, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)
    return path


def make_assets(real, synthetic, losses, spectra):
    assets = {}
    fig, ax = plt.subplots(figsize=(12.7, 4.5))
    for temp, color in [(3.5, TEAL), (8.5, ORANGE), (14., BLUE), (25., PURPLE)]:
        s = spectra[temp]
        y = s.intensity / np.max(np.abs(s.intensity))
        ax.plot(s.field, y, "o-", ms=3.8, lw=1.7, color=color, label=f"{temp:g} К • {len(y)} точек")
    ax.axvline(.72525, color=GRAY, lw=1, ls=":", label=r"$B_L=0.72525$ Тл")
    style_axis(ax, "Внешнее поле B, Тл", "Нормированная интенсивность")
    ax.legend(ncol=2, fontsize=12)
    assets["spectra"] = save_asset(fig, "01_measured_spectra")

    h = np.linspace(1e-6, .2, 1001)
    b = np.linspace(.5, .95, 551)
    weights = trapezoid_weights(h)
    forward = build_cell_integrated_matrix(b, h)
    curves = []
    for center, width, color, label in [(.045, .006, TEAL, "Узкая компонента"),
                                       (.11, .024, ORANGE, "Широкая компонента")]:
        f = np.exp(-.5 * ((h - center) / width)**2)
        f /= f @ weights
        curves.append((f, color, label))
    mix = .35 * curves[0][0] + .65 * curves[1][0]
    curves.append((mix, BLUE, "Сумма двух компонент"))
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 4.3))
    for f, color, label in curves:
        signal = forward @ f
        axes[0].plot(h, f, lw=2.1, color=color, label=label)
        axes[1].plot(b, signal / signal.max(), lw=2.1, color=color)
    style_axis(axes[0], "Локальное поле h, Тл", "Плотность f, 1/Тл", "Неизвестное распределение")
    style_axis(axes[1], "Внешнее поле B, Тл", "Интенсивность", "Спектр после физического интеграла")
    axes[0].legend(fontsize=11)
    fig.tight_layout()
    assets["forward"] = save_asset(fig, "02_forward_transform")

    f0 = np.exp(-.5 * ((h - .08) / .023)**2)
    f0 /= f0 @ weights
    f1 = f0 * (1 + .6 * np.sin(2 * np.pi * h / .003))
    f1 /= f1 @ weights
    g0, g1 = forward @ f0, forward @ f1
    scale = g0.max()
    err = np.sqrt(np.mean(((g1 - g0) / scale)**2))
    ferr = np.sqrt(((f1-f0)**2 @ weights) / (f0**2 @ weights))
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 4.3))
    axes[0].plot(h, f1, color=ORANGE, lw=1.1, label="Плотность с осцилляциями")
    axes[0].plot(h, f0, color=TEAL, lw=2.5, label="Гладкая плотность")
    axes[1].plot(b, g1 / scale, color=ORANGE, lw=2, label="Осциллирующая f")
    axes[1].plot(b, g0 / scale, color=TEAL, lw=1.5, ls="--", label="Гладкая f")
    style_axis(axes[0], "h, Тл", "f, 1/Тл", f"Различие плотностей: rel. L₂ = {ferr:.2f}")
    style_axis(axes[1], "B, Тл", "Нормированная интенсивность", f"Различие спектров: RMSE = {err:.2g}")
    for ax in axes:
        ax.legend(fontsize=11)
    fig.tight_layout()
    assets["illposed"] = save_asset(fig, "03_illposedness")

    x = np.linspace(0, 1, 1001)
    u = np.log1p(x/.05) / np.log1p(1/.05)
    q = np.exp(-.5*((x-.075)/.025)**2) + .12*np.exp(-.5*((x-.58)/.13)**2)
    q /= q @ trapezoid_weights(x)
    jac = np.log1p(1/.05) * (.05+x)
    fig, axes = plt.subplots(1, 3, figsize=(12.7, 3.8))
    axes[0].plot(x, u, color=TEAL, lw=2.5)
    axes[0].plot(x, x, ls="--", color=GRAY, lw=1)
    style_axis(axes[0], "Физическая координата x", "Лог-координата u", "Преобразование входа")
    axes[1].plot(x, q, color=BLUE, lw=2.5)
    style_axis(axes[1], "x", "q(x)", "Плотность по x")
    axes[2].plot(u, q*jac, color=ORANGE, lw=2.5)
    style_axis(axes[2], "u", "r(u) = q(x) J(x)", "Плотность по u")
    fig.tight_layout()
    assets["coordinate"] = save_asset(fig, "04_log_coordinate_and_jacobian")

    fig, axes = plt.subplots(1, 2, figsize=(12.7, 3.7))
    y = .35 + np.exp(-.5*((x-.17)/.12)**2) + .28*np.sin(5*x)**2
    taper = x*(1-x)**2
    fn = y*taper
    fn /= fn @ trapezoid_weights(x)
    axes[0].plot(x, y, color=GRAY, lw=2, label="Положительный выход MLP")
    axes[0].plot(x, taper/taper.max(), color=ORANGE, lw=2, label="Форма граничного множителя")
    axes[1].plot(x, fn, color=TEAL, lw=2.5, label="Нормированная плотность")
    for ax in axes:
        ax.legend(fontsize=11)
        style_axis(ax, "x", "Условные единицы")
    fig.tight_layout()
    assets["constraints"] = save_asset(fig, "05_positivity_normalization")

    s = spectra[14.]
    y = s.intensity / np.max(np.abs(s.intensity))
    dense = np.linspace(s.field.min(), s.field.max(), 1401)
    pchip = PchipInterpolator(s.field, y)
    train, val, test = split_spectrum(len(y), 3426, s.field)
    allowed = train | val
    held = PchipInterpolator(s.field[allowed], y[allowed], extrapolate=False)
    fig, axes = plt.subplots(1, 2, figsize=(12.7, 4.2))
    axes[0].plot(dense, pchip(dense), color=TEAL, lw=2, label="PCHIP через ВСЕ узлы")
    axes[0].scatter(s.field, y, color=NAVY, s=26, zorder=4, label="Исходные измерения")
    axes[1].plot(dense, held(dense), color=BLUE, lw=2, label="PCHIP: TRAIN + VALIDATION")
    for mask, color, label, marker in [(train, TEAL, "TRAIN", "o"), (val, ORANGE, "VALIDATION", "s"), (test, RED, "TEST", "x")]:
        axes[1].scatter(s.field[mask], y[mask], color=color, s=48, marker=marker, zorder=4, label=f"{label}: {mask.sum()}")
    for ax in axes:
        style_axis(ax, "B, Тл", "Интенсивность")
        ax.legend(fontsize=10, loc="upper left")
    axes[0].set_title("Полная инверсия: 27 исходных точек", loc="left", fontsize=16)
    axes[1].set_title("Проверка: TEST не входит в сплайн", loc="left", fontsize=16)
    fig.tight_layout()
    assets["spline"] = save_asset(fig, "06_full_vs_held_spline")

    fig, ax = plt.subplots(figsize=(12.7, 4.1))
    old_n = np.array([70, 139, 281, 561, 1121, 2241, 4481])
    old_rmse = [.00202321, .01174932, .01375102, .01420696, .01431973, .01434805, .01435512]
    ax.plot(old_n, old_rmse, "o-", color=RED, lw=2.3, label="Старая сеть: веса / A / c / нормировка заморожены")
    ax.plot([281, 561, 1121, 2241, 4481], [.00227462, .00221729, .00222110, .00222344, .00222405],
            "s-", color=TEAL, lw=2.3, label="Гладкий контроль: обучение на 561 узле, λ₂=10⁻⁶")
    ax.set_xscale("log", base=2)
    ax.set_xticks(old_n, [str(v) for v in old_n])
    style_axis(ax, "Число узлов при вычислении интеграла", "Full Fit RMSE")
    ax.legend(fontsize=11, loc="center right")
    assets["quadrature"] = save_asset(fig, "07_14K_frozen_quadrature_replay")

    fig, axes = plt.subplots(1, 2, figsize=(12.7, 4.5), gridspec_kw={"width_ratios":[1.6,1]})
    temps = real[:,0]
    axes[0].plot(temps, real[:,3], "o--", color=ORANGE, lw=2, ms=4, label="Тихонов: исходный baseline")
    axes[0].plot(temps, real[:,4], "o-", color=TEAL, lw=2.4, ms=4, label="Нейросетевая инверсия v9.11")
    for t in [4.5,5.5,7.5]:
        j = np.where(temps==t)[0][0]
        axes[0].scatter([t], [real[j,4]], facecolors="none", edgecolors=RED, s=115, lw=1.8, zorder=5)
    style_axis(axes[0], "Температура T, К", "Test RMSE")
    axes[0].legend(fontsize=10.5)
    axes[1].scatter(real[:,3], real[:,4], s=55, color=TEAL)
    axes[1].plot([0,.095],[0,.095], color=GRAY, ls="--")
    axes[1].set_xlim(0,.095);axes[1].set_ylim(0,.095)
    style_axis(axes[1], "Test RMSE Тихонова", "Test RMSE v9.11")
    axes[1].text(.007,.081,"Ниже диагонали — лучше",fontsize=11,color=TEAL)
    fig.tight_layout()
    assets["real_scores"] = save_asset(fig, "08_real_test_rmse")

    names = list(synthetic)
    labels = ["Гаусс", "Лоренц", "Смесь", "Два пика", "У края", "Ступень", "Дельта*", "Три пика", "Узкий +\nширокий"]
    tick = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(13,4.6))
    for ax,metric,title in [(axes[0],3,"Прогноз исходных TEST-точек"),(axes[1],0,"Ошибка известной плотности")]:
        ax.bar(tick-.18,[synthetic[n]["Tikhonov (diploma)"][metric] for n in names],width=.36,color=ORANGE,label="Тихонов")
        ax.bar(tick+.18,[synthetic[n]["PINN"][metric] for n in names],width=.36,color=TEAL,label="v9.11")
        ax.set_xticks(tick, labels, rotation=40,ha="right",fontsize=10)
        style_axis(ax, ylabel="Test RMSE" if metric==3 else "Относительная L₂-ошибка f",title=title)
        ax.legend(fontsize=11)
    fig.tight_layout()
    assets["synthetic_scores"] = save_asset(fig, "09_synthetic_metrics")

    fig, axes = plt.subplots(1,2,figsize=(12.7,3.8))
    labels = ["3.5 К", "14 К", "25 К", "Гаусс", "Дельта*"]
    fixed = np.array([.00823,.00734,.00549,.00577,.00648])
    anneal = np.array([.00825,.00734,.00549,.00568,.00633])
    xx = np.arange(5)
    axes[0].bar(xx-.18,fixed,width=.36,color=GRAY,label="Фиксированные веса")
    axes[0].bar(xx+.18,anneal,width=.36,color=TEAL,label="Временная балансировка")
    axes[0].set_xticks(xx,labels)
    style_axis(axes[0],ylabel="Test RMSE",title="Парный контроль: 400 Adam / 40 L-BFGS")
    axes[0].legend(fontsize=10)
    steps = np.array([0,50,100,150,200,250,300,400])
    # A schematic schedule, not a recorded training trajectory.
    axes[1].plot(steps,[1,1.14,1.20,1.27,1,1,1,1],color=ORANGE,lw=2.3)
    axes[1].axvspan(0,200,color=ORANGE,alpha=.08)
    axes[1].axhline(1,color=GRAY,lw=1,ls="--")
    axes[1].set_ylim(.9,1.4)
    style_axis(axes[1],"Шаг Adam","Множитель prior-веса", "Принцип расписания — схема")
    fig.tight_layout()
    assets["anneal"] = save_asset(fig, "10_v912_paired_control")

    fig, ax = plt.subplots(figsize=(12.7,3.7))
    chosen=["3.50K","8.50K","14.00K","25.00K"]
    bottom=np.zeros(4)
    for j,label,color in [(0,"Ошибка измерений",BLUE),(1,"Spline-prior",PURPLE),(2,"Кривизна f",TEAL),(3,"Кривизна g",ORANGE),(5,"Prior центра",GRAY)]:
        values=np.array([losses[n][j] for n in chosen])
        ax.bar(np.arange(4),values,bottom=bottom,color=color,label=label,width=.55)
        bottom+=values
    ax.set_xticks(np.arange(4),["3.5 К","8.5 К","14 К","25 К"])
    style_axis(ax,ylabel="Вклад в полный Loss")
    ax.legend(ncol=3,fontsize=10,loc="upper left",bbox_to_anchor=(0,1.23))
    ax.ticklabel_format(axis="y",style="sci",scilimits=(0,0))
    fig.tight_layout()
    assets["losses"] = save_asset(fig,"11_actual_loss_contributions")
    return assets


class Deck:
    def __init__(self):
        self.pdf=PdfPages(PDF,metadata={"Title":"Восстановление распределений локальных магнитных полей по ЯМР-спектрам",
            "Subject":"Физически информированная нейросетевая инверсия; теория, алгоритм и результаты v9.11–v9.12",
            "Author":"", "Creator":"NMR_Diplom / presentation/build_presentation.py"})
        self.fig=None
        self.index=[]
        self.layout_warnings=[]

    def slide(self,section,title,subtitle="",source="",note=""):
        if self.fig is not None:
            self.finish()
        self.fig=plt.figure(figsize=(16,9),facecolor=BG,dpi=100)
        self.fig.add_artist(plt.Rectangle((0,.968),1,.032,transform=self.fig.transFigure,color=NAVY,lw=0))
        self.text(.055,.944,section.upper(),size=11.5,color=TEAL,weight="bold")
        title_size=30 if len(title)<56 else 27
        self.text(.055,.895,title,size=title_size,weight="bold")
        if subtitle:
            self.text(.055,.832,subtitle,size=14.5,color=GRAY)
        self.fig.add_artist(plt.Line2D([.055,.945],[.067,.067],transform=self.fig.transFigure,color=LIGHT,lw=1))
        self.text(.055,.047,"ЛОКАЛЬНЫЕ ПОЛЯ • ФИЗИЧЕСКИ ИНФОРМИРОВАННАЯ ИНВЕРСИЯ",size=9.2,color=GRAY)
        self.text(.945,.047,f"{len(self.index)+1:02d}",size=10,color=GRAY,ha="right")
        if source:
            self.text(.055,.103,source,size=10.3,color=GRAY)
        self.index.append({"number":len(self.index)+1,"section":section,"title":title,"subtitle":subtitle,"source":source,"note":note,"text":[]})
        return self

    def text(self,x,y,text,size=20,color=NAVY,weight="normal",ha="left",va="top",**kwargs):
        return self.fig.text(x,y,text,fontsize=size,color=color,fontweight=weight,ha=ha,va=va,**kwargs)

    def wrap(self,text,width,size=19,weight="normal"):
        renderer=self.fig.canvas.get_renderer()
        prop=font_manager.FontProperties(family="DejaVu Sans",size=size,weight=weight)
        max_width=width*self.fig.get_figwidth()*self.fig.dpi
        output=[]
        for line in text.split("\n"):
            current=""
            for word in line.split():
                candidate=f"{current} {word}".strip()
                w=renderer.get_text_width_height_descent(candidate,prop,False)[0]
                if w>max_width and current:
                    output.append(current);current=word
                else: current=candidate
            output.append(current)
        return "\n".join(output)

    def para(self,x,y,width,text,size=19,color=NAVY,weight="normal",gap=.02):
        wrapped=self.wrap(text,width,size,weight)
        self.text(x,y,wrapped,size=size,color=color,weight=weight,linespacing=1.3)
        self.index[-1]["text"].append(text)
        height=len(wrapped.splitlines())*size/72/self.fig.get_figheight()*1.3
        return y-height-gap

    def bullets(self,x,y,width,items,size=19,gap=.025):
        for item in items:
            self.text(x,y,"•",size=size,color=TEAL)
            y=self.para(x+.018,y,width-.018,item,size=size,gap=gap)
        return y

    def eq(self,x,y,formula,size=24,color=NAVY,ha="left"):
        self.index[-1]["text"].append(formula)
        return self.text(x,y,f"${formula}$",size=size,color=color,ha=ha)

    def rect(self,x,y,w,h,face=WHITE,edge=None):
        patch=FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.012,rounding_size=0.012",transform=self.fig.transFigure,
                            fc=face,ec=edge or LIGHT,lw=1)
        self.fig.add_artist(patch)
        return patch

    def box(self,x,y,w,h,title,body="",color=TEAL,size=18):
        self.rect(x,y,w,h)
        self.text(x+.017,y+h-.024,title,size=size+1,color=color,weight="bold")
        if body:
            self.para(x+.017,y+h-.082,w-.034,body,size=size-1,gap=0)

    def arrow(self,x1,y1,x2,y2,color=TEAL,style="-|>",lw=2):
        self.fig.add_artist(FancyArrowPatch((x1,y1),(x2,y2),transform=self.fig.transFigure,
                           arrowstyle=style,mutation_scale=18,lw=lw,color=color))

    def image(self,path,x,y,w,h,viewport=None):
        im=plt.imread(path)
        ax=self.fig.add_axes([x,y,w,h])
        ax.imshow(im)
        if viewport:
            ih,iw=im.shape[:2]
            x0,y0,x1,y1=viewport
            ax.set_xlim(x0*iw,x1*iw);ax.set_ylim(y1*ih,y0*ih)
        ax.set_axis_off()
        return ax

    def callout(self,text,x=.055,y=.155,w=.89,color=TEAL):
        wrapped=self.wrap(text,w-.035,16)
        lines=len(wrapped.splitlines())
        h=.024+lines*.031
        self.rect(x,y,w,h,face="#eaf4f4",edge="#cce2e3")
        self.text(x+.016,y+h-.012,wrapped,size=16,color=color,linespacing=1.15)

    def table(self,headers,rows,x=.055,y=.78,w=.89,col_widths=None,size=15,row_h=.047):
        widths=np.array(col_widths if col_widths is not None else [1]*len(headers),dtype=float)
        widths=widths/widths.sum()*w
        pos=np.r_[x,x+np.cumsum(widths)]
        self.fig.add_artist(plt.Rectangle((x,y-row_h),w,row_h,transform=self.fig.transFigure,fc=NAVY,ec="none"))
        for j,head in enumerate(headers):
            self.text(pos[j]+.009,y-.012,head,size=size,color=WHITE,weight="bold")
        for i,row in enumerate(rows):
            top=y-row_h*(i+1)
            if i%2==0:
                self.fig.add_artist(plt.Rectangle((x,top-row_h),w,row_h,transform=self.fig.transFigure,fc="#ebf0f5",ec="none"))
            for j,value in enumerate(row):
                self.text(pos[j]+.009,top-.011,str(value),size=size,color=NAVY)
        return y-row_h*(len(rows)+1)

    def finish(self):
        self.fig.canvas.draw()
        renderer=self.fig.canvas.get_renderer()
        fw,fh=self.fig.canvas.get_width_height()
        for artist in self.fig.texts:
            bb=artist.get_window_extent(renderer)
            if bb.x0<-.5 or bb.y0<-.5 or bb.x1>fw+.5 or bb.y1>fh+.5:
                self.layout_warnings.append({"slide":len(self.index),"text":artist.get_text(),"bbox":list(bb.bounds)})
        self.pdf.savefig(self.fig,facecolor=self.fig.get_facecolor())
        plt.close(self.fig);self.fig=None

    def close(self):
        self.finish();self.pdf.close()
        (HERE/"layout_check.json").write_text(json.dumps(self.layout_warnings,ensure_ascii=False,indent=2),encoding="utf-8")
        notes=["# Пояснения к презентации", "",f"Подготовлено {DATE}. Основной завершённый результат — v9.11; v9.12 — ограниченный эксперимент.",
               "Новые рисунки — поясняющие расчёты, а не новое обучение. Сохранённые PNG показаны без изменения кривых.",""]
        for page in self.index:
            notes.extend([f"## {page['number']:02d}. {page['title']}","",page["subtitle"],"",*page["text"],"",page["note"],"",f"Источник: {page['source']}",""])
        (HERE/"slide_notes.md").write_text("\n".join(notes),encoding="utf-8")
        return len(self.index)


def draw_network(deck):
    xs=[.11,.30,.50,.70,.89]
    counts=[1,5,5,1,1]
    colors=[GRAY,TEAL,TEAL,BLUE,ORANGE]
    ys=[np.linspace(.46,.68,n) if n>1 else np.array([.57]) for n in counts]
    for k in range(3):
        for y0 in ys[k]:
            for y1 in ys[k+1]:
                deck.fig.add_artist(Line2D([xs[k],xs[k+1]],[y0,y1],transform=deck.fig.transFigure,color="#cad8e4",lw=.7,zorder=1))
    for k,(xx,yy) in enumerate(zip(xs,ys)):
        for v in yy:
            deck.fig.add_artist(Circle((xx,v),.012,transform=deck.fig.transFigure,facecolor=colors[k],edgecolor=WHITE,lw=1.5,zorder=3))
    deck.arrow(.725,.57,.855,.57,color=ORANGE)
    for xx,label in zip(xs,["Поле h","32 · tanh","32 · tanh","softplus","f ≥ 0, ∫f = 1"]):
        deck.text(xx,.405,label,size=17,ha="center",weight="bold")
    deck.text(.40,.735,"1153 обучаемых веса и смещения",size=21,ha="center",color=TEAL,weight="bold")
    deck.text(.825,.685,"taper +\nнормировка",size=15,ha="center",color=ORANGE)


def build_deck(assets,real,synthetic,spectra):
    d=Deck()
    rsrc="[R1] pinn/results_real/report.md • v9.11 • код 137f318309fb"
    ssrc="[S1] pinn/archive/v911_experiment/restart_synthetic/report.md • v9.11"
    esrc="[E1] pinn/archive/v912_experiment/report.md • ограниченный парный контроль"
    # 01
    d.slide("Исследование / алгоритм и результаты","Восстановление распределений",source=f"Состояние проекта на {DATE} • основная модель v9.11; экспериментальная v9.12",
        note="Презентация описывает физическую постановку и реально выполненные вычисления. Она не заявляет установление магнитной структуры по одной восстановленной плотности.")
    d.text(.055,.815,"локальных магнитных полей",size=35,weight="bold")
    d.para(.055,.705,.80,"Физически информированная нейросетевая инверсия ЯМР-спектров",size=25,color=TEAL)
    d.image(assets["forward"],.07,.235,.86,.36)
    d.text(.055,.178,"От регуляризации Тихонова — к непрерывной положительной MLP",size=20)
    # 02
    d.slide("01 / постановка задачи","ЯМР как зонд локальных магнитных полей","⁷Li в LiCuFe₂(VO₄)₃ • фиксированная частота 12 МГц",source="[D1] Diplom.pdf, разделы 2.2 и 3 • [R1] данные test_data/")
    d.image(assets["spectra"],.055,.31,.89,.45)
    d.box(.065,.17,.27,.10,"22 температуры","",size=18)
    d.box(.365,.17,.27,.10,"3.5–25 К","",size=18)
    d.box(.665,.17,.27,.10,"27–71 точка / спектр","",size=18)
    # 03
    d.slide("01 / физическая модель","Из распределения полей — в наблюдаемый спектр",source="[D1] Diplom.pdf, формулы 15–30 • [C1] pinn/kernel.py",
        note="Изотропность ориентаций — предположение модели поликристалла. Общий масштаб ядра поглощён амплитудой A. Используемая формула не является доказательством применимости ко всем механизмам уширения.")
    d.eq(.055,.775,r"\mathbf{B}_{\rm eff}=\mathbf{B}+\mathbf{h},\qquad \nu_0=\frac{\gamma_n}{2\pi}|\mathbf{B}_{\rm eff}|",size=25)
    d.eq(.055,.655,r"\widehat g(B)=A\int_{h_{\min}}^{h_{\max}}K(B,h;B_L+\delta)f_\theta(h)\,dh+c",size=26)
    d.eq(.055,.525,r"K(B,h;B_L)=\frac{B^2+B_L^2-h^2}{h B^2}\,\Theta\!\left(h-|B-B_L|\right)",size=25)
    d.bullets(.065,.395,.87,["B — внешнее поле; h — модуль локального поля; f(h) — искомая плотность.","В расчёте: B_L = 0.72525 Тл, h ∈ [10⁻⁶; 0.2] Тл, A ≥ 0 и c ≥ 0.","Это рабочее ядро для h < B_L; общее геометрическое условие приведено в приложении."],size=18,gap=.016)
    # 04
    d.slide("01 / обратная задача","Почему хорошего RMSE недостаточно","Интегрирование подавляет различия между распределениями",source="Поясняющий расчёт настоящим ядром проекта; это не результат обучения MLP")
    d.image(assets["illposed"],.055,.29,.89,.49)
    d.callout("Сильно разные f могут давать почти одинаковые g. Гладкость — необходимый prior, но не доказательство истинности.")
    # 05
    d.slide("02 / исходный метод","Регуляризация Тихонова: точка сравнения",source="[D1] раздел 3 • [C2] pinn/tikhonov.py • исходный baseline сохранён",
        note="Фактический baseline решает ограниченные НК с квадратной матрицей вторых разностей и свободным фоном. Его GCV использует исходную приближённую trace-формулу. Он не подменяется улучшенным классическим решателем.")
    d.eq(.055,.775,r"\min_{\mathbf{z}\geq0,\,c\in\mathbb{R}}\;\|K\mathbf{z}+c\mathbf{1}-\mathbf{g}\|_2^2+\lambda\|D_2\mathbf{z}\|_2^2",size=27)
    d.box(.065,.44,.40,.19,"Что выбирает метод","Значения распределения на 70 узлах и постоянный фон; λ — по исходному GCV.")
    d.box(.535,.44,.40,.19,"Что меняется в MLP","Непрерывная положительная функция, нормировка, калибровка и контроль интеграла.")
    d.bullets(.065,.365,.86,["Обе схемы решают обратную интегральную задачу и нуждаются в регуляризации.","Сравнение относится ко всему алгоритму, а не к изолированному эффекту архитектуры.","В baseline фон свободный; в MLP фон неотрицательный. Квадратуры также различаются.","GCV для D₂ использует исходную приближённую trace-формулу; baseline не исправлялся."],size=17.5,gap=.016)
    # 06
    d.slide("03 / нейросетевая параметризация","Одна обычная MLP для неизвестной плотности","Архитектура завершённых сравнений v9.11: 1 → 32 → 32 → 1",source="[R1], [S1] • отдельная сеть для каждого спектра; один алгоритм для всех T")
    draw_network(d)
    d.callout("Нет Fourier-признаков, Gaussian / B-сплайн-базиса, второй MLP и ограничения числа максимумов.",y=.19)
    # 07
    d.slide("03 / жёсткие ограничения","Положительность, нулевые края и нормировка",source="[C3] pinn/train.py: density_values • [C4] pinn/model.py",
        note="Единичная масса обеспечивается на текущей интегральной квадратуре. Нормировка непрерывной функции требует численного контроля. Нулевые края задаются алгоритмом и не выведены из эксперимента.")
    d.eq(.055,.775,r"x=\frac{h-h_{\min}}{h_{\max}-h_{\min}},\quad a_\theta(x)=\operatorname{softplus}\!\left(N_\theta(2u(x)-1)\right)+10^{-12}",size=24)
    d.eq(.055,.665,r"f_\theta(h)=\frac{a_\theta(x)\,x(1-x)^2}{\int a_\theta(x(t))x(t)(1-x(t))^2\,dt}",size=27)
    d.image(assets["constraints"],.055,.245,.89,.34)
    d.callout("Положительность и масса встроены жёстко. Нулевые края — выбранное априорное ограничение, а не универсальный закон.")
    # 08
    d.slide("03 / координаты и разрешение","Логарифмическая координата и сохранение массы",source="[C3] continuous_curvature / regularization_grid • s = 0.05",
        note="Это логарифмическая координата, а не логарифм плотности. Сглаживание r(u) отличается от сглаживания f(h), поэтому одинаковые λ в этих координатах не эквивалентны.")
    d.eq(.055,.775,r"u=\frac{\ln(1+x/s)}{\ln(1+1/s)},\quad J=\frac{dx}{du}=\ln(1+1/s)(s+x)",size=24)
    d.eq(.055,.67,r"q(x)=\Delta h\,f(h),\qquad r(u)=q(x(u))J(x(u)),\qquad r\,du=q\,dx",size=23)
    d.image(assets["coordinate"],.055,.245,.89,.36)
    d.callout("Лог-вход повышает относительное разрешение около h = 0. Сглаживается r(u), а не просто f(h).")
    # 09
    d.slide("04 / функция потерь","Физическая невязка и априорные ограничения",source="[C3] train_pinn / evaluate • точные обозначения раскрыты в приложении",
        note="Физика входит в data MSE через AQf+c. Сплайн и оба штрафа кривизны не являются дополнительными физическими уравнениями. λ_tail=0 в основном завершённом сравнении.")
    d.eq(.055,.78,r"L=L_{\rm data}+\lambda_s L_{\rm spline}+\lambda_2 A^2 R_f+\lambda_g A^2R_g+\lambda_t M_2+L_{\rm center}",size=24)
    d.eq(.055,.66,r"L_{\rm data}=\frac{1}{N}\sum_i\left[A(Qf_\theta)_i+c-g_i\right]^2,\qquad R_f=\int_0^1[r_\theta''(u)]^2du",size=24)
    d.table(["Слагаемое","Назначение"],[
        ["L_data, вес 1","Согласование физического прогноза с исходными измерениями"],
        ["λs L_spline","Согласование того же прогноза с интерполирующей кривой"],
        ["λ₂ A² Rf","Гладкость неизвестной плотности в выбранной координате"],
        ["λg A² Rg","Гладкость наблюдаемого спектра; λg = 0.01"],
        ["λt M₂; L_center","M₂ = ∫x²q dx (λt=0); prior центра wδ(δ/sδ)²"]],
        y=.545,col_widths=[1,3],size=15,row_h=.052)
    d.callout("Отдельного PDE-Loss нет: интегральная физическая связь встроена непосредственно в прогноз.",y=.15)
    # 10
    d.slide("04 / проекция дополнительных параметров","Масштаб и фон не нужно учить второй сетью",source="[C3] positive_affine_projection • производные проходят через выбранную ветвь",
        note="Для фиксированной f выпуклая квадратичная задача по A,c решается перебором внутренней точки и граничных случаев. Ridge включает штрафы, умноженные на A². Поправка δ в отдельном fit фиксирована, её предлагает внешний калибратор.")
    d.eq(.055,.775,r"(A,c)=\underset{A,c\geq0}{\arg\min}\left\{\sum_iw_i(As_i+c-y_i)^2+\eta A^2\right\},\qquad s=Qf_\theta",size=25)
    d.box(.065,.45,.40,.19,"Внутри каждого шага","Сеть задаёт форму f. Затем точно решается малая задача по A и c.")
    d.box(.535,.45,.40,.19,"Учитываются все веса","Исходные точки, spline-точки и A²-регуляризация входят в одну проекцию.")
    d.bullets(.065,.375,.86,["Неотрицательность прогноза получается из f ≥ 0, Q ≥ 0, A ≥ 0 и c ≥ 0.","Центр: B_L + δ, |δ| ≤ 0.003 Тл; априорный масштаб 0.0015 Тл.","Сдвиг проверяется на разрешённом наборе данных, без температурных правил."],size=18,gap=.018)
    # 11
    d.slide("05 / использование данных","PCHIP: плотная кривая без новых измерений","Сплайн интерполирует наблюдаемый g(B), а не параметризует неизвестный f(h)",source="[C5] pinn/data.py: prepare_spline_spectrum • полный exact-refit начиная с v9.10")
    d.image(assets["spline"],.055,.285,.89,.50)
    d.callout("Полное восстановление использует ВСЕ исходные узлы. Для held-out проверки строится отдельный сплайн без TEST.")
    # 12
    d.slide("05 / проверка качества","Полная инверсия и TEST — два разных refit",source="[C3] split_spectrum / fit_with_validation • [R1] протокол сравнения",
        note="На каждой пятёрке исходных индексов выбирается по одной VAL и TEST точке; остаток идёт в TRAIN. Ближайшая к центру не-TEST точка резервируется в TRAIN без изменения TEST-маски. Все исходные точки входят в full refit.")
    d.box(.33,.66,.34,.105,"Исходные измерения","",size=20)
    d.arrow(.46,.65,.28,.57);d.arrow(.54,.65,.73,.57)
    d.box(.065,.37,.40,.19,"Ветка оценки качества","TRAIN ≈ 60% → внутренняя CV; VALIDATION ≈ 20% → выбор; TEST ≈ 20% скрыт.")
    d.box(.535,.37,.40,.19,"Ветка итоговой инверсии","После выбора — новый fit по ВСЕМ исходным точкам и полный PCHIP.")
    d.arrow(.265,.36,.265,.305);d.arrow(.735,.36,.735,.305)
    d.box(.065,.185,.40,.11,"TRAIN + VAL → Test RMSE","",color=BLUE,size=19)
    d.box(.535,.185,.40,.11,"ВСЕ точки → f и Fit RMSE","",color=ORANGE,size=19)
    # 13
    d.slide("06 / обучение","Пошаговый вычислительный алгоритм",source="[C3] stable selection / current-mask refit • подробности в приложении")
    steps=[("1","Подготовка","Координаты B, интенсивности, маски; оценка шума на разрешённых данных."),
           ("2","Выбор настроек","Внутренняя CV; исходная VALIDATION; одинаковый бюджет финалистов."),
           ("3","Инициализация","Неотрицательный inverse-teacher → предобучение одной MLP."),
           ("4","Оптимизация","Adam → L-BFGS; strong→weak путь и сравнение со свежим стартом."),
           ("5","Численный контроль","Замороженная сеть → уточнение интеграла → при необходимости новый refit.")]
    for i,(number,title,body) in enumerate(steps):
        y=.685-i*.111
        d.rect(.065,y,.058,.064,face=TEAL,edge=TEAL)
        d.text(.094,y+.052,number,size=21,color=WHITE,ha="center",weight="bold")
        d.text(.145,y+.060,title,size=19,weight="bold")
        d.para(.385,y+.060,.54,body,size=17,gap=0)
    d.callout("Один алгоритм для всех температур. Разные λ допустимы, если выбраны одним общим правилом.",y=.145)
    # 14
    d.slide("06 / выбор регуляризации","Не лучший TRAIN-fit, а гладкость в допустимой ошибке",source="[C3] discrepancy_selection / resolved_path_selection • правило эвристическое")
    d.bullets(.065,.775,.86,["Сначала исключаются явно недообученные варианты по TRAIN-ошибке, шуму и model-error.","Затем сохраняются кандидаты с сопоставимым качеством CV / VALIDATION.","Среди допустимых решений выбирается меньшая кривизна, а не заданное число пиков.","При уточнении интеграла λ проверяется заново по общей лестнице 10⁻¹²…10⁻³.","Разные λ не сравниваются по полным Loss с разными штрафными коэффициентами."],size=20,gap=.030)
    d.callout("Важен не сам маленький λ, а фактический штраф, масштаб A и координата регуляризации.",y=.155)
    # 15
    d.slide("07 / отладка и путь к v9.11","14 К: ошибка была не только в регуляризации","Одна и та же замороженная сеть даёт разную подгонку при уточнении интеграла",source="[Q1] pinn/archive/v911_debug14/report.md • отдельный диагностический опыт, не новый TEST")
    d.image(assets["quadrature"],.055,.285,.89,.48)
    d.callout("Cell точно интегрирует линейный интерполянт узлов, но не непрерывную MLP. На узком пике 70 узлов бывает мало.")
    # 16
    d.slide("07 / отладка и путь к v9.11","v9.11: согласовать сеть, интеграл и регуляризацию",source="[Q1], [R1] • общее исправление без условий по температуре",
        note="Уточнение интегральной сетки не увеличивает число обучаемых параметров MLP. При смене дискретизации диапазон полезных λ может меняться в обе стороны. В последующем аудите найден крайний сценарий обработки флага сходимости; это ограничение реализации, а не доказанный сбой на реальной температуре.")
    d.box(.065,.54,.26,.20,"Проверить","Заморозить f, A, c и нормировку; пересчитать тот же интеграл на вложенных сетках.",size=18)
    d.box(.37,.54,.26,.20,"Пересчитать","При заметном различии — не менее 8 подъячеек: 70 → 553; заново пройти λ-лестницу.",size=18)
    d.box(.675,.54,.26,.20,"Сохранить точность","Выбрать гладкое f в data-error допуске; при застревании пути проверить fresh-start.",size=18)
    d.arrow(.332,.64,.358,.64);d.arrow(.637,.64,.663,.64)
    d.eq(.065,.405,r"\mathrm{MSE}_{\rm data}\leq\max\!\left(\mathrm{MSE}_{\rm best,fine},\mathrm{MSE}_{\rm previous}\right)+\sigma^2+\epsilon_{\rm model}^2",size=22)
    d.bullets(.065,.30,.86,["Никаких ручных λ для 14 К или другой температуры.","Нет ограничения числа максимумов и фильтрации уже нарисованного профиля."],size=18,gap=.025)
    # 17
    d.slide("08 / эволюция алгоритма","От Fourier-признаков к одной обычной MLP",source="[V1] pinn/VERSIONS.md • номера обозначают этапы, не обязательно Git-теги")
    d.table(["Версии","Что изменилось","Главный вывод"],[
        ["v1","Fourier-MLP","Высокие частоты допускали осцилляции"],
        ["v2 / v2.1","Положительные B-сплайны для f","Подход отклонён; это не нынешний PCHIP"],
        ["v3–v4","Обычная MLP; эксперименты с prior","Штраф первой производной удалён"],
        ["v5","Положительность, масса, нулевые края","Свободная форма без числа компонент"],
        ["v6","Две MLP и отдельный integral L_phys","Новая связь усложнила оптимизацию"],
        ["v7 / v7.1","Снова одна MLP; spline; log-вход","Физический прогноз задан напрямую"]],
        col_widths=[.9,2,2.2],size=15.5,row_h=.075)
    d.callout("Обратная задача была с v1. В v7 мягкое согласование двух сетей заменено жёстким интегральным прогнозом.",y=.15)
    # 18
    d.slide("08 / эволюция алгоритма","Главные изменения v8–v9.12",source="[V1] • отклонённые эксперименты сохранены в pinn/archive/")
    d.table(["Версии","Направление","Итог"],[
        ["v8–v9.2","CV, калибровка, autodiff-кривизна","Единый алгоритм; температурные ветви удалены"],
        ["v9.3–v9.4","Локальные веса / exp / слабые λ","Риски регрессий и ложных пиков"],
        ["v9.5–v9.7","Переработка отбора и равного бюджета","Стабильность не заменяет точность fit"],
        ["v9.8","Ограничение числа максимумов","Отклонено; в текущей модели отсутствует"],
        ["v9.9–v9.10","Log-mass; prior g; полный PCHIP","Улучшен refit; остаётся ошибка интеграла"],
        ["v9.11","Resolved-refit + fresh-rescue","Принятая основная численная модель"],
        ["v9.12","Градиенты; anneal; seed/noise fits","Эксперимент, не доказанная замена v9.11"]],
        col_widths=[1,2,2.4],size=14.5,row_h=.070)
    # 19
    d.slide("09 / реальные спектры","Результат v9.11: ниже Test RMSE в 19/22 случаях",source=rsrc)
    for x,value,label,color in [(.065,"0.03608","Тихонов: средний Test RMSE",ORANGE),(.37,"0.01523","v9.11: средний Test RMSE",TEAL),(.675,"−57.8%","Снижение среднего RMSE",TEAL)]:
        d.rect(x,.645,.26,.13)
        d.text(x+.015,.753,value,size=27,color=color,weight="bold")
        d.text(x+.015,.685,label,size=12.2,color=GRAY)
    d.image(assets["real_scores"],.055,.22,.89,.405)
    d.para(.065,.192,.86,"Исключения: 4.5, 5.5 и 7.5 К. Среднее — по температурам, не по всем отдельным точкам.",size=15,gap=0)
    # 20
    d.slide("09 / реальные спектры","Свободная форма сохраняет узкие и широкие компоненты",subtitle="Фрагменты исходных PNG v9.11; кривые не пересчитывались",source="[R1] 3.50K.png, 8.50K.png, 14.00K.png, 25.00K.png • истинное f неизвестно")
    for (x,y,temp) in [(.05,.47,3.5),(.515,.47,8.5),(.05,.15,14.),(.515,.15,25.)]:
        d.image(ROOT/f"pinn/results_real/{temp:.2f}K.png",x,y,.435,.31,viewport=(.012,.075,.501,.515))
        d.text(x+.015,y+.315,f"{temp:g} К",size=17,weight="bold",color=TEAL)
    # 21
    d.slide("09 / реальные спектры","14 К после общего численного исправления","Один алгоритм, один физический оператор; без специального режима для 14 К",source=rsrc)
    d.image(ROOT/"pinn/results_real/14.00K.png",.045,.315,.455,.46,viewport=(.012,.075,.501,.515))
    d.image(ROOT/"pinn/results_real/14.00K.png",.51,.315,.455,.46,viewport=(.505,.075,.997,.515))
    d.box(.065,.17,.40,.11,"Test: 0.02549 → 0.00735","",size=20)
    d.box(.535,.17,.40,.11,"Full Fit: 0.01076 → 0.00260","",size=20)
    # 22
    d.slide("10 / синтетическая проверка","Спектральный RMSE и ошибка f дают разные выводы",subtitle="9 профилей; аддитивный шум σ = 0.005; *дельта — узкий конечный пик",source=ssrc)
    d.image(assets["synthetic_scores"],.055,.275,.89,.50)
    d.callout("Победы v9.11: Test RMSE — 5/9, относительная L₂-ошибка f — 4/9. Универсальное превосходство не получено.")
    # 23
    d.slide("10 / синтетическая проверка","Известная истина позволяет проверять форму",subtitle="Чёрный — истина; оранжевый — Тихонов; синий — full MLP; фиолетовый — held MLP",source=ssrc)
    for x,y,name,label in [(.05,.47,"gaussian","Гаусс"),(.515,.47,"double_gaussian","Два гауссовых пика"),(.05,.15,"triple_gaussian","Три компоненты"),(.515,.15,"narrow_broad","Узкая + широкая компоненты")]:
        d.image(SYN.parent/f"{name}.png",x,y,.435,.31,viewport=(.012,.075,.501,.515))
        d.text(x+.015,y+.315,label,size=16,weight="bold",color=TEAL)
    # 24
    d.slide("10 / синтетическая проверка","Дельта-подобный пик: устойчивость ≠ правильность",source="[S1] delta.png • [E1] диагностика повторов v9.12",
        note="В v9.11 delta имеет rel.L2=0.5478. В ограниченном v9.12 опыте rel.L2 около0.535; W1 к baseline около2.5e-5…4e-5T, к истине около0.00126T. Эти числа относятся к разным протоколам и не объединяются в один результат.")
    d.image(SYN.parent/"delta.png",.045,.335,.47,.44,viewport=(.012,.075,.501,.515))
    d.bullets(.55,.765,.38,["v9.11: Test RMSE 0.00627, но относительная L₂-ошибка f = 0.5478.","В v9.12 повторы близки друг к другу, но сохраняется ошибка относительно истины.","Нужны W₁, положение, ширина и массы компонент — не только RMSE(g)."],size=18,gap=.025)
    d.callout("Один и тот же систематический сдвиг может воспроизводиться во всех seed. Узкая полоса ансамбля не доказывает точность.")
    # 25
    d.slide("11 / эксперимент v9.12","Диагностика градиентов и повторяемости",source=esrc)
    d.eq(.055,.775,r"G_i=\|\nabla_\theta(\lambda_iL_i)\|_2,\qquad \cos\alpha_i=\frac{\langle\nabla L_{\rm data},\nabla(\lambda_iL_i)\rangle}{\|\nabla L_{\rm data}\|_2\,G_i}",size=23)
    d.box(.065,.405,.40,.22,"Что измеряется","Значения Loss, нормы градиентов и конфликт направлений. Производные включают зависимость A,c от θ.",size=19)
    d.box(.535,.405,.40,.22,"Что повторяется","По 3 fresh seed и 3 добавочных шумовых fit для full и held при фиксированных λ / центре / сетке.",size=19)
    d.para(.065,.335,.86,"3.5 К / full: G_data ≈ 1.285·10⁻⁴, G_curvature ≈ 1.177·10⁻⁴, cos α ≈ −0.950.",size=19)
    d.callout("Это условная чувствительность. Min/max-полосы не являются калиброванными доверительными интервалами.")
    # 26
    d.slide("11 / эксперимент v9.12","Балансировка: пока без общего выигрыша",subtitle="В первой половине Adam множители prior-весов ∈ [0.5; 2], затем все возвращаются к 1",source=esrc)
    d.image(assets["anneal"],.055,.285,.89,.48)
    d.callout("На 3 реальных температурах заметного общего улучшения нет. Полный новый прогон 22 + 9 для v9.12 не выполнялся.")
    # 27
    d.slide("12 / границы выводов","Что результат доказывает — и чего не доказывает",source="[R1], [S1], [E1] • последующий аудит реализации; источники в README презентации")
    d.box(.065,.425,.40,.30,"Подтверждено","Положительное нормированное решение; общий алгоритм по T; улучшение Test RMSE на большинстве реальных спектров; исправление конкретной численной несогласованности.",size=18)
    d.box(.535,.425,.40,.30,"Не подтверждено","Истинность реального f; превосходство на всех профилях; фазовая принадлежность каждого пика; полноценная статистическая неопределённость.",size=18)
    d.bullets(.065,.345,.86,["Данные многократно использовались при разработке: это development benchmark, не новый blind test.","Численная модель и baseline различаются калибровкой, ограничениями и интегрированием.","Следующий аудит: независимый генератор, строгая обработка несходимости, разделение selection-cache."],size=17,gap=.025)
    # 28
    d.slide("12 / итог и дальнейшие шаги","Итог: алгоритм готов к физической проверке",source="Реализовано: [R1], [S1], [E1] • направления ниже ещё не реализованы")
    d.bullets(.065,.78,.86,["Построена непрерывная положительная нейросетевая инверсия с явным интегральным оператором.","Согласованы предобработка, отдельная TEST-проверка, полный refit и контроль квадратуры.","На реальных данных v9.11: средний Test RMSE ниже на 57.8%; улучшение на 19 из 22 температур."],size=20,gap=.030)
    d.text(.065,.44,"Ближайшие исследовательские эксперименты",size=22,color=TEAL,weight="bold")
    d.bullets(.065,.375,.86,["Восстановить f отдельно по двум крыльям и проверить взаимный прогноз.","Добавить калиброванную функцию уширения и температурные характеристики f.","Отдельно проверить общую f(h,T) на полностью скрытых температурах; не подменять этим текущую модель."],size=18,gap=.025)
    # 29
    d.slide("Приложение A / параметры завершённых запусков","Численные настройки и происхождение результатов",source="[R1], [S1] — именно настройки сохранённых запусков, не любые будущие API-defaults")
    d.table(["Параметр","Завершённый протокол v9.11"],[
        ["Архитектура / вход","1 → 32 → 32 → 1; tanh / softplus; log, s=0.05"],
        ["Обучаемые параметры","1153; отдельная MLP на каждый спектр"],
        ["Локальное поле","[10⁻⁶; 0.2] Тл; начальная сетка 70 узлов"],
        ["Физическое интегрирование","real: cell; synthetic: trapezoid; resolved-refit при необходимости"],
        ["Кривизна","autodiff; log_mass / L₂; 560 Gauss–Legendre точек"],
        ["Лестница λ₂","10⁻¹², 10⁻¹⁰, 10⁻⁹, …, 10⁻³"],
        ["Spline / prior g / хвост","λs ∈ {0, .01, .1}; exact-refit λs≥.01; λg=.01; λtail=0"],
        ["Adam / L-BFGS","real: 1200 / 120; synthetic: 2500 / 250; lr=.001"],
        ["Предобучение","inverse-teacher: 200 Adam / 40 L-BFGS; при необходимости cap1000"],
        ["Вычисления / seed","CPU / float64; base seed2026 + постоянный offset спектра"]],
        col_widths=[1.25,3.4],size=14.5,row_h=.056)
    # 30
    d.slide("Приложение B / вывод ядра","Геометрия резонанса и область применимости",source="[D1] Diplom.pdf, раздел 2.2 и формула 30 • общий масштаб включён в A",
        note="Знак угла определяется выбором направления; здесь α — угол между B и h. При h<BL геометрическая верхняя граница h≤B+BL в нашем диапазоне выполняется автоматически, числитель положителен. Не повторяется ошибочное утверждение об обязательной корневой расходимости самой I(B) на обоих краях.")
    d.eq(.055,.78,r"B_L^2=B^2+h^2+2Bh\cos\alpha,\qquad \cos\alpha=\frac{B_L^2-B^2-h^2}{2Bh}",size=24)
    d.eq(.055,.655,r"I(B\mid h)\propto\left|\frac{d\cos\alpha}{dB}\right|=\frac{|B^2+B_L^2-h^2|}{2hB^2}",size=26)
    d.eq(.055,.525,r"|B-h|\leq B_L\leq B+h\quad\Longleftrightarrow\quad |B-B_L|\leq h\leq B+B_L",size=24)
    d.bullets(.065,.39,.86,["Изотропное распределение ориентаций: плотность по cos α постоянна.","В рабочем диапазоне h≤0.2 Тл < B_L модуль числителя можно опустить; масштаб поглощает A.","При h>B_L нужны обе геометрические границы и проверка ветвей. Смена знака Θ сама по себе недостаточна."],size=18,gap=.020)
    # 31
    d.slide("Приложение C / дискретизация","Ячеечное интегрирование физического ядра",source="[C1] build_cell_integrated_matrix • точность функции всё равно зависит от сетки")
    d.eq(.055,.78,r"f(h)\approx\sum_j f(h_j)\varphi_j(h),\qquad Q_{ij}=\int K(B_i,h)\varphi_j(h)\,dh",size=24)
    d.eq(.055,.65,r"K=\frac{a_i}{h}-b_i h,\quad a_i=1+\frac{B_L^2}{B_i^2},\quad b_i=\frac{1}{B_i^2},\quad \ell=\max(u,|B_i-B_L|)",size=22)
    d.eq(.055,.525,r"Q_{i,j}^{\rm cell}=\int_{\ell}^{v}\left(\frac{a_i}{h}-b_i h\right)\frac{v-h}{v-u}\,dh",size=25)
    d.bullets(.065,.395,.86,["Ячейка [u,v] разрезается точно на пороге Хевисайда; первообразная содержит логарифмы и полиномы.","Матрица Q уже содержит интегральные веса: повторно умножать её на Δh нельзя.","Точно интегрируется кусочно-линейный интерполянт f(h_j), а не произвольная непрерывная MLP."],size=18,gap=.023)
    # 32
    d.slide("Приложение D / регуляризация","Непрерывная кривизна и правило цепочки",source="[C3] continuous_curvature • 560 детерминированных узлов Gauss–Legendre")
    d.eq(.055,.78,r"R_f=\int_0^1\left[\frac{d^2}{du^2}\left(q(x(u))\,J(x(u))\right)\right]^2du",size=27)
    d.eq(.055,.65,r"L=\ln(1+1/s),\quad J=L(s+x),\qquad \frac{d^2r}{du^2}=J^3q_{xx}+3LJ^2q_x+L^2Jq",size=23)
    d.eq(.055,.535,r"R_g=\frac{1}{M}\|CQf\|_2^2,\quad C\mathbf{1}=C\mathbf{B}=0,\qquad L_{\rm spline}=\sum_kv_k[\widehat g(B_k)-S(B_k)]^2",size=22)
    d.bullets(.065,.40,.86,["Autodiff учитывает MLP, taper и якобиан. Нормировка зависит от весов, но не от collocation-координаты.","Первая производная — промежуточный шаг autodiff; отдельного штрафа её величины нет.","Множитель A² согласует штраф с масштабом интенсивности. Spline-веса нормированы: Σv = 1."],size=17,gap=.024)
    # 33
    d.slide("Приложение E / variable projection","Аналитическое исключение масштаба и фона",source="[C3] positive_affine_projection • веса ниже нормированы: Σw = 1")
    d.eq(.055,.78,r"\overline{s}=\sum_iw_is_i,\quad\overline{y}=\sum_iw_iy_i,\quad V_s=\sum_iw_i(s_i-\overline{s})^2",size=24)
    d.eq(.055,.655,r"A_* = \frac{\sum_i w_i(s_i-\overline{s})(y_i-\overline{y})}{V_s+\eta},\qquad c_* = \overline{y}-A_*\overline{s}",size=26)
    d.table(["Кандидат","Решение / проверка"],[
        ["Внутренняя точка","Допустимая стационарная точка квадратичного функционала"],
        ["Граница c = 0","A = max(0, Σw s y / (Σw s² + η))"],
        ["Граница A = 0","c = max(0, Σw y)"],
        ["Выбор","Минимум одного и того же полного квадратичного функционала"]],
        y=.51,col_widths=[1,3.5],size=15,row_h=.056)
    d.callout("Это кусочно-дифференцируемая точная проекция для фиксированной формы f, а не отдельное обучение A и c.")
    # 34
    d.slide("Приложение F / отбор кандидатов","Discrepancy: допустимая ошибка и гладкость",source="[C3] discrepancy_selection / resolved_path_selection • τ=3; εmodel=.002 от TRAIN-пика")
    d.eq(.055,.78,r"E_{\rm train}\leq\tau^2\max\!\left(\min E_{\rm train},\sigma_{\rm train}^2\right)+\epsilon_{\rm model}^2",size=25)
    d.eq(.055,.655,r"E_{\rm CV}\leq\max\!\left(E_{\rm best}+\min(SE_{\rm best},E_{\rm best}),\sigma_{\rm train}^2\right)+\epsilon_{\rm model}^2",size=22)
    d.eq(.055,.53,r"\widehat\lambda=\underset{\lambda\;\in\;\mathrm{eligible}}{\arg\min}\;R_f(f_\lambda)",size=26)
    d.bullets(.065,.395,.86,["Это правило подбора, а не доверительный интервал и не новый физический закон.","Для fine-refit используется отдельный текущий data-MSE допуск с прежним уровнем подгонки.","TEST-интенсивности не входят в выбор. Selection-cache должен отдельно хранить настройки подбора и full-refit."],size=18,gap=.024)
    # 35
    d.slide("Приложение G / метрики","Качество спектра, плотности и физических характеристик",source="[C3] density_wasserstein • [C6] distribution_features • [S1] известная истина только на синтетике")
    d.eq(.055,.78,r"\mathrm{RMSE}_{\rm test}=\sqrt{\frac{1}{N_{\rm test}}\sum_{i\in\rm TEST}(\widehat g_i-g_i)^2}",size=25)
    d.eq(.055,.66,r"e_f=\sqrt{\frac{\int(\widehat f-f)^2dh}{\int f^2dh}},\qquad W_1=\int|F_{\widehat f}(h)-F_f(h)|\,dh",size=25)
    d.eq(.055,.535,r"\mu=\int hf(h)dh,\qquad \sigma_h^2=\int(h-\mu)^2f(h)dh",size=26)
    d.bullets(.065,.405,.86,["Для реальных данных: μ, σh, квантили, положение / ширина пика, масса хвоста и чувствительность.","Большая кривизна бывает у правильного узкого пика; малая кривизна — у неправильного размытого.","Для настоящей δ-функции L₂-ошибка плотности неприменима; текущая delta — конечный пик."],size=18,gap=.023)
    # 36
    d.slide("Приложение H / все реальные температуры","Test RMSE: полный завершённый набор v9.11",source=rsrc)
    for block,x in [(real[:11],.055),(real[11:],.515)]:
        rows=[]
        for t,_,_,tik,nn in block:
            rows.append([f"{t:.2f}",f"{tik:.5f}",f"{nn:.5f}","лучше" if nn<tik else "хуже"])
        d.table(["T, К","Тихонов","MLP","Итог"],rows,x=x,y=.79,w=.43,
                col_widths=[.7,1,1,.8],size=14.5,row_h=.048)
    # 37
    d.slide("Приложение I / источники","Физическая постановка и методические ориентиры",source="Ссылки проверены при подготовке. Работы с другими ядрами не являются прямой валидацией нашего метода.")
    refs=[
        ("[D1] Исходная работа: Diplom.pdf","Поликристаллическое ядро, постановка Фредгольма, Тихонов; разделы 2.2–3.",None),
        ("Raissi, Perdikaris, Karniadakis — PINNs","Физические ограничения в обучении; J. Comput. Phys. 378, 686–707 (2019).","https://doi.org/10.1016/j.jcp.2018.10.045"),
        ("Wang, Teng, Perdikaris — градиентные патологии","Мотивация диагностики составного Loss; arXiv:2001.04536.","https://arxiv.org/abs/2001.04536"),
        ("Lakshminarayanan et al. — Deep Ensembles","Мотивация независимых решений; NeurIPS 2017. Наш ансамбль — условная чувствительность.","https://arxiv.org/abs/1612.01474"),
        ("Borgia, Brown, Fantazzini — UPEN","Узкие и широкие компоненты при инверсии; J. Magn. Reson. 132, 65–77 (1998).","https://pubmed.ncbi.nlm.nih.gov/9615412/"),
        ("Chen et al. — LiCuFe₂(VO₄)₃","Магнитные переходы и промежуточная мультиферроидная фаза; Inorg. Chem. 61 (2022).","https://arxiv.org/abs/2112.14915"),
    ]
    for i,(title,body,url) in enumerate(refs):
        y=.79-i*.099
        d.text(.065,y,title,size=17,weight="bold",url=url)
        d.para(.065,y-.038,.86,body,size=14.8,gap=0)
    # 38
    d.slide("Приложение J / воспроизводимость","Что относится к какому результату",source=f"Дата сборки: {DATE} • presentation/build_presentation.py • README.md и slide_notes.md")
    d.table(["Материал","Проверяемый источник"],[
        ["Реальные 22/22; v9.11","pinn/results_real/report.md • 137f318309fb"],
        ["Синтетика 9/9; v9.11","archive/v911_experiment/restart_synthetic/report.md"],
        ["Диагностика 14 К","archive/v911_debug14/report.md; не отдельный финальный TEST"],
        ["Эксперимент v9.12","archive/v912_experiment/report.md; 3 температуры + 2 профиля"],
        ["Новые поясняющие рисунки","Построены скриптом презентации; не новое обучение"],
        ["Перестроение PDF",".venv\\Scripts\\python.exe presentation\\build_presentation.py"]],
        y=.78,col_widths=[1.35,3],size=14.5,row_h=.063)
    d.bullets(.065,.295,.86,["Старые модели, исходные измерения и папки results не перезаписывались.","Обычный pinn/results/report.md относится к v9.10; в этой презентации используется архивная синтетика v9.11.","Результат не доказывает физическую структуру фаз и не является новым независимым blind test."],size=17,gap=.020)
    return d.close()


def main():
    HERE.mkdir(exist_ok=True)
    (HERE/"figures").mkdir(exist_ok=True)
    real,synthetic,loss=evidence()
    spectra={s.temperature:s for s in load_all_field_sweeps(ROOT/"test_data")}
    assets=make_assets(real,synthetic,loss,spectra)
    count=build_deck(assets,real,synthetic,spectra)
    sources=[REAL,SYN,EXP,ROOT/"Diplom.pdf",ROOT/"pinn/VERSIONS.md",ROOT/"pinn/archive/v911_debug14/report.md"]
    manifest={"date":DATE,"slides":count,"baseline_version":"9.11","baseline_source_hash":"137f318309fb",
              "real_cases":22,"synthetic_cases":9,"real_test_wins":19,
              "means_from_rounded_report_rows":{"real_tikhonov_test":float(real[:,3].mean()),"real_mlp_test":float(real[:,4].mean())},
              "model_retrained":False,"sources":{str(p.relative_to(ROOT)).replace("\\","/"):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}}
    (HERE/"sources.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    print(f"Built {count} slides: {PDF}")
    print(f"PDF: {PDF.stat().st_size/1024/1024:.2f} MiB; figures: {len(assets)}")


if __name__=="__main__":
    main()
