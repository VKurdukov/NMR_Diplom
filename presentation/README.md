# Восстановление распределений локальных магнитных полей

PDF-презентация на русском языке, формат 16:9. Подготовлена 21.10.2026.
Основная часть — слайды 1–28; подробное математическое приложение — 29–38.

## Готовые материалы

- `NMR_Physics_Informed_Reconstruction.pdf` — презентация.
- `slide_notes.md` — формулы, пояснения и ограничения по каждому слайду.
- `figures/` — новые поясняющие графики, созданные скриптом.
- `preview/` — контактные листы и растровые проверки фактических страниц PDF.
- `sources.json` — источники, SHA256 и сводка использованных результатов.
- `validation.json`, `layout_check.json` — техническая проверка PDF и границ текста.
- `build_presentation.py` — воспроизводимая сборка, без запуска обучения.

## Что именно представлено

Основная завершённая модель — **v9.11**, исходный код запуска `137f318309fb`.
Реальные результаты: `pinn/results_real/report.md`, завершено 22/22, без selection-cache.
Синтетика: `pinn/archive/v911_experiment/restart_synthetic/report.md`, завершено 9/9.
Обычный `pinn/results/report.md` относится к v9.10 и не используется как v9.11.

**v9.12 показана отдельно как эксперимент**, а не как доказанно улучшенная основная
модель. Парный контроль: 3.5/14/25 К и Gaussian/delta, бюджет 400 Adam / 40 L-BFGS;
источник — `pinn/archive/v912_experiment/report.md`. Полного нового прогона 22+9 нет.

Численные настройки на слайдах соответствуют сохранённым отчётам, а не любым
последующим изменениям низкоуровневых defaults в `pinn/config.py`.
Средние показатели пересчитаны из округлённых строк исходных таблиц.

Поясняющие графики про прямое преобразование, неустойчивость, taper и log-координату
не являются новыми результатами обучения. График расписания anneal — явная схема,
не зарегистрированная траектория множителей. Кривые replay14К взяты из численного
протокола `pinn/archive/v911_debug14/report.md`; они относятся к full-data диагностике,
не к новому Test RMSE. Фрагменты ранее сохранённых PNG используются как viewport
без изменения исходных кривых и без перезаписи файлов.

Ограничения: реальное f неизвестно; PCHIP не создаёт независимые измерения;
development benchmark не равен blind test; min/max ансамбля не доверительный
интервал; улучшение всего pipeline не изолирует преимущество архитектуры.
Отрицательные шумовые исходные точки не исключаются из полного PCHIP.
Нулевые края — prior; дополнительная свёртка основного PINN не включена.
Будущие исследования (два крыла, уширение, f(h,T)) не представлены как реализованные.

## Пересобрать обычным Python

Из корня проекта:

```powershell
.\.venv\Scripts\python.exe presentation\build_presentation.py
```

Нужны уже имеющиеся в окружении модели NumPy, SciPy, Matplotlib и Pillow.
Скрипт читает код/данные/готовые отчёты, создаёт только материалы в `presentation/`.
Модели не переобучает; `results/` и `results_real/` не меняет.

Для независимого чтения и рендеринга готового PDF нужен **опциональный PyMuPDF**.
Во время подготовки он устанавливался во временную папку, а не в `.venv`.
Если PyMuPDF доступен в выбранном Python:

```powershell
python presentation\build_presentation.py --verify-only
```

Также можно передать `--pdf-tools ПУТЬ_К_ПАПКЕ_С_PYMUPDF`.
Проверка рендерит все страницы реального PDF, проверяет извлечение кириллицы,
число страниц, ключевые результаты и отсутствие текста за границами страницы.
Визуальная проверка контактных листов дополняет, но не заменяет эти проверки.

## Научные источники

1. `Diplom.pdf`, разделы 2.2–3: физическое ядро и исходная регуляризованная задача.
2. Raissi et al., *Physics-informed neural networks*, JCP 378 (2019):
   https://doi.org/10.1016/j.jcp.2018.10.045
3. Wang et al., *Understanding and mitigating gradient pathologies…*:
   https://arxiv.org/abs/2001.04536
4. Lakshminarayanan et al., *Simple and Scalable Predictive Uncertainty Estimation…*:
   https://arxiv.org/abs/1612.01474
5. Borgia et al., *Uniform-penalty inversion of multiexponential decay data*:
   https://pubmed.ncbi.nlm.nih.gov/9615412/
6. Chen et al., *Direct evidence for intermediate multiferroic phase in LiCuFe₂(VO₄)₃*:
   https://arxiv.org/abs/2112.14915

Работы с другими физическими ядрами используются как методические ориентиры,
не как прямое доказательство точности нашей модели. Формула рабочего ядра в коде
показана с её областью применимости; общий геометрический носитель — в приложении.

## Обозначения локальных источников на слайдах

Все пути ниже относительно корня проекта; пути `archive/...` на слайдах —
относительно `pinn/`.

| Метка | Источник |
|---|---|
| D1 | `Diplom.pdf` |
| R1 | `pinn/results_real/report.md` и PNG того же запуска |
| S1 | `pinn/archive/v911_experiment/restart_synthetic/report.md` и PNG |
| E1 | `pinn/archive/v912_experiment/report.md` |
| Q1 | `pinn/archive/v911_debug14/report.md` |
| V1 | `pinn/VERSIONS.md` |
| C1 | `pinn/kernel.py` |
| C2 | `pinn/tikhonov.py` |
| C3 | `pinn/train.py` |
| C4 | `pinn/model.py` |
| C5 | `pinn/data.py` |
| C6 | `pinn/run_benchmark.py` |
