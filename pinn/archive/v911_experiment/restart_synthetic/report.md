# PINN vs Тихонов: симуляционные спектры

Версия: **9.11**; SHA256 кода при запуске: 137f318309fb.

Начало: 2026-10-18T22:18:27+03:00; обновлено: 2026-10-18T22:36:26+03:00 (UTC+03:00, Москва).
Статус: **завершён**. Готово 9/9.
Текущий запуск: gaussian, lorentzian, mixture, double_gaussian, edge_peak, step, delta, triple_gaussian, narrow_broad.
Обновлённые PNG: gaussian.png, lorentzian.png, mixture.png, double_gaussian.png, edge_peak.png, step.png, delta.png, triple_gaussian.png, narrow_broad.png.
PNG вне этого списка могут относиться к предыдущему запуску; они не удаляются.

seed=2026 (шум симуляции); базовый split_seed=2026; базовый init_seed=2026; restarts=3. К базовым seed добавляется прежний постоянный offset конкретного спектра. --init-seed не меняет шум или разбиение; --split-seed явно меняет разбиение.
Финальные refit: Adam 1200; L-BFGS до 120; CPU, float64. Отдельное предобучение новой MLP: 200 Adam и 40 L-BFGS; при relative teacher MSE>0.01 единый cap Adam=1000 на каждом этапе; warm-start пропускает предобучение.
Только MLP (одна сеть): (hidden, depth)=[(32, 2)]; активация tanh; положительный выход softplus; кандидаты lr=(0.001,).
Штраф кривизны: l2; epsilon=1. Координата регуляризации: log_mass. Не задаётся число максимумов; Raw R2 — квадрат кривизны в указанной координате.
Дополнительный prior измеряемого спектра: lambda_g=0.01; mean((C*g_hat)²) на исходных координатах B, без TEST-интенсивностей.
Refit policy: resolved; minimum exact-spline weight=0.01. При consistent full refit: точный PCHIP по ВСЕМ исходным узлам, без clipping/сглаживания; центр повторно калибруется по ВСЕМ данным; путь strong-to-selected lambda строится заново на том же полном наборе. Held refit — отдельная проверка: всё то же только по train+validation, TEST не используется. Свежий refit и same-mask путь сравниваются при одном выбранном lambda, без подсчёта пиков. Калибровка — предложение: обновлённый центр принимается только при улучшении текущего регуляризованного teacher-objective сверх noise/model-error допуска; иначе сохраняется TRAIN-центр.
Selection cache: pinn\archive\v99_experiment\uniform_synthetic\report.md. При наличии — повторно используются проверенные параметры/seed из завершённого отчёта; они не подбираются вручную по температуре. Refits независимы от старых TRAIN-весов. Свежий refit и same-mask путь сравниваются по кривизне только в пределах допуска noise²+model_error² одновременно по полному Loss и data MSE. TEST при отборе held не используется.
Входная координата: log; log-scale s=0.05. При auto линейный и логарифмический вход сравниваются по внутренней TRAIN-CV, затем по исходной VALIDATION. При linear масштаб s не влияет на вход; физическое ядро и производные не меняются.
Тихонов: 70 узлов; PINN: начальная сетка 70 узлов [1e-6, 0.2] Тл, квадратура trapezoid; сетка кривизны: 281; B_L=0.72525 Тл.
Поиск lambda2=[1e-12, 1e-10, 1e-09, 1e-08, 1e-07, 1e-06, 1e-05, 0.0001, 0.001]; lambda_tail=(0.0,); lambda_spline=(0.0, 0.01, 0.1). Вес исходной физической MSE=1. Сетка lambda_tail указана в нормированных единицах интенсивности.
Сетка spline B: 281; dimensionless adaptive smoothing strength α: вложенный TRAIN-only auto. α v7 не равен глобальному cubic-spline λ v6; данные не заменяются spline-значениями.
Центральный training anchor включён: ближайшая к B_L=0.72525 Тл точка среди НЕ-test резервируется для train. Если она была validation, меняется местами с ближайшей прежней train-точкой. Числа train/validation и исходная test-маска сохранены. Правило использует только координаты B, не интенсивности; test-точки не переносятся в train. Единственная MLP принимает локальное поле b.
Поиск: внутренние radial CV folds; согласованный fit/stability/smoothness отбор, не минимум TRAIN Loss. Это ограниченный этапный поиск, не полный декартов перебор.
Если квадратура или число узлов отличаются от исходных, это сравнение улучшенного интегрального решателя с оригинальным дипломным baseline, а не доказательство превосходства архитектуры сети.

v9.11: одна свободная tanh/softplus MLP, f>=0, интегральная нормировка и нулевые края. g_hat=A*Q(BL+delta)*f+c, A,c>=0. Fourier/RBF, второй MLP и штрафа первой производной нет. Число/знаки экстремумов не заданы; графики после обучения не фильтруются. Loss=MSE_original+lambda_spline*L_spline+lambda2*A^2*R+lambda_g*A^2*mean((C Qf)²)+lambda_tail*moment2+center_prior. C — row-normalized локальные контрасты на ИСХОДНЫХ координатах B: C*1=C*B=0. λ_g сглаживает тот же интегральный прогноз и ограничивает острые экстраполяции в пропущенном центре; это дополнительный prior наблюдаемой функции, не PDE и не новые измерения. При physical R=integral(rho(q''(x)))dx; при log_mass u=log(1+x/s)/log(1+1/s), J=dx/du=log(1+1/s)*(s+x), r(u)=q(x(u))*J и R=integral(rho(r''(u)))du. Якобиан сохраняет r du=q dx. Это prior относительного разрешения, не новый закон ЯМР. Default rho(z)=z²; экспериментальный tv2: sqrt(z²+epsilon²)-epsilon. 560 детерминированных Gauss-Legendre точек учитывают taper, нормировку и chain rule. Короткая continuation только предлагает конфигурации; --refinement-grid full заново сравнивает ВСЕ предложенные уровни lambda2 в каждой семье fresh TRAIN-only teacher/seed с одинаковым финальным бюджетом Adam/LBFGS. neighbors — старое ограниченное соседство v9.7. Spline/architecture поиск остаётся этапным, не полным декартовым. Default --selection-rule discrepancy: сначала TRAIN_MSE<=tau²*max(min_TRAIN_MSE,sigma_TRAIN²)+model_error²; tau=--discrepancy-factor, default3, один для всех температур. Best TRAIN residual учитывает возможную модельную ошибку, не только шум фона. затем CV/VAL_MSE<=max(best_eligible_MSE+min(best_SE,best_MSE),sigma_TRAIN²)+model_error². Так разброс sparse-CV не подменяется только дисперсией измерительного шума, но грубое недообучение блокируется отдельным TRAIN-условием. Это эвристика, не доверительный интервал. fidelity сохраняет v9.6: допуск best_MSE+model_error²+min(best_SE,sigma_TRAIN²*sqrt(2/N)), без TRAIN-guard. В discrepancy среди допустимых fit выбирается минимальная кривизна; разброс прогнозов и CDF/W1 — диагностика, не запрет гладкой модели. Расстояние до пула РАЗНЫХ параметров не является uncertainty. В fidelity сохранены прежние SD_peak/CDF gates. SD_peak² не прибавляется к MSE. Между folds сравниваются физические g_hat на общих координатах B, но не TEST-интенсивности. Площадь на1001точке — диагностика; ошибка>2% не отбрасывает точный fit. При refit сравниваются fresh и same-mask путь при одном финальном lambda: min curvature только в noise/model-error допуске по data MSE и полному Loss. Шумовая sensitivity измеряется после выбора и не переопределяет параметры. Центр: отдельный TRAIN-only pilot lambda2=1e-9..1e-5 на70узлах; не наследует сильный NN-prior. При известном sigma nominal-compatibility учитывает max(model_error²,sigma²): шум известной амплитуды не должен сам порождать сдвиг. Для неизвестного реального шума прежнее фиксированное правило центра сохранено. Центр подбора TRAIN-only; при refit предложение новой калибровки проверяется текущим регуляризованным inverse-teacher, без TEST для held. TRAIN-spline: неотрицательные сглаженные узлы+PCHIP; веса sum=1, lambda_s=0/.01/.1. Псевдоточки — prior, не независимые измерения. Test RMSE считается по исходным TEST-точкам отдельного TRAIN+VALIDATION refit. График f и Fit RMSE — full refit, не held-out оценка. Все температуры используют один алгоритм. Тихонов70/BL=.72525/GCV/свободный фон не изменены. Гладкость и малый RMSE не доказывают физическую истинность. Это development benchmark, не blind test. v9.10 refit: EXACT PCHIP по всем текущим исходным узлам, без smoothing/clipping, включая каждый узел в collocation; min lambda_s задаётся --full-spline-weight. Дополнительный same-mask continuation идёт до выбранного lambda, затем сравнивается с fresh по кривизне в явном шумовом допуске. Старые TRAIN-веса не переносятся. Полная инверсия использует ВСЕ измерения; held-out benchmark — отдельная проверка без TEST-интенсивностей. Центр-кандидат сравнивается со старым по дискретному teacher при финальном lambda и том же точном сплайне; допуск noise²+model_error². Это surrogate, не доказательство глобального NN-минимума.

Stable настройки: cv_folds=3; stability_samples=3; adaptive=False; omega_min=0.2; extended pretrain=1000; mesh_check=True.

Selection controls: rule=discrepancy; tau=3; refinement_grid=full; reliability=True; cv_discrepancy=False; curvature_method=autodiff; model_error=0.002 от TRAIN peak; center_bound=0.003 Тл; center_prior_std=0.0015 Тл; center_mode=compatible; continuation=True; candidate_validation=True. Графики f и Fit относятся к full refit; Test RMSE — отдельный train+validation refit.

Аддитивный шум σ=0.005. Исходные измерения и тестовые интенсивности сохранены. Spline добавляет отдельный prior, не заменяет их сглаженными значениями.

| Профиль | Метод | f, rel. L2 | Fit RMSE | Clean RMSE | Test RMSE | Кривизна (70 узлов) |
|---|---|---:|---:|---:|---:|---:|
| gaussian | Tikhonov (diploma) | 0.0195 | 0.00492 | 0.00149 | 0.00564 | 29282.98 |
| gaussian | PINN | 0.0360 | 0.00530 | 0.00250 | 0.00563 | 28574.97 |
| lorentzian | Tikhonov (diploma) | 0.0711 | 0.00432 | 0.00289 | 0.00427 | 79945.85 |
| lorentzian | PINN | 0.0669 | 0.00490 | 0.00314 | 0.00431 | 75557.01 |
| mixture | Tikhonov (diploma) | 0.0689 | 0.00477 | 0.00230 | 0.00727 | 139138.88 |
| mixture | PINN | 0.0972 | 0.00534 | 0.00309 | 0.00569 | 139424.59 |
| double_gaussian | Tikhonov (diploma) | 0.0606 | 0.00505 | 0.00234 | 0.00555 | 246519.00 |
| double_gaussian | PINN | 0.0503 | 0.00502 | 0.00190 | 0.00525 | 268285.36 |
| edge_peak | Tikhonov (diploma) | 0.0465 | 0.00558 | 0.00158 | 0.01250 | 1420088.63 |
| edge_peak | PINN | 0.0646 | 0.00593 | 0.00197 | 0.02075 | 1387032.11 |
| step | Tikhonov (diploma) | 0.1676 | 0.00549 | 0.00372 | 0.01013 | 219031.82 |
| step | PINN | 0.1489 | 0.00535 | 0.00301 | 0.00830 | 556475.64 |
| delta | Tikhonov (diploma) | 0.4932 | 0.00503 | 0.00190 | 0.00646 | 22489271.59 |
| delta | PINN | 0.5478 | 0.00903 | 0.00759 | 0.00627 | 35592789.37 |
| triple_gaussian | Tikhonov (diploma) | 0.0947 | 0.00468 | 0.00251 | 0.00473 | 1249256.48 |
| triple_gaussian | PINN | 0.0573 | 0.00456 | 0.00198 | 0.00524 | 1617154.27 |
| narrow_broad | Tikhonov (diploma) | 0.1480 | 0.00487 | 0.00202 | 0.00576 | 6355941.12 |
| narrow_broad | PINN | 0.1751 | 0.00898 | 0.00755 | 0.00675 | 4657738.02 |

## Качество формы известного f (НЕ используется для подбора)

W1 в теслах измеряет перемещение вероятностной массы. Peak/FWHM относятся к доминирующему пику на сетке генератора; для многопиковых профилей дополнительно показано число пиков. Точность отдельного пика и глобальная ошибка — разные характеристики. Delta — конечный grid-resolved пик.

| Профиль | Метод | W1, Тл | Ошибка центра пика, Тл | Ошибка FWHM, Тл | Лишних пиков | Пропущенных пиков | Ошибка tail mass |
|---|---|---:|---:|---:|---:|---:|---:|
| gaussian | Tikhonov (diploma) | 0.00023967 | 0 | 0.00077482 | 0 | 0 | 0.0019539 |
| gaussian | PINN | 0.00030472 | 0 | 0.0013461 | 0 | 0 | 0.0039159 |
| lorentzian | Tikhonov (diploma) | 0.0006296 | 0 | 0.0027957 | 1 | 0 | 0.0020291 |
| lorentzian | PINN | 0.00066276 | 0 | 0.0035789 | 0 | 0 | 0.0020823 |
| mixture | Tikhonov (diploma) | 0.00056126 | 0 | 0.00062901 | 0 | 0 | 0.00083064 |
| mixture | PINN | 0.00080087 | 0 | 0.00013952 | 0 | 0 | 0.0070971 |
| double_gaussian | Tikhonov (diploma) | 0.00027986 | 0 | 0.001957 | 0 | 0 | 0.002882 |
| double_gaussian | PINN | 0.00021929 | 0 | 0.0016208 | 0 | 0 | 0.0024164 |
| edge_peak | Tikhonov (diploma) | 0.00023282 | 0 | 0.00064624 | 0 | 0 | 1.0203e-05 |
| edge_peak | PINN | 0.0002426 | 0 | 0.00049189 | 0 | 0 | 1.4409e-11 |
| step | Tikhonov (diploma) | 0.00040023 | 0.04058 | 0.0018642 | 1 | 0 | 0.010923 |
| step | PINN | 0.00026154 | 0.037681 | 0.0011173 | 0 | 0 | 0.0098029 |
| delta | Tikhonov (diploma) | 0.0013538 | 0 | 0.002839 | 0 | 0 | 0.0049498 |
| delta | PINN | 0.0012257 | 0 | 0.0022187 | 0 | 0 | 2.2629e-06 |
| triple_gaussian | Tikhonov (diploma) | 0.00039697 | 0 | 0.0020095 | 0 | 0 | 0.00088883 |
| triple_gaussian | PINN | 0.00037708 | 0 | 0.00088876 | 0 | 0 | 0.0023822 |
| narrow_broad | Tikhonov (diploma) | 0.00107 | 0 | 0.0012005 | 0 | 0 | 0.0064021 |
| narrow_broad | PINN | 0.0052271 | 0 | 0.0016966 | 0 | 0 | 0.059033 |

Tikhonov (diploma): средний тестовый RMSE = 0.00692; средняя относительная L2-ошибка f = 0.1300.

PINN: средний тестовый RMSE = 0.00758; средняя относительная L2-ошибка f = 0.1382.

## Выбранные модели и фактические вклады в Loss (полный refit)

λ₂ не меняется при масштабировании интенсивности, поскольку кривизна умножена на A². λ_tail указан после умножения на квадрат training_scale. Значения вкладов приведены в исходных единицах интенсивности и суммируются в Loss. Малый λ сам по себе не означает малого штрафа.

Physical MSE и L_data теперь одна и та же ошибка A·Q·f+c на исходных точках: она входит в Loss ровно один раз. Дополнительный spline prior сравнивает тот же интегральный прогноз со сглаженной TRAIN-функцией.

| Спектр | Одна MLP | Параметры f | lr | λ₂ | λ_tail | λ_spline |
|---|---|---:|---:|---:|---:|---:|
| gaussian | MLP (2 x 32, tanh, log input, softplus output) | 1153 | 0.001 | 1.00e-07 | 0.00e+00 | 0.01 |
| lorentzian | MLP (2 x 32, tanh, log input, softplus output) | 1153 | 0.001 | 1.00e-08 | 0.00e+00 | 0.01 |
| mixture | MLP (2 x 32, tanh, log input, softplus output) | 1153 | 0.001 | 1.00e-08 | 0.00e+00 | 0.01 |
| double_gaussian | MLP (2 x 32, tanh, log input, softplus output) | 1153 | 0.001 | 1.00e-08 | 0.00e+00 | 0.01 |
| edge_peak | MLP (2 x 32, tanh, log input, softplus output) | 1153 | 0.001 | 1.00e-05 | 0.00e+00 | 0.01 |
| step | MLP (2 x 32, tanh, log input, softplus output) | 1153 | 0.001 | 1.00e-09 | 0.00e+00 | 0.01 |
| delta | MLP (2 x 32, tanh, log input, softplus output) | 1153 | 0.001 | 1.00e-12 | 0.00e+00 | 0.01 |
| triple_gaussian | MLP (2 x 32, tanh, log input, softplus output) | 1153 | 0.001 | 1.00e-09 | 0.00e+00 | 0.01 |
| narrow_broad | MLP (2 x 32, tanh, log input, softplus output) | 1153 | 0.001 | 1.00e-05 | 0.00e+00 | 0.01 |

| Спектр | Physical data MSE | λ_spline·L_spline | λ₂·A²·curvature | λ_g·curvature(g) | λ_tail·moment2 | Center prior | Loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| gaussian | 2.811e-05 | 9.374e-07 | 4.066e-05 | 1.018e-06 | 0.000e+00 | 0.000e+00 | 7.073e-05 |
| lorentzian | 2.399e-05 | 5.502e-07 | 1.169e-05 | 7.955e-07 | 0.000e+00 | 0.000e+00 | 3.702e-05 |
| mixture | 2.849e-05 | 8.761e-07 | 1.146e-05 | 9.646e-07 | 0.000e+00 | 0.000e+00 | 4.179e-05 |
| double_gaussian | 2.524e-05 | 9.611e-07 | 1.717e-05 | 1.154e-06 | 0.000e+00 | 0.000e+00 | 4.453e-05 |
| edge_peak | 3.514e-05 | 2.228e-06 | 2.013e-05 | 5.562e-06 | 0.000e+00 | 0.000e+00 | 6.305e-05 |
| step | 2.861e-05 | 8.967e-07 | 2.909e-06 | 8.786e-07 | 0.000e+00 | 0.000e+00 | 3.329e-05 |
| delta | 8.146e-05 | 7.292e-07 | 4.166e-05 | 2.236e-05 | 0.000e+00 | 0.000e+00 | 1.462e-04 |
| triple_gaussian | 2.083e-05 | 8.504e-07 | 6.555e-06 | 2.277e-06 | 0.000e+00 | 0.000e+00 | 3.051e-05 |
| narrow_broad | 8.056e-05 | 3.181e-06 | 1.745e-04 | 7.482e-06 | 0.000e+00 | 0.000e+00 | 2.657e-04 |

### Проверка заданной сетки λ₂ (исходный TRAIN, внутренние folds)

OOF здесь не является TEST; по этим значениям и устойчивости выбирается конфигурация. Поиск этапный, не полный декартов перебор. При расширенном поиске показаны фактические бюджеты, не полный fit для screening.

| Спектр | λ₂ | OOF RMSE | TRAIN RMSE | Raw R2 | W1/span | Adam/LBFGS |
|---|---:|---:|---:|---:|---:|---|
| gaussian | 1e-07 | 0.0060175 | 0.0053172 | 3.803e+05 | 0.0009199 | 1200/120 |
| lorentzian | 1e-08 | 0.0063765 | 0.0050208 | 1.086e+06 | 0.002334 | 1200/120 |
| mixture | 1e-08 | 0.0062441 | 0.0050227 | 1.231e+06 | 0.003666 | 1200/120 |
| double_gaussian | 1e-08 | 0.0056885 | 0.0045035 | 1.355e+06 | 0.002172 | 1200/120 |
| edge_peak | 1e-05 | 0.017462 | 0.0053118 | 7.41e+04 | 0.004461 | 1200/120 |
| step | 1e-09 | 0.0055393 | 0.0050242 | 2.034e+06 | 0.0007579 | 1200/120 |
| delta | 1e-12 | 0.029715 | 0.0051137 | 3.725e+09 | 0.004995 | 1200/120 |
| triple_gaussian | 1e-09 | 0.0090845 | 0.0057856 | 7.303e+06 | 0.007288 | 1200/120 |
| narrow_broad | 1e-05 | 0.065567 | 0.0074336 | 7.319e+04 | 0.03068 | 1200/120 |

### Поправка центра и метод кривизны

При consistent предложение нового центра проверяется на текущем регуляризованном inverse-teacher; смена допускается только при значимом улучшении. При legacy центр заморожен по TRAIN. Достижение границы допустимого сдвига — предупреждение, не подтверждение физического центра.

| Спектр | δ TRAIN, Тл | δ held, Тл | δ full, Тл | BL full, Тл | Кривизна | Collocation | model_error |
|---|---:|---:|---:|---:|---|---:|---:|
| gaussian | 0 | 0 | 0 | 0.72525 | autodiff | 560 | 0.002 |
| lorentzian | 0 | 0 | 0 | 0.72525 | autodiff | 560 | 0.002 |
| mixture | 0 | 0 | 0 | 0.72525 | autodiff | 560 | 0.002 |
| double_gaussian | 0 | 0 | 0 | 0.72525 | autodiff | 560 | 0.002 |
| edge_peak | 0 | 0 | 0 | 0.72525 | autodiff | 560 | 0.002 |
| step | 0 | 0 | 0 | 0.72525 | autodiff | 560 | 0.002 |
| delta | 0 | 0 | 0 | 0.72525 | autodiff | 560 | 0.002 |
| triple_gaussian | 0 | 0 | 0 | 0.72525 | autodiff | 560 | 0.002 |
| narrow_broad | 0 | 0 | 0 | 0.72525 | autodiff | 560 | 0.002 |

### Гиперпараметры: исходная VALIDATION после CV shortlist

Каждая строка обучена только на исходном TRAIN. VALIDATION пересматривает вход и lambda2, а не только seed одной CV-конфигурации. Бюджет одинаковый для всех проверяемых строк; warm/fresh — разные инициализации, не ансамбль. TEST не участвует. Сначала fit/stability/smoothness отбор этих строк, затем полные restarts выбранной конфигурации.

| Спектр | Вход | lambda2 | Инициализация | TRAIN RMSE | VAL RMSE | R2 | Adam/LBFGS |
|---|---|---:|---|---:|---:|---:|---|
| gaussian | log | 1e-07 | warm_candidate | 0.0054869 | 0.0050239 | 3.855e+05 | 1200/120 |
| gaussian | log | 1e-07 | fresh_candidate | 0.0053991 | 0.0049525 | 3.759e+05 | 1200/120 |
| lorentzian | log | 1e-08 | warm_candidate | 0.0051736 | 0.0054125 | 1.081e+06 | 1200/120 |
| lorentzian | log | 1e-08 | fresh_candidate | 0.0052043 | 0.0051632 | 1.066e+06 | 1200/120 |
| mixture | log | 1e-08 | warm_candidate | 0.0052891 | 0.005926 | 1.203e+06 | 1200/120 |
| mixture | log | 1e-08 | fresh_candidate | 0.0051988 | 0.0057963 | 1.241e+06 | 1200/120 |
| double_gaussian | log | 1e-08 | warm_candidate | 0.0046996 | 0.0067958 | 1.33e+06 | 1200/120 |
| double_gaussian | log | 1e-08 | fresh_candidate | 0.004699 | 0.0068045 | 1.328e+06 | 1200/120 |
| edge_peak | log | 1e-05 | warm_candidate | 0.0055627 | 0.0057206 | 9.183e+04 | 1200/120 |
| edge_peak | log | 1e-05 | fresh_candidate | 0.0055608 | 0.0057387 | 9.124e+04 | 1200/120 |
| step | log | 1e-09 | warm_candidate | 0.0051815 | 0.0062967 | 1.803e+06 | 1200/120 |
| step | log | 1e-09 | fresh_candidate | 0.0052245 | 0.0061868 | 2.042e+06 | 1200/120 |
| delta | log | 1e-12 | warm_candidate | 0.005123 | 0.0038433 | 2.923e+09 | 1200/120 |
| delta | log | 1e-12 | fresh_candidate | 0.0052182 | 0.0038016 | 5.545e+09 | 1200/120 |
| triple_gaussian | log | 1e-09 | warm_candidate | 0.006369 | 0.0072439 | 6.669e+06 | 1200/120 |
| triple_gaussian | log | 1e-09 | fresh_candidate | 0.0045897 | 0.0056916 | 8.3e+06 | 1200/120 |
| narrow_broad | log | 1e-05 | warm_candidate | 0.0076867 | 0.039683 | 8.311e+04 | 1200/120 |
| narrow_broad | log | 1e-05 | fresh_candidate | 0.0076911 | 0.039273 | 8.307e+04 | 1200/120 |

### Фактически проверенные сетки весов

λ_tail здесь указан до пересчёта масштаба интенсивности. Поиск использует только train/validation.

| Спектр | hidden | depth | Вход | lr | Кандидаты λ₂ | Кандидаты λ_tail | Кандидаты λ_spline |
|---|---:|---:|---|---:|---|---|---|
| gaussian | 32 | 2 | log | 0.001 | 1e-07 | 0 | 0 |
| lorentzian | 32 | 2 | log | 0.001 | 1e-08 | 0 | 0 |
| mixture | 32 | 2 | log | 0.001 | 1e-08 | 0 | 0 |
| double_gaussian | 32 | 2 | log | 0.001 | 1e-08 | 0 | 0.01 |
| edge_peak | 32 | 2 | log | 0.001 | 1e-05 | 0 | 0 |
| step | 32 | 2 | log | 0.001 | 1e-09 | 0 | 0.01 |
| delta | 32 | 2 | log | 0.001 | 1e-12 | 0 | 0.01 |
| triple_gaussian | 32 | 2 | log | 0.001 | 1e-09 | 0 | 0.01 |
| narrow_broad | 32 | 2 | log | 0.001 | 1e-05 | 0 | 0 |

### Warm-finalist и повторные инициализации

Разбиение и исходные test-точки фиксированы; меняются только веса инициализации MLP. Warm-finalist из этапного подбора сохраняется в пуле вместе со свежими restarts. В legacy выбор — минимальный MSE исходной validation. В stable — fit/noise gate, CDF stability gate и минимальная физическая кривизна; Test RMSE не участвует. Значения ниже относятся к подбору по TRAIN, до окончательного refit. Несколько проверенных seed не являются гарантией глобального минимума или устойчивости ко всем инициализациям.

| Спектр | split seed | Выбранный init seed | Выбранный кандидат | Проверенные кандидаты: Validation RMSE |
|---|---:|---:|---|---|
| gaussian | 2026 | 2026 | warm_finalist | fresh_restart/2026: 0.0049525; warm_finalist/2026: 0.0049566 |
| lorentzian | 2027 | 2027 | fresh_restart | fresh_restart/2027: 0.0051632; warm_finalist/2027: 0.0051644 |
| mixture | 2028 | 2028 | warm_finalist | fresh_restart/2028: 0.0057963; warm_finalist/2028: 0.0059226 |
| double_gaussian | 2029 | 2030 | warm_finalist | fresh_restart/2030: 0.0068045; warm_finalist/2030: 0.0067941 |
| edge_peak | 2030 | 2032 | fresh_restart | fresh_restart/2032: 0.0057387; warm_finalist/2032: 0.005736 |
| step | 2031 | 2031 | warm_finalist | fresh_restart/2031: 0.0061868; warm_finalist/2031: 0.0063026 |
| delta | 2032 | 2032 | warm_finalist | fresh_restart/2032: 0.0038016; warm_finalist/2032: 0.0038434 |
| triple_gaussian | 2033 | 2033 | warm_finalist | fresh_restart/2033: 0.0056916; warm_finalist/2033: 0.0047795 |
| narrow_broad | 2034 | 2034 | warm_finalist | fresh_restart/2034: 0.039273; warm_finalist/2034: 0.039657 |

### Выбор инициализации окончательного refit

На каждом ТЕКУЩЕМ наборе обучения сравниваются warm-start выбранной модели и fresh-start с заново построенным только по этому набору inverse-teacher. В legacy выбирается минимальный полный TRAIN Loss. В consistent свежий старт и same-mask путь сравниваются при одном λ/Loss: минимальная кривизна только в пределах noise²+model_error² по Loss И data MSE. Масса остаётся диагностикой. Тестовые ошибки не используются. Для held-out refit TRAIN означает train+validation, для полного refit — все исходные точки (этот fit служит визуализации, не test-оценке). Вклады ниже уже приведены в исходных единицах интенсивности.

| Спектр | Refit | Выбранный start | Кандидаты: TRAIN Loss / data MSE |
|---|---|---|---|
| gaussian | train+validation (TEST excluded) | same_mask_continuation | same_mask_continuation: 7.108e-05 / 2.76e-05; fresh: 7.3347e-05 / 2.8377e-05 |
| gaussian | full (visualization) | same_mask_continuation | same_mask_continuation: 7.0731e-05 / 2.8112e-05; fresh: 7.3081e-05 / 2.8888e-05 |
| lorentzian | train+validation (TEST excluded) | same_mask_continuation | same_mask_continuation: 3.9231e-05 / 2.5633e-05; fresh: 4.0632e-05 / 2.6425e-05 |
| lorentzian | full (visualization) | same_mask_continuation | same_mask_continuation: 3.7019e-05 / 2.3987e-05; fresh: 3.8281e-05 / 2.5204e-05 |
| mixture | train+validation (TEST excluded) | same_mask_continuation | same_mask_continuation: 4.2396e-05 / 2.8332e-05; fresh: 4.3191e-05 / 2.8886e-05 |
| mixture | full (visualization) | same_mask_continuation | same_mask_continuation: 4.1791e-05 / 2.8492e-05; fresh: 4.2139e-05 / 2.8643e-05 |
| double_gaussian | train+validation (TEST excluded) | fresh | same_mask_continuation: 4.5031e-05 / 2.5218e-05; fresh: 4.4699e-05 / 2.5117e-05 |
| double_gaussian | full (visualization) | same_mask_continuation | same_mask_continuation: 4.4527e-05 / 2.5238e-05; fresh: 4.4775e-05 / 2.5464e-05 |
| edge_peak | train+validation (TEST excluded) | same_mask_continuation | same_mask_continuation: 6.0862e-05 / 3.1584e-05; fresh: 6.0686e-05 / 3.156e-05 |
| edge_peak | full (visualization) | same_mask_continuation | same_mask_continuation: 6.3051e-05 / 3.5135e-05; fresh: 6.308e-05 / 3.514e-05 |
| step | train+validation (TEST excluded) | fresh | same_mask_continuation: 3.1655e-05 / 2.5046e-05; fresh: 3.0227e-05 / 2.5441e-05 |
| step | full (visualization) | fresh | same_mask_continuation: 3.5556e-05 / 2.8203e-05; fresh: 3.3293e-05 / 2.8609e-05 |
| delta | train+validation (TEST excluded) | resolved_discrepancy_path | same_mask_continuation: 5.967e-05 / 2.4205e-05; fresh: 6.0496e-05 / 2.4503e-05 |
| delta | full (visualization) | resolved_discrepancy_path | same_mask_continuation: 5.9307e-05 / 2.7529e-05; fresh: 6.0028e-05 / 2.7798e-05 |
| triple_gaussian | train+validation (TEST excluded) | same_mask_continuation | same_mask_continuation: 2.9785e-05 / 2.0114e-05; fresh: 2.9748e-05 / 1.9526e-05 |
| triple_gaussian | full (visualization) | same_mask_continuation | same_mask_continuation: 3.0514e-05 / 2.0831e-05; fresh: 4.7976e-05 / 3.7083e-05 |
| narrow_broad | train+validation (TEST excluded) | resolved_discrepancy_path | same_mask_continuation: 0.0002655 / 7.7545e-05; fresh: 0.00026623 / 7.6994e-05 |
| narrow_broad | full (visualization) | same_mask_continuation | same_mask_continuation: 0.00026572 / 8.0556e-05; fresh: 0.00026591 / 8.0116e-05 |

### v9.11: сходимость интеграла и повторный выбор гладкости

Замороженная MLP/A/c проверяется на уточняемых сетках без TEST-интенсивностей. При RMS-разнице больше max(model_error,3*sigma_current) выполняется новый same-mask путь. Между разными lambda сравнивается physical data MSE исходных измерений, не сумма prior-членов. Предел=max(best_fine_fidelity,previous_current_mask_fidelity)+noise²+model_error²; в нём выбирается минимальная кривизна. Previous fidelity — целевой уровень сохранения подгонки, не статистическая оценка шума. Число пиков не проверяется. При уточнении сетки старая TRAIN sensitivity не рисуется как неопределённость новой модели.

| Спектр | Refit | Уточнение | Узлов | Исходная ошибка интеграла | Допуск | Итоговый lambda2 |
|---|---|---|---:|---:|---:|---:|
| gaussian | full | False | 70 | 0.00668908 | 0.014838 | 1e-07 |
| gaussian | held | False | 70 | 0.00677039 | 0.014838 | 1e-07 |
| lorentzian | full | False | 70 | 0.005949 | 0.015063 | 1e-08 |
| lorentzian | held | False | 70 | 0.00618844 | 0.015063 | 1e-08 |
| mixture | full | False | 70 | 0.00671812 | 0.0149774 | 1e-08 |
| mixture | held | False | 70 | 0.00712971 | 0.0149774 | 1e-08 |
| double_gaussian | full | False | 70 | 0.00657091 | 0.0149289 | 1e-08 |
| double_gaussian | held | False | 70 | 0.00694737 | 0.0149289 | 1e-08 |
| edge_peak | full | False | 70 | 0.0137545 | 0.0149884 | 1e-05 |
| edge_peak | held | False | 70 | 0.0155622 | 0.0177185 | 1e-05 |
| step | full | False | 70 | 0.0063557 | 0.0150718 | 1e-09 |
| step | held | False | 70 | 0.00664961 | 0.0151472 | 1e-09 |
| delta | full | True | 553 | 0.0204335 | 0.0148504 | 1e-12 |
| delta | held | True | 553 | 0.0230833 | 0.0150851 | 1e-12 |
| triple_gaussian | full | False | 70 | 0.00766129 | 0.0148663 | 1e-09 |
| triple_gaussian | held | False | 70 | 0.00699592 | 0.0148663 | 1e-09 |
| narrow_broad | full | False | 70 | 0.0146829 | 0.0149331 | 1e-05 |
| narrow_broad | held | True | 553 | 0.0167517 | 0.0149331 | 1e-06 |

#### Кандидаты на уточнённой сетке (все исходные точки текущей маски)

| Спектр | Refit | lambda2 | data MSE | Raw R | Ошибка квадратуры | Допущен | Выбран | Старт |
|---|---|---:|---:|---:|---:|---|---|---|
| delta | full | 0.001 | 0.027353407 | 9867.5929 | 0.00060429985 | False | False | continuation |
| delta | full | 0.0001 | 0.018313206 | 30522.732 | 0.00064070076 | False | False | fresh_rescue |
| delta | full | 1e-05 | 0.011852675 | 211295.72 | 0.00074830483 | False | False | fresh_rescue |
| delta | full | 1e-06 | 0.0073962455 | 1467629.7 | 0.00089001114 | False | False | fresh_rescue |
| delta | full | 1e-07 | 0.0044052637 | 9955488.9 | 0.0010657988 | False | False | continuation |
| delta | full | 1e-08 | 0.0024610295 | 64937172 | 0.0012759313 | False | False | fresh_rescue |
| delta | full | 1e-09 | 0.0012544264 | 4.052146e+08 | 0.001518389 | False | False | fresh_rescue |
| delta | full | 1e-10 | 0.00051424844 | 2.4624576e+09 | 0.0017869952 | False | False | continuation |
| delta | full | 1e-12 | 8.146193e-05 | 3.2798613e+10 | 0.0017077728 | True | True | continuation |
| delta | held | 0.001 | 0.026074435 | 9416.7892 | 0.00062218658 | False | False | continuation |
| delta | held | 0.0001 | 0.017902386 | 28719.21 | 0.000637449 | False | False | fresh_rescue |
| delta | held | 1e-05 | 0.012198431 | 191211.72 | 0.00073440792 | False | False | fresh_rescue |
| delta | held | 1e-06 | 0.0082019343 | 1352967.8 | 0.00089202752 | False | False | continuation |
| delta | held | 1e-07 | 0.005174063 | 10263962 | 0.0011393049 | False | False | continuation |
| delta | held | 1e-08 | 0.0028914207 | 75560795 | 0.0014551106 | False | False | fresh_rescue |
| delta | held | 1e-09 | 0.0014469801 | 4.804455e+08 | 0.0017499884 | False | False | continuation |
| delta | held | 1e-10 | 0.0005695435 | 2.9022359e+09 | 0.0020548232 | False | False | continuation |
| delta | held | 1e-12 | 8.5712145e-05 | 3.7701288e+10 | 0.0018690959 | True | True | continuation |
| narrow_broad | held | 0.001 | 0.0023357425 | 11693.031 | 0.0012191646 | False | False | continuation |
| narrow_broad | held | 0.0001 | 0.00084462141 | 40560.582 | 0.0014312528 | False | False | continuation |
| narrow_broad | held | 1e-05 | 0.00022770175 | 130257.65 | 0.0017167588 | False | False | continuation |
| narrow_broad | held | 1e-06 | 8.1268992e-05 | 312345.74 | 0.001844489 | True | True | continuation |
| narrow_broad | held | 1e-07 | 3.8031921e-05 | 1005812.2 | 0.0014650908 | True | False | continuation |
| narrow_broad | held | 1e-08 | 2.3427942e-05 | 2587978.8 | 0.0011382593 | True | False | continuation |
| narrow_broad | held | 1e-09 | 2.1897688e-05 | 3970879.2 | 0.00097265957 | True | False | continuation |
| narrow_broad | held | 1e-10 | 2.1542005e-05 | 7993216.2 | 0.00081808243 | True | False | continuation |
| narrow_broad | held | 1e-12 | 2.1445907e-05 | 19251675 | 0.00058051868 | True | False | continuation |

## Устойчивость формы f: CV, возмущения и сетка

W1 в теслах: меньшие значения означают меньшее перемещение массы, не доказанную истинность. CV_W1 сравнивает модели разных внутренних folds; perturb_W1 — TRAIN-only возмущения. Шум оценён по TRAIN, истинное f и TEST для отбора не используются. R2 ниже НЕ нормирована на mean(q²), считается в выбранной координате регуляризации на плотной сетке. Пики выделены с prominence=5% максимума, это диагностический порог, не физическое число компонент.

| Спектр | OOF RMSE | σ TRAIN | CV W1, Тл | perturb W1, Тл | samples | ω min | R2(q) | Пики |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| gaussian | 0.0060175 | 0.005 | 0.00018397 | 0.0001293 | 3 | 1 | 3.6601e+05 | 1 |
| lorentzian | 0.0063765 | 0.005 | 0.00046671 | 0.00036446 | 3 | 1 | 9.9685e+05 | 1 |
| mixture | 0.0062441 | 0.005 | 0.00073311 | 0.00038568 | 3 | 1 | 1.0623e+06 | 2 |
| double_gaussian | 0.0056885 | 0.005 | 0.00043437 | 0.00027326 | 3 | 1 | 1.3723e+06 | 2 |
| edge_peak | 0.017462 | 0.005 | 0.00089212 | 9.741e-05 | 3 | 1 | 82855 | 1 |
| step | 0.0055393 | 0.005 | 0.00015159 | 0.00012171 | 3 | 1 | 2.3727e+06 | 1 |
| delta | 0.029715 | 0.005 | 0.00099897 | 1.2253e-05 | 3 | 1 | 3.2799e+10 | 1 |
| triple_gaussian | 0.0090845 | 0.005 | 0.0014575 | 0.00054355 | 3 | 1 | 7.0337e+06 | 3 |
| narrow_broad | 0.065567 | 0.005 | 0.006136 | 0.00026583 | 3 | 1 | 89033 | 2 |

### Согласование TRAIN с шумом

Для симуляции σ известна из условий эксперимента, не из f/clean/TEST. При неизвестном σ estimator может быть смещён; False ниже означает, что текущие кандидаты не достигли шумового floor. Это не доказательство ошибки физики: возможны нехватка оптимизации, аппроксимации, шумовой модели или самого ядра.

| Спектр | Источник σ | Шумовой floor достижим | TRAIN RMSE limit |
|---|---|---|---:|
| gaussian | provided_measurement_metadata | True | 0.016079 |
| lorentzian | provided_measurement_metadata | True | 0.015194 |
| mixture | provided_measurement_metadata | True | 0.015201 |
| double_gaussian | provided_measurement_metadata | True | 0.015134 |
| edge_peak | provided_measurement_metadata | False | 0.016025 |
| step | provided_measurement_metadata | True | 0.015202 |
| delta | provided_measurement_metadata | True | 0.015469 |
| triple_gaussian | provided_measurement_metadata | False | 0.017474 |
| narrow_broad | provided_measurement_metadata | False | 0.022391 |

### Удвоенная интегральная сетка — только диагностика

Replay сохраняет ту же MLP/A/c; finer refit обучается только на train+validation. TEST не выбирает сетку или веса; finer модель НЕ подставляется в основные Fit/Test. Изменение после refit включает также эффект оптимизации, не только квадратуры.

| Спектр | Узлы fine | W1 coarse/fine, Тл | Replay TRAIN RMSE | Fine refit TRAIN RMSE |
|---|---:|---:|---:|---:|
| gaussian | 139 | 8.3269e-05 | 0.0088875 | 0.0089892 |
| lorentzian | 139 | 0.00026332 | 0.0069624 | 0.0064323 |
| mixture | 139 | 0.00017621 | 0.0082132 | 0.0078078 |
| double_gaussian | 139 | 0.00014827 | 0.0088581 | 0.0084482 |
| edge_peak | 139 | 0.00033532 | 0.011239 | 0.0066198 |
| step | 139 | 0.00011678 | 0.0083422 | 0.0082101 |
| delta | 1105 | 0.00013121 | 0.0085334 | 0.0087063 |
| triple_gaussian | 139 | 0.00028408 | 0.0090696 | 0.0059873 |
| narrow_broad | 1105 | 4.3029e-05 | 0.0081971 | 0.0081098 |

### Устойчивость физического прогноза и согласованность плотности

SD_peak — максимальный по B разброс прогнозов внутренних TRAIN-folds/возмущений; это не ошибка по TEST и не доверительный интервал. Mass error — отклонение площади непрерывного full-refit f от1 на1001точке. >2% означает недостаточное разрешение интегральной сетки.

| Спектр | SD_peak, исходные единицы | Ошибка массы full f |
|---|---:|---:|
| gaussian | 0.0032719 | 1.2105e-05 |
| lorentzian | 0.0077443 | 0.00022108 |
| mixture | 0.0029436 | 9.0371e-05 |
| double_gaussian | 0.0037899 | 5.7819e-06 |
| edge_peak | 0.12528 | 0.0035713 |
| step | 0.0025286 | 0.0012332 |
| delta | 0.11134 | 3.1897e-09 |
| triple_gaussian | 0.018794 | 0.00013325 |
| narrow_broad | 0.20354 | 0.00039551 |

## Точный PCHIP по ВСЕМ исходным измерениям (полная инверсия)

Ни один исходный узел не исключён или изменён. S(B_i)=g_i, без сглаживания узлов и без clipping отрицательного шума. Collocation содержит все исходные координаты и дополнительные точки внутри интервалов. Веса интегральные, sum=1. Шум оценивается отдельно; он не меняет исходные интенсивности. Это непрерывный ориентир, не новые независимые измерения. Spline Fit RMSE здесь почти ноль по определению интерполяции и не означает подавления шума. Held-out проверка строит другой PCHIP только по train+validation, не используя TEST.

| Спектр | Исходных узлов | Spline-сетка | α | Оценка σ | Защищённых контрастов | Spline Fit RMSE | Spline Clean RMSE |
|---|---:|---:|---:|---:|---:|---:|---:|
| gaussian | 111 | 281 | 0 | 0.0054462 | 13 | 1.4903e-17 | 0.0050503 |
| lorentzian | 111 | 281 | 0 | 0.0064575 | 7 | 8.2967e-20 | 0.0052513 |
| mixture | 111 | 281 | 0 | 0.007769 | 8 | 8.2326e-20 | 0.0051812 |
| double_gaussian | 111 | 281 | 0 | 0.0064322 | 10 | 1.1805e-17 | 0.0050295 |
| edge_peak | 111 | 281 | 0 | 0.0066126 | 9 | 0 | 0.0055474 |
| step | 111 | 281 | 0 | 0.0058059 | 18 | 1.3179e-18 | 0.0051681 |
| delta | 111 | 281 | 0 | 0.0055725 | 6 | 0 | 0.0053054 |
| triple_gaussian | 111 | 281 | 0 | 0.0063397 | 9 | 5.1454e-21 | 0.0048426 |
| narrow_broad | 111 | 281 | 0 | 0.0074068 | 7 | 4.1163e-20 | 0.0050451 |

Оценка σ и число защищённых контрастов здесь относятся к полному refit, не к истинному шуму и не к тестовой выборке. Число защищённых контрастов не равно числу физических пиков. Метод: exact_all_current_knots_pchip_v910

### Подбор α: в legacy исходная validation, в stable вложенный TRAIN-only holdout

Spline строится только по обучающим узлам: legacy использует исходную validation, stable использует отдельный holdout внутри текущего TRAIN, не внешние OOF/VAL/TEST. Интерполированная функция оценивается на отложенных исходных точках внутри TRAIN-диапазона. Test-интенсивности и истинное f не используются. Если внутри диапазона нет validation-точек, используется α=0 без выдуманной оценки.

| Спектр | Validation-точек внутри TRAIN-диапазона | Кандидаты α: Validation RMSE |
|---|---:|---|
| gaussian | 16 | 0: 0.012601; 0.3: 0.010052; 1: 0.0077819; 3: 0.0087323; 10: 0.016687; 30: 0.029584 |
| lorentzian | 16 | 0: 0.01343; 0.3: 0.012891; 1: 0.013043; 3: 0.01456; 10: 0.018169; 30: 0.023318 |
| mixture | 16 | 0: 0.015307; 0.3: 0.015889; 1: 0.018046; 3: 0.022924; 10: 0.030737; 30: 0.03831 |
| double_gaussian | 16 | 0: 0.016381; 0.3: 0.017198; 1: 0.01913; 3: 0.022567; 10: 0.028752; 30: 0.037503 |
| edge_peak | 16 | 0: 0.019517; 0.3: 0.019801; 1: 0.020179; 3: 0.020578; 10: 0.021375; 30: 0.02339 |
| step | 16 | 0: 0.017595; 0.3: 0.017119; 1: 0.017724; 3: 0.01928; 10: 0.021956; 30: 0.025695 |
| delta | 16 | 0: 0.07722; 0.3: 0.077168; 1: 0.077122; 3: 0.077028; 10: 0.077055; 30: 0.077197 |
| triple_gaussian | 16 | 0: 0.026039; 0.3: 0.026424; 1: 0.027554; 3: 0.029628; 10: 0.032913; 30: 0.036419 |
| narrow_broad | 16 | 0: 0.035705; 0.3: 0.035538; 1: 0.035455; 3: 0.035465; 10: 0.035653; 30: 0.036134 |

## Хвосты локального распределения

moment2 = integral(x²*q dx). Tail mass — доля массы на x>=0.5, то есть приблизительно B_loc>=0.1 Тл. Метрики рассчитаны с весами на собственной физической сетке каждого метода. Меньшая масса здесь не обязательно физически правильнее: широкий профиль может иметь настоящий хвост. Нулевое значение одного крайнего узла не доказывает отсутствие внутреннего хвоста.

| Спектр | moment2: Тихонов | moment2: PINN | Tail mass: Тихонов | Tail mass: PINN | f(B_max): Тихонов | f(B_max): PINN |
|---|---:|---:|---:|---:|---:|---:|
| gaussian | 1.353e-01 | 1.351e-01 | 2.451e-02 | 2.647e-02 | 4.918e-17 | 0.000e+00 |
| lorentzian | 1.896e-01 | 1.890e-01 | 1.700e-01 | 1.701e-01 | 1.474e-19 | 0.000e+00 |
| mixture | 1.958e-01 | 1.899e-01 | 3.866e-01 | 3.786e-01 | 5.674e-01 | 0.000e+00 |
| double_gaussian | 1.842e-01 | 1.845e-01 | 2.962e-01 | 2.967e-01 | 3.394e-18 | 0.000e+00 |
| edge_peak | 4.582e-03 | 4.511e-03 | 1.020e-05 | 1.441e-11 | 2.343e-14 | 0.000e+00 |
| step | 1.599e-01 | 1.595e-01 | 9.434e-02 | 9.546e-02 | 4.021e-15 | 0.000e+00 |
| delta | 1.590e-01 | 1.567e-01 | 4.950e-03 | 2.296e-06 | 1.110e+00 | 0.000e+00 |
| triple_gaussian | 2.296e-01 | 2.305e-01 | 2.853e-01 | 2.886e-01 | 2.896e-33 | 0.000e+00 |
| narrow_broad | 2.920e-01 | 2.684e-01 | 5.756e-01 | 5.229e-01 | 4.639e-16 | 0.000e+00 |

Сглаживание может расширять дельта-пики и округлять ступени. Дельта здесь — узкий пик на конечной сетке. Генерация и оба метода инверсии используют одинаковую 70-точечную трапецеидальную дискретизацию (inverse crime). Физическое расхождение модели здесь не проверяется. Один seed не даёт статистической гарантии.

Сохраняются только PNG и report.md. Отчёт обновляется после каждого спектра.
