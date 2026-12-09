#let title = [Reconstruction of Local Magnetic Field \
  Distributions from Powder NMR Spectra \
  with a Physics-Informed Neural Network]
#set document(title: title)
#set page(paper: "a4", margin: (x: 24mm, top: 20mm, bottom: 20mm), numbering: "1")
#set text(font: "Times New Roman", size: 11pt, lang: "en")
#set par(justify: true, leading: .63em, spacing: .78em)
#set heading(numbering: "1.")
#show heading.where(level: 1): set text(size: 15pt)
#show heading.where(level: 2): set text(size: 12pt)
#set math.equation(numbering: "(1)", supplement: none)
#show ref: it => {
  if it.element != none and it.element.func() == math.equation {
    [Eq. (#it)]
  } else {
    it
  }
}
#show figure.caption: set text(size: 9.5pt)
#show bibliography: set text(size: 9.5pt)
#show bibliography: set par(spacing: .55em, leading: .55em)
#set table(stroke: (x: none, y: .35pt + rgb("c1cad1")), inset: (x: 7pt, y: 4pt))
#show table.cell: set par(justify: false)
#let compound = [LiCuFe₂(VO₄)₃]
#let lithium = [#super[7]Li]
#let panel(file, caption) = figure(image("figures/" + file + ".svg", width: 100%), caption: caption)

#align(center)[
  #text(size: 19pt, weight: "bold")[#title]
  #v(.55em)
  #text(size: 10pt, fill: rgb("4c5b66"))[Manuscript draft · Author and affiliation details pending]
]

*Abstract.* Powder averaging makes nuclear magnetic resonance (NMR) spectra sensitive to the distribution of local magnetic fields while attenuating fine structure in that distribution. We examine whether a physics-informed neural representation can fit sparse field-swept spectra while retaining the structure of the underlying density. The model represents the density by a nonnegative, normalized multilayer perceptron and calculates the spectrum with an integral operator derived from the vector resonance condition. The inversion penalizes curvature in a logarithmic field coordinate, with the density transformed by its Jacobian, and tests quadrature accuracy by reevaluating each fitted profile on finer grids. Across 22 #lithium spectra of #compound measured at approximately 12 MHz and 3.5–25 K, the mean root-mean-square error at held-out field samples was 0.01523 for the neural procedure and 0.03608 for a reference Tikhonov procedure, with lower neural error in 19 spectra. In nine simulations with known densities, the neural procedure gave smaller density error in four cases, and its mean relative density error was 0.1382 compared with 0.1300 for Tikhonov. A grid-refinement control at 14 K and a forward simulation with perturbed densities distinguish quadrature error from loss of identifiability due to finite sampling. Together, the comparisons show that spectral prediction, quadrature accuracy, and density recovery require separate assessment.

*Keywords:* nuclear magnetic resonance, powder spectra, local magnetic fields, inverse problems, physics-informed neural networks, Tikhonov regularization.

= Introduction

Field-swept NMR probes the magnetic environment of a nucleus through the position and shape of its resonance line. In a polycrystal, a local field of fixed magnitude produces a range of resonance fields because its orientation varies across grains. Recovering a distribution of local-field magnitudes therefore requires inverting an angular average. The problem is relevant to the mixed-spin vanadate #compound, which has a howardevansite-type structure and exhibits two successive magnetic transitions. Measurements of susceptibility, heat capacity and polarization establish the transitions independently of the inversion considered here. @belik @koshelev18 @chen @koshelev20

Regularized inversion provides a way to interpret overlapping contributions to a powder line. It can recover a nonnegative distribution of interaction parameters while retaining a forward model for the measured spectrum. Neural parameterizations provide another means of constraining the inverse solution, with the known forward model used to evaluate a continuous candidate profile.

Spectral agreement alone is an incomplete criterion for these reconstructions. The forward operator can suppress differences between distinct densities, and a narrow feature in a continuous profile can fall between quadrature nodes. The first effect limits what the measurements resolve. The second can make the predicted spectrum depend on the numerical grid used to evaluate an otherwise fixed profile.

We represent the density by a neural network and derive the field-swept spectrum from the powder resonance geometry. The method controls curvature in a coordinate that resolves small local fields and checks the integral of each fitted profile on finer grids. The same selection rule is used across the temperature series.

The study establishes the limitations imposed by the integral model and finite sampling, derives the mass-preserving change of coordinate for regularization, and evaluates the resulting inversion procedure. We use both experimental spectra and simulations with known input profiles. The experimental series tests prediction at held-out field samples. The simulations test recovery of the density as well as of the spectrum.

#panel("observations", [Field-swept #lithium NMR in #compound at approximately 12 MHz. (a) Broad lines at 3.5 and 9 K. (b) The line at 14 K on an expanded field axis. The symbols denote original measurements. For the 14 K example, five samples were reserved for evaluation. Each spectrum is scaled by its own peak magnitude.]) <fig-data>

= Related work

Zwanziger formulated powder-pattern inversion as a Fredholm equation whose kernel is the line shape of an individual environment. Schäfer and colleagues combined nonnegative least squares and Tikhonov regularization to invert a powder spectrum. These formulations motivate our use of a nonnegative distribution and a fixed spectral operator. Our comparison retains a discrete second-difference Tikhonov procedure as a reference and uses a continuous neural density in the alternative procedure. The two procedures differ in their discretizations and selection of regularization parameters. @zwanziger @schaefer95

In the original physics-informed neural network (PINN) formulation, a network represents a field constrained by differential-equation residuals. Fractional and nonlocal PINNs combine neural parameterizations with numerical approximations to operators that cannot be evaluated by local differentiation alone. The unknown in this study is a density, and the measured quantity is an integral of that density. The physics enters the map that produces the spectrum evaluated in the data residual. Fitting a fresh network to each measurement set, without a collection of labeled densities, is related to the use of untrained neural parameterizations in inverse problems. Here the network architecture is supplemented by an explicit curvature penalty. @raissi @pangf @pangn @ulyanov

= Physics and formulation of the inverse problem

The observations are intensity samples $y_i$ at applied fields $B_i$, $i=1,dots,N$ (Fig. 1). Let $h$ denote the magnitude of the local field, $H=[a,b]$ its modeled range, and $f$ its probability density. We use $a=10^(-6)$ T and $b=0.20$ T. At fixed excitation frequency $nu_0$ the nominal Larmor field is $B_0=nu_0 slash gamma_f$, where $gamma_f$ is the gyromagnetic ratio in Hz/T. The nominal value in the experiments is $B_0=0.72525$ T. We write $B_c=B_0+delta$ for the effective center parameter in the resonance condition. The model is
$ y_i &= g(B_i)+epsilon_i, quad
  g(B) = A (cal(K)_delta f)(B)+c, \
  (cal(K)_delta f)(B)&= integral_a^b K_delta(B,h) f(h) dif h, quad
  f>=0, quad integral_a^b f(h) dif h=1, $ <forward>
where $A>=0$ controls the intensity scale, $c>=0$ is a constant background, and $epsilon_i$ is measurement error. Normalizing $f$ removes the scale ambiguity between $A$ and $f$. Estimation uses a regularized spectral misfit. Evaluation uses the root-mean-square error (RMSE) at original held-out samples and, when a reference density is available, the relative $L^2$ error of the reconstructed density.

== Resonance geometry and the powder kernel

Let $alpha$ be the angle between the applied and local field vectors and let $u=cos(alpha)$. We assume that the local-field vector is fixed during the field scan, that its direction at a given $h$ is isotropic, and that the measured line is proportional to the density of resonance fields. The vector sum at resonance yields
$ B_c^2=B^2+h^2+2B h u, quad
  u_*(B,h)=(B_c^2-B^2-h^2)/(2B h). $ <geometry>
For $h<B_c$, each $u in [-1,1]$ corresponds to a single positive resonance field, $B=-h u+sqrt(B_c^2-h^2+h^2u^2)$. The condition $abs(u_*)<=1$ restricts $B$ to $[B_c-h,B_c+h]$. Isotropy gives a uniform density of $1/2$ in $u$ because $dif u=-sin(alpha) dif alpha$. The density in $B$ is therefore $(1/2)abs(partial u_* slash partial B)$ on its support. Absorbing a constant factor of four into the fitted intensity scale gives the implementation's kernel
$ K_delta(B,h) = 1_(abs(B-B_c)<=h) (B^2+B_c^2-h^2)/(h B^2). $ <kernel>
For fixed $h>0$ the kernel is finite at both edges of the support. The divergence of $dif alpha slash dif B$ at a collinear orientation cancels against the angular measure. This derivation treats the signal as a density of resonance fields. Transition-specific excitation, quadrupole effects and intrinsic linewidth are omitted in the benchmark operator.

For $d=abs(B-B_c) in (a,b)$ define $U(d)=integral_d^b f(h)/h dif h$ and $V(d)=integral_d^b (B_c^2-h^2) f(h)/h dif h$. The two wings satisfy
$ g(B_c plus.minus d) &= A[U(d)+(B_c plus.minus d)^(-2)V(d)]+c, \
  g(B_c-d)-g(B_c+d) &= A[(B_c-d)^(-2)-(B_c+d)^(-2)]V(d). $ <wings>
The right-hand side is nonnegative for a nonnegative density. Thus the isotropic model already permits a specific geometric asymmetry. The difference between measurements at matching offsets can be used to check compatibility with this prediction when the effective center is known. The difference tends to zero as $d$ tends to zero for bounded $V$, so using it to estimate $V$ near the center amplifies errors.

Amplitude and background can in principle be separated by a scan covering the line and an exterior interval. The kernel vanishes for $abs(B-B_c)>b$, so the model predicts $g=c$ there. Since $integral_0^infinity K_delta(B,h) dif B=4$ for each $h$, the area of $g-c$ over a window containing $[B_c-b,B_c+b]$ is $4A$. These identities follow from the normalization of the pushforward density for fixed $h$ and the normalization of $f$. A truncated scan need not contain the full support or a baseline interval. The fitted amplitude and background can then compensate for differences in the inferred density, especially its tail.

== Uniqueness with continuous data and ambiguity with finite samples

On the high-field wing, let $G(d)=(g(B_c+d)-c)/A$ for known $A>0$, $c$ and $B_c$. Then $G(d)=integral_d^b k(d,h)f(h) dif h$, where $k(d,h)=K_delta(B_c+d,h)$ for $h>=d$. The smooth part of the kernel has diagonal $k(d,d)=2B_c slash [d(B_c+d)]>0$. Differentiation for a continuous density gives
$ f(d)=-G'(d)/k(d,d) + integral_d^b (partial_d k(d,h))/k(d,d) f(h) dif h. $ <volterra-exact>
This is a Volterra equation of the second kind. The ratio in its kernel is bounded on $a<=d<=h<=b$. If two continuous densities produced the same complete wing, their difference $v$ would satisfy $abs(v(d))<=M integral_d^b abs(v(h)) dif h$ for a finite constant $M$. The integral inequality forces $v=0$. This uniqueness statement uses a continuous, noiseless wing and specified nuisance parameters.

Equation @volterra-exact requires differentiating the measured line. In the high-field limit with $h,d << B_c$, one has $k approx 2/h$ and $f(d) approx -d G'(d)/2$. An oscillatory measurement error of fixed amplitude can have a derivative whose amplitude grows with frequency. More generally, on bounded field intervals separated from $B=0$ the kernel is square integrable and defines a compact forward map. Inverting its infinite-dimensional range in an $L^2$ data norm is unstable. The numerical example in Fig. 2 illustrates attenuation of a small-scale density perturbation.

The differentiated equation gives a conditional error bound for complete wings. For two continuous densities with the same nuisance parameters, write $v=f_1-f_2$ and $e=G_1-G_2$. Let $k_min=min_(d in [a,b]) k(d,d)>0$ and let $M$ bound the absolute value of the kernel ratio in @volterra-exact. Then
$ norm(v)_infinity <= exp(M(b-a)) / k_min norm(e')_infinity. $ <conditional>
Indeed, @volterra-exact bounds $abs(v(d))$ by $norm(e')_infinity/k_min+M integral_d^b abs(v(h)) dif h$. Iterating the integral inequality yields the exponential series. The distinction between @conditional and the measured RMSE is the derivative norm on the right. Sparse amplitude samples do not control this norm, and error in the effective center would change the comparison further.

For finite data, even exact intensity samples admit multiple positive normalized densities. Choose $N+2$ smooth bumps with disjoint supports in an interior interval where $f>0$. The conditions of zero integrated mass and zero change at each $B_i$ give $N+1$ homogeneous linear constraints on their coefficients. A nonzero combination exists and can be added with sufficiently small amplitude to preserve positivity. The finite-sample problem consequently requires a rule for selecting among observationally compatible solutions.

#panel("operator_smoothing", [Sensitivity of the forward map to a density perturbation. (a) A smooth unit-mass profile and a unit-mass profile with an added modulation of period 10 mT. Their relative $L^2$ difference is 0.212. (b) Spectra computed using @kernel and scaled by the peak of the smooth case. Their RMS difference is 0.00290. The lower panel shows the spectral difference on an expanded intensity scale. This is a forward calculation with specified densities.]) <fig-operator>

== Extension to anisotropic orientation weights

Consider a conditional direction-cosine density $p(u|h)$ normalized on $[-1,1]$. If the resonance geometry in @geometry is retained, changing the measure in $u$ changes the kernel on its support to
$ K_p(B,h) = K_delta(B,h) [2p(u_*(B,h)|h)]. $ <anisotropy>
The factor of two divides out the isotropic density $1/2$. This adjustment preserves the integrated kernel area for each $h$. For example, the family $2p(u|h)=1-eta+3eta u^2$, $0<=eta<=1$, models two equally weighted preferred directions along the applied field. For $h,d << B_c$ one has $u_* approx -(B-B_c)/h$, so this weight acts primarily on the even part of the spectrum. In the exact geometry, the two wings generally sample unequal values of $u_*^2$ at the same offset. A different mechanism is anisotropy of the shift or quadrupole interaction, which changes the resonance condition itself. Field-swept powder lines in that case require averaging field-dependent transition frequencies and weights. The orientation-weighted kernel was not fitted in the benchmark. @schaefer98 @fieldstep

= Regularized neural inversion

== Positive density and logarithmic field coordinate

Let $L=b-a$ and $x=(h-a)/L$. For $s=0.05$, use the dimensionless coordinate $t(x)=log(1+x/s)/log(1+1/s)$. The network $m_theta$ has two hidden layers of 32 units with hyperbolic tangent activations. It defines
$ v_theta(x) &= x(1-x)^2 "softplus"(m_theta(2t(x)-1)), \
  q_theta(x)&=v_theta(x) / integral_0^1 v_theta(z) dif z, quad
  f_theta(h)=q_theta(x)/L. $ <density>
The taper sets the density to zero at both endpoints and its derivative to zero at $b$. These conditions constrain the solution near the boundary and may bias reconstructions if the measured system has appreciable mass there. The number of interior maxima is free. The implementation uses trapezoidal normalization at the current integration nodes, so unit mass for the continuous network is approached as the quadrature converges.

The logarithmic coordinate allocates a larger interval of $t$ per unit of $h$ near $a$. A curvature penalty applied to the density in that coordinate must account for the change in measure. With $ell=log(1+1/s)$ and $J(x)=dif x slash dif t=ell(s+x)$, set
$ r_theta(t)=J(x(t))q_theta(x(t)), quad
  r_theta(t) dif t=q_theta(x) dif x, quad
  R_2(theta)=integral_0^1 [r_theta''(t)]^2 dif t. $ <curvature>
In terms of derivatives of $q_theta$ with respect to $x$,
$ r_theta''(t)=J^3 q_theta''(x)+3ell J^2 q_theta'(x)+ell^2 J q_theta(x). $ <chain>
The transformation therefore affects both the resolution scale and the form of the penalty. In the implementation, the derivatives follow from automatic differentiation and the integral uses 560 Gauss–Legendre nodes, independently of the nodes used to compute the spectrum.

The penalty imposes a trade-off on narrow peaks. A peak of fixed mass $M$ and width $w$ in $t$, written as $r_w(t)=M w^(-1) phi((t-t_0)/w)$ with $integral phi=1$, has curvature energy $M^2 w^(-5) integral [phi''(z)]^2 dif z$, provided it lies within the interval. This scaling accounts for the difficulty of retaining narrow peaks with a large global curvature weight. In the same coordinate, broader features undergo a smaller penalty at fixed mass. Changing coordinates does not add spectral information, but it changes the preference among profiles that fit the measurements.

== Objective and elimination of amplitude and background

For available original samples $S$, the primary discrepancy is $E_S=abs(S)^(-1)sum_(i in S)(g(B_i)-y_i)^2$. During final fitting, a shape-preserving piecewise cubic Hermite interpolant $P_S$ is constructed on all available measured knots. With evaluation fields $z_j$ and quadrature weights $w_j>=0$ summing to one, set $E_s=sum_j w_j(g(z_j)-P_S(z_j))^2$. The term is a soft constraint on the shape between measured fields. Its target ordinates are deterministic functions of the measured intensities. @fritsch

We also penalize local contrasts of the calculated spectrum. Write $bold(s)_theta=(cal(K)_delta f_theta)(bold(B))$ for the spectral shape at the original field coordinates. The rows of $C$ are normalized three-point residuals from linear interpolation on those coordinates. Hence $C bold(1)=C bold(B)=0$. With $n_C$ rows, the objective is
$ cal(J)(theta,A,c,delta) &= E_S+lambda_s E_s + A^2 R + P_delta, \
  R&=lambda_2 R_2(theta)+lambda_g norm(C bold(s)_theta)_2^2/n_C, \
  P_delta &= lambda_delta(delta/sigma_delta)^2. $ <objective>
The contrast term uses the field coordinates and calculated intensities, including at the held-out coordinates. It provides a constraint on the spectrum and does not directly control curvature of the density. The factor $A^2$ puts the two curvature terms on the intensity scale of the data residual. The center correction is restricted to $abs(delta)<=0.003$ T, with $sigma_delta=0.0015$ T. The nominal center is retained when a regularized reference fit meets the compatibility criterion. Otherwise a scalar correction is considered using the available samples. An inferred correction alone cannot distinguish a physical shift from a field offset or model error.

At fixed $(theta,delta)$, the terms depending on $A,c$ form a nonnegative weighted least-squares problem with a quadratic penalty on $A$. For combined weights normalized to sum to one, let $s_*$ denote the spectral shape on the combined sample and spline grid, $y_*$ the corresponding targets, and $rho=R/(1+lambda_s)$. The unconstrained minimizer satisfies
$ A = "Cov"_w(s_*,y_*) / ("Var"_w(s_*)+rho), quad
  c="mean"_w(y_*)-A "mean"_w(s_*), $ <projection>
when the denominator is positive. If the minimizer is outside the nonnegative quadrant, the minimum is attained on one of its two axes. Comparing the interior and boundary candidates eliminates $A,c$ from the network optimization. The remaining problem is nonconvex in $theta$.

== Exact cell integration and an error bound

The discontinuity in @kernel at $h=abs(B-B_c)$ can lie inside an integration cell. Let $I_Delta f_theta=sum_j f_theta(h_j)phi_j(h)$ be the piecewise-linear interpolant on a grid with maximum step $Delta$. In the cell quadrature, the integration is split at the support boundary and the contributions of $phi_j$ are evaluated analytically. With $d_i=abs(B_i-B_c)$,
$ Q_(i j)=integral_max(a,d_i)^b K_delta(B_i,h)phi_j(h) dif h, $ <cell>
with zero contribution if $d_i>b$. The integral is exact for $I_Delta f_theta$. The error for a twice continuously differentiable density satisfies
$ abs((cal(K)_delta f_theta)(B_i) - (Q bold(f)_theta)_i)
  <= Delta^2/8 norm(f_theta'')_infinity integral_a^b abs(K_delta(B_i,h)) dif h. $ <bound>
Here $bold(f)_theta$ is the vector of density values at $h_j$. The bound follows from the interpolation remainder on each cell and the triangle inequality. Its curvature factor can be large for a narrow peak. It quantifies quadrature error for a fixed profile and gives no bound on density error from a measured spectral residual.

The numerical check reevaluates the same density with its weights and normalization frozen, keeping $A,c$ fixed. The resulting RMS change in intensity isolates grid dependence from optimization. If the change exceeds the tolerance, the inverse problem is solved again on a finer grid. This second optimization is needed because several densities may give comparable predictions on the refined grid. Choosing the smoothest candidate within a common misfit allowance limits the extent to which finer quadrature introduces additional structure in the recovered density.

== Selection and final fitting

The inputs are the field samples, their intensity values, the nominal field and common grids of regularization parameters. The output is $f_theta$ and its calculated spectrum. The procedure is as follows.

+ Estimate the noise and scale on the available fitting samples and assess the nominal center. Use a discretized nonnegative solution to initialize a fresh network.
+ Optimize the regularized objective with Adam followed by L-BFGS. Screen the curvature and spline weights by internal cross-validation and a validation subset. Retain the smallest curvature among candidates satisfying the training and validation misfit allowances.
+ Refit on the requested subset with exact PCHIP through its knots. Compare a fresh fit with continuation from stronger regularization. Check the integral on finer grids. When refinement is triggered, compare converged candidates across regularization weights using a common spectral misfit criterion. Use a fresh start where continuation fails to reach the target misfit.
+ For a full reconstruction, use all observations. For held-out evaluation, repeat the final fit on the union of the training and validation subsets and compute the error only at the retained test samples.

The training filter allows mean squared error up to $tau^2 max(E_min,hat(sigma)^2)+sigma_"mod"^2$, where $E_min$ is the best available training error, $hat(sigma)$ is the noise estimate, $tau=3$, and $sigma_"mod"=0.002$ relative to the training peak. The validation allowance also accounts for the variation of the estimated error. After refinement, the misfit ceiling is the greater of the best refined training error and the prior fit's error on the same samples, plus a noise and model-error allowance. These rules select candidates by empirical discrepancy. They are shared across temperatures and do not imply convergence of the optimizer to a global minimum.

= Evaluation

== Data, comparison procedure and criteria

The experimental series consists of 22 field sweeps of #lithium in #compound from 3.5 to 25 K, with 27–71 field samples per sweep. The intensity is obtained from the integrated spin echo. The reported normalization divides each original sweep by its peak magnitude. In each complete block of five sorted field samples, one is assigned to validation and one to testing. The nearest available non-test point to $B_0$ is assigned to training by exchanging it with a training point when necessary. Internal validation uses three folds stratified by absolute field offset. Some archived runs reuse hyperparameter results from a previous fit on the same split.

Held-out intensities are excluded from spline construction and direct fitting of the held-out predictor. The initial normalization of the real sweeps uses the full sweep, so the scale itself can depend on a held-out value. The split evaluates interpolation across held-out fields in a development series. It does not evaluate prediction of a new sweep or temperature.

The nine synthetic densities cover Gaussian and Lorentzian peaks, their mixture, two and three Gaussian peaks, a peak near the low-field boundary, a step, a delta-like peak, and a narrow peak combined with a broad component. The generator uses the isotropic operator on a 70-node local-field grid with trapezoidal weights and 111 observation fields between 0.50 and 0.95 T. The delta-like density is a sampled Gaussian with a standard deviation of 0.55 grid spacings. One realization per profile is obtained by adding independent Gaussian noise with standard deviation 0.005 after normalizing the clean spectrum to peak height one. The neural fits use cell integration for the experimental series and a trapezoidal rule for this synthetic series.

The reference minimizes $norm(K bold(v)+c bold(1)-bold(y))_2^2 +lambda norm(D_2 bold(v))_2^2$ with $bold(v)>=0$ and a free constant $c$. Here $K$ evaluates @kernel at 70 nodes with the nominal center, and $D_2$ contains second differences with the boundary rows of the original implementation. The regularization weight is selected by the original generalized cross-validation (GCV) score on a logarithmic grid from $10^0$ to $10^10$. Its effective degrees of freedom are approximated from the singular values of $K$ using the ridge-filter trace. This trace does not account for the second-difference penalty, the free background, or the active constraints. The comparison measures the combined effect of each inversion procedure. @golub

Spectral accuracy is evaluated by $"RMSE"_U=(abs(U)^(-1)sum_(i in U)(g(B_i)-y_i)^2)^(1/2)$ for the full or held-out index set $U$. Where a ground-truth density is available, we report $norm(hat(f)-f)_2 slash norm(f)_2$ using trapezoidal weights on the common 70-node grid. For comparisons between repeated fits, we use the one-dimensional Wasserstein distance $W_1=integral_a^b abs(hat(F)(h)-F(h)) dif h$, where $F$ and $hat(F)$ are cumulative probabilities. The location, width and reproducibility of peaks and the mass in the right tail are additional shape diagnostics.

== Grid sensitivity at 14 K

For one earlier fit at 14 K, the full-spectrum RMSE was 0.00202 on its training grid of 70 local-field nodes. Reevaluating the same network on 4481 nodes raised the RMSE to 0.01436 (Fig. 3). The mass of the continuous density differed from one by about 0.6%. At finer resolution, the largest changes appeared near the center of the predicted line. A second fit, trained on 561 nodes with stronger curvature regularization, gave RMSE values of 0.002217 on its training grid and 0.002224 on the finest evaluation grid.

With a small penalty weight, refitting on a fine grid reduced the discrepancy while allowing multiple reconstructed peaks. This control separates adequacy of the forward discretization from selection of a density on that grid. In v9.11, the refinement trigger applies the same test to each spectrum. The 14 K control motivated the trigger and does not establish how many physical components the sample has.

#panel("quadrature", [Full-spectrum RMSE at 14 K when the integral of each of two fitted networks is reevaluated on different grids. Filled symbols mark the training grids. The network weights, amplitude, background and normalization are fixed along each curve. Values are taken from the archived grid control.]) <fig-quadrature>

== Spectral error and density recovery

#figure(table(columns: (1fr, auto, auto, auto), align: (left, right, right, right),
    table.header([*Criterion*], [*Tikhonov*], [*Neural*], [*Lower neural error*]),
    [Experimental, held-out RMSE], [0.03608], [0.01523], [19 / 22],
    [Experimental, full-fit RMSE], [0.02389], [0.00549], [22 / 22],
    [Synthetic, held-out RMSE], [0.00692], [0.00758], [5 / 9],
    [Synthetic, relative density error], [0.1300], [0.1382], [4 / 9],
  ), caption: [Arithmetic means of per-spectrum errors and counts of cases with lower error for the neural procedure. Results are from the v9.11 benchmark.]) <tab-results>

Mean held-out RMSE was 0.01523 for the neural method and 0.03608 for Tikhonov, a relative reduction of 58% on this series. The neural method had higher held-out RMSE at 4.5, 5.5 and 7.5 K (Fig. 4). At 7.5 K it gave a full-fit error of 0.01412 compared with 0.03487 for Tikhonov, while the held-out errors were 0.03348 and 0.00843, respectively. The experimental samples have no reference density, so these errors quantify spectral prediction only.

#panel("real_rmse", [Errors on the 22 experimental spectra. (a) Held-out RMSE for fits to the non-test samples. Open rings mark the three temperatures where the neural method gives the larger error. (b) RMSE when each method uses the full spectrum. Both panels have the same intensity-error scale.]) <fig-real>

The synthetic results show that ranking the methods by spectral error can reverse their ranking by density error (Fig. 5). For the Gaussian–Lorentzian mixture, neural held-out RMSE fell from 0.00727 to 0.00569 while its density error rose from 0.0689 to 0.0972 relative to the reference method. The three-peak profile showed the opposite ranking, with density errors of 0.0947 and 0.0573 and held-out RMSE values of 0.00473 and 0.00524 for Tikhonov and the neural procedure, respectively. The delta-like peak yielded relative density errors of 0.4932 and 0.5478. The average over all synthetic cases favors Tikhonov on both metrics (Table 1).

#panel("synthetic_errors", [Ratios of neural to Tikhonov errors in nine simulations. (a) Relative $L^2$ density error after fitting the full spectrum. (b) Held-out spectral RMSE. The dashed line at one indicates equal errors. Circles denote lower neural error and squares denote higher neural error.]) <fig-synth>

= Discussion

== Changes to the model and repeatability

Early experiments used Fourier inputs, Gaussian features and spline parameterizations of the density. A two-network formulation introduced an independent approximation to the measured spectrum with a penalty for disagreement with the integral. The final formulation removes this degree of freedom by evaluating @forward for every candidate density. Earlier variants with a local pilot-based curvature weight and fixed numbers of maxima constrained the recovered shapes through assumptions that were difficult to verify on experimental samples. The retained formulation estimates the shape with a global curvature penalty in the transformed coordinate. It controls the tails through the endpoint taper and the misfit criterion. A separate tail-moment penalty was tested, with zero weight in the reported main runs.

In the v9.12 exploratory runs, gradient norms and their alignment with the data gradient were monitored to assess the interaction between loss terms. Motivated by adaptive weights for PINN training, the method temporarily rescales the nonzero regularizers early in Adam and restores the original objective before the final optimization stage. In paired runs on three experimental spectra and two simulated spectra with a reduced optimization budget, the largest reported change in held-out RMSE was 0.00015. The number of comparisons and the reduced budget limit inference about the effect of rescaling on the full benchmark. @wang

Independent restarts and added-noise runs were also used to assess repeatability at fixed hyperparameters and forward operator. Their purpose is sensitivity analysis, with independent fits motivated by ensemble methods. For the delta-like case, the distances of repeated fits from the reference neural fit ranged from about $2.5 times 10^(-5)$ to $4.0 times 10^(-5)$ T. The latter fit differed from the true density by about $1.26 times 10^(-3)$ T in $W_1$. Repetition under the specified perturbations can therefore coexist with systematic reconstruction error. These runs do not provide calibrated uncertainty intervals. @ensembles

== Angular anisotropy and physical interpretation

Application of the orientation weight in @anisotropy would require independent information on the powder texture or a comparison between sample orientations. Otherwise the unknown weight and radial density would both have to be inferred from the same finite set of spectral samples. The sign constraint in @wings can first be checked against measurements at matching offsets with the uncertainty in the effective center included.

For $h>=B_c$ the resonance geometry requires the full support condition $abs(B-h)<=B_c<=B+h$. The map from an orientation to the resonance field can have more than one positive branch, so this domain requires its own field-swept signal model. Additional linewidth can also be introduced by calibrating a broadening function independently. Separate inversions of both wings, comparison across excitation frequencies, and estimates of the mean and spread of the recovered field would provide tests of the model. At a single frequency the inferred radial density does not uniquely specify the magnetic structure or the number of phases.

== Scope of the comparison

The reported experimental reduction involves the network, quadrature, regularization, center treatment and background constraints together. A controlled comparison of representations would use the same forward matrix, background model, scale derived from fitting samples, and validation strategy. The synthetic spectra share the inversion's physical assumptions and use one noise draw per profile. An independently discretized generator, multiple noise and split realizations, and a separate experimental series would test robustness of the reported differences. Comparing moments or interval masses across temperatures would also require propagating uncertainty in the operator and nuisance parameters.

= Conclusion

The method represents a positive local-field density by a neural network and calculates its powder NMR spectrum through a physical integral operator. The logarithmic-coordinate regularizer controls the curvature of the transformed density, and the fixed-profile quadrature test identifies grid-dependent spectral errors. On the experimental series the procedure gave lower held-out spectral error in 19 of 22 sweeps than the reference Tikhonov procedure. On synthetic profiles the density error improved in four of nine cases. Resolving the distribution, particularly its narrow peaks, requires evidence beyond the spectral residual.

*Data and code availability.* The field sweeps, benchmark reports and implementation are available in the #link("https://github.com/VKurdukov/NMR_Diplom")[NMR_Diplom repository]. The main results use the archived v9.11 implementation (`137f318309fb`). The figure script and editable manuscript are included in the repository's `article/` directory.

#bibliography("references.bib", style: "ieee", title: "References")
