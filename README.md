# Open-loop control of the chaotic Lorenz system: adjoint vs EnVar

We look for a time-dependent forcing `u(t; θ)` that reduces the chaotic
fluctuations of the Lorenz-63 system over a horizon `T`. Two optimisation
methods are compared:

- **Adjoint**: gradient in the full parameter space from a backward adjoint solve, then L-BFGS-B.
- **EnVar**: optimisation in a small subspace spanned by the leading modes of a
  prior covariance `B`, with a finite-difference ensemble gradient (forward solves only).

The interesting regime is long horizons. The system is chaotic (Lyapunov time ≈ 1.1),
so the adjoint gradient grows like `exp(λ T)` and becomes unusable after a few tens
of time units. EnVar does not differentiate the trajectory and keeps working: at
`T = 100` it reduces the cost to about 10% of the uncontrolled value.

## Problem

```
ẋ = σ(y − x)      + u_x(t; θ)
ẏ = x(ρ − z) − y  + u_y(t; θ)          (σ, ρ, β) = (10, 28, 8/3)
ż = xy − βz       + u_z(t; θ)
```

The forcing is open-loop (it depends on `t` and `θ` only). Available controls:

- `single`: `u_i = A_i sin(ω_i t + φ_i)` (9 parameters)
- `ampphase`: `u_i = Σ_m A_{i,m} sin(m ω0 t + φ_{i,m})` (6M parameters)
- `sincos`: `u_i = Σ_m a_{i,m} sin(m ω0 t) + b_{i,m} cos(m ω0 t)` (6M parameters)

Cost, with `q' = q − mean(q)` after discarding the first 20% of the window:

```
J(θ) = J_f + J_p
J_f  = ½ mean_t( q'ᵀ q' )                     fluctuation energy
J_p  = ½ (θ − θ_e)ᵀ B⁻¹ (θ − θ_e)             prior (θ_e = no forcing)
```

EnVar writes `θ = θ_e + E w`, where `E` holds the `N_e` leading modes of `B`. The
prior then becomes `½ (N_e − 1) wᵀw`, and the gradient is estimated from `N_e`
perturbed forward runs:

```
∇_w J ≈ Yᵀ H + (N_e − 1) w,     Y[:,k] = [H(θ + ε E_k) − H(θ)] / ε,     H_i = rms(q'_i)
```

## Installation

```bash
git clone <this-repo-url>
cd lorenz-envar-adjoint
pip install -r requirements.txt        # numpy, scipy, matplotlib
```

## Layout

```
lorenz_opt/     library: controls, model (cost, B, E), adjoint, envar, plotting
runners/        scripts to run (all accept --help)
data/           initial state on the attractor + optimal parameters of the T=100 case
figures/        figures shown in this README
results/        outputs of the runners (created automatically, git-ignored)
```

## How to run

Run the scripts from the repository root:

```bash
# 1. initial state on the attractor (spin-up from (1,1,1))
python runners/01_initial_condition.py

# 2. check the adjoint gradient against finite differences at small T
python runners/02_fd_adjoint_check.py

# 3. initial gradient norm vs horizon T: adjoint blows up, EnVar stays bounded
python runners/03_gradient_vs_horizon.py --T 2 5 10 30

# 4. optimise with adjoint and EnVar for a few horizons
python runners/04_adjoint_vs_envar.py --T 2 10

# 5. EnVar at T = 100 with a 5-harmonic control: re-evaluate the saved optimum ...
python runners/05_envar_best_T100.py
#    ... or optimise from scratch (long run)
python runners/05_envar_best_T100.py --optimise
```

Each runner writes a few files (PNG figures and one CSV/JSON summary) to
`results/<runner>/`. Runner 5 should print `J/J0 ≈ 0.10`.

The main parameters (horizon `--T`, covariance scale `--cov-scale`, ensemble size
`--n-ens`, finite-difference step `--eps-fd`, ...) can be set from the command line.
The library can also be used directly:

```python
from lorenz_opt import make_control, build_covariance_from_control, build_E_from_covariance, EnVarOptimiser

control = make_control("ampphase", M=5, omega0=0.5)
B, _, _ = build_covariance_from_control(control, scale=12.0)
E, _ = build_E_from_covariance(B, n_modes=9)
opt = EnVarOptimiser(control.theta_center, E, tf=30.0, eps_fd=1e-2, control=control)
res = opt.optimise(maxiter=20)
theta_opt = opt.theta_from_w(res.x)
```

## Figures

**Initial condition** (runner 1): the uncontrolled trajectory, started from the
attractor state used in all runs.

![initial condition](figures/initial_condition.png)

**Gradient vs horizon** (runner 3): the adjoint gradient grows like `exp(λT)`,
while the EnVar estimate stays bounded.

![gradient vs horizon](figures/gradient_vs_horizon.png)

**EnVar at T = 100** (runner 5): uncontrolled (black) vs controlled (red).
The fluctuation energy drops by about 95%.

![EnVar T=100](figures/envar_T100_xyz.png)

<img src="figures/envar_T100_phase.png" width="380" alt="x-z phase portrait">

## Notes

- At small `T` the adjoint gradient matches finite differences to about 1e-3–1e-2.
- Forward solves use `DOP853` (`rtol = 1e-10`). The time step `dt` only sets how
  often samples are saved for the cost.
- No hard bounds are placed on `θ`. Large controls are penalised only by the prior,
  so always look at `J_f` and `J_p` separately.
