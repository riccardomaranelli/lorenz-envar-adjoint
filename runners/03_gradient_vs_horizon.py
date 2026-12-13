"""Initial gradient norm vs optimisation horizon T: adjoint vs EnVar.

At theta = theta_e (no forcing) and for each T, computes the adjoint gradient
norm and the EnVar gradient estimate mapped to parameter space. The adjoint
grows like exp(lambda_max T) (chaotic sensitivity); EnVar stays bounded.

    python runners/03_gradient_vs_horizon.py
    python runners/03_gradient_vs_horizon.py --T 2 5 10 30

Outputs: gradient_norms.csv, fig_gradient_vs_horizon.png
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from _common import load_state0, out_dir, save_csv
from lorenz_opt import (EnVarOptimiser, build_covariance_from_control, build_E_from_covariance,
                        cost_and_adjoint_gradient, make_control)
from lorenz_opt.plotting import savefig, set_style, style_axes

LAMBDA_MAX = 0.91  # largest Lyapunov exponent of Lorenz-63 at rho = 28


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, nargs="+", default=[2, 5, 10, 30, 60, 100, 150])
    p.add_argument("--dt", type=float, default=1e-3)
    p.add_argument("--n-ens", type=int, default=9)
    p.add_argument("--eps-fd", type=float, default=1e-3)
    p.add_argument("--cov-scale", type=float, default=1.0)
    a = p.parse_args()

    out = out_dir("03_gradient_vs_horizon")
    state0 = load_state0()
    control = make_control("single")
    B, _, _ = build_covariance_from_control(control, scale=a.cov_scale)
    E, info = build_E_from_covariance(B, a.n_ens)
    B_inv_full = np.linalg.pinv(B, rcond=1e-12)

    rows = []
    for T in a.T:
        adj = cost_and_adjoint_gradient(control.theta_center, tf=T, dt=a.dt, state0=state0,
                                        B_inv=B_inv_full, theta_prior_mean=control.theta_center,
                                        control=control)
        env = EnVarOptimiser(control.theta_center, E, tf=T, dt=a.dt, state0=state0,
                             eps_fd=a.eps_fd, control=control)
        g_env = env.physical_gradient(np.zeros(E.shape[1]), info["eigenvalues"])
        rows.append({"T": T, "adjoint": adj["grad_norm"], "envar": float(np.linalg.norm(g_env))})
        print(f"T={T:6g}  |g_adjoint|={rows[-1]['adjoint']:.4e}  |g_EnVar|={rows[-1]['envar']:.4e}")
        save_csv(out / "gradient_norms.csv", rows)

    T = np.array([r["T"] for r in rows])
    g_adj = np.array([r["adjoint"] for r in rows])
    set_style()
    fig, ax = plt.subplots(figsize=(4.6, 3.1))
    ax.semilogy(T, g_adj, "k-o", mfc="white", ms=4.5, label="Adjoint")
    ax.semilogy(T, [r["envar"] for r in rows], "-s", color="tab:blue", mfc="white", ms=4, label="EnVar")
    ax.semilogy(T, g_adj[0] * np.exp(LAMBDA_MAX * (T - T[0])), "--", color="0.4",
                label=rf"$C e^{{\lambda T}}$, $\lambda={LAMBDA_MAX}$")
    ax.set_xlabel("final time $T$")
    ax.set_ylabel("initial gradient norm")
    style_axes(ax)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(pad=0.4)
    savefig(fig, str(out / "fig_gradient_vs_horizon"))
    print("outputs in", out)


if __name__ == "__main__":
    main()
