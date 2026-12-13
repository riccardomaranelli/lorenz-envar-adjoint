"""Optimise the control with the adjoint and/or EnVar over several horizons T.

For every T both methods start from no forcing (theta = theta_e) and minimise
J = J_f + J_p. The adjoint works on the full theta vector, EnVar on the N_e
leading covariance modes. The adjoint is aborted if its first gradient norm
exceeds --blowup, and skipped for T > --adjoint-max-T.

    python runners/04_adjoint_vs_envar.py --T 2 10
    python runners/04_adjoint_vs_envar.py --methods envar --T 30 60 --cov-scale 12 --eps-fd 1e-2

Outputs: summary.csv, fig_cost_ratio_vs_T.png, T<T>_<method>.png (trajectories)
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from _common import load_state0, out_dir, save_csv
from lorenz_opt import (EnVarOptimiser, build_covariance_from_control, build_E_from_covariance,
                        compute_total_cost, make_control, optimise_with_adjoint, solve_lorenz)
from lorenz_opt.plotting import plot_overlay, savefig, set_style, style_axes


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--methods", nargs="+", default=["adjoint", "envar"], choices=["adjoint", "envar"])
    p.add_argument("--T", type=float, nargs="+", default=[2.0, 10.0])
    p.add_argument("--dt", type=float, default=1e-3)
    p.add_argument("--control", default="single", choices=["single", "ampphase", "sincos"])
    p.add_argument("--M", type=int, default=3, help="harmonics (Fourier controls only)")
    p.add_argument("--omega0", type=float, default=1.0, help="base frequency (Fourier controls only)")
    p.add_argument("--cov-scale", type=float, default=1.0, help="scales the prior std-devs")
    p.add_argument("--n-ens", type=int, default=6)
    p.add_argument("--eps-fd", type=float, default=1e-3)
    p.add_argument("--maxiter", type=int, default=30)
    p.add_argument("--blowup", type=float, default=1e8, help="adjoint abort threshold on |grad|")
    p.add_argument("--adjoint-max-T", type=float, default=40.0)
    a = p.parse_args()

    out = out_dir("04_adjoint_vs_envar")
    control = make_control(a.control, M=a.M, omega0=a.omega0)
    state0 = load_state0()
    B, _, _ = build_covariance_from_control(control, scale=a.cov_scale)
    B_inv_full = np.linalg.pinv(B, rcond=1e-12)
    E, info = build_E_from_covariance(B, a.n_ens)
    th_e = control.theta_center

    def evaluate(theta, T, B_inv):
        t, q = solve_lorenz(theta, tf=T, dt=a.dt, state0=state0, control=control)
        J, Jf, Jp, *_ = compute_total_cost(t, q, theta, B_inv=B_inv, theta_prior_mean=th_e)
        return t, q, J, Jf, Jp

    rows = []
    for T in a.T:
        t0, q0, J0, *_ = evaluate(th_e, T, None)
        print(f"\n=== T = {T:g}   J0 = {J0:.4f}")

        for method in a.methods:
            if method == "adjoint":
                if T > a.adjoint_max_T:
                    print("  adjoint skipped (T > adjoint-max-T)")
                    continue
                theta, _, inf = optimise_with_adjoint(
                    th_e.copy(), maxiter=a.maxiter, blowup_threshold=a.blowup, verbose=False,
                    tf=T, dt=a.dt, state0=state0, B_inv=B_inv_full, theta_prior_mean=th_e,
                    control=control)
                B_inv, note = B_inv_full, ("gradient blow-up" if inf["blowup"] else "")
            else:
                env = EnVarOptimiser(th_e, E, tf=T, dt=a.dt, state0=state0,
                                     eps_fd=a.eps_fd, control=control)
                theta = env.theta_from_w(env.optimise(maxiter=a.maxiter).x)
                B_inv, note = info["B_inv"], ""

            t, q, J, Jf, Jp = evaluate(theta, T, B_inv)
            rows.append({"T": T, "method": method, "J0": J0, "J": J, "J_f": Jf, "J_p": Jp,
                         "ratio": J / J0, "note": note, "theta": " ".join(f"{v:.6g}" for v in theta)})
            print(f"  {method:8s} J/J0 = {J / J0:.4f}  (J_f = {Jf:.3f}, J_p = {Jp:.3f}) {note}")
            plot_overlay(t0, q0, t, q, str(out / f"T{T:g}_{method}"))
        save_csv(out / "summary.csv", rows)

    set_style()
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    for method, style in (("adjoint", "k-o"), ("envar", "r-s")):
        rr = [r for r in rows if r["method"] == method]
        if rr:
            ax.plot([r["T"] for r in rr], [r["ratio"] for r in rr], style, mfc="white", label=method)
    ax.set_xlabel("final time $T$")
    ax.set_ylabel("$J/J_0$")
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout(pad=0.4)
    savefig(fig, str(out / "fig_cost_ratio_vs_T"))
    print("\noutputs in", out)


if __name__ == "__main__":
    main()
