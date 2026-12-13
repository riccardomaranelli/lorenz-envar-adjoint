"""Verify the adjoint gradient against centred finite differences (low T).

At T = 2 (below the predictability limit) the adjoint gradient of J is compared
with g_FD(eps) = [J(theta + eps e_i) - J(theta - eps e_i)] / (2 eps) over a sweep
of eps. Expected: a plateau of relative error ~1e-3..1e-2.

    python runners/02_fd_adjoint_check.py [--params Ax omegax phix] [--T 2]
"""

import argparse

import matplotlib.pyplot as plt
import numpy as np

from _common import load_state0, out_dir, save_csv
from lorenz_opt import (BASELINE, build_covariance_from_control, compute_total_cost,
                        cost_and_adjoint_gradient, solve_lorenz)
from lorenz_opt.plotting import savefig, set_style, style_axes

THETA_REF = np.array([0.5, 0.4, 0.3, 1.2, 0.9, 1.1, 0.2, -0.1, 0.15])
EPS = np.array([1e-10, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 2e-1, 5e-1, 1.0])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--T", type=float, default=2.0)
    p.add_argument("--dt", type=float, default=1e-3)
    p.add_argument("--params", nargs="*", default=["Ax", "omegax", "phix"],
                   help=f"subset of {BASELINE.param_names}")
    p.add_argument("--attractor-state", action="store_true",
                   help="start from the attractor state instead of the legacy (1,1,1)")
    a = p.parse_args()

    out = out_dir("02_fd_adjoint_check")
    control = BASELINE
    B, _, _ = build_covariance_from_control(control, scale=1.0)
    kw = dict(tf=a.T, dt=a.dt, state0=load_state0(legacy=not a.attractor_state),
              B_inv=np.linalg.pinv(B, rcond=1e-12),
              theta_prior_mean=control.theta_center, control=control)

    ref = cost_and_adjoint_gradient(THETA_REF, **kw)
    g_adj = ref["grad"]
    print(f"J = {ref['J']:.10e}  (J_f = {ref['J_f']:.6e}, J_p = {ref['J_p']:.6e})")

    def J(theta):  # forward-only cost evaluation
        t, q = solve_lorenz(theta, tf=kw["tf"], dt=kw["dt"], state0=kw["state0"], control=control)
        return compute_total_cost(t, q, theta, B_inv=kw["B_inv"],
                                  theta_prior_mean=kw["theta_prior_mean"])[0]

    rows = []
    set_style()
    fig, ax = plt.subplots(figsize=(5.0, 3.3))
    for name in a.params:
        i = control.param_names.index(name)
        errs = []
        for eps in EPS:
            e = np.zeros(9)
            e[i] = eps
            g_fd = (J(THETA_REF + e) - J(THETA_REF - e)) / (2 * eps)
            err = abs(g_fd - g_adj[i]) / abs(g_adj[i])
            errs.append(err)
            rows.append({"parameter": name, "eps": eps, "adjoint": g_adj[i],
                         "central_fd": g_fd, "rel_error": err})
        k = int(np.argmin(errs))
        print(f"{name:7s} adjoint={g_adj[i]: .8e}  best rel. error={errs[k]:.2e} at eps={EPS[k]:.0e}")
        ax.loglog(EPS, errs, marker="o", ms=3.5, label=name)
    ax.set_xlabel(r"$\epsilon$")
    ax.set_ylabel("relative error  |FD - adjoint| / |adjoint|")
    style_axes(ax)
    ax.legend(frameon=False)
    fig.tight_layout(pad=0.4)
    savefig(fig, str(out / f"fig_fd_adjoint_relative_error_T{a.T:g}"))
    save_csv(out / "fd_adjoint_check.csv", rows)
    print("outputs in", out)


if __name__ == "__main__":
    main()
