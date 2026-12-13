"""Best long-horizon result: EnVar with a 5-harmonic control at T = 100.

Control: u_i = sum_{m=1..5} A_{i,m} sin(m * 0.5 * t + phi_{i,m})  (30 parameters),
covariance scale gamma_B = 12, N_e = 9 modes, eps_fd = 1e-2, null initial control,
DOP853 (rtol 1e-10) forward solves saved every dt = 0.01.

Default mode re-evaluates the shipped optimal parameters:
    python runners/05_envar_best_T100.py
        -> J0 = 109.526, J_f = 5.521, J_p = 5.517, J/J0 = 0.1008

Full optimisation from scratch (long run):
    python runners/05_envar_best_T100.py --optimise
The adjoint is not attempted here: at T = 100 its gradient norm is ~1e37.
"""

import argparse
from time import perf_counter

import numpy as np

from _common import DATA, load_state0, out_dir, save_json
from lorenz_opt import (EnVarOptimiser, build_covariance_from_control, build_E_from_covariance,
                        compute_total_cost, make_control, solve_lorenz)
from lorenz_opt.plotting import plot_history, plot_overlay, plot_phase_xz


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--optimise", action="store_true", help="run the EnVar optimisation from w = 0")
    p.add_argument("--T", type=float, default=100.0)
    p.add_argument("--dt", type=float, default=0.01)
    p.add_argument("--cov-scale", type=float, default=12.0)
    p.add_argument("--n-ens", type=int, default=9)
    p.add_argument("--eps-fd", type=float, default=1e-2)
    p.add_argument("--maxiter", type=int, default=25)
    a = p.parse_args()

    out = out_dir("05_envar_best_T100")
    state0 = load_state0()
    control = make_control("ampphase", M=5, omega0=0.5)
    B, _, _ = build_covariance_from_control(control, scale=a.cov_scale)
    E, info = build_E_from_covariance(B, a.n_ens)
    th_e = control.theta_center

    def evaluate(theta):
        t, q = solve_lorenz(theta, tf=a.T, dt=a.dt, state0=state0, control=control)
        J, Jf, Jp, *_ = compute_total_cost(t, q, theta, B_inv=info["B_inv"], theta_prior_mean=th_e)
        return t, q, J, Jf, Jp

    t0, q0, J0, *_ = evaluate(th_e)
    print(f"uncontrolled J0 = {J0:.5f}")

    history = None
    if a.optimise:
        tic = perf_counter()
        env = EnVarOptimiser(th_e, E, tf=a.T, dt=a.dt, state0=state0,
                             eps_fd=a.eps_fd, control=control, verbose=True)
        res = env.optimise(maxiter=a.maxiter)
        theta = env.theta_from_w(res.x)
        history = env.history
        print(f"{res.message}  ({perf_counter() - tic:.0f} s, {env.n_getJ} evaluations)")
    else:
        theta = np.loadtxt(DATA / "best_T100_theta_opt.txt")

    t, q, J, Jf, Jp = evaluate(theta)
    J0f = J0  # null control => zero prior term
    print(f"controlled   J = {J:.5f}  (J_f = {Jf:.5f}, J_p = {Jp:.5f})")
    print(f"J/J0 = {J / J0:.5f}   physical ratio J_f/J_f0 = {Jf / J0f:.5f}")

    save_json(out / "summary.json", {"mode": "optimise" if a.optimise else "reevaluate",
                                     "args": vars(a), "J0": J0, "J": J, "J_f": Jf, "J_p": Jp,
                                     "ratio": J / J0, "physical_ratio": Jf / J0f,
                                     "param_names": control.param_names, "theta": theta})
    plot_overlay(t0, q0, t, q, str(out / "fig_T100_xyz"))
    plot_phase_xz(q0, q, str(out / "fig_T100_phase"))
    if history is not None:
        plot_history(history, str(out / "fig_T100_history"), J0=J0)
    print("outputs in", out)


if __name__ == "__main__":
    main()
