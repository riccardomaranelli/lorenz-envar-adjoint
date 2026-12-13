"""Spin up the uncontrolled Lorenz system to obtain an initial state on the attractor.

Starting from (1, 1, 1) the uncontrolled system is advanced for T_spin = 40;
the final state is the production initial condition used by all other runners
(a copy is shipped in data/attractor_initial_state_xyz.txt).

    python runners/01_initial_condition.py [--spinup 40] [--write-data]
"""

import argparse

import numpy as np

from _common import ATTRACTOR_STATE_FILE, out_dir, save_json
from lorenz_opt import BASELINE, solve_lorenz
from lorenz_opt.plotting import plot_overlay


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spinup", type=float, default=40.0)
    p.add_argument("--dt", type=float, default=1e-3)
    p.add_argument("--rho", type=float, default=28.0)
    p.add_argument("--write-data", action="store_true",
                   help="overwrite data/attractor_initial_state_xyz.txt with the new state")
    a = p.parse_args()

    out = out_dir("01_initial_condition")
    t, q = solve_lorenz(BASELINE.theta_center, rho=a.rho, tf=a.spinup, dt=a.dt,
                        state0=[1.0, 1.0, 1.0])
    state = q[:, -1]
    print("attractor state:", np.array2string(state, precision=10))

    saved = np.loadtxt(ATTRACTOR_STATE_FILE, comments="#")
    print("shipped state:  ", np.array2string(saved, precision=10),
          f"(max abs diff {np.max(np.abs(saved - state)):.2e})")

    save_json(out / "attractor_initial_state.json",
              {"spinup_time": a.spinup, "dt": a.dt, "rho": a.rho,
               "raw_state0": [1, 1, 1], "state0_attractor": state})
    plot_overlay(t, q, None, None, str(out / "fig_spinup_timeseries"))
    if a.write_data:
        np.savetxt(ATTRACTOR_STATE_FILE, state[None, :], fmt="%.16e",
                   header=f"x y z  (state after a T={a.spinup:g} uncontrolled spin-up from (1,1,1), rho={a.rho:g})")
        print("updated", ATTRACTOR_STATE_FILE)
    print("outputs in", out)


if __name__ == "__main__":
    main()
