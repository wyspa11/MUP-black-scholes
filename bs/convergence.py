import numpy as np
from PyMPDATA_examples.Arabas_and_Farhat_2020.setup1_european_corridor import Settings as CorridorSettings
from PyMPDATA_examples.Arabas_and_Farhat_2020.simulation import Simulation

from bs.errors import l2_error
from bs.mpdata import CallSettings

C_OPTS = np.geomspace(2**-9.5, 2**-6, 6)
CORRIDOR_C_OPTS = np.geomspace(2**-9.5, 2**-6, 5)
L2_OPTS = (2, 4, 8)


def run_series(make_settings, C_opts, l2_opts, n_iters=(1, 2), S_lo=50.0, S_hi=200.0):
    records = []
    for l2_opt in l2_opts:
        for C_opt in C_opts:
            sim = Simulation(make_settings(C_opt=C_opt, l2_opt=l2_opt))
            ref = sim.settings.analytical_solution(sim.S)
            for n in n_iters:
                V = sim.run(n)
                records.append(
                    dict(
                        n_iters=n,
                        l2_opt=l2_opt,
                        C_opt=C_opt,
                        dx=float(np.log(sim.S[1] / sim.S[0])),
                        dt=sim.dt,
                        nt=sim.nt,
                        nx=sim.nx,
                        C=sim.C,
                        l2=sim.l2,
                        err=l2_error(sim.S, V, ref, S_lo, S_hi),
                        err_paper=float(np.sqrt(np.sum((V - ref) ** 2) / sim.nt / V.size)),
                    )
                )
    return records


def empirical_order(h, err):
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])


def select(records, n_iters, l2_opt):
    rows = sorted((r for r in records if r["n_iters"] == n_iters and r["l2_opt"] == l2_opt), key=lambda r: r["dx"])
    return np.array([r["dx"] for r in rows]), np.array([r["err"] for r in rows]), np.array([r["err_paper"] for r in rows])


def orders(records, err_key="err"):
    out = {}
    for n in sorted({r["n_iters"] for r in records}):
        for l2_opt in sorted({r["l2_opt"] for r in records}):
            h, err, err_paper = select(records, n, l2_opt)
            out[n, l2_opt] = empirical_order(h, err if err_key == "err" else err_paper)
    return out


def call_series():
    return run_series(CallSettings, C_OPTS, L2_OPTS)


def corridor_series():
    return run_series(
        lambda C_opt, l2_opt: CorridorSettings(n_iters=2, l2_opt=l2_opt, C_opt=C_opt),
        CORRIDOR_C_OPTS,
        (2,),
        n_iters=(2,),
        S_lo=50.0,
        S_hi=250.0,
    )
