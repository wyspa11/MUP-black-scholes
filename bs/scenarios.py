import numpy as np
from PyMPDATA_examples.Arabas_and_Farhat_2020.simulation import Simulation

from bs.analytic import call_delta, call_gamma
from bs.cn import price_cn
from bs.greeks import grid_greeks
from bs.mpdata import CallSettings

SCENARIOS = {
    "A": dict(settings=dict(C_opt=0.0025), nt=10, methods=("CN", "CN+R")),
    "B": dict(settings=dict(T=0.1, C_opt=0.01), nt=None, methods=("MPDATA", "CN", "CN+R")),
    "C": dict(settings=dict(T=0.1, C_opt=0.005), nt=None, methods=("MPDATA", "CN", "CN+R")),
}
WINDOW = (0.8, 1.25)


def run_scenario(name):
    spec = SCENARIOS[name]
    s = CallSettings(**spec["settings"])
    sim = Simulation(s)
    nt = spec["nt"] or sim.nt
    dx = float(np.log(sim.S[1] / sim.S[0]))
    solvers = {
        "MPDATA": lambda: sim.run(2),
        "CN": lambda: price_cn(sim.S, s.K, s.T, s.r, s.sigma, nt),
        "CN+R": lambda: price_cn(sim.S, s.K, s.T, s.r, s.sigma, nt, 2),
    }
    return dict(
        settings=s,
        S=sim.S,
        nt=nt,
        dx=dx,
        d=s.sigma**2 / 2 * s.T / nt / dx**2,
        V={m: solvers[m]() for m in spec["methods"]},
    )


def window_greeks(S, V, s):
    x, delta, gamma = grid_greeks(S, V)
    m = (x >= WINDOW[0] * s.K) & (x <= WINDOW[1] * s.K)
    return x[m], delta[m], gamma[m]


def greek_metrics(S, V, s):
    x, delta, gamma = window_greeks(S, V, s)
    gamma_ref = call_gamma(x, s.K, s.T, s.r, s.sigma)
    err_g = float(np.abs(gamma - gamma_ref).max())
    g_max = gamma.max()
    peaks = (gamma[1:-1] > gamma[:-2]) & (gamma[1:-1] > gamma[2:]) & (gamma[1:-1] > 1e-3 * g_max)
    return dict(
        err_delta=float(np.abs(delta - call_delta(x, s.K, s.T, s.r, s.sigma)).max()),
        err_gamma=err_g,
        err_gamma_rel=err_g / float(gamma_ref.max()),
        gamma_min=float(gamma.min()),
        gamma_peak=float(g_max),
        n_peaks=int(peaks.sum()),
        delta_monotone=bool(np.diff(delta).min() >= -1e-6),
    )


def metrics_table(names=tuple(SCENARIOS)):
    rows = []
    for name in names:
        run = run_scenario(name)
        for method, V in run["V"].items():
            rows.append(dict(scenario=name, method=method, nt=run["nt"], d=run["d"], **greek_metrics(run["S"], V, run["settings"])))
    return rows
