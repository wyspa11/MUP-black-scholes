import time

import numpy as np
from PyMPDATA_examples.Arabas_and_Farhat_2020.simulation import Simulation

from bs.analytic import call_price
from bs.cn import price_cn
from bs.convergence import C_OPTS
from bs.errors import l2_error
from bs.mpdata import CallSettings

KAPPA = 4.0
METHODS = ("MPDATA", "CN", "CN+R")


def cpu_times(prepare, compute, repeats=5):
    result = compute(prepare())
    times = []
    for _ in range(repeats):
        obj = prepare()
        t0 = time.perf_counter()
        result = compute(obj)
        times.append(time.perf_counter() - t0)
    return np.array(times), result


def rannacher_nt(sim, kappa=KAPPA):
    return int(np.ceil(sim.settings.T / (kappa * np.log(sim.S[1] / sim.S[0]))))


def cost_series(C_opts=C_OPTS, repeats=5, kappa=KAPPA):
    records = []
    for C_opt in C_opts:
        settings = CallSettings(C_opt=C_opt)
        sim = Simulation(settings)
        s = settings
        bs = call_price(sim.S, s.K, s.T, s.r, s.sigma)
        nt_r = rannacher_nt(sim, kappa)
        variants = (
            ("MPDATA", sim.nt, lambda: Simulation(settings), lambda o: o.run(2)),
            ("CN", sim.nt, lambda: sim, lambda o: price_cn(o.S, s.K, s.T, s.r, s.sigma, o.nt)),
            ("CN+R", nt_r, lambda: sim, lambda o: price_cn(o.S, s.K, s.T, s.r, s.sigma, nt_r, 2)),
        )
        for method, nt, prepare, compute in variants:
            times, V = cpu_times(prepare, compute, repeats)
            records.append(
                dict(
                    method=method,
                    dx=float(np.log(sim.S[1] / sim.S[0])),
                    nx=sim.nx,
                    nt=nt,
                    err=l2_error(sim.S, V, bs),
                    time=float(np.median(times)),
                    times=times,
                )
            )
    return records


def pick(records, method, key="time"):
    rows = sorted((r for r in records if r["method"] == method), key=lambda r: r["dx"])
    return np.array([r["dx"] for r in rows]), np.array([r[key] for r in rows]), np.array([r["err"] for r in rows])


def time_at_error(records, method, target=1e-3):
    _, t, err = pick(records, method)
    order = np.argsort(err)
    return float(np.exp(np.interp(np.log(target), np.log(err[order]), np.log(t[order]))))
