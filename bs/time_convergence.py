import numpy as np
from PyMPDATA_examples.Arabas_and_Farhat_2020.simulation import Simulation

from bs.analytic import call_price
from bs.cn import price_cn
from bs.convergence import empirical_order
from bs.errors import l2_error
from bs.mpdata import CallSettings, price_mpdata_nt

C_OPT = 0.0025
NTS = np.unique(np.round(np.geomspace(5, 2000, 10)).astype(int))
NT_REF = 20000
MPDATA_L2 = (2, 4, 8, 16)
MPDATA_L2_REF = 128
MPDATA_L2_MIN = 2


def grid(C_opt=C_OPT):
    sim = Simulation(CallSettings(C_opt=C_opt))
    return sim, float(np.log(sim.S[1] / sim.S[0]))


def nt_for_l2(sim, dx, l2):
    s = sim.settings
    return int(round(s.T * s.sigma**2 * l2 / dx**2))


def time_series(C_opt=C_OPT, nts=NTS):
    sim, dx = grid(C_opt)
    s, S = sim.settings, sim.S
    bs = call_price(S, s.K, s.T, s.r, s.sigma)
    cn = lambda nt, n: price_cn(S, s.K, s.T, s.r, s.sigma, nt, n)
    runs = [("CN", nt, cn(nt, 0)) for nt in nts]
    runs += [("CN+R", nt, cn(nt, 2)) for nt in nts]
    runs += [("MPDATA", nt, price_mpdata_nt(sim, nt)) for nt in (nt_for_l2(sim, dx, l2) for l2 in MPDATA_L2)]
    refs = {"CN": cn(NT_REF, 2), "MPDATA": price_mpdata_nt(sim, nt_for_l2(sim, dx, MPDATA_L2_REF))}
    refs["CN+R"] = refs["CN"]
    return [
        dict(
            method=method,
            nt=int(nt),
            dt=s.T / nt,
            d=s.sigma**2 / 2 * s.T / nt / dx**2,
            err_time=l2_error(S, V, refs[method]),
            err_bs=l2_error(S, V, bs),
        )
        for method, nt, V in runs
    ]


def pick(records, method, key="err_time", d_max=np.inf):
    rows = sorted((r for r in records if r["method"] == method and r["d"] <= d_max), key=lambda r: r["dt"])
    return np.array([r["dt"] for r in rows]), np.array([r[key] for r in rows])


def time_order(records, method, d_max=np.inf):
    return empirical_order(*pick(records, method, d_max=d_max))
