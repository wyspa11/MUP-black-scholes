import time

import numba
import numpy as np
from scipy.stats import norm
from PyMPDATA import Options
from PyMPDATA.boundary_conditions import Extrapolated
from PyMPDATA_examples.Arabas_and_Farhat_2020.options import OPTIONS
from PyMPDATA_examples.Arabas_and_Farhat_2020.setup1_european_corridor import Settings as CorridorSettings
from PyMPDATA_examples.Arabas_and_Farhat_2020.simulation import Simulation
from PyMPDATA_examples.utils.financial_formulae import Black_Scholes_1973 as bs73


# %% Analityka BS i greki


def _d1(S, K, T, r, sigma):
    return (np.log(S / K) + (r + sigma**2 / 2) * T) / (sigma * np.sqrt(T))


def call_price(S, K, T, r, sigma):
    S = np.asarray(S, dtype=float)
    return np.asarray(bs73.c_euro(S, K, T, r, r, sigma))


def put_price(S, K, T, r, sigma):
    S = np.asarray(S, dtype=float)
    return np.asarray(bs73.p_euro(S, K, T, r, r, sigma))


def call_delta(S, K, T, r, sigma):
    S = np.asarray(S, dtype=float)
    return norm.cdf(_d1(S, K, T, r, sigma))


def call_gamma(S, K, T, r, sigma):
    S = np.asarray(S, dtype=float)
    return norm.pdf(_d1(S, K, T, r, sigma)) / (S * sigma * np.sqrt(T))


# %% MPDATA


class CallSettings:
    amer = False

    def __init__(self, *, K=100.0, sigma=0.2, r=0.05, T=1.0, S_min=10.0, S_max=1000.0, C_opt=0.01, l2_opt=2):
        self.K = K
        self.sigma = sigma
        self.r = r
        self.T = T
        self.S_min = S_min
        self.S_max = S_max
        self.C_opt = C_opt
        self.l2_opt = l2_opt
        self.S_match = K

    def payoff(self, S):
        return np.exp(-self.r * self.T) * np.maximum(S - self.K, 0.0)

    def analytical_solution(self, S):
        return call_price(S, self.K, self.T, self.r, self.sigma)


def price_mpdata(settings, n_iters):
    sim = Simulation(settings)
    V = sim.run(n_iters)
    return sim.S, V, sim


def price_mpdata_nt(sim, nt):
    s = sim.settings
    dt = s.T / nt
    dx = np.log(sim.S[1] / sim.S[0])
    solver = Simulation._factory(
        options=Options(**OPTIONS),
        advectee=s.payoff(sim.S),
        advector=(s.sigma**2 / 2 - s.r) * dt / dx,
        boundary_conditions=(Extrapolated(),),
    )
    solver.advance(nt, mu_coeff=(s.sigma**2 * dt / dx**2 / 2,))
    return solver.advectee.get()


# %% Crank–Nicolson


@numba.njit
def cn_march(u, S, K, r, dt, nt, n_rannacher, d, ell, p):
    n = u.size
    cp, inv, dp = np.zeros(n), np.ones(n), np.zeros(n)
    for i in range(1, n - 1):
        inv[i] = 1.0 / (1 + d + ell / 2 * cp[i - 1])
        cp[i] = -p / 2 * inv[i]
    tau = 0.0
    for k in range(nt):
        sub = 2 if k < n_rannacher else 1
        for _ in range(sub):
            tau += dt / sub
            for i in range(1, n - 1):
                rhs = u[i] if sub == 2 else ell / 2 * u[i - 1] + (1 - d) * u[i] + p / 2 * u[i + 1]
                dp[i] = (rhs + ell / 2 * dp[i - 1]) * inv[i]
            u[n - 1] = S[n - 1] * np.exp(r * tau) - K
            for i in range(n - 2, 0, -1):
                u[i] = dp[i] - cp[i] * u[i + 1]
            u[0] = 0.0
    return u


def price_cn(S, K, T, r, sigma, nt, n_rannacher=0):
    S = np.asarray(S, dtype=float)
    steps = np.diff(np.log(S))
    dx = steps[0]
    assert np.allclose(steps, dx, rtol=1e-9, atol=0)
    dt = T / nt
    d = sigma**2 / 2 * dt / dx**2
    C = (sigma**2 / 2 - r) * dt / dx
    u = cn_march(np.maximum(S - K, 0.0), S, float(K), float(r), dt, int(nt), int(n_rannacher), d, d + C / 2, d - C / 2)
    return np.exp(-r * T) * u


def price_cn_on(sim, n_rannacher=0):
    s = sim.settings
    return price_cn(sim.S, s.K, s.T, s.r, s.sigma, sim.nt, n_rannacher)


# %% Greki z siatki i błąd L2


def grid_greeks(S, V):
    S = np.asarray(S, dtype=float)
    V = np.asarray(V, dtype=float)
    steps = np.diff(np.log(S))
    dx = steps[0]
    assert np.allclose(steps, dx, rtol=1e-9, atol=0)
    first = (V[2:] - V[:-2]) / (2 * dx)
    second = (V[2:] - 2 * V[1:-1] + V[:-2]) / dx**2
    s = S[1:-1]
    return s, first / s, (second - first) / s**2


def l2_error(S, V_num, V_ref, S_lo=None, S_hi=None, K=100.0):
    S_lo = K / 2 if S_lo is None else S_lo
    S_hi = 2 * K if S_hi is None else S_hi
    mask = (S >= S_lo) & (S <= S_hi)
    return float(np.sqrt(np.mean((np.asarray(V_num)[mask] - np.asarray(V_ref)[mask]) ** 2)))


# %% Zbieżność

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
                    )
                )
    return records


def empirical_order(h, err):
    return float(np.polyfit(np.log(h), np.log(err), 1)[0])


def select(records, n_iters, l2_opt):
    rows = sorted((r for r in records if r["n_iters"] == n_iters and r["l2_opt"] == l2_opt), key=lambda r: r["dx"])
    return np.array([r["dx"] for r in rows]), np.array([r["err"] for r in rows])


def orders(records):
    out = {}
    for n in sorted({r["n_iters"] for r in records}):
        for l2_opt in sorted({r["l2_opt"] for r in records}):
            out[n, l2_opt] = empirical_order(*select(records, n, l2_opt))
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


# %% Zbieżność w czasie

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


def pick_time(records, method, key="err_time", d_max=np.inf):
    rows = sorted((r for r in records if r["method"] == method and r["d"] <= d_max), key=lambda r: r["dt"])
    return np.array([r["dt"] for r in rows]), np.array([r[key] for r in rows])


def time_order(records, method, d_max=np.inf):
    return empirical_order(*pick_time(records, method, d_max=d_max))


# %% Koszt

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


def pick_cost(records, method, key="time"):
    rows = sorted((r for r in records if r["method"] == method), key=lambda r: r["dx"])
    return np.array([r["dx"] for r in rows]), np.array([r[key] for r in rows]), np.array([r["err"] for r in rows])


def time_at_error(records, method, target=1e-3):
    _, t, err = pick_cost(records, method)
    order = np.argsort(err)
    return float(np.exp(np.interp(np.log(target), np.log(err[order]), np.log(t[order]))))


# %% Scenariusze greków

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
