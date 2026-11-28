import numpy as np
from scipy.linalg import solve_banded


def price_cn(S, K, T, r, sigma, nt, n_rannacher=0):
    S = np.asarray(S, dtype=float)
    steps = np.diff(np.log(S))
    dx = steps[0]
    assert np.allclose(steps, dx, rtol=1e-9, atol=0)
    dt = T / nt
    d = sigma**2 / 2 * dt / dx**2
    C = (sigma**2 / 2 - r) * dt / dx
    ell, p = d + C / 2, d - C / 2

    ab = np.zeros((3, S.size))
    ab[0, 2:] = -p / 2
    ab[1, 1:-1] = 1 + d
    ab[2, :-2] = -ell / 2
    ab[1, 0] = ab[1, -1] = 1.0

    u = np.maximum(S - K, 0.0)
    rhs = np.empty_like(u)
    tau = 0.0
    for n in range(nt):
        rannacher = n < n_rannacher
        for h in (dt / 2, dt / 2) if rannacher else (dt,):
            tau += h
            if rannacher:
                rhs[1:-1] = u[1:-1]
            else:
                rhs[1:-1] = ell / 2 * u[:-2] + (1 - d) * u[1:-1] + p / 2 * u[2:]
            rhs[0] = 0.0
            rhs[-1] = S[-1] * np.exp(r * tau) - K
            u = solve_banded((1, 1), ab, rhs)
    return np.exp(-r * T) * u


def price_cn_on(sim, n_rannacher=0):
    s = sim.settings
    return price_cn(sim.S, s.K, s.T, s.r, s.sigma, sim.nt, n_rannacher)
