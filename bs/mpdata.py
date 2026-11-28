import numpy as np
from PyMPDATA import Options
from PyMPDATA.boundary_conditions import Extrapolated
from PyMPDATA_examples.Arabas_and_Farhat_2020.options import OPTIONS
from PyMPDATA_examples.Arabas_and_Farhat_2020.simulation import Simulation

from bs.analytic import call_price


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
