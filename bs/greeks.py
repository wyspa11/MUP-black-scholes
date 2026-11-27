import numpy as np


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
