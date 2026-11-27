import numpy as np


def l2_error(S, V_num, V_ref, S_lo=None, S_hi=None, K=100.0):
    S_lo = K / 2 if S_lo is None else S_lo
    S_hi = 2 * K if S_hi is None else S_hi
    mask = (S >= S_lo) & (S <= S_hi)
    return float(np.sqrt(np.mean((np.asarray(V_num)[mask] - np.asarray(V_ref)[mask]) ** 2)))
