import numpy as np
from scipy.stats import norm
from PyMPDATA_examples.utils.financial_formulae import Black_Scholes_1973 as bs73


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
