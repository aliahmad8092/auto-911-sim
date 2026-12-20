"""Exact M/M/c (Erlang C) formulas, used to validate the simulator."""
from math import exp, factorial


def erlang_c(c, a):
    """Probability an arriving call must wait. c servers, offered load a = lambda/mu (a < c)."""
    head = sum(a**k / factorial(k) for k in range(c))
    tail = a**c / factorial(c) * c / (c - a)
    return tail / (head + tail)


def mean_wait(c, lam, mu):
    """Mean time in queue (same unit as 1/lam)."""
    return erlang_c(c, lam / mu) / (c * mu - lam)


def prob_wait_at_most(t, c, lam, mu):
    """P(wait <= t)."""
    return 1 - erlang_c(c, lam / mu) * exp(-(c * mu - lam) * t)
