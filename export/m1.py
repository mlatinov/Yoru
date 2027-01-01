"""M1 posterior draws: weights per draw, scores, and the numbers a fit is judged by.

Independent of the Laplace and Lapis code on purpose; `tests` compare it with both.
"""
import pathlib

import numpy as np

LEGAL = np.ones((64, 6))
LEGAL[:8, 0] = LEGAL[56:, 0] = 0


def load(path):
    """Draws with chains and draws merged: name -> (S, ...)."""
    z = np.load(path, allow_pickle=True)
    return {k: z[k].reshape((-1,) + z[k].shape[2:]).astype(np.float64)
            for k in z.files if getattr(z[k], "ndim", 0) >= 2}


def beta(kappa, rho, u, Z):
    """(S, 384) weights, guide eq. (9)."""
    S = len(kappa)
    v = kappa[:, None] * np.concatenate([np.ones((S, 1)), rho, np.zeros((S, 1))], 1)
    Zl = Z * LEGAL
    Zc = (Zl - Zl.sum(1, keepdims=True) / LEGAL.sum(0)) * LEGAL
    b = v[:, None, :] * LEGAL + u[:, None, :] * Zc      # (S, 64, 6)
    return b.transpose(0, 2, 1).reshape(S, 384)         # column by column


def weights(d):
    return (beta(d["kappa_mg"], d["rho_mg"], d["u_mg"], d["Z_mg"]),
            beta(d["kappa_eg"], d["rho_eg"], d["u_eg"], d["Z_eg"]))


def arrays(path):
    p = pathlib.Path(path)
    return {n: np.load(p / f"{n}.npy") for n in ("A", "B", "phi", "stm", "elo", "win", "draw", "loss")}


def eta(d, x, elo=True):
    """(S, n) scores."""
    mg, eg = weights(d)
    X = (x["A"] - x["B"]).astype(np.float64)
    e = x["phi"] * (mg @ X.T) + (1 - x["phi"]) * (eg @ X.T) + np.outer(d["tau"], x["stm"])
    return e + np.outer(d["gamma"], x["elo"]) if elo else e


def sig(z):
    return 1 / (1 + np.exp(-z))


def probs(e, c):
    """Win, draw, loss averaged over draws: (n, 3)."""
    w, l = sig(e - c[:, None]).mean(0), sig(-e - c[:, None]).mean(0)
    return np.stack([w, 1 - w - l, l], 1)


def point_loss(p, x):
    return -np.log((p * np.stack([x["win"], x["draw"], x["loss"]], 1)).sum(1))


def rhat(a):
    """Split R-hat of (chains, draws, n)."""
    h = a.shape[1] // 2
    a = np.concatenate([a[:, :h], a[:, h:2 * h]])
    B, W = h * a.mean(1).var(0, ddof=1), a.var(1, ddof=1).mean(0)
    return np.sqrt(((h - 1) / h * W + B / h) / W)
