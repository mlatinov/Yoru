"""Which handmade features does M1 miss? A quick screen, not a replacement for fitting M2.

    python export/missing_features.py FIT.npz TRAIN_DIR VALID_DIR

Keeps M1's posterior mean score fixed (up to one scale), adds tapered feature weights with
the guide's N(0, 0.5) prior by penalised maximum likelihood on the training split, and
reports the change in held-out log loss with its paired standard error. Because M1 is not
refitted, gains are if anything understated.
"""
import sys

import numpy as np
from scipy.optimize import minimize

import m1

sys.path.insert(0, str(m1.pathlib.Path(__file__).resolve().parents[1] / "data"))
from yoru_data.features import NAMES  # noqa: E402


def prepare(d, path):
    x = m1.arrays(path)
    mg, eg = (w.mean(0) for w in m1.weights(d))
    X = (x["A"] - x["B"]).astype(np.float64)
    e = x["phi"] * (X @ mg) + (1 - x["phi"]) * (X @ eg) + d["tau"].mean() * x["stm"] + d["gamma"].mean() * x["elo"]
    F = np.load(m1.pathlib.Path(path) / "F.npy").astype(np.float64)
    G = np.concatenate([x["phi"][:, None] * F, (1 - x["phi"][:, None]) * F], 1)
    return x, e, G


def fit(x, e, G, prior_sd=0.5):
    w, dr, l = (x[k].astype(np.float64) for k in ("win", "draw", "loss"))

    def f(p):
        s, c, a = np.exp(p[0]), np.exp(p[1]), p[2:]
        z = s * e + G @ a
        sw, sl, su, sv = m1.sig(z - c), m1.sig(-z - c), m1.sig(z + c), m1.sig(c - z)
        q = np.exp(-2 * c)
        ll = (w * np.log(sw) + l * np.log(sl) + dr * (np.log(su) + np.log(sv) + np.log1p(-q))).sum()
        dz = w * (1 - sw) - l * (1 - sl) + dr * ((1 - su) - (1 - sv))
        dc = (-w * (1 - sw) - l * (1 - sl) + dr * ((1 - su) + (1 - sv) + 2 * q / (1 - q))).sum()
        g = np.concatenate([[s * (dz @ e), c * dc], G.T @ dz - a / prior_sd**2])
        return -(ll - (a**2).sum() / (2 * prior_sd**2)), -g
    r = minimize(f, np.r_[0.0, -1.5, np.zeros(G.shape[1])], jac=True, method="L-BFGS-B", options=dict(maxiter=500))
    return r.x


def loss(p, x, e, G):
    return m1.point_loss(m1.probs((np.exp(p[0]) * e + G @ p[2:])[None], np.exp(p[1:2])), x)


def main(path, train, valid):
    d = m1.load(path)
    (x, e, G), (xv, ev, Gv) = prepare(d, train), prepare(d, valid)
    J = len(NAMES)

    def run(cols):
        k = [j for j in cols] + [j + J for j in cols]
        p = fit(x, e, G[:, k])
        return p, loss(p, xv, ev, Gv[:, k])
    _, base = run([])
    full, lf = run(range(J))
    kappa = d["kappa_mg"].mean()

    def line(a, b):
        t = a - b
        return f"{1e4 * t.mean():7.1f} ± {1e4 * t.std(ddof=1) / len(t) ** .5:4.1f}"
    print(f"{len(ev)} held-out positions; log loss M1 {base.mean():.5f}, with all 12 {lf.mean():.5f}")
    print(f"gain in log loss x 1e4 (all 12: {line(base, lf)})")
    print(f"{'feature':16}{'added alone':>16}{'lost if removed':>18}{'mg cp':>8}{'eg cp':>8}")
    for j, n in enumerate(NAMES):
        alone, without = run([j])[1], run([i for i in range(J) if i != j])[1]
        print(f"{n:16}{line(base, alone):>16}{line(without, lf):>18}{100 * full[2 + j] / kappa:8.0f}{100 * full[2 + J + j] / kappa:8.0f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
