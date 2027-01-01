"""Judge a fit on held-out positions, and compare it with a second fit.

    python export/judge.py FIT.npz VALID_DIR [OTHER.npz]
"""
import sys

import numpy as np
from scipy.optimize import minimize

import m1


def elo_only(train_like):
    """Log loss of a model that knows only the rating difference (fitted on the same rows)."""
    x = train_like

    def f(p):
        return m1.point_loss(m1.probs((p[0] * x["elo"])[None], np.array([np.exp(p[1])])), x).mean()
    return minimize(f, [1.0, -1.5], method="Nelder-Mead").fun


def main(fit, valid, other=None):
    x = m1.arrays(valid)
    d = m1.load(fit)
    e = m1.eta(d, x)
    p = m1.probs(e, d["cut"])
    ll = m1.point_loss(p, x)
    chains = np.load(fit, allow_pickle=True)["kappa_mg"].shape[0]
    fixed = e[:, :1000].reshape(chains, -1, min(1000, e.shape[1]))
    print(f"{fit}: {e.shape[0]} draws, {e.shape[1]} held-out positions")
    print(f"  max R-hat of eta      {m1.rhat(fixed).max():.4f}")
    print(f"  log loss              {ll.mean():.4f}   (rating difference only: {elo_only(x):.4f})")
    s, r = p[:, 0] + p[:, 1] / 2, x["win"] + x["draw"] / 2
    bins = np.clip((s * 10).astype(int), 0, 9)
    print("  calibration           " + "  ".join(
        f"{s[bins == b].mean():.2f}>{r[bins == b].mean():.2f}({(bins == b).sum()})" for b in range(10) if (bins == b).any()))
    for ph in ("mg", "eg"):
        q = lambda a: f"{a.mean():.2f}±{a.std():.2f}"
        print(f"  {ph}: pawn {q(d['kappa_' + ph])} logits; N B R Q = " + " ".join(q(d["rho_" + ph][:, i]) for i in range(4)))
    print("  tempo {:.3f}  gamma {:.2f}  cut {:.3f}".format(*(d[k].mean() for k in ("tau", "gamma", "cut"))))
    if other:
        d2 = m1.load(other)
        e2 = m1.eta(d2, x)
        sd = e.std(0)
        z = (e.mean(0) - e2.mean(0)) / sd
        dl = m1.point_loss(m1.probs(e2, d2["cut"]), x) - ll
        print(f"against {other}")
        print(f"  mean eta: largest |difference| {np.abs(e.mean(0) - e2.mean(0)).max():.4f} logits, {np.abs(z).max():.3f} posterior sd; "
              f"correlation {np.corrcoef(e.mean(0), e2.mean(0))[0, 1]:.6f}")
        print(f"  posterior sd ratio: {np.quantile(e2.std(0) / sd, [0, .5, 1]).round(3)}")
        print(f"  log loss difference (positive: first is better) {dl.mean():+.5f} ± {dl.std(ddof=1) / len(dl) ** .5:.5f}")


if __name__ == "__main__":
    main(*sys.argv[1:])
