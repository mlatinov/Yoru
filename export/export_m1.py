"""Export an M1 fit to the engine's weights directory (format: engine.md).

    python export/export_m1.py FIT.npz POSITIONS_DIR OUT_DIR --model-so yoru_lin1_model.so

check.json holds 100 positions scored by the compiled Laplace model itself (BridgeStan), at
every posterior draw with elo = 0, and then averaged. It shares no code with the weights.
The draws stay in FIT.npz; nothing is removed from it.
"""
import argparse
import hashlib
import json
import pathlib

import bridgestan
import numpy as np
import pyarrow.parquet as pq

import m1


def laplace_eta(so, d, x, n_draws=None):
    """Posterior mean eta from Laplace's own transformed parameters."""
    n = len(x["phi"])
    data = {k: np.asarray(v, float).tolist() for k, v in x.items()} | {"N": n}
    data["elo"] = [0.0] * n
    model = bridgestan.StanModel(str(so), json.dumps(data))
    names = model.param_names(include_tp=True)
    at = np.array([names.index(f"eta_base.{i + 1}") for i in range(n)])
    S = len(d["tau"])
    total = np.zeros(n)
    for s in range(S):
        # <lower=0> parameters are logs; matrices go column by column
        q = np.concatenate([
            np.log(d["kappa_mg"][s, None]), np.log(d["rho_mg"][s]), np.log(d["u_mg"][s]), d["Z_mg"][s].ravel("F"),
            np.log(d["kappa_eg"][s, None]), np.log(d["rho_eg"][s]), np.log(d["u_eg"][s]), d["Z_eg"][s].ravel("F"),
            np.log([d["tau"][s], d["gamma"][s], d["cut"][s]])])
        total += model.param_constrain(q, include_tp=True)[at]
    return total / S


def main(a):
    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    d = m1.load(a.fit)
    mg, eg = m1.weights(d)
    np.save(out / "beta_mg.npy", mg.mean(0).astype("<f4"))
    np.save(out / "beta_eg.npy", eg.mean(0).astype("<f4"))
    sha = hashlib.sha256(pathlib.Path(a.fit).read_bytes()).hexdigest()
    (out / "model.json").write_text(json.dumps(dict(
        model="M1", S=len(mg), H=0, H2=0, activation=None, tempo=float(d["tau"].mean()), c=float(d["cut"].mean()),
        kappa_mg=float(d["kappa_mg"].mean()), fit=f"{pathlib.Path(a.fit).parent.name}:{sha[:12]}"), indent=1))
    x = {k: v[:100] for k, v in m1.arrays(a.positions).items()}
    fens = pq.read_table(pathlib.Path(a.positions) / "meta.parquet")["fen"].to_pylist()[:100]
    eta = laplace_eta(a.model_so, d, x)
    (out / "check.json").write_text(json.dumps([dict(fen=f, eta=float(e)) for f, e in zip(fens, eta)], indent=0))
    print(f"wrote {out}; python and Laplace differ by at most "
          f"{np.abs(m1.eta(d, x, elo=False).mean(0) - eta).max():.2e} logits")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("fit")
    p.add_argument("positions")
    p.add_argument("out")
    p.add_argument("--model-so", required=True)
    main(p.parse_args())
