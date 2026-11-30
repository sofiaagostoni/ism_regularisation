#%%
"""
Riassunto dei tempi della grid search (run_timing_3d.sh): legge i .pth di
<root>/sim_seed0 e <root>/real_<nome> e stampa/salva, per (dato, metodo, prior, lam_out):
numero di lambda, tempo totale della grid search, tempo per lambda (media, min, max),
iterazioni totali, tempo per iterazione (mediana sui lambda), GPU.

Se nella cartella c'è gpu<i>_util.csv (registrato durante i run), per ogni grid search riporta
anche l'utilizzo medio della GPU: un valore molto sopra quello di un run da solo indica altri
processi sulla GPU nello stesso momento.

    python timing_summary_3d.py [--root Results/timing_3d]
Output: <root>/timing_summary.csv (+ timing_per_lambda.csv)
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch

PAT = re.compile(r"ism_3D_(?P<kind>sim|real)_(?P<method>[a-z]+)_(?P<prior>[a-z0-9]+)_(?P<name>.+)_"
                 r"lamin(?P<li>[0-9.e+-]+)_lamout(?P<lo>[0-9.e+-]+)\.pth$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="Results/timing_3d")
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.root, "*", "ism_3D_*.pth"))):
        m = PAT.search(os.path.basename(f))
        if not m:
            continue
        d = torch.load(f, map_location="cpu", weights_only=False)
        h, r = d["hparams"], d["results"]
        rows.append({"data": os.path.basename(os.path.dirname(f)), "method": h["method"], "prior": h["prior"],
                     "lam_in": float(h["lam_in"]), "lam_out": float(h["lam_out"]),
                     "n_iter": int(torch.as_tensor(r["funct"]).numel()), "time_s": h.get("time_s"),
                     "timing_mode": h.get("timing_mode", False), "gpu": h.get("gpu", "?"),
                     "mtime": os.path.getmtime(f)})
    if not rows:
        raise SystemExit(f"nessun run in {args.root}")
    df = pd.DataFrame(rows).sort_values(["data", "method", "prior", "lam_out", "lam_in"])
    df["s_per_iter"] = df["time_s"] / df["n_iter"]
    if not df["timing_mode"].all():
        print("ATTENZIONE: alcuni run non sono in modalità --timing (metriche per iterazione incluse)")

    out = []
    for (data, meth, prior, lo), g in df.groupby(["data", "method", "prior", "lam_out"]):
        row = {"data": data, "method": meth, "prior": prior, "lam_out": lo, "n_lambda": len(g),
               "grid_time_min": g["time_s"].sum() / 60, "per_lambda_s_mean": g["time_s"].mean(),
               "per_lambda_s_min": g["time_s"].min(), "per_lambda_s_max": g["time_s"].max(),
               "iters_total": int(g["n_iter"].sum()), "ms_per_iter_median": 1e3 * g["s_per_iter"].median(),
               "n_maxiter_hit": int((g["n_iter"] >= 10000).sum()), "gpu": ", ".join(sorted(set(g["gpu"])))}
        # utilizzo medio della GPU nella finestra della grid search, se registrato
        t1, t0 = g["mtime"].max(), (g["mtime"] - g["time_s"]).min()
        for uf in glob.glob(os.path.join(args.root, "gpu*_util.csv")):
            u = pd.read_csv(uf, skipinitialspace=True)
            u.columns = [c.split(" ")[0] for c in u.columns]
            ts = pd.to_datetime(u["timestamp"], format="%Y/%m/%d %H:%M:%S.%f", errors="coerce")
            ts = ts.dt.tz_localize(None).astype("int64") / 1e9
            sel = (ts >= t0) & (ts <= t1)
            if sel.any():
                util = pd.to_numeric(u.loc[sel, "utilization.gpu"].astype(str).str.rstrip(" %"), errors="coerce")
                row[f"util_{os.path.basename(uf)[:4]}_mean"] = util.mean()
        out.append(row)
    summ = pd.DataFrame(out)
    pd.set_option("display.width", 220)
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.3g}"))
    summ.to_csv(os.path.join(args.root, "timing_summary.csv"), index=False)
    df.drop(columns="mtime").to_csv(os.path.join(args.root, "timing_per_lambda.csv"), index=False)
    print(f"\ncsv: {args.root}/timing_summary.csv, {args.root}/timing_per_lambda.csv")


if __name__ == "__main__":
    main()
