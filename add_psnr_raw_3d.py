#%%
"""
Aggiunge ai csv dei seed 3D (wp_from_saved_3d.py) la PSNR SENZA normalizzazione per il massimo:

    psnr_raw_in  = 10 log10( max(gt_in)^2  / MSE(x_in,  gt_in)  )     piano a fuoco (1)
    psnr_raw_out = 10 log10( max(gt_out)^2 / MSE(x_out, gt_out) )     piano fuori fuoco (0)

gt = dataset['ground_truth'] = flux * immagine (generate_meas_ism_3D), quindi nelle stesse
unità (conteggi) della ricostruzione results['x_result']: nessun riscalamento. Il valore di
picco è il massimo della GT del piano, uguale per tutti i metodi e i lambda.
Legge solo x_result e ground_truth dai .pth (CPU, nessun solve, nessuna whiteness ricalcolata)
e riscrive i csv con le due colonne in più (le altre colonne restano invariate).

    python add_psnr_raw_3d.py                    # Results/WP_saved_3d_seeds/seed*/
    python add_psnr_raw_3d.py --no-table         # senza la tabella riassuntiva

Poi stampa, per lam_out = 0 e per ogni criterio W, la perdita di psnr_raw_in rispetto
all'oracolo (max di psnr_raw_in su lambda, per seed), media ± std sui seed, accanto a quella
della PSNR normalizzata (psnr_in) per confronto.
"""
import argparse
import glob
import os
import re

import numpy as np
import pandas as pd
import torch

WCOLS = ["W_stack_masked_standard", "W_stack_whole_standard",
         "W_confocal_masked_standard", "W_confocal_whole_standard"]
METHODS = [("prox", "l1"), ("md", "l1"), ("pgd", "tv"), ("md", "tv")]


def psnr_raw(x, gt):
    mse = torch.mean((x.double() - gt.double()) ** 2)
    return float(10 * torch.log10(gt.double().max() ** 2 / mse))


def add_columns(csv, folder):
    df = pd.read_csv(csv)
    raw_in, raw_out = [], []
    for n, f in enumerate(df["file"]):
        path = os.path.join(folder, f)
        d = torch.load(path, map_location="cpu", weights_only=False)
        x, gt = d["results"]["x_result"].float(), d["dataset"]["ground_truth"].float()
        raw_in.append(psnr_raw(x[:, 1], gt[:, 1]))
        raw_out.append(psnr_raw(x[:, 0], gt[:, 0]))
        if (n + 1) % 50 == 0:
            print(f"  {n + 1}/{len(df)}")
    df["psnr_raw_in"], df["psnr_raw_out"] = raw_in, raw_out
    df.to_csv(csv, index=False)
    print(f"{csv}: {len(df)} righe, psnr_raw_in in [{min(raw_in):.2f}, {max(raw_in):.2f}]")
    return df


def table(df, lam_out):
    rows = []
    for m, p in METHODS:
        g = df[(df["method"] == m) & (df["prior"] == p) & np.isclose(df["lam_out"], lam_out) & (df["lam_in"] > 0)]
        if g.empty:
            continue
        for w in WCOLS:
            loss_raw, loss_n, lam_sel, lam_or = [], [], [], []
            for s, gs in g.groupby("seed"):
                gs = gs.sort_values("lam_in")
                i = gs[w].values.argmin()
                loss_raw.append(gs["psnr_raw_in"].max() - gs["psnr_raw_in"].values[i])
                loss_n.append(gs["psnr_in"].max() - gs["psnr_in"].values[i])
                lam_sel.append(gs["lam_in"].values[i])
                lam_or.append(gs["lam_in"].values[gs["psnr_raw_in"].values.argmax()])
            gor = g.groupby("seed")["psnr_raw_in"].max()
            rows.append({"method": f"{m}+{p}", "W": w.replace("W_", "").replace("_standard", ""),
                         "n_seed": len(loss_raw), "oracle_raw": f"{gor.mean():.2f}±{gor.std(ddof=0):.2f}",
                         "lam_oracle_raw": f"{np.median(lam_or):.3g}", "lam_W": f"{np.median(lam_sel):.3g}",
                         "loss_raw": f"{np.mean(loss_raw):.2f}±{np.std(loss_raw):.2f}",
                         "loss_norm": f"{np.mean(loss_n):.2f}±{np.std(loss_n):.2f}"})
    print(f"\nlam_out = {lam_out:g}: perdita di PSNR a fuoco al lambda della min W (media ± std sui seed)")
    print("  loss_raw = rispetto a flux*x senza normalizzazione; loss_norm = PSNR normalizzata per max (come prima)")
    print(pd.DataFrame(rows).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wp-root", default="Results/WP_saved_3d_seeds")
    ap.add_argument("--sweep-root", default="Results/ism_results_3d_seeds")
    ap.add_argument("--no-table", dest="table", action="store_false")
    a = ap.parse_args()
    dfs = []
    for csv in sorted(glob.glob(os.path.join(a.wp_root, "seed*", "wp_from_saved_3d.csv"))):
        s = int(re.search(r"seed(\d+)", csv).group(1))
        d = add_columns(csv, os.path.join(a.sweep_root, f"seed{s}"))
        d["seed"] = s
        dfs.append(d)
    if a.table and dfs:
        df = pd.concat(dfs, ignore_index=True).drop_duplicates(["seed", "method", "prior", "lam_in", "lam_out"],
                                                               keep="last")
        pd.set_option("display.width", 220)
        for lo in (0.0, 1e-3):
            table(df, lo)


if __name__ == "__main__":
    main()
