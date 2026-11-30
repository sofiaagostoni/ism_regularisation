#%%
"""
Residual whiteness W(lambda) dalle ricostruzioni GIÀ SALVATE in Results/ism_results
(sweep di ism_solver_wandb_gridsearch.py, 2D simulato, tubulin): nessun nuovo solve.

Per ogni file ism_2D_sim_<method>_tubulin_lam<lam>.pth:
    y          = dataset['noise_image']   (la misura salvata nel file, conteggi Poisson)
    x          = results['x_result']
    lambda_hat = A x + b                  (A, b ricostruiti con prepare_ism_data, stessa flux)
    W          = M_eff * whiteness_measure(Z),  Z standardizzato con 'masked' / 'whole'
      stack    : Z sullo stack dei 25 detector (25, N, N), FFT 3D
      confocal : prima si sommano i detector, sum_j y_j vs sum_j lambda_hat_j
                 (somma di Poisson = Poisson), poi Z sull'immagine (N, N), FFT 2D
e la W oracolo con x = ground_truth (stessa y). PSNR/SSIM = ultimo valore salvato dal solver.

Controllo: clean_image salvato vs A gt + b ricostruito -> errore relativo per file
(colonna clean_relerr; > 1e-4 = fisica/background diversi da quelli del run, W non affidabile).
I run di maggio sono senza normalizzazione di y, quindi la fisica viene ricostruita con
normalization_y=False (A e b non dipendono comunque dalla normalizzazione).

    python wp_from_saved.py                              # pgd, prox, md
    python wp_from_saved.py --methods pgd --sums confocal --modes standard highpass
    python wp_from_saved.py --plot-only                  # solo figure dal csv
    python wp_from_saved.py --plot-only --all-y          # senza filtro sulla misura y (*_ally.png)

Di default le figure usano solo i file con la misura y più frequente (sweep principale);
i file esclusi vengono elencati. Ultima riga di ogni figura: iterazioni del solver vs lambda.

Output (Results/WP_saved): wp_from_saved.csv (una riga per file) e wp_from_saved_<sum>_<mode>.png
(per metodo: W vs lambda per ogni maschera con la W oracolo, PSNR sull'asse destro).
"""
import argparse
import contextlib
import glob
import io
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from opt_functions.Data_manager.generate_measurments import prepare_ism_data
from opt_functions.Solver_functions.whiteness import compute_whiteness, poisson_mean

PATTERN = re.compile(r"ism_2D_sim_(?P<method>[a-z]+)_tubulin_lam(?P<lam>[0-9.e+-]+)\.pth$")


def build_physics(flux, device, cache={}):
    """physics, back_vec per la flux data (2D tub_level, come ism_solver_wandb_gridsearch.py)."""
    if flux not in cache:
        with contextlib.redirect_stdout(io.StringIO()):
            ds = prepare_ism_data(is_real=False, real_name="tubulin",
                                  load_path="Data/Simul_data/tub_level.pth", phantom_type="tubulin",
                                  Nx=256, Ny=256, Nz=1, pxsize=40, flux=flux, device=device,
                                  show_plots=False, normalization_y=False)
        cache[flux] = (ds["physics"], ds["back_vec"])
    return cache[flux]


def last(v):
    if v is None:
        return np.nan
    v = torch.as_tensor(v)
    return float(v[-1]) if v.numel() else np.nan


def compute(args):
    device = torch.device(args.device)
    files = []
    for m in args.methods:
        files += sorted(glob.glob(os.path.join(args.folder, f"ism_2D_sim_{m}_tubulin_lam*.pth")))
    files = [f for f in files if PATTERN.search(os.path.basename(f))]   # niente varianti _iterN
    print(f"{len(files)} file")

    rows = []
    oracle_cache = {}
    for n, f in enumerate(files):
        d = torch.load(f, map_location=device, weights_only=False)
        h, r, ds = d["hparams"], d["results"], d["dataset"]
        method = PATTERN.search(os.path.basename(f))["method"]
        flux = h.get("flux", 20)
        physics, back = build_physics(flux, device)

        y = ds["noise_image"].to(device).float()
        x = r["x_result"].to(device).float()
        gt = ds["ground_truth"].to(device).float()

        with torch.no_grad():
            clean_rebuilt = poisson_mean(gt, physics, back, is_3d=False)
            clean_saved = ds["clean_image"].to(device).float()
            clean_relerr = (torch.linalg.norm(clean_rebuilt - clean_saved)
                            / torch.linalg.norm(clean_saved)).item()

        row = {"file": os.path.basename(f), "method": method, "lam": float(h["lam"]),
               "flux": flux, "psnr": last(r.get("psnr")), "ssim": last(r.get("ssim")),
               "n_iter": int(torch.as_tensor(r["funct"]).numel()),
               "clean_relerr": clean_relerr,
               "y_integer": bool(torch.all(y == torch.round(y)).item())}

        # la y può cambiare da un run all'altro (seed/device): oracolo per y distinta
        y_key = (flux, float(y.sum()), float((y ** 2).sum()))
        row["y_sum"], row["y_sqsum"] = y_key[1], y_key[2]       # identificano la misura y
        for sm in args.sums:
            for mask in args.masks:
                for mode in args.modes:
                    kw = dict(mask_type=mask, mode=mode, cutoff=args.cutoff,
                              confocal=(sm == "confocal"))
                    key = f"{sm}_{mask}_{mode}"
                    W, zm = compute_whiteness(x, y, physics, back, False, **kw)
                    row[f"W_{key}"] = W.item()
                    row[f"zmean_{sm}_{mask}"] = zm.item()
                    ok = (y_key, key)
                    if ok not in oracle_cache:
                        oracle_cache[ok] = compute_whiteness(gt, y, physics, back, False, **kw)[0].item()
                    row[f"Wtrue_{key}"] = oracle_cache[ok]
        rows.append(row)
        print(f"[{n + 1}/{len(files)}] {method:4s} lam={row['lam']:.4g}  PSNR={row['psnr']:.2f}  "
              + "  ".join(f"{k}={v:.4g}" for k, v in row.items() if k.startswith("W_"))
              + f"  clean_relerr={clean_relerr:.1e}")

    df = pd.DataFrame(rows).sort_values(["method", "lam"])
    df.to_csv(args.csv, index=False)
    print(f"csv: {args.csv}")
    n_y = len({k[0] for k in oracle_cache})
    print(f"misure y distinte: {n_y}  |  max clean_relerr: {df['clean_relerr'].max():.2e}  |  "
          f"y intere: {df['y_integer'].all()}")
    return df


def select_main_y(df):
    """
    Tiene solo i file con la misura y più frequente (lo sweep principale): i run singoli
    fatti in altri giorni hanno un'altra realizzazione del rumore e non vanno sulla stessa curva.
    Identificazione: (y_sum, y_sqsum) se presenti, altrimenti la W oracolo (csv vecchi).
    """
    if "y_sum" in df:
        y_id = df["y_sum"].round(3).astype(str) + "_" + df["y_sqsum"].round(3).astype(str)
    else:
        wt = [c for c in df.columns if c.startswith("Wtrue_")]
        y_id = df[wt].round(6).astype(str).agg("_".join, axis=1)
    main = y_id.value_counts().idxmax()
    keep = y_id == main
    print(f"misura y principale: {keep.sum()} file; esclusi {(~keep).sum()} file con un'altra y:")
    for _, r in df[~keep].sort_values(["method", "lam"]).iterrows():
        print(f"    {r['file']}  (PSNR {r['psnr']:.2f}, n_iter {r['n_iter']})")
    return df[keep]


def plot(df, args):
    if not args.all_y:
        df = select_main_y(df)
    suffix = "_ally" if args.all_y else ""
    # colonne W_<sum>_<mask>_<mode>
    keys = [c[2:].split("_") for c in df.columns if c.startswith("W_")]
    methods = [m for m in ["pgd", "prox", "md"] if m in set(df["method"])] + \
              sorted(set(df["method"]) - {"pgd", "prox", "md"})
    for sm, mode in sorted({(k[0], k[2]) for k in keys}):
        ms = sorted({k[1] for k in keys if k[0] == sm and k[2] == mode})
        tag = f"{sm}_{mode}"
        # una riga per maschera + l'ultima riga con il numero di iterazioni del solver
        fig, axes = plt.subplots(len(ms) + 1, len(methods), figsize=(5 * len(methods), 3.8 * len(ms) + 2.6),
                                 squeeze=False, layout="constrained",
                                 gridspec_kw={"height_ratios": [3.8] * len(ms) + [2.6]})
        for j, meth in enumerate(methods):
            ax = axes[-1, j]
            sub = df[(df["method"] == meth) & (df["lam"] > 0)].sort_values("lam")
            if sub.empty:
                ax.axis("off")
                continue
            ax.loglog(sub["lam"], sub["n_iter"], ".-", color="tab:gray", ms=3, lw=0.8)
            ax.axhline(sub["n_iter"].max(), color="k", ls=":", lw=0.8)
            ax.axhline(100, color="tab:orange", ls=":", lw=0.8, label="100 iter")
            ax.set_xlabel("lambda")
            ax.set_ylabel("n_iter")
            ax.set_title(f"{meth} - iterazioni del solver", fontsize=10)
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=7)
        print(f"\n[{tag}] {'method':5s} {'mask':7s} {'lam(min W)':>10s} {'PSNR':>6s} "
              f"{'lam(|W-Wtrue| min)':>18s} {'PSNR':>6s} {'lam(oracle)':>11s} {'PSNR':>6s}")
        for i, mask in enumerate(ms):
            for j, meth in enumerate(methods):
                ax = axes[i, j]
                sub = df[(df["method"] == meth) & (df["lam"] > 0)].sort_values("lam")
                if sub.empty:
                    ax.axis("off")
                    continue
                lam, W, P = sub["lam"].values, sub[f"W_{sm}_{mask}_{mode}"].values, sub["psnr"].values
                Wt = sub[f"Wtrue_{sm}_{mask}_{mode}"].median()
                iw, it, ip = (int(np.nanargmin(W)), int(np.nanargmin(np.abs(W - Wt))),
                              int(np.nanargmax(P)))
                ax.semilogx(lam, W, ".-", color="tab:blue", ms=3, label="W")
                ax.axhline(Wt, color="tab:blue", ls=":", lw=1, label=f"W oracle {Wt:.3g}")
                ax.axvline(lam[iw], color="tab:blue", ls="--", lw=1, label=f"min W: {lam[iw]:.3g}")
                ax.set_ylabel(f"W ({mask})", color="tab:blue")
                ax.set_xlabel("lambda")
                ax2 = ax.twinx()
                ax2.semilogx(lam, P, color="tab:red", lw=1, label="PSNR")
                ax2.axvline(lam[ip], color="tab:red", ls="--", lw=1, label=f"oracle: {lam[ip]:.3g}")
                ax2.set_ylabel("PSNR (dB)", color="tab:red")
                ax.set_title(f"{meth} - {sm} - {mask} - {mode}", fontsize=10)
                ax.grid(alpha=0.3, which="both")
                h1, l1 = ax.get_legend_handles_labels()
                h2, l2 = ax2.get_legend_handles_labels()
                ax.legend(h1 + h2, l1 + l2, fontsize=7)
                print(f"[{tag}] {meth:5s} {mask:7s} {lam[iw]:10.4g} {P[iw]:6.2f} "
                      f"{lam[it]:18.4g} {P[it]:6.2f} {lam[ip]:11.4g} {P[ip]:6.2f}")
        out = os.path.join(args.out, f"wp_from_saved_{tag}{suffix}.png")
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"figura: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="Results/ism_results")
    ap.add_argument("--methods", nargs="+", default=["pgd", "prox", "md"])
    ap.add_argument("--masks", nargs="+", default=["masked", "whole"])
    ap.add_argument("--sums", nargs="+", default=["stack", "confocal"],
                    help="stack: W sui 25 detector; confocal: W sulla somma dei detector")
    ap.add_argument("--modes", nargs="+", default=["standard"], help="standard / highpass")
    ap.add_argument("--cutoff", type=float, default=0.10, help="solo per highpass")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="Results/WP_saved")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--all-y", action="store_true",
                    help="non filtrare: tiene anche i file con un'altra misura y (figure *_ally.png)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    args.csv = os.path.join(args.out, "wp_from_saved.csv")

    df = pd.read_csv(args.csv) if args.plot_only else compute(args)
    plot(df, args)


if __name__ == "__main__":
    main()
