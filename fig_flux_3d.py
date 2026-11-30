#%%
"""
Figure della sezione "Robustness to different photon flux levels" (s2ISM simulato, lam_out = 0).
Nessun solve, CPU: legge gli sweep di run_flux_3d.sh (flux != 20) e quelli dei seed a flux 20.

  (A) fig_flux_W.pdf: W stack masked media sui 10 seed in funzione di lambda, una curva per flux,
      solo --method (default MD-TV); linea tratteggiata = media dei lambda* (argmin di W) dei seed di quel flux
      (sostituisce la vecchia diffflux_mean.png).
  (B) pannelli per la griglia LaTeX (fig:flux_comparison): per ogni flux, sul seed 0, somma
      rumorosa dei 25 detector, piano a fuoco e piano fuori fuoco di --method (default MD-TV) alla
      media dei lambda* dei seed (punto di griglia più vicino); PSNR raw e MicroSSIM del piano a fuoco stampati (rispetto a F x_1,GT).
  (C) tabella stampata: per flux (--method), media dei lambda* dei seed (griglia), PSNR/MicroSSIM medi sui seed a
      quel lambda e all'oracolo (massimo della media).

    python fig_flux_3d.py                         # flux 10 20 40, MD-TV
    python fig_flux_3d.py --fluxes 20             # prova sul solo flux 20
Output: Images_pdf/flux/ (fig_flux_W.pdf/.png, panels/flux<F>_{Noisy_sum,In_focus,Out_of_focus}.pdf).
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lam_select import lam_star_seeds
import torch

from fig_3d_recon import load, metrics, save_panel, sci

METHODS = [("ProxGD-$\\ell_1$", "prox", "l1"), ("MD-$\\ell_1$", "md", "l1"),
           ("PGD-TV", "pgd", "tv"), ("MD-TV", "md", "tv")]
WCOL = "W_stack_masked_standard"
C_FLUX = ["#9ec5f2", "#5a9fe8", "#257de0", "#11427a", "#081f3d"]     # rampa blu: flux crescente


def dirs(F):
    """(cartelle dello sweep del seed 0, radice dei csv della whiteness) per il flux F."""
    if F == 20:
        return ["Results/ism_results_3d_seeds/seed0", "Results/ism_results_3d_sweep"], "Results/WP_saved_3d_seeds"
    return [f"Results/ism_results_3d_flux{F}_seeds/seed0"], f"Results/WP_saved_3d_flux{F}_seeds"


def table(root):
    fs = sorted(glob.glob(os.path.join(root, "seed*", "wp_from_saved_3d.csv")))
    assert fs, f"nessun csv in {root}/seed*/ (run_flux_3d.sh finito?)"
    df = pd.concat([pd.read_csv(f).assign(seed=int(re.search(r"seed(\d+)", f).group(1))) for f in fs])
    df = df[np.isclose(df["lam_out"], 0) & (df["lam_in"] > 0)].copy()
    df["lam"] = df["lam_in"].round(10)
    return df.drop_duplicates(["seed", "method", "prior", "lam"]), len(fs)


def run_file(folders, m, p, lam):
    for fo in folders:
        for f in glob.glob(f"{fo}/ism_3D_sim_{m}_{p}_tubulin_lamin*_lamout0.pth"):
            li = float(re.search(r"lamin([0-9.e+-]+)_", f).group(1))
            if np.isclose(li, lam, rtol=1e-3):
                return os.path.realpath(f)
    raise SystemExit(f"{m}+{p}: run a lambda={lam:.4g} non trovata in {folders}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fluxes", type=int, nargs="+", default=[10, 20, 40])
    ap.add_argument("--method", default="md:tv", help="metodo:prior dei pannelli (B)")
    ap.add_argument("--pct", type=float, default=99.7)
    ap.add_argument("--cmap", default="hot")
    ap.add_argument("--out", default="Images_pdf/flux")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "panels"), exist_ok=True)
    data = {F: table(dirs(F)[1]) for F in a.fluxes}

    # (A) + (C)
    m, p = a.method.split(":")
    fig, ax = plt.subplots(figsize=(3.6, 2.7), constrained_layout=True)
    print(f"{'metodo':10s} {'flux':>4s} {'seed':>4s} {'lam*':>9s} {'PSNR@lam*':>14s} {'PSNR oracle':>11s} "
          f"{'MS@lam*':>14s} {'MS oracle':>9s}")
    for label in [dict((mm + ":" + pp, l) for l, mm, pp in METHODS)[a.method]]:
        for i, F in enumerate(a.fluxes):
            df, ns = data[F]
            d = df[(df["method"] == m) & (df["prior"] == p)]
            g = d.groupby("lam")
            W, Ws = g[WCOL].mean(), g[WCOL].std()
            P, S = g["psnr_raw_in"], g["microssim_in"]
            st = lam_star_seeds(d, lam_col="lam")
            ls = st["lam"]                  # media dei lambda* dei seed, punto di griglia più vicino
            c = C_FLUX[i if len(a.fluxes) > 1 else 2]
            ax.plot(W.index, W.values, color=c, lw=1.8, label=f"$F={F}$")
            ax.fill_between(W.index, W - Ws, W + Ws, color=c, alpha=0.18, lw=0)
            ax.axvline(st["mean"], color=c, ls="--", lw=1.1)
            ax.plot(ls, W[ls], "o", color=c, ms=4, zorder=5)
            print(f"{m + '+' + p:10s} {F:4d} {ns:4d} {ls:9.4g} {P.mean()[ls]:7.2f}±{P.std()[ls]:5.2f} "
                  f"{P.mean().max():11.2f} {S.mean()[ls]:7.3f}±{S.std()[ls]:5.3f} {S.mean().max():9.3f}")
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_title(label, fontsize=9); ax.set_xlabel("$\\lambda$")
        ax.grid(True, color="#e6e6e6", lw=0.6)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    ax.set_ylabel("mean $\\mathcal{W}(\\lambda)$")
    ax.legend(frameon=False, fontsize=8)
    base = os.path.join(a.out, "fig_flux_W")
    fig.savefig(base + ".pdf", bbox_inches="tight"); fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {base}.pdf")

    # (B) pannelli sul seed 0 al lambda* della W media
    for F in a.fluxes:
        df, _ = data[F]
        d = df[(df["method"] == m) & (df["prior"] == p)]
        ls = lam_star_seeds(d, lam_col="lam")["lam"]
        r, ds = load(run_file(dirs(F)[0], m, p, ls))
        x, gt, y = r["x_result"].float(), ds["ground_truth"].float(), ds["noise_image"].float()
        assert float(y.sum()) == float(y.round().sum()), f"flux {F}: y non intera"
        pin, msin = metrics(x[0, 1], gt[0, 1])
        pout, msout = metrics(x[0, 0], gt[0, 0])
        print(f"flux {F:3d} {m}+{p} seed 0: lambda* = ${sci(ls)}$  in-focus PSNR raw {pin:.2f} MicroSSIM {msin:.3f}"
              f"  | out-of-focus PSNR raw {pout:.2f} MicroSSIM {msout:.3f}")
        for name, im in [("Noisy_sum", y.sum(0)[0]), ("In_focus", x[0, 1]), ("Out_of_focus", x[0, 0])]:
            im = im.numpy()
            save_panel(os.path.join(a.out, "panels", f"flux{F}_{name}.pdf"), im, np.percentile(im, a.pct), a.cmap)
    print(f"-> {a.out}/panels/")


if __name__ == "__main__":
    main()
