#%%
"""
Figura per il paper (PDF): scelta di lambda con la RWP (stack dei 25 detector, maschera
'masked', tutte le frequenze) sullo sweep 3D simulato (tub_3D, flux 20), media ± std su
10 realizzazioni del rumore. Nessun nuovo calcolo: legge i csv di wp_from_saved_3d.py

    Results/WP_saved_3d_seeds/seed<s>/wp_from_saved_3d.csv

Colonne = ProxGD-l1 | MD-l1 | PGD-TV | MD-TV (lam_out fissato, default 0 = solo piano a fuoco
regolarizzato, come nel paper). Righe:
    W(lambda)            scala log, curva intera
    W(lambda), zoom      (solo con --zoom) scala lineare, +-ZOOM punti di griglia attorno al minimo
    PSNR piano a fuoco
    MicroSSIM piano a fuoco
lambda*_s = argmin di W per ogni seed; linea arancione = media (aritmetica) dei lambda*_s, banda
arancione chiara = media +- std dei lambda*_s (lam_select.py; le metriche in tabella sono al punto di
griglia più vicino alla media); linea grigia = oracolo (max della media di PSNR / MicroSSIM).

    python fig_wp_3d_seeds.py                       # lam_out = 0
    python fig_wp_3d_seeds.py --lam-out 1e-3
    python fig_wp_3d_seeds.py --dim 2                # 2D: Results/WP_saved_2d_seeds -> fig_wp_2d_seeds.pdf
    python fig_wp_3d_seeds.py --zoom                 # con la riga di zoom di W (default: senza)

Output: Images_pdf/fig_wp_3d_seeds_lamout<lo>.pdf (+ .png) e tabella stampata.
CPU, pochi secondi (solo pandas + matplotlib).
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from lam_select import lam_star_seeds

METHODS = [("ProxGD-$\\ell_1$", "prox", "l1"), ("MD-$\\ell_1$", "md", "l1"),
           ("PGD-TV", "pgd", "tv"), ("MD-TV", "md", "tv")]
WCOL = "W_stack_masked_standard"
C_SERIES = "#257de0"     # curva media ± std
C_SEL = "#f47230"        # lambda* della RWP
C_ORACLE = "#666666"     # oracolo
ZOOM = 4                 # punti di griglia a sx/dx del minimo nella riga di zoom


def load(root, lam_out):
    dfs = []
    for f in sorted(glob.glob(os.path.join(root, "seed*", "wp_from_saved_3d.csv"))):
        d = pd.read_csv(f)
        d["seed"] = int(re.search(r"seed(\d+)", f).group(1))
        dfs.append(d)
    if not dfs:
        raise SystemExit(f"nessun csv in {root}/seed*/")
    df = pd.concat(dfs, ignore_index=True)
    df = df[np.isclose(df["lam_out"], lam_out) & (df["lam_in"] > 0)]
    return df.drop_duplicates(["seed", "method", "prior", "lam_in"], keep="last")


def band(ax, lam, M, color, log=False):
    mu, sd = M.mean(0), M.std(0)
    lo = np.maximum(mu - sd, mu * 0.5) if log else mu - sd
    ax.fill_between(lam, lo, mu + sd, color=color, alpha=0.2, lw=0)
    ax.plot(lam, mu, color=color, lw=2)
    return mu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=3, choices=[2, 3])
    ap.add_argument("--root", default=None, help="default: Results/WP_saved_<dim>d_seeds")
    ap.add_argument("--lam-out", type=float, default=0.0)
    ap.add_argument("--out", default="Images_pdf")
    ap.add_argument("--psnr", default="raw", choices=["raw", "norm", "both", "none"],
                    help="raw (paper): PSNR rispetto a flux*x senza riscalare (psnr_raw_in, add_psnr_raw_3d.py); "
                         "norm: normalizzata per il max; both: due righe; none: nessuna riga PSNR (solo W e MicroSSIM)")
    ap.add_argument("--zoom", action="store_true", help="aggiunge la riga con lo zoom di W attorno al minimo")
    a = ap.parse_args()

    a.root = a.root or f"Results/WP_saved_{a.dim}d_seeds"
    plane = " in focus" if a.dim == 3 else ""
    df = load(a.root, a.lam_out)
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False})
    # PSNR raw (rispetto a flux * x, senza normalizzazione): colonna psnr_raw_in (add_psnr_raw_3d.py)
    raw_ok = "psnr_raw_in" in df and df["psnr_raw_in"].notna().all()
    if a.psnr in ("raw", "both") and not raw_ok:
        raise SystemExit("psnr_raw_in assente nei csv: lancia prima add_psnr_raw_3d.py (o usa --psnr norm)")
    if a.psnr == "raw":
        df["psnr_in"] = df["psnr_raw_in"]           # una sola riga PSNR, quella raw
    has_raw = a.psnr == "both"
    has_p = a.psnr != "none"
    names = ["W"] + (["Z"] if a.zoom else []) + (["P"] if has_p else []) + (["RAW"] if has_raw else []) + ["S"]
    R_W, R_S = names.index("W"), names.index("S")
    R_P = names.index("P") if has_p else None
    R_Z = names.index("Z") if a.zoom else None
    R_RAW = names.index("RAW") if has_raw else None
    nrow = len(names)
    fig, axes = plt.subplots(nrow, len(METHODS), figsize=(7.2, 1.85 * nrow), constrained_layout=True)
    rows = []
    for j, (label, method, prior) in enumerate(METHODS):
        g = df[(df["method"] == method) & (df["prior"] == prior)]
        if g.empty:
            raise SystemExit(f"nessuna run {method}+{prior} con lam_out={a.lam_out:g}")
        cols = [WCOL, "psnr_in", "microssim_in"] + (["psnr_raw_in"] if has_raw else [])
        piv = {c: g.pivot(index="seed", columns="lam_in", values=c).sort_index(axis=1) for c in cols}
        lam = piv[WCOL].columns.values
        W, P, S = (piv[c].values for c in (WCOL, "psnr_in", "microssim_in"))
        n_seed = W.shape[0]

        st = lam_star_seeds(g)                              # media dei lambda* dei singoli seed
        sel_seed, l_mean, l_std = st["per_seed"], st["mean"], st["std"]
        i_sel = int(np.argmin(np.abs(np.log10(lam) - np.log10(st["lam"]))))   # punto di griglia usato
        i_p, i_s = int(np.nanargmax(P.mean(0))), int(np.nanargmax(S.mean(0)))
        row = {"method": label, "n_seed": n_seed, "lam_sel": lam[i_sel],
               "lam_seed_min": sel_seed.min(), "lam_seed_max": sel_seed.max(),
               "lam_seed_mean": l_mean, "lam_seed_std": l_std,
               "psnr_sel": P.mean(0)[i_sel], "lam_psnr": lam[i_p], "psnr_max": P.mean(0)[i_p],
               "ms_sel": S.mean(0)[i_sel], "lam_ms": lam[i_s], "ms_max": S.mean(0)[i_s]}
        if has_raw:
            Pr = piv["psnr_raw_in"].values
            i_r = int(np.nanargmax(Pr.mean(0)))
            row.update(psnr_raw_sel=Pr.mean(0)[i_sel], lam_psnr_raw=lam[i_r], psnr_raw_max=Pr.mean(0)[i_r])
        rows.append(row)

        def mark(ax, oracle=None):
            ax.axvspan(max(l_mean - l_std, lam[0]), min(l_mean + l_std, lam[-1]), color=C_SEL, alpha=0.07, lw=0)
            ax.axvline(l_mean, color=C_SEL, lw=1.2, ls="--")
            if oracle is not None:
                ax.axvline(lam[oracle], color=C_ORACLE, lw=1.2, ls=":")

        ax = axes[R_W, j]
        band(ax, lam, W, C_SERIES, log=True)
        ax.set_yscale("log")
        mark(ax)
        ax.set_title(label)

        if a.zoom:
            ax = axes[R_Z, j]
            k0, k1 = max(i_sel - ZOOM, 0), min(i_sel + ZOOM + 1, len(lam))
            band(ax, lam[k0:k1], W[:, k0:k1], C_SERIES)
            ax.plot(lam[i_sel], W.mean(0)[i_sel], "o", color=C_SEL, ms=4, zorder=5)
            mark(ax)
            ax.set_xlim(lam[k0], lam[k1 - 1])
            ax.ticklabel_format(axis="y", useOffset=False)

        if has_p:
            ax = axes[R_P, j]
            band(ax, lam, P, C_SERIES)
            mark(ax, i_p)

        if has_raw:
            ax = axes[R_RAW, j]
            band(ax, lam, Pr, C_SERIES)
            mark(ax, i_r)

        ax = axes[R_S, j]
        band(ax, lam, S, C_SERIES)
        mark(ax, i_s)
        ax.set_xlabel("$\\lambda$")

        for ax in axes[:, j]:
            ax.set_xscale("log")
            ax.grid(True, which="major", color="#e6e6e6", lw=0.6)

    axes[R_W, 0].set_ylabel("$\\mathcal{W}(\\lambda)$")
    if a.zoom:
        axes[R_Z, 0].set_ylabel("$\\mathcal{W}(\\lambda)$ (zoom)")
    if has_p:
        axes[R_P, 0].set_ylabel(f"PSNR{plane} (dB)\n(max-normalized)" if has_raw else f"PSNR{plane} (dB)")
    if has_raw:
        axes[R_RAW, 0].set_ylabel(f"PSNR{plane} (dB)\n(vs. $F\\,x_{{GT}}$, raw)")
    axes[R_S, 0].set_ylabel(f"MicroSSIM{plane}")
    handles = [plt.Line2D([], [], color=C_SERIES, lw=2, label=f"mean $\\pm$ std ({n_seed} noise realizations)"),
               plt.Line2D([], [], color=C_SEL, lw=1.2, ls="--", label="$\\bar\\lambda^*$ = mean of per-realization $\\lambda^*$"),
               matplotlib.patches.Patch(color=C_SEL, alpha=0.15, lw=0,
                                        label="$\\bar\\lambda^* \\pm$ std of per-realization $\\lambda^*$"),
               plt.Line2D([], [], color=C_ORACLE, lw=1.2, ls=":", label="oracle (max of mean PSNR / MicroSSIM)" if has_p else "oracle (max of mean MicroSSIM)")]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0))

    os.makedirs(a.out, exist_ok=True)
    suffix = ("" if a.psnr == "raw" else "_nopsnr" if a.psnr == "none" else f"_{a.psnr}") + ("_zoom" if a.zoom else "")
    base = os.path.join(a.out, (f"fig_wp_3d_seeds_lamout{a.lam_out:g}" if a.dim == 3 else "fig_wp_2d_seeds") + suffix)
    fig.savefig(base + ".pdf", bbox_inches="tight")
    fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
    print(f"salvato: {base}.pdf (+ .png)")
    pd.set_option("display.width", 200)
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == "__main__":
    main()
