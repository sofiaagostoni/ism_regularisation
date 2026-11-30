#%%
"""
Stabilità rispetto al rumore delle curve W(lambda_in) e PSNR(lambda_in) dello sweep 3D
(ism_sweep_3d.py): stessa x vera, flux e griglia di lambda, seed diversi della misura y.
Nessun nuovo calcolo: legge i csv di wp_from_saved_3d.py, uno per seed,

    <root>/seed<s>/wp_from_saved_3d.csv           (vedi run_seeds_3d.sh)

e tiene un solo (method, prior, lam_out).

    python wp_seeds_3d.py                                     # pgd + TV, lam_out = 1e-3
    python wp_seeds_3d.py --ratio                             # W / W oracolo del seed
    python wp_seeds_3d.py --no-seeds                          # solo media ± std

Output (<root>):
  wp_seeds_3d_<method>_<prior>_lamout<lo>.png   colonne = stack / confocal; righe = W per
      maschera, PSNR a fuoco, lambda ottimo per seed. Nelle righe W e PSNR: media ± std sui
      seed (nero, banda) con il suo min/max (--), più una curva sottile per seed
      (o = minimo di W, * = max PSNR, : = W oracolo del seed). Accanto a ogni riga lo zoom
      (--zoom k): per W i k punti della griglia attorno ai minimi dei seed e della media, per
      il PSNR attorno ai suoi massimi; per lambda ottimo l'unione delle finestre di W e PSNR
      della colonna. Se il csv ha la MicroSSIM (wp_from_saved_3d.py), riga in più come il
      PSNR (P = massimo) e il suo lambda ottimo nel pannello lambda ottimo (P grigio);
  wp_seeds_3d_<method>_<prior>_lamout<lo>.csv   per seed e per W: lambda del minimo di W,
      PSNR e MicroSSIM lì, lambda e valore dei massimi di PSNR e MicroSSIM, perdite.
Funziona anche a sweep in corso: i seed con griglia incompleta vengono segnalati.
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, ScalarFormatter
import numpy as np
import pandas as pd


def load(args):
    dfs = []
    for f in sorted(glob.glob(os.path.join(args.root, "seed*", "wp_from_saved_3d.csv"))):
        d = pd.read_csv(f)
        d["seed"] = int(re.search(r"seed(\d+)", f).group(1))
        dfs.append(d)
    if not dfs:
        raise SystemExit(f"nessun csv in {args.root}/seed*/")
    df = pd.concat(dfs, ignore_index=True)
    df = df[(df["method"] == args.method) & (df["prior"] == args.prior)
            & np.isclose(df["lam_out"], args.lam_out) & (df["lam_in"] > 0)]
    if df.empty:
        raise SystemExit(f"nessuna run {args.method}+{args.prior} con lam_out={args.lam_out:g}")
    n = df.groupby("seed").size()
    for s, k in n.items():
        if k < n.max():
            print(f"ATTENZIONE: seed {s} ha {k}/{n.max()} lam_in (sweep incompleto?)")
    if (df.groupby("seed")[["y_sum", "y_sqsum"]].nunique() > 1).any().any():
        print("ATTENZIONE: dentro uno stesso seed ci sono misure y diverse")
    return df.sort_values(["seed", "lam_in"])


def has_ms(df):
    return "microssim_in" in df and df["microssim_in"].notna().any()


def summary(df, wcols):
    rows = []
    for s, g in df.groupby("seed"):
        li, P = g["lam_in"].values, g["psnr_in"].values
        M = g["microssim_in"].values if has_ms(df) else np.full(len(li), np.nan)
        ip = int(np.nanargmax(P))
        im = int(np.nanargmax(M)) if np.isfinite(M).any() else ip
        for col in wcols:
            iw = int(np.nanargmin(g[col].values))
            rows.append({"seed": s, "W": col[2:], "lam_minW": li[iw], "psnr_at_minW": P[iw],
                         "lam_maxPSNR": li[ip], "psnr_max": P[ip], "psnr_loss": P[ip] - P[iw],
                         "grid_steps_off": iw - ip,
                         "ms_at_minW": M[iw], "lam_maxMS": li[im], "ms_max": M[im],
                         "ms_loss": M[im] - M[iw], "psnr_at_maxMS": P[im]})
    return pd.DataFrame(rows)


def band(ax, df, values, label):
    """Media ± std sui seed (per lambda_in) come curva nera con banda; ritorna x, media e std."""
    piv = df.pivot_table(index="lam_in", columns="seed", values=values)
    x, m, sd = piv.index.values, piv.mean(axis=1).values, piv.std(axis=1).values
    ax.fill_between(x, m - sd, m + sd, color="k", alpha=0.18, lw=0, zorder=3)
    ax.plot(x, m, "k-", lw=1.8, zorder=4, label=f"{label} (n={piv.shape[1]} seed)")
    return x, m, sd


def zoom_axes(axz, lo_x, hi_x, grid_x, title):
    """Assi di un pannello di zoom: x log con tick solo sui lambda della griglia, y lineare
    (come in wp_from_saved_3d.py, copiata per non importare torch)."""
    grid_x = [x for x in grid_x if lo_x <= x <= hi_x]
    axz.set_xscale("log")
    axz.xaxis.set_major_locator(FixedLocator(grid_x[::max(1, int(np.ceil(len(grid_x) / 4)))]))
    axz.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2g}"))
    axz.xaxis.set_minor_locator(NullLocator())
    axz.set_xlim(lo_x / 1.15, hi_x * 1.15)
    axz.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    axz.tick_params(labelsize=7)
    axz.set_title(title, fontsize=9)
    axz.grid(alpha=0.3)


def zoom_window(curves, k, arg=np.nanargmin):
    """Finestra in lambda: k punti della griglia a sx/dx del minimo (arg=np.nanargmax: del massimo)
    di ciascuna curva (x, y), unione."""
    lo = min(x[max(int(arg(y)) - k, 0)] for x, y in curves)
    hi = max(x[min(int(arg(y)) + k, len(x) - 1)] for x, y in curves)
    return lo, hi


def ylim_in(axz, lo, hi, curves, extra=()):
    """ylim dello zoom: i valori delle curve (x, y) dentro [lo, hi], più i valori `extra`."""
    ys = [v for x, y in curves for a, v in zip(x, y) if lo <= a <= hi and np.isfinite(v)] + list(extra)
    y0, y1 = min(ys), max(ys)
    pad = 0.08 * (y1 - y0 if y1 > y0 else abs(y1) * 1e-3 + 1e-12)
    axz.set_ylim(y0 - pad, y1 + pad)


def draw_W(ax, v, wt, marker, color, args):
    """Pannello W: curve dei seed (o = minimo, : = W oracolo del seed), media ± std, min della media."""
    curves = []
    if not args.no_seeds:
        for s, g in v.groupby("seed"):
            W = g["_v"].values
            iw = int(np.nanargmin(W))
            ax.plot(g["lam_in"], W, "-", color=color[s], lw=0.7, alpha=0.6, label=f"seed {s}")
            ax.plot(g["lam_in"].values[iw], W[iw], marker, color=color[s], ms=4, alpha=0.8)
            if not args.ratio:
                ax.axhline(g[wt].iloc[0], color=color[s], ls=":", lw=0.5)
            curves.append((g["lam_in"].values, W))
    x, m, sd = band(ax, v, "_v", "media ± std")
    ax.axvline(x[int(np.nanargmin(m))], color="k", ls="--", lw=1,
               label=f"min della media: {x[int(np.nanargmin(m))]:.3g}")
    if args.ratio:
        ax.axhline(1, color="k", ls=":", lw=1)
    elif args.no_seeds:
        ax.axhline(v[wt].mean(), color="k", ls=":", lw=1, label="W oracolo (media)")
    return curves, (x, m), [(x, m - sd), (x, m + sd)]


def draw_psnr(ax, df, color, args, col="psnr_in", marker="*"):
    """Pannello PSNR (o MicroSSIM, col="microssim_in"): curve dei seed (marker = max), media ± std,
    max della media. Ritorna (curve dei seed, media, bordi della banda) come liste di (x, y)."""
    curves = []
    if not args.no_seeds:
        for s, g in df.groupby("seed"):
            P = g[col].values
            if not np.isfinite(P).any():        # seed con csv vecchio (senza MicroSSIM)
                continue
            ip = int(np.nanargmax(P))
            ax.plot(g["lam_in"], P, "-", color=color[s], lw=0.7, alpha=0.6)
            ax.plot(g["lam_in"].values[ip], P[ip], marker, color=color[s], ms=7, alpha=0.8)
            curves.append((g["lam_in"].values, P))
    x, m, sd = band(ax, df, col, "media ± std")
    ax.axvline(x[int(np.nanargmax(m))], color="k", ls="--", lw=1,
               label=f"max della media: {x[int(np.nanargmax(m))]:.3g}")
    return curves, [(x, m)], [(x, m - sd), (x, m + sd)]


def draw_opt(ax, summ, sm, mode, masks, markers, color, seeds, with_labels=True, ms=False):
    """Pannello lambda ottimo per seed: minimo di W per maschera, max PSNR (e max MicroSSIM)."""
    dy = np.linspace(-0.25, 0.25, len(masks) + 1 + ms)
    for k, mask in enumerate(masks):
        t = summ[summ["W"] == f"{sm}_{mask}_{mode}"]
        lab = (f"min W {mask}: perdita PSNR {t['psnr_loss'].mean():.2f} ± {t['psnr_loss'].std():.2f} dB"
               + (f", MicroSSIM {t['ms_loss'].mean():.3f} ± {t['ms_loss'].std():.3f}" if ms else ""))
        ax.scatter(t["lam_minW"], t["seed"] + dy[k], marker=markers[mask], s=22,
                   c=[color[s] for s in t["seed"]], label=lab if with_labels else None)
    t = summ.drop_duplicates("seed")
    ax.scatter(t["lam_maxPSNR"], t["seed"] + dy[len(masks)], marker="*", s=60, c="k",
               label="max PSNR" if with_labels else None)
    if ms:
        ax.scatter(t["lam_maxMS"], t["seed"] + dy[-1], marker="P", s=40, c="0.45",
                   label="max MicroSSIM" if with_labels else None)
    ax.set_yticks(seeds)


def plot(df, summ, wcols, args, out):
    sums = [s for s in ["stack", "confocal"] if any(c.startswith(f"W_{s}_") for c in wcols)]
    masks = sorted({c.split("_")[2] for c in wcols})
    mode = wcols[0].split("_")[3]
    seeds = sorted(df["seed"].unique())
    cmap = plt.get_cmap("tab10" if len(seeds) <= 10 else "viridis")
    color = {s: cmap(i if len(seeds) <= 10 else i / max(len(seeds) - 1, 1)) for i, s in enumerate(seeds)}
    markers = dict(zip(masks, ["o", "s", "^", "D", "v"]))
    grid_x = sorted(df["lam_in"].unique())
    zoom = args.zoom > 0
    cw = 2 if zoom else 1                       # colonne della griglia per ogni "sum"

    ms = bool(has_ms(df))
    nr = len(masks) + 2 + ms
    fig = plt.figure(figsize=((6.8 + 2.8 * zoom) * len(sums), 3.3 * nr), layout="constrained")
    gs = fig.add_gridspec(nr, cw * len(sums), width_ratios=([2.4, 1] if zoom else [1]) * len(sums))
    ref = None                                  # tutti i pannelli principali: stessa scala in lambda
    for j, sm in enumerate(sums):
        windows = []                            # finestre degli zoom di W, per lo zoom di PSNR e lambda ottimo
        for i, mask in enumerate(masks):
            col = f"W_{sm}_{mask}_{mode}"
            ax = fig.add_subplot(gs[i, cw * j], sharex=ref)
            ref = ref or ax
            wt = f"Wtrue_{sm}_{mask}_{mode}"
            v = df.assign(_v=df[col] / (df[wt] if args.ratio else 1))
            curves, mean, sd_band = draw_W(ax, v, wt, markers[mask], color, args)
            if zoom:
                axz = fig.add_subplot(gs[i, cw * j + 1])
                draw_W(axz, v, wt, markers[mask], color, args)
                lo, hi = zoom_window((curves if args.zoom_on == "all" else []) + [mean], args.zoom)
                ax.axvspan(lo, hi, color="0.6", alpha=0.15, lw=0, zorder=0)
                oracle = [1.0] if args.ratio else list(v[wt].unique()) if not args.no_seeds else [v[wt].mean()]
                zoom_axes(axz, lo, hi, grid_x, "zoom sul minimo di W")
                ylim_in(axz, lo, hi, curves + [mean] + sd_band, oracle)
                windows.append((lo, hi))
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylabel(f"W / W oracolo ({mask})" if args.ratio else f"W ({mask})")
            ax.set_title(f"{args.method}+{args.prior}, lam_out={args.lam_out:g} - {sm} - {mask} - {mode}",
                         fontsize=10)
            ax.grid(alpha=0.3, which="both")
            ax.legend(fontsize=7, ncol=2 if (i == 0 and j == 0 and not args.no_seeds) else 1)
            if not (i == 0 and j == 0) and not args.no_seeds:      # legenda dei seed solo nel primo
                h, l = ax.get_legend_handles_labels()
                ax.legend([a for a, b in zip(h, l) if not b.startswith("seed")],
                          [b for b in l if not b.startswith("seed")], fontsize=7)

        ax = fig.add_subplot(gs[len(masks), cw * j], sharex=ref)
        seed_p, mean_p, band_p = draw_psnr(ax, df, color, args)
        ax.legend(fontsize=7)
        ax.set_xscale("log")
        ax.set_ylabel("PSNR a fuoco (dB)")
        ax.set_title("PSNR piano a fuoco (* = lambda oracolo)", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        win_p = (zoom_window((seed_p if args.zoom_on == "all" else []) + mean_p, args.zoom, np.nanargmax)
                 if zoom else None)
        if win_p:
            axz = fig.add_subplot(gs[len(masks), cw * j + 1])
            draw_psnr(axz, df, color, args)
            ax.axvspan(*win_p, color="0.6", alpha=0.15, lw=0, zorder=0)
            zoom_axes(axz, *win_p, grid_x, "zoom sul massimo del PSNR")
            ylim_in(axz, *win_p, seed_p + mean_p + band_p)

        win_m = None
        if ms:
            ax = fig.add_subplot(gs[len(masks) + 1, cw * j], sharex=ref)
            seed_m, mean_m, band_m = draw_psnr(ax, df, color, args, col="microssim_in", marker="P")
            ax.legend(fontsize=7)
            ax.set_xscale("log")
            ax.set_ylabel("MicroSSIM a fuoco")
            ax.set_title("MicroSSIM piano a fuoco (P = massimo)", fontsize=10)
            ax.grid(alpha=0.3, which="both")
            win_m = (zoom_window((seed_m if args.zoom_on == "all" else []) + mean_m, args.zoom, np.nanargmax)
                     if zoom else None)
            if win_m:
                axz = fig.add_subplot(gs[len(masks) + 1, cw * j + 1])
                draw_psnr(axz, df, color, args, col="microssim_in", marker="P")
                ax.axvspan(*win_m, color="0.6", alpha=0.15, lw=0, zorder=0)
                zoom_axes(axz, *win_m, grid_x, "zoom sul massimo di MicroSSIM")
                ylim_in(axz, *win_m, seed_m + mean_m + band_m)

        # zoom di lambda ottimo: unione delle finestre degli zoom di W della colonna, PSNR e MicroSSIM
        ws = windows + [w for w in (win_p, win_m) if w]
        win = (min(w[0] for w in ws), max(w[1] for w in ws)) if win_p else None

        ax = fig.add_subplot(gs[len(masks) + 1 + ms, cw * j], sharex=ref)
        draw_opt(ax, summ, sm, mode, masks, markers, color, seeds, ms=ms)
        ax.set_xscale("log")
        ax.set_ylabel("seed")
        ax.set_xlabel("lambda a fuoco")
        ax.set_title("lambda ottimo per seed", fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=7)
        if win:
            axz = fig.add_subplot(gs[len(masks) + 1 + ms, cw * j + 1], sharey=ax)
            draw_opt(axz, summ, sm, mode, masks, markers, color, seeds, with_labels=False, ms=ms)
            ax.axvspan(*win, color="0.6", alpha=0.15, lw=0, zorder=0)
            zoom_axes(axz, *win, grid_x, "zoom")
            axz.set_xlabel("lambda a fuoco")

    fig.savefig(out, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"figura: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="Results/WP_saved_3d_seeds")
    ap.add_argument("--method", default="pgd")
    ap.add_argument("--prior", default="tv")
    ap.add_argument("--lam-out", type=float, default=1e-3)
    ap.add_argument("--mode", default="standard")
    ap.add_argument("--ratio", action="store_true", help="W / W oracolo del seed invece di W")
    ap.add_argument("--no-seeds", action="store_true",
                    help="solo media ± std, senza le curve dei singoli seed")
    ap.add_argument("--zoom", type=int, default=3,
                    help="pannello di zoom accanto a ogni riga: punti della griglia a sx/dx dei minimi "
                         "di W / dei massimi del PSNR (dei seed e della media; 0 = niente zoom)")
    ap.add_argument("--zoom-on", default="all", choices=["all", "mean"],
                    help="finestra di zoom attorno agli ottimi di tutti i seed e della media (all) o "
                         "solo della curva media (mean: più stretta, le curve dei seed restano disegnate)")
    args = ap.parse_args()

    df = load(args)
    wcols = [c for c in df.columns if c.startswith("W_") and not c.startswith("W_solver")
             and c.endswith(f"_{args.mode}") and df[c].notna().any()]
    summ = summary(df, wcols)

    pd.set_option("display.width", 200)
    print(f"{df['seed'].nunique()} seed: {sorted(df['seed'].unique())}\n")
    print(summ.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
    print("\nlog10(lambda) e perdite sui seed (media ± std):")
    agg = summ.assign(l=np.log10(summ["lam_minW"]), lp=np.log10(summ["lam_maxPSNR"]),
                      lm=np.log10(summ["lam_maxMS"]))
    for w, t in agg.groupby("W"):
        print(f"  {w:28s} min W: {t['l'].mean():.2f} ± {t['l'].std():.2f}   "
              f"max PSNR: {t['lp'].mean():.2f} ± {t['lp'].std():.2f}   "
              f"perdita {t['psnr_loss'].mean():.2f} ± {t['psnr_loss'].std():.2f} dB"
              + (f"   |   max MicroSSIM: {t['lm'].mean():.2f} ± {t['lm'].std():.2f}   "
                 f"perdita {t['ms_loss'].mean():.3f} ± {t['ms_loss'].std():.3f}   "
                 f"(PSNR al max MicroSSIM {t['psnr_at_maxMS'].mean():.2f} dB)" if has_ms(df) else ""))

    tag = (f"{args.method}_{args.prior}_lamout{args.lam_out:g}" + ("_ratio" if args.ratio else "")
           + ("_mean" if args.no_seeds else "")
           + (f"_zoom{args.zoom}mean" if args.zoom_on == "mean" and not args.no_seeds else ""))
    summ.to_csv(os.path.join(args.root, f"wp_seeds_3d_{tag}.csv"), index=False)
    plot(df, summ, wcols, args, os.path.join(args.root, f"wp_seeds_3d_{tag}.png"))


if __name__ == "__main__":
    main()
