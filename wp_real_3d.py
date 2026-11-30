#%%
"""
Residual whiteness W(lambda_in) dallo sweep 3D su dati REALI (ism_sweep_3d.py --real <nome>),
nessun nuovo solve. Come wp_from_saved_3d.py, ma senza ground truth: niente PSNR, MicroSSIM
né W oracolo. Al loro posto:
  - intensità totale per piano (sum x_p) e n_iter in funzione di lambda_in;
  - un mosaico del piano a fuoco (e fuori fuoco) ai lambda scelti dai minimi delle W e a
    qualche lambda di riferimento, per il controllo visivo.

Per ogni file ism_3D_real_<method>_<prior>_<nome>_lamin<li>_lamout<lo>.pth:
    y          = dataset['noise_image']               (25, 1, N, N)
    lambda_hat = sum_piani A x + b                     (A, b da prepare_ism_data(is_real=True))
    W          = M_eff * whiteness_measure(Z), Z con 'masked' / 'whole', stack / confocal
                 (--modes standard band: anche W nella banda dell'OTF, vedi otf_band_mask)

    python wp_real_3d.py --real 02_TUB
    python wp_real_3d.py --real 02_TUB --modes standard band
    python wp_real_3d.py --real 02_TUB --plot-only

Incrementale come wp_from_saved_3d.py (righe del csv tenute se il file non è cambiato).
Output (Results/WP_real_3d_<nome>): wp_real_3d.csv, wp_real_3d_<method>_<prior>_<mode>.png
(colonne stack / confocal con zoom sul minimo di W; righe = maschere, intensità per piano,
n_iter; una curva per lam_out) e recon_<method>_<prior>_lamout<lo>.png (mosaico).
"""
import argparse
import contextlib
import glob
import io
import itertools
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from opt_functions.Data_manager.generate_measurments import prepare_ism_data
from opt_functions.Solver_functions.whiteness import compute_whiteness, otf_band_mask
from wp_from_saved_3d import zoom_axes

PATTERN = re.compile(r"ism_3D_real_(?P<method>[a-z]+)_(?P<prior>[a-z0-9]+)_(?P<name>.+)_"
                     r"lamin(?P<li>[0-9.e+-]+)_lamout(?P<lo>[0-9.e+-]+)\.pth$")


def build_physics(name, device, cache={}):
    if name not in cache:
        with contextlib.redirect_stdout(io.StringIO()):
            ds = prepare_ism_data(is_real=True, real_name=name, Nz=2, device=device, show_plots=False)
        # prepare_ism_data mette la physics sul device globale (GPU se visibile)
        if ds["back_vec"].device.type != torch.device(device).type:
            raise SystemExit(f"--device {device}, ma la physics è su {ds['back_vec'].device}: "
                             "per la CPU lancia con CUDA_VISIBLE_DEVICES=\"\"")
        cache[name] = (ds["physics"], ds["back_vec"])
    return cache[name]


def compute(args):
    device = torch.device(args.device)
    all_files = sorted(f for f in glob.glob(os.path.join(args.folder, "ism_3D_real_*.pth"))
                       if PATTERN.search(os.path.basename(f)))
    mtime = {os.path.basename(f): os.path.getmtime(f) for f in all_files}

    wanted = [f"W_{s}_{m}_{o}" for s in args.sums for m in args.masks for o in args.modes]
    old = pd.read_csv(args.csv) if os.path.exists(args.csv) and not args.recompute else None
    if old is not None and not set(wanted) <= set(old.columns):
        print("csv esistente senza tutte le colonne richieste: ricalcolo tutto")
        old = None
    if old is not None and "band" in args.modes and not old["band_thr"].dropna().eq(args.band_thr).all():
        print("csv esistente con un'altra --band-thr: ricalcolo tutto")
        old = None
    if old is not None:
        # modi già nel csv ma non richiesti (es. band): calcolati anche per i file nuovi, così il csv
        # non ha righe con NaN in quelle colonne
        for mode in sorted({c.split("_")[3] for c in old.columns
                            if c.startswith("W_") and not c.startswith("W_solver")} - set(args.modes)):
            args.modes.append(mode)
            if mode == "band" and old["band_thr"].notna().any():
                args.band_thr = float(old["band_thr"].dropna().iloc[0])
            print(f"il csv ha anche W '{mode}': calcolata anche per i file nuovi")
        wanted = [f"W_{s}_{m}_{o}" for s in args.sums for m in args.masks for o in args.modes]
        old = old[old["file"].map(mtime).eq(old["mtime"])]          # via i file spariti o riscritti
        miss = old[wanted].isna().any(axis=1)                       # righe senza una W richiesta: rifatte
        if miss.any():
            print(f"{int(miss.sum())} righe del csv senza tutte le W richieste: ricalcolate")
        old = old[~miss]
    done = set() if old is None else set(old["file"])
    files = [f for f in all_files if os.path.basename(f) not in done]
    print(f"{len(all_files)} file: {len(done)} già nel csv, {len(files)} da elaborare")

    rows, bands = [], {}
    for n, f in enumerate(files):
        try:
            d = torch.load(f, map_location=device, weights_only=False)
        except Exception as e:         # es. file che lo sweep sta ancora scrivendo
            print(f"[{n + 1}/{len(files)}] salto {os.path.basename(f)} (non leggibile: {e})")
            continue
        h, r, ds = d["hparams"], d["results"], d["dataset"]
        name = h["real_name"]
        physics, back = build_physics(name, device)
        y = ds["noise_image"].to(device).float()
        x = r["x_result"].to(device).float()
        if "band" in args.modes and name not in bands:
            bands[name] = {sm: otf_band_mask(physics, x, back.numel(), sm == "confocal", args.band_thr)
                           for sm in ("stack", "confocal")}
            print(f"banda OTF (soglia {args.band_thr:g}): "
                  + ", ".join(f"{sm} {m.float().mean().item():.3f}" for sm, m in bands[name].items()))
        row = {"file": os.path.basename(f), "mtime": mtime[os.path.basename(f)], "real_name": name,
               "method": h["method"], "prior": h["prior"],
               "lam_in": float(h["lam_in"]), "lam_out": float(h["lam_out"]),
               "n_iter": int(torch.as_tensor(r["funct"]).numel()), "time_s": h.get("time_s"),
               "W_solver_stack": r.get("whiteness"), "W_solver_confocal": r.get("whiteness_confocal"),
               "mass_in": x[:, 1].sum().item(), "mass_out": x[:, 0].sum().item(),
               "y_sum": float(y.sum()),
               "band_thr": args.band_thr if "band" in args.modes else np.nan}
        with torch.no_grad():
            for sm in args.sums:
                for mask in args.masks:
                    for mode in args.modes:
                        W, zm = compute_whiteness(x, y, physics, back, True, mask_type=mask, mode=mode,
                                                  cutoff=args.cutoff, confocal=(sm == "confocal"),
                                                  band_mask=bands[name][sm] if mode == "band" else None)
                        row[f"W_{sm}_{mask}_{mode}"], row[f"zmean_{sm}_{mask}"] = W.item(), zm.item()
        rows.append(row)
        print(f"[{n + 1}/{len(files)}] {row['method']}+{row['prior']} lam_in={row['lam_in']:.4g} "
              f"lam_out={row['lam_out']:.4g} n_iter={row['n_iter']}  "
              + "  ".join(f"{k}={v:.5g}" for k, v in row.items() if k.startswith("W_") and "solver" not in k))
        del d, x, y
        torch.cuda.empty_cache() if device.type == "cuda" else None

    df = pd.concat([d for d in (old, pd.DataFrame(rows)) if d is not None and not d.empty],
                   ignore_index=True)
    if df.empty:
        raise SystemExit(f"nessun file in {args.folder}")
    df = df.sort_values(["method", "prior", "lam_out", "lam_in"])
    df.to_csv(args.csv, index=False)
    print(f"csv: {args.csv}")
    if df["y_sum"].nunique() > 1:
        print("ATTENZIONE: le run non hanno tutte la stessa y")
    return df


def wcols_of(df, mode):
    return [c for c in df.columns if c.startswith("W_") and not c.startswith("W_solver")
            and c.endswith(f"_{mode}") and df[c].notna().any()]


def plot(df, args):
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    modes = sorted({c.split("_")[3] for c in df.columns if c.startswith("W_") and not c.startswith("W_solver")})
    k = args.zoom
    cw = 2 if k > 0 else 1
    for (meth, prior), g in df[df["lam_in"] > 0].groupby(["method", "prior"]):
        lam_outs = sorted(g["lam_out"].unique())
        grid_x = sorted(g["lam_in"].unique())
        for mode in modes:
            wc = wcols_of(g, mode)
            sums = [s for s in ("stack", "confocal") if any(c.startswith(f"W_{s}_") for c in wc)]
            masks = sorted({c.split("_")[2] for c in wc})
            nr = len(masks) + 2
            fig = plt.figure(figsize=((6 + 2.6 * (k > 0)) * len(sums), 3.4 * nr), layout="constrained")
            gs = fig.add_gridspec(nr, cw * len(sums), width_ratios=([2.4, 1] if k > 0 else [1]) * len(sums))
            print(f"\n[{meth}+{prior} {mode}] lambda del minimo di W")
            for j, sm in enumerate(sums):
                ref = None
                for i, mask in enumerate(masks):
                    col = f"W_{sm}_{mask}_{mode}"
                    ax = fig.add_subplot(gs[i, cw * j], sharex=ref)
                    ref = ref or ax
                    axz = fig.add_subplot(gs[i, cw * j + 1]) if k > 0 else None
                    lo_x, hi_x, ys = np.inf, -np.inf, []
                    for c, lo in zip(itertools.cycle(colors), lam_outs):
                        s = g[g["lam_out"] == lo].sort_values("lam_in")
                        li, W = s["lam_in"].values, s[col].values
                        if not np.isfinite(W).any():
                            print(f"   {sm:8s} {mask:7s} lam_out={lo:<8g} nessuna W {mode}: rilancia senza "
                                  f"--plot-only con --modes {mode}")
                            continue
                        iw = int(np.nanargmin(W))
                        print(f"   {sm:8s} {mask:7s} lam_out={lo:<8g} min W a lam_in={li[iw]:.4g} (W={W[iw]:.5g})")
                        for a in [ax] + ([axz] if axz else []):
                            a.plot(li, W, ".-", color=c, ms=3,
                                   label=f"lam_out={lo:g}: min W {li[iw]:.3g}" if a is ax else None)
                            a.axvline(li[iw], color=c, ls="--", lw=0.8)
                        a0, a1 = max(iw - k, 0), min(iw + k, len(li) - 1)
                        lo_x, hi_x = min(lo_x, li[a0]), max(hi_x, li[a1])
                        ys += list(W[a0:a1 + 1])
                    ax.set_xscale("log")
                    ax.set_yscale("log")
                    ax.set_ylabel(f"W ({mask})")
                    ax.set_title(f"{meth}+{prior} - {sm} - {mask} - {mode}", fontsize=10)
                    ax.grid(alpha=0.3, which="both")
                    ax.legend(fontsize=7)
                    if axz and ys:
                        ax.axvspan(lo_x, hi_x, color="0.6", alpha=0.15, lw=0, zorder=0)
                        zoom_axes(axz, lo_x, hi_x, grid_x, "zoom sul minimo di W")
                        y0, y1 = np.nanmin(ys), np.nanmax(ys)
                        pad = 0.08 * (y1 - y0 if y1 > y0 else abs(y1) * 1e-3 + 1e-12)
                        axz.set_ylim(y0 - pad, y1 + pad)

                ax = fig.add_subplot(gs[len(masks), cw * j], sharex=ref)
                for c, lo in zip(itertools.cycle(colors), lam_outs):
                    s = g[g["lam_out"] == lo].sort_values("lam_in")
                    m0 = s["mass_in"].iloc[0] + s["mass_out"].iloc[0]
                    ax.plot(s["lam_in"], s["mass_in"] / m0, ".-", color=c, ms=3, label=f"a fuoco, lam_out={lo:g}")
                    ax.plot(s["lam_in"], s["mass_out"] / m0, ".:", color=c, ms=3, label=f"fuori fuoco, lam_out={lo:g}")
                ax.set_xscale("log")
                ax.set_ylabel("sum x_p / sum x (lam_in min)")
                ax.set_title("intensità per piano (nessuna ground truth)", fontsize=10)
                ax.grid(alpha=0.3, which="both")
                ax.legend(fontsize=7)

                ax = fig.add_subplot(gs[len(masks) + 1, cw * j], sharex=ref)
                for c, lo in zip(itertools.cycle(colors), lam_outs):
                    s = g[g["lam_out"] == lo].sort_values("lam_in")
                    ax.plot(s["lam_in"], s["n_iter"], ".-", color=c, ms=3, lw=0.8, label=f"lam_out={lo:g}")
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.set_xlabel("lambda a fuoco")
                ax.set_ylabel("n_iter")
                ax.grid(alpha=0.3, which="both")
                ax.legend(fontsize=7)
            out = os.path.join(args.out, f"wp_real_3d_{meth}_{prior}_{mode}.png")
            fig.savefig(out, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"figura: {out}")


def mosaic(df, args):
    """Piano a fuoco (riga 1) e fuori fuoco (riga 2) ai lambda dei minimi di W (mode 'standard')
    e ai lambda della griglia più vicini a ogni decade; crop centrale --crop px."""
    for (meth, prior, lo), g in df.groupby(["method", "prior", "lam_out"]):
        g = g.sort_values("lam_in")
        li = g["lam_in"].values
        picks = {}
        for col in wcols_of(g, "standard"):
            v = li[int(np.nanargmin(g[col].values))]
            picks.setdefault(v, []).append(col[2:-len("_standard")])
        pos = li[li > 0]
        for dec in range(int(np.floor(np.log10(pos.min()))), int(np.ceil(np.log10(pos.max()))) + 1):
            v = pos[np.argmin(np.abs(np.log10(pos) - dec))]
            picks.setdefault(v, [])
        if 0.0 in li:
            picks.setdefault(0.0, [])
        lams = sorted(picks)
        fig, axs = plt.subplots(2, len(lams), figsize=(2.6 * len(lams), 5.6), squeeze=False,
                                layout="constrained")
        for j, lam in enumerate(lams):
            f = os.path.join(args.folder, g.loc[g["lam_in"] == lam, "file"].iloc[0])
            x = torch.load(f, map_location="cpu", weights_only=False)["results"]["x_result"].float()
            N = x.shape[-1]
            c0 = max((N - args.crop) // 2, 0)
            for i, p in enumerate((1, 0)):
                im = x[0, p, c0:c0 + args.crop, c0:c0 + args.crop].numpy()
                axs[i, j].imshow(im, cmap="magma", vmin=0, vmax=np.percentile(im, 99.7))
                axs[i, j].set_xticks([]); axs[i, j].set_yticks([])
            tag = "\n".join(picks[lam]) if picks[lam] else ""
            axs[0, j].set_title(f"lam_in={lam:.3g}" + (f"\nmin W: {tag}" if tag else ""), fontsize=7)
        axs[0, 0].set_ylabel("a fuoco")
        axs[1, 0].set_ylabel("fuori fuoco")
        fig.suptitle(f"{meth}+{prior}, lam_out={lo:g} (crop {args.crop}px, scala per immagine)", fontsize=10)
        out = os.path.join(args.out, f"recon_{meth}_{prior}_lamout{lo:g}.png")
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"figura: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="02_TUB")
    ap.add_argument("--folder", default=None, help="default: Results/ism_results_3d_real_<real>")
    ap.add_argument("--masks", nargs="+", default=["masked", "whole"])
    ap.add_argument("--sums", nargs="+", default=["stack", "confocal"])
    ap.add_argument("--modes", nargs="+", default=["standard"], help="standard / highpass / band")
    ap.add_argument("--cutoff", type=float, default=0.10, help="solo per highpass")
    ap.add_argument("--band-thr", type=float, default=1e-3, help="solo per band")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None, help="default: Results/WP_real_3d_<real>")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--zoom", type=int, default=3, help="punti della griglia a sx/dx del minimo (0 = niente zoom)")
    ap.add_argument("--crop", type=int, default=400, help="lato del crop centrale nel mosaico (px)")
    args = ap.parse_args()
    args.folder = args.folder or f"Results/ism_results_3d_real_{args.real}"
    args.out = args.out or f"Results/WP_real_3d_{args.real}"
    os.makedirs(args.out, exist_ok=True)
    args.csv = os.path.join(args.out, "wp_real_3d.csv")
    df = pd.read_csv(args.csv) if args.plot_only else compute(args)
    plot(df, args)
    mosaic(df, args)


if __name__ == "__main__":
    main()
