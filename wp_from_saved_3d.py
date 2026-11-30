#%%
"""
Residual whiteness W(lambda_in) dallo sweep 3D di ism_sweep_3d.py (nessun nuovo solve).

Per ogni file ism_3D_sim_<method>_<prior>_tubulin_lamin<li>_lamout<lo>.pth:
    y          = dataset['noise_image']               (25, 1, N, N), uguale per tutte le run
    lambda_hat = sum_piani A x + b                     (A, b ricostruiti con prepare_ism_data, Nz = 2)
    W          = M_eff * whiteness_measure(Z), Z con 'masked' / 'whole'
      stack    : Z sullo stack dei 25 detector, FFT 3D
      confocal : detector sommati (sum_j y_j vs sum_j lambda_hat_j), Z (N, N), FFT 2D
più la W oracolo (x = ground truth), il PSNR di ciascun piano (x / max vs gt / max, come
nel solver; quello "a fuoco" coincide con results['psnr'][-1]) e la MicroSSIM di ciascun
piano (micro_structural_similarity(gt, x), default della libreria).
Un csv vecchio senza MicroSSIM viene ricalcolato tutto.
Controllo: clean_image salvato vs sum_piani A gt + b ricostruito (clean_relerr ~ 0).

    python wp_from_saved_3d.py
    python wp_from_saved_3d.py --modes standard highpass
    python wp_from_saved_3d.py --modes standard band [--band-thr 1e-3]   (W solo nella banda dell'OTF)
    python wp_from_saved_3d.py --plot-only

Incrementale: il csv tiene le righe dei file già elaborati; a ogni lancio vengono elaborati
solo i file nuovi o riscritti (--recompute per tutti). Un nuovo lam_out (o metodo) diventa
una curva (o figura) in più automaticamente.

Output (Results/WP_saved_3d): wp_from_saved_3d.csv e una figura per <method>_<prior>_<mode>:
colonne = stack / confocal (ciascuna con accanto lo zoom sul minimo di W, --zoom), righe =
maschere + PSNR per piano + MicroSSIM per piano + iterazioni; una curva per
lam_out. lam_in = 0 non va sull'asse log: è nella tabella stampata.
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
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator, ScalarFormatter
import numpy as np
import pandas as pd
import torch
from deepinv.loss.metric import PSNR
from microssim import micro_structural_similarity

from opt_functions.Data_manager.generate_measurments import prepare_ism_data
from opt_functions.Solver_functions.whiteness import compute_whiteness, otf_band_mask, poisson_mean

PATTERN = re.compile(r"ism_3D_sim_(?P<method>[a-z]+)_(?P<prior>[a-z0-9]+)_tubulin_"
                     r"lamin(?P<li>[0-9.e+-]+)_lamout(?P<lo>[0-9.e+-]+)\.pth$")
_psnr = PSNR()


def build_physics(flux, device, cache={}):
    if flux not in cache:
        with contextlib.redirect_stdout(io.StringIO()):
            ds = prepare_ism_data(is_real=False, real_name="tubulin",
                                  load_path="Data/Simul_data/tub_3D.pth", phantom_type="tubulin",
                                  Nx=256, Ny=256, Nz=2, pxsize=40, flux=flux, device=device,
                                  show_plots=False)
        # in 3D prepare_ism_data ignora `device`: la physics va sulla GPU se è visibile
        # (device globale di real_data_load)
        if ds["back_vec"].device.type != torch.device(device).type:
            raise SystemExit(f"--device {device}, ma la physics simulata è su {ds['back_vec'].device}: "
                             "per la CPU lancia con CUDA_VISIBLE_DEVICES=\"\"")
        cache[flux] = (ds["physics"], ds["back_vec"])
    return cache[flux]


def band_masks(flux, device, x_like, rel_thr, cache={}):
    """Maschere di banda dell'OTF (mode='band') per 'stack' e 'confocal', una volta per flux."""
    if (flux, rel_thr) not in cache:
        physics, back = build_physics(flux, device)
        cache[flux, rel_thr] = {sm: otf_band_mask(physics, x_like, back.numel(), sm == "confocal", rel_thr)
                                for sm in ("stack", "confocal")}
        print(f"banda OTF (flux={flux}, soglia {rel_thr:g}): frazione di frequenze spaziali "
              + ", ".join(f"{sm} {m.float().mean().item():.3f}" for sm, m in cache[flux, rel_thr].items()))
    return cache[flux, rel_thr]


def plane_psnr(x, gt, p):
    a, b = x[:, p:p + 1], gt[:, p:p + 1]
    return _psnr(b / b.max(), a / a.max().clamp_min(1e-12)).item()


def plane_psnr_raw(x, gt, p):
    """PSNR senza normalizzazione: gt = flux * immagine, stesse unità di x; picco = max della GT."""
    a, b = x[:, p:p + 1].double(), gt[:, p:p + 1].double()
    return float(10 * torch.log10(b.max() ** 2 / torch.mean((a - b) ** 2)))


def plane_microssim(x, gt, p):
    """MicroSSIM del piano p (default della libreria, come in opt_functions/plot_results.py)."""
    a, b = (t[:, p:p + 1].squeeze().detach().cpu().numpy().astype(np.float32) for t in (x, gt))
    return float(micro_structural_similarity(b, a))


def compute(args):
    device = torch.device(args.device)
    all_files = sorted(f for f in glob.glob(os.path.join(args.folder, "ism_3D_sim_*.pth"))
                       if PATTERN.search(os.path.basename(f)))
    mtime = {os.path.basename(f): os.path.getmtime(f) for f in all_files}

    # incrementale: tiene le righe del csv dei file invariati (stesso mtime) se il csv ha
    # già tutte le colonne richieste; elabora solo i file nuovi o riscritti (--recompute: tutti)
    wanted = [f"W_{s}_{m}_{o}" for s in args.sums for m in args.masks for o in args.modes]
    wanted += ["microssim_in", "microssim_out"]
    old = pd.read_csv(args.csv) if os.path.exists(args.csv) and not args.recompute else None
    if old is not None and ("mtime" not in old or not set(wanted) <= set(old.columns)):
        print("csv esistente senza mtime o senza tutte le colonne richieste: ricalcolo tutto")
        old = None
    if old is not None and "band" in args.modes and not old.get("band_thr", pd.Series([np.nan])).eq(args.band_thr).all():
        print("csv esistente con un'altra --band-thr: ricalcolo tutto")
        old = None
    if old is not None:
        old = old[old["file"].map(mtime).eq(old["mtime"])]      # via i file spariti o riscritti
    done = set() if old is None else set(old["file"])
    files = [f for f in all_files if os.path.basename(f) not in done]
    print(f"{len(all_files)} file: {len(done)} già nel csv, {len(files)} da elaborare")

    rows, oracle_cache = [], {}
    for n, f in enumerate(files):
        try:
            d = torch.load(f, map_location=device, weights_only=False)
        except Exception as e:         # es. file che lo sweep sta ancora scrivendo
            print(f"[{n + 1}/{len(files)}] salto {os.path.basename(f)} (non leggibile: {e}); "
                  "verrà elaborato al prossimo lancio")
            continue
        h, r, ds = d["hparams"], d["results"], d["dataset"]
        flux = h.get("flux", 20)
        physics, back = build_physics(flux, device)
        y = ds["noise_image"].to(device).float()
        x = r["x_result"].to(device).float()
        gt = ds["ground_truth"].to(device).float()

        with torch.no_grad():
            clean_saved = ds["clean_image"].to(device).float()
            clean_relerr = (torch.linalg.norm(poisson_mean(gt, physics, back, True) - clean_saved)
                            / torch.linalg.norm(clean_saved)).item()
            row = {"file": os.path.basename(f), "mtime": mtime[os.path.basename(f)],
                   "method": h["method"], "prior": h["prior"],
                   "lam_in": float(h["lam_in"]), "lam_out": float(h["lam_out"]), "flux": flux,
                   "psnr_in": plane_psnr(x, gt, 1), "psnr_out": plane_psnr(x, gt, 0),
                   "psnr_raw_in": plane_psnr_raw(x, gt, 1), "psnr_raw_out": plane_psnr_raw(x, gt, 0),
                   "microssim_in": plane_microssim(x, gt, 1), "microssim_out": plane_microssim(x, gt, 0),
                   "n_iter": int(torch.as_tensor(r["funct"]).numel()),
                   "W_solver_stack": r.get("whiteness"), "W_solver_confocal": r.get("whiteness_confocal"),
                   "clean_relerr": clean_relerr,
                   "y_sum": float(y.sum()), "y_sqsum": float((y ** 2).sum()),
                   "band_thr": args.band_thr if "band" in args.modes else np.nan}
        bands = band_masks(flux, device, gt, args.band_thr) if "band" in args.modes else {}

        for sm in args.sums:
            for mask in args.masks:
                for mode in args.modes:
                    kw = dict(mask_type=mask, mode=mode, cutoff=args.cutoff, confocal=(sm == "confocal"),
                              band_mask=bands.get(sm) if mode == "band" else None)
                    key = f"{sm}_{mask}_{mode}"
                    W, zm = compute_whiteness(x, y, physics, back, True, **kw)
                    row[f"W_{key}"], row[f"zmean_{sm}_{mask}"] = W.item(), zm.item()
                    ok = (row["y_sum"], row["y_sqsum"], key)
                    if ok not in oracle_cache:
                        oracle_cache[ok] = compute_whiteness(gt, y, physics, back, True, **kw)[0].item()
                    row[f"Wtrue_{key}"] = oracle_cache[ok]
        rows.append(row)
        print(f"[{n + 1}/{len(files)}] {row['method']}+{row['prior']} lam_in={row['lam_in']:.4g} "
              f"lam_out={row['lam_out']:.4g}  PSNR in/out={row['psnr_in']:.2f}/{row['psnr_out']:.2f}  "
              f"MicroSSIM in/out={row['microssim_in']:.3f}/{row['microssim_out']:.3f}  "
              + "  ".join(f"{k}={v:.4g}" for k, v in row.items() if k.startswith("W_"))
              + f"  clean_relerr={clean_relerr:.1e}")

    df = pd.concat([d for d in (old, pd.DataFrame(rows)) if d is not None and not d.empty],
                   ignore_index=True)
    if df.empty:
        raise SystemExit(f"nessun file in {args.folder}")
    df = df.sort_values(["method", "prior", "lam_out", "lam_in"])
    df.to_csv(args.csv, index=False)
    n_y = df[["y_sum", "y_sqsum"]].drop_duplicates().shape[0]
    print(f"csv: {args.csv}\nmisure y distinte: {n_y}  |  max clean_relerr: {df['clean_relerr'].max():.2e}")
    if n_y > 1:
        print("ATTENZIONE: le run non hanno tutte la stessa y: le curve non sono confrontabili")
    return df


def draw_zoom(axz, ax, curves, Wt, k):
    """
    Pannello di zoom accanto al pannello W `ax`: per ogni curva i k punti della griglia a
    sinistra e a destra del minimo, con la W oracolo e le linee del minimo (x log, y lineare).
    Nel pannello principale la zona ingrandita è una fascia grigia (non copre le curve).
    """
    lo_x = min(li[max(iw - k, 0)] for li, W, c, iw in curves)
    hi_x = max(li[min(iw + k, len(li) - 1)] for li, W, c, iw in curves)
    ys = [Wt] + [w for li, W, c, iw in curves for x, w in zip(li, W) if lo_x <= x <= hi_x]
    y0, y1 = min(ys), max(ys)
    pad = 0.08 * (y1 - y0 if y1 > y0 else abs(y1) * 1e-3 + 1e-12)

    ax.axvspan(lo_x, hi_x, color="0.6", alpha=0.15, lw=0, zorder=0)
    for li, W, c, iw in curves:
        sel = (li >= lo_x) & (li <= hi_x)
        axz.plot(li[sel], W[sel], ".-", color=c, ms=5)
        axz.axvline(li[iw], color=c, ls="--", lw=0.8)
    axz.axhline(Wt, color="k", ls=":", lw=1)
    grid_x = sorted({float(x) for li, W, c, iw in curves for x in li})
    zoom_axes(axz, lo_x, hi_x, grid_x, "zoom sul minimo di W")
    axz.set_ylim(y0 - pad, y1 + pad)
    return lo_x, hi_x


def zoom_axes(axz, lo_x, hi_x, grid_x, title):
    """Assi di un pannello di zoom: x log con tick solo sui lambda della griglia, y lineare."""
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


def plot(df, args):
    keys = [c[2:].split("_") for c in df.columns if c.startswith("W_") and not c.startswith("W_solver")]
    sums = [s for s in ["stack", "confocal"] if s in {k[0] for k in keys}]
    masks = sorted({k[1] for k in keys})
    modes = sorted({k[2] for k in keys})
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    zoom = args.zoom > 0
    cw = 2 if zoom else 1                       # colonne della griglia per ogni "sum"

    for (meth, prior), g in df.groupby(["method", "prior"]):
        lam_outs = sorted(g["lam_out"].unique())
        has_ms = "microssim_in" in g and g["microssim_in"].notna().any()     # csv vecchi: senza MicroSSIM
        for mode in modes:
            nr = len(masks) + 2 + has_ms
            fig = plt.figure(figsize=((6 + 2.6 * zoom) * len(sums), 3.4 * nr), layout="constrained")
            gs = fig.add_gridspec(nr, cw * len(sums), width_ratios=([2.4, 1] if zoom else [1]) * len(sums))
            print(f"\n[{meth}+{prior} {mode}] {'sum':8s} {'mask':7s} {'lam_out':>8s} "
                  f"{'lam_in(min W)':>13s} {'PSNR in':>7s} {'MS in':>6s} {'lam_in(oracle)':>14s} {'PSNR in':>7s} "
                  f"{'lam_in(max MS)':>14s} {'MS in':>6s} {'W(lam_in=0)':>11s} {'W oracle':>8s}")
            for j, sm in enumerate(sums):
                ref = None              # tutti i pannelli principali della colonna: stessa scala in lambda
                windows = []            # finestre degli zoom di W, per lo zoom di PSNR e iterazioni
                for i, mask in enumerate(masks):
                    col = f"W_{sm}_{mask}_{mode}"
                    if col not in g:
                        continue
                    ax = fig.add_subplot(gs[i, cw * j], sharex=ref)
                    ref = ref or ax
                    Wt = g[f"Wtrue_{sm}_{mask}_{mode}"].iloc[0]
                    curves = []
                    for c, lo in zip(itertools.cycle(colors), lam_outs):
                        s = g[g["lam_out"] == lo].sort_values("lam_in")
                        s0, s = s[s["lam_in"] == 0], s[s["lam_in"] > 0]
                        if s.empty:
                            continue
                        li, W, P = s["lam_in"].values, s[col].values, s["psnr_in"].values
                        iw, ip = int(np.nanargmin(W)), int(np.nanargmax(P))
                        ax.semilogx(li, W, ".-", color=c, ms=3, label=f"lam_out={lo:g}: min W {li[iw]:.3g}")
                        ax.axvline(li[iw], color=c, ls="--", lw=0.8)
                        curves.append((li, W, c, iw))
                        W0 = s0[col].iloc[0] if not s0.empty else np.nan
                        M = s["microssim_in"].values if has_ms else np.full(len(li), np.nan)
                        im = int(np.nanargmax(M)) if np.isfinite(M).any() else 0
                        print(f"[{meth}+{prior} {mode}] {sm:8s} {mask:7s} {lo:8.3g} {li[iw]:13.4g} "
                              f"{P[iw]:7.2f} {M[iw]:6.3f} {li[ip]:14.4g} {P[ip]:7.2f} "
                              f"{li[im]:14.4g} {M[im]:6.3f} {W0:11.4g} {Wt:8.4g}")
                    ax.axhline(Wt, color="k", ls=":", lw=1, label=f"W oracle {Wt:.3g}")
                    ax.set_yscale("log")
                    ax.set_ylabel(f"W ({mask})")
                    ax.set_title(f"{meth}+{prior} - {sm} - {mask} - {mode}", fontsize=10)
                    ax.grid(alpha=0.3, which="both")
                    ax.legend(fontsize=7)
                    if zoom and curves:
                        windows.append(draw_zoom(fig.add_subplot(gs[i, cw * j + 1]), ax, curves, Wt, args.zoom))

                # zoom delle iterazioni: l'unione delle finestre degli zoom di W della colonna;
                # zoom del PSNR: --zoom punti della griglia attorno al massimo del PSNR a fuoco di ogni curva
                win = (min(w[0] for w in windows), max(w[1] for w in windows)) if windows else None
                runs = [(c, lo, g[(g["lam_out"] == lo) & (g["lam_in"] > 0)].sort_values("lam_in"))
                        for c, lo in zip(itertools.cycle(colors), lam_outs)]
                runs = [(c, lo, s) for c, lo, s in runs if not s.empty]
                grid_x = sorted(g.loc[g["lam_in"] > 0, "lam_in"].unique())
                win_p = None
                if zoom and runs:
                    k, ips = args.zoom, [(s["lam_in"].values, int(np.nanargmax(s["psnr_in"].values)))
                                         for c, lo, s in runs]
                    win_p = (min(li[max(ip - k, 0)] for li, ip in ips),
                             max(li[min(ip + k, len(li) - 1)] for li, ip in ips))

                # PSNR per piano
                ax = fig.add_subplot(gs[len(masks), cw * j], sharex=ref)
                ref = ref or ax
                axz = fig.add_subplot(gs[len(masks), cw * j + 1]) if win_p else None
                for c, lo, s in runs:
                    li = s["lam_in"].values
                    ip = int(np.nanargmax(s["psnr_in"].values))
                    for a in [ax] + ([axz] if axz else []):
                        a.plot(li, s["psnr_in"], ".-", color=c, ms=3, label=f"a fuoco, lam_out={lo:g}")
                        a.plot(li, s["psnr_out"], ".:", color=c, ms=3, label=f"fuori fuoco, lam_out={lo:g}")
                        a.axvline(li[ip], color=c, ls="--", lw=0.8)
                ax.set_xscale("log")
                ax.set_ylabel("PSNR (dB)")
                ax.set_title("PSNR per piano (-- : lam_in oracolo a fuoco)", fontsize=10)
                ax.grid(alpha=0.3, which="both")
                ax.legend(fontsize=7)
                if axz:
                    ax.axvspan(*win_p, color="0.6", alpha=0.15, lw=0, zorder=0)
                    zoom_axes(axz, *win_p, grid_x, "zoom sul massimo del PSNR a fuoco")
                    inwin = pd.concat([s[(s["lam_in"] >= win_p[0]) & (s["lam_in"] <= win_p[1])] for c, lo, s in runs])
                    yv = inwin[["psnr_in", "psnr_out"]].values
                    pad = 0.08 * max(np.nanmax(yv) - np.nanmin(yv), 0.1)
                    axz.set_ylim(np.nanmin(yv) - pad, np.nanmax(yv) + pad)

                # MicroSSIM per piano (zoom: --zoom punti attorno al massimo a fuoco di ogni curva)
                if has_ms:
                    ax = fig.add_subplot(gs[len(masks) + 1, cw * j], sharex=ref)
                    win_m = None
                    if zoom and runs:
                        k, ims = args.zoom, [(s["lam_in"].values, int(np.nanargmax(s["microssim_in"].values)))
                                             for c, lo, s in runs]
                        win_m = (min(li[max(im - k, 0)] for li, im in ims),
                                 max(li[min(im + k, len(li) - 1)] for li, im in ims))
                    axz = fig.add_subplot(gs[len(masks) + 1, cw * j + 1]) if win_m else None
                    for c, lo, s in runs:
                        li = s["lam_in"].values
                        im = int(np.nanargmax(s["microssim_in"].values))
                        for a in [ax] + ([axz] if axz else []):
                            a.plot(li, s["microssim_in"], ".-", color=c, ms=3,
                                   label=f"a fuoco, lam_out={lo:g}: max {li[im]:.3g}")
                            a.plot(li, s["microssim_out"], ".:", color=c, ms=3, label=f"fuori fuoco, lam_out={lo:g}")
                            a.axvline(li[im], color=c, ls="--", lw=0.8)
                    ax.set_xscale("log")
                    ax.set_ylabel("MicroSSIM")
                    ax.set_title("MicroSSIM per piano (-- : lam_in del massimo a fuoco)", fontsize=10)
                    ax.grid(alpha=0.3, which="both")
                    ax.legend(fontsize=7)
                    if axz:
                        ax.axvspan(*win_m, color="0.6", alpha=0.15, lw=0, zorder=0)
                        zoom_axes(axz, *win_m, grid_x, "zoom sul massimo di MicroSSIM a fuoco")
                        inwin = pd.concat([s[(s["lam_in"] >= win_m[0]) & (s["lam_in"] <= win_m[1])]
                                           for c, lo, s in runs])
                        yv = inwin[["microssim_in", "microssim_out"]].values
                        pad = 0.08 * max(np.nanmax(yv) - np.nanmin(yv), 1e-3)
                        axz.set_ylim(np.nanmin(yv) - pad, np.nanmax(yv) + pad)

                # iterazioni del solver
                ax = fig.add_subplot(gs[len(masks) + 1 + has_ms, cw * j], sharex=ref)
                axz = fig.add_subplot(gs[len(masks) + 1 + has_ms, cw * j + 1]) if win else None
                for c, lo, s in runs:
                    for a in [ax] + ([axz] if axz else []):
                        a.plot(s["lam_in"], s["n_iter"], ".-", color=c, ms=3, lw=0.8, label=f"lam_out={lo:g}")
                ax.set_xscale("log")
                ax.set_yscale("log")
                ax.axhline(100, color="tab:orange", ls=":", lw=0.8)
                ax.set_xlabel("lambda a fuoco")
                ax.set_ylabel("n_iter")
                ax.grid(alpha=0.3, which="both")
                ax.legend(fontsize=7)
                if axz:
                    ax.axvspan(*win, color="0.6", alpha=0.15, lw=0, zorder=0)
                    zoom_axes(axz, *win, grid_x, "zoom")
                    axz.set_xlabel("lambda a fuoco")
                    inwin = pd.concat([s[(s["lam_in"] >= win[0]) & (s["lam_in"] <= win[1])] for c, lo, s in runs])
                    axz.set_ylim(0, inwin["n_iter"].max() * 1.08)

            out = os.path.join(args.out, f"wp_from_saved_3d_{meth}_{prior}_{mode}.png")
            fig.savefig(out, dpi=120, bbox_inches="tight")
            plt.close(fig)
            print(f"figura: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="Results/ism_results_3d_sweep")
    ap.add_argument("--masks", nargs="+", default=["masked", "whole"])
    ap.add_argument("--sums", nargs="+", default=["stack", "confocal"])
    ap.add_argument("--modes", nargs="+", default=["standard"], help="standard / highpass / band")
    ap.add_argument("--cutoff", type=float, default=0.10, help="solo per highpass")
    ap.add_argument("--band-thr", type=float, default=1e-3,
                    help="solo per band: frequenze con |OTF| > band_thr * |OTF(0)|")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="Results/WP_saved_3d")
    ap.add_argument("--plot-only", action="store_true")
    ap.add_argument("--recompute", action="store_true",
                    help="rielabora tutti i file (di default solo quelli nuovi o riscritti)")
    ap.add_argument("--zoom", type=int, default=3,
                    help="pannello di zoom accanto a ogni W: punti della griglia a sx/dx del minimo (0 = niente zoom)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    args.csv = os.path.join(args.out, "wp_from_saved_3d.csv")
    df = pd.read_csv(args.csv) if args.plot_only else compute(args)
    plot(df, args)


if __name__ == "__main__":
    main()
