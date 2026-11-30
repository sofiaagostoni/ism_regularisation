#%%
"""
Diagnostica della whiteness sullo sweep 3D di ism_sweep_3d.py (nessun nuovo solve):
perché W(lambda_in) è così piatta?

Con la standardizzazione 'whole' il residuo si scompone esattamente:
    Z  = (y - lam_hat) / sqrt(lam_hat) = Zn + Zd
    Zn = (y - lam_gt)       / sqrt(lam_hat)     rumore       (lam_gt  = sum_piani A gt + b)
    Zd = (lam_gt - lam_hat) / sqrt(lam_hat)     bias della ricostruzione (lam_hat = sum_piani A x + b)
e nello spettro |FZ|^2 = |FZn|^2 + |FZd|^2 + 2 Re(FZn conj FZd).
Per ogni run, per stack / confocal e su tutte le frequenze ('all') o solo sulla banda dell'OTF
('band', vedi otf_band_mask):
    eps2   = sum|FZd|^2 / sum|FZn|^2              energia del bias rispetto al rumore
    rho    = sum 2Re(FZn conj FZd) / sum|FZn|^2   correlazione rumore-bias (< 0: x_hat assorbe
                                                  rumore, cioè overfitting)
    dW     = W(Z) - W(Zn)                         effetto della ricostruzione su W
    dWpred = W(Zd) * eps2^2                       previsione al 2° ordine se bias e rumore fossero
                                                  indipendenti; W(Zd) misura quanto è concentrato
                                                  lo spettro del bias
Riferimento: sigma_W, deviazione standard Monte Carlo di W per solo rumore (y_k ~ Poisson(lam_gt),
Z = (y_k - lam_gt) / sqrt(lam_gt)), --mc realizzazioni. Se l'escursione di dW nella zona utile è
<< sigma_W, il minimo di W dipende dalla realizzazione del rumore più che da lambda.

Per piano (p = in: piano 1, a fuoco; p = out: piano 0), il bias si scompone ancora:
    Zd = Zd_in + Zd_out,   Zd_p = to_sum(A_p (gt_p - x_hat_p)) / sqrt(lam_hat)
    eps2_in, eps2_out = sum|FZd_p|^2 / sum|FZn|^2       bias che ciascun piano lascerebbe nei dati
    canc   = sum|FZd|^2 / (sum|FZd_in|^2 + sum|FZd_out|^2)
             ~1: errori dei piani scorrelati nei dati; << 1: si cancellano nella somma (scambio di
             intensità fra piani invisibile ai dati); > 1: si sommano
e nel dominio dell'immagine (senza A):
    relx_p = ||x_hat_p - gt_p|| / ||gt_p||,   mass_p = sum x_hat_p / sum gt_p

Calcoli in float64. Solo standardizzazione 'whole': la 'masked' non è lineare in y, la
scomposizione non vale.

    python wp_bias_noise_3d.py [--band-thr 1e-3] [--mc 30]
    python wp_bias_noise_3d.py --plot-only

Output (Results/WP_saved_3d): bias_noise_3d.csv e bias_noise_3d_<method>_<prior>.png
(colonne stack / confocal; righe eps2, rho, dW con sigma_W, PSNR a fuoco; una curva per lam_out,
continua = tutte le frequenze, tratteggiata = banda OTF), più bias_planes_3d_<method>_<prior>.png
(scomposizione per piano).
"""
import argparse
import glob
import itertools
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from opt_functions.Solver_functions.whiteness import otf_band_mask, poisson_mean
from wp_from_saved_3d import PATTERN, build_physics, plane_psnr

SUMS = ("stack", "confocal")
BANDS = ("all", "band")
STYLE = {"all": "-", "band": "--"}
PLANES = {"in": 1, "out": 0}                     # come plane_psnr: piano 1 a fuoco, piano 0 fuori fuoco
PSTYLE = {"in": "-", "out": "--", "tot": ":"}


def spec(Z):
    """|FZ|^2 come in whiteness_measure (FFT su tutti gli assi non singleton, fftshift), in float64."""
    return torch.abs(torch.fft.fftshift(torch.fft.fftn(Z.squeeze().double()))) ** 2


def select(P, m):
    """Valori di P sulle frequenze della maschera spaziale m (None = tutte)."""
    return P if m is None else P[m.expand_as(P)]


def W_of(P, m):
    """W = M_eff * sum P^2 / (sum P)^2 sulle frequenze m: stessa formula di whiteness_measure."""
    P = select(P, m)
    return (P.numel() * (P ** 2).sum() / P.sum() ** 2).item()


def to_sum(t, sm):
    """stack: (25, 1, N, N) invariato; confocal: somma sui detector."""
    return t.sum(0, keepdim=True) if sm == "confocal" else t


def noise_reference(lam_gt, masks, K, seed=0):
    """Media e std di W per solo rumore: y_k ~ Poisson(lam_gt), Z standardizzato con lam_gt."""
    gen = torch.Generator(device=lam_gt.device).manual_seed(seed)
    Ws = {(sm, b): [] for sm in SUMS for b in BANDS}
    for _ in range(K):
        yk = torch.poisson(lam_gt, generator=gen)
        for sm in SUMS:
            lg = to_sum(lam_gt, sm)
            P = spec((to_sum(yk, sm) - lg) / lg.sqrt())
            for b in BANDS:
                Ws[sm, b].append(W_of(P, masks[sm] if b == "band" else None))
    return {k: (float(np.mean(v)), float(np.std(v, ddof=1))) for k, v in Ws.items()}


def compute(args):
    device = torch.device(args.device)
    files = sorted(f for f in glob.glob(os.path.join(args.folder, "ism_3D_sim_*.pth"))
                   if PATTERN.search(os.path.basename(f)))
    if not files:
        raise SystemExit(f"nessun file in {args.folder}")
    rows, ref = [], {}
    for n, f in enumerate(files):
        try:
            d = torch.load(f, map_location=device, weights_only=False)
        except Exception as e:
            print(f"[{n + 1}/{len(files)}] salto {os.path.basename(f)} (non leggibile: {e})")
            continue
        h, r, ds = d["hparams"], d["results"], d["dataset"]
        flux = h.get("flux", 20)
        physics, back = build_physics(flux, device)
        y = ds["noise_image"].to(device).double()
        x = r["x_result"].to(device).float()
        gt = ds["ground_truth"].to(device).float()
        with torch.no_grad():
            lam_hat = poisson_mean(x, physics, back, True).double()
            lam_gt = poisson_mean(gt, physics, back, True).double()
            # A_p (gt_p - x_hat_p) per detector e piano, senza background: (25, Nz, N, N);
            # la somma sui piani è lam_gt - lam_hat
            d_planes = (physics(gt.repeat(back.numel(), 1, 1, 1))
                        - physics(x.repeat(back.numel(), 1, 1, 1))).double()

        key = (flux, float(y.sum()), float((y ** 2).sum()))       # una volta per misura y
        if key not in ref:
            masks = {sm: otf_band_mask(physics, gt, back.numel(), sm == "confocal", args.band_thr)
                     for sm in SUMS}
            mc = noise_reference(lam_gt, masks, args.mc) if args.mc > 1 else {}
            ref[key] = (masks, mc)
            print(f"flux={flux}: banda OTF (soglia {args.band_thr:g}) = "
                  + ", ".join(f"{sm} {m.float().mean().item():.3f}" for sm, m in masks.items())
                  + " delle frequenze spaziali")
            for (sm, b), (mu, sd) in mc.items():
                print(f"   solo rumore, {sm:8s} {b:4s}: W = {mu:.5f} +- {sd:.2e}  ({args.mc} realizzazioni)")
        masks, mc = ref[key]

        row = {"file": os.path.basename(f), "method": h["method"], "prior": h["prior"],
               "lam_in": float(h["lam_in"]), "lam_out": float(h["lam_out"]), "flux": flux,
               "psnr_in": plane_psnr(x, gt, 1), "psnr_out": plane_psnr(x, gt, 0),
               "band_thr": args.band_thr}
        for pl, p in PLANES.items():
            xp, gp = x[:, p].double(), gt[:, p].double()
            row[f"relx_{pl}"] = (torch.linalg.norm(xp - gp) / torch.linalg.norm(gp)).item()
            row[f"mass_{pl}"] = (xp.sum() / gp.sum()).item()
        for sm in SUMS:
            ys, lh, lg = to_sum(y, sm), to_sum(lam_hat, sm), to_sum(lam_gt, sm)
            s = lh.sqrt()
            Pz, Pn, Pd = spec((ys - lh) / s), spec((ys - lg) / s), spec((lg - lh) / s)
            Pc = Pz - Pn - Pd                                    # 2 Re(FZn conj FZd)
            Pp = {pl: spec(to_sum(d_planes[:, p:p + 1], sm) / s) for pl, p in PLANES.items()}
            for b in BANDS:
                m = masks[sm] if b == "band" else None
                En, Ed, C = (select(P, m).sum().item() for P in (Pn, Pd, Pc))
                Ep = {pl: select(P, m).sum().item() for pl, P in Pp.items()}
                Wz, Wn, Wd = W_of(Pz, m), W_of(Pn, m), W_of(Pd, m)
                k = f"{sm}_{b}"
                mu, sd = mc.get((sm, b), (np.nan, np.nan))
                row.update({f"eps2_{k}": Ed / En, f"rho_{k}": C / En,
                            f"W_{k}": Wz, f"Wnoise_{k}": Wn, f"Wbias_{k}": Wd,
                            f"dW_{k}": Wz - Wn, f"dWpred_{k}": Wd * (Ed / En) ** 2,
                            f"Wmc_mean_{k}": mu, f"Wmc_std_{k}": sd,
                            f"eps2_in_{k}": Ep["in"] / En, f"eps2_out_{k}": Ep["out"] / En,
                            f"canc_{k}": Ed / (Ep["in"] + Ep["out"])})
        rows.append(row)
        print(f"[{n + 1}/{len(files)}] {row['method']}+{row['prior']} lam_in={row['lam_in']:.4g} "
              f"lam_out={row['lam_out']:.4g} PSNR in={row['psnr_in']:.2f}  "
              + "  ".join(f"{sm}/{b}: eps2={row[f'eps2_{sm}_{b}']:.2e} rho={row[f'rho_{sm}_{b}']:+.2e} "
                          f"dW={row[f'dW_{sm}_{b}']:.2e}" for sm in SUMS for b in BANDS)
              + f"  | stack/all: eps2 in/out={row['eps2_in_stack_all']:.2e}/{row['eps2_out_stack_all']:.2e} "
                f"canc={row['canc_stack_all']:.3f}  mass in/out={row['mass_in']:.3f}/{row['mass_out']:.3f}")

    df = pd.DataFrame(rows).sort_values(["method", "prior", "lam_out", "lam_in"])
    df.to_csv(args.csv, index=False)
    print(f"csv: {args.csv}")
    return df


def summary(df, lam_max):
    """Per ogni curva: escursione di dW per 0 < lam_in <= lam_max rispetto a sigma_W."""
    print(f"\nescursione di dW per 0 < lam_in <= {lam_max:g}, confrontata con sigma_W (solo rumore)")
    print(f"{'run':22s} {'lam_out':>8s} {'sum':8s} {'band':4s} {'eps2@bestPSNR':>13s} "
          f"{'rho@bestPSNR':>12s} {'range dW':>9s} {'sigma_W':>9s} {'range/sig':>9s}")
    for (meth, prior, lo), g in df[df["lam_in"] > 0].groupby(["method", "prior", "lam_out"]):
        g = g.sort_values("lam_in")
        best = g.loc[g["psnr_in"].idxmax()]
        w = g[g["lam_in"] <= lam_max]
        for sm in SUMS:
            for b in BANDS:
                k = f"{sm}_{b}"
                rng = w[f"dW_{k}"].max() - w[f"dW_{k}"].min()
                sd = g[f"Wmc_std_{k}"].iloc[0]
                print(f"{meth + '+' + prior:22s} {lo:8.3g} {sm:8s} {b:4s} {best[f'eps2_{k}']:13.3e} "
                      f"{best[f'rho_{k}']:+12.3e} {rng:9.2e} {sd:9.2e} {rng / sd:9.2f}")


def plot(df, args):
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for (meth, prior), g in df[df["lam_in"] > 0].groupby(["method", "prior"]):
        lam_outs = sorted(g["lam_out"].unique())
        fig, axs = plt.subplots(4, 2, figsize=(14, 14), sharex=True, layout="constrained")
        for j, sm in enumerate(SUMS):
            for c, lo in zip(itertools.cycle(colors), lam_outs):
                s = g[g["lam_out"] == lo].sort_values("lam_in")
                li = s["lam_in"].values
                for b in BANDS:
                    k, ls = f"{sm}_{b}", STYLE[b]
                    lab = f"lam_out={lo:g}, {b}"
                    axs[0, j].plot(li, s[f"eps2_{k}"], ls, color=c, marker=".", ms=3, label=lab)
                    axs[1, j].plot(li, s[f"rho_{k}"], ls, color=c, marker=".", ms=3, label=lab)
                    axs[2, j].plot(li, s[f"dW_{k}"], ls, color=c, marker=".", ms=3, label=f"dW, {lab}")
                    axs[2, j].plot(li, s[f"dWpred_{k}"], "x", color=c, ms=4,
                                   label=f"W(Zd) eps2^2, {b}" if lo == lam_outs[0] else None)
                axs[3, j].plot(li, s["psnr_in"], "-", color=c, marker=".", ms=3, label=f"lam_out={lo:g}")
                for a in axs[:, j]:
                    a.axvline(li[int(np.nanargmax(s["psnr_in"].values))], color=c, ls=":", lw=0.8)
            for b in BANDS:
                sd = g[f"Wmc_std_{sm}_{b}"].iloc[0]
                if np.isfinite(sd):
                    axs[2, j].axhline(sd, color="k", ls=STYLE[b], lw=1, label=f"sigma_W solo rumore, {b}")
            axs[0, j].set_yscale("log")
            axs[0, j].set_ylabel("eps2 = E_bias / E_rumore")
            axs[1, j].axhline(0, color="k", lw=0.6)
            axs[1, j].set_yscale("symlog", linthresh=1e-4)
            axs[1, j].set_ylabel("rho = 2<n,d> / E_rumore")
            axs[2, j].set_yscale("symlog", linthresh=1e-5)
            axs[2, j].set_ylabel("dW = W(Z) - W(Zn)")
            axs[3, j].set_ylabel("PSNR a fuoco (dB)")
            axs[3, j].set_xlabel("lambda a fuoco")
            axs[0, j].set_title(f"{meth}+{prior} - {sm} (- tutte le frequenze, -- banda OTF; "
                                f": = lam_in oracolo PSNR)", fontsize=9)
            for a in axs[:, j]:
                a.set_xscale("log")
                a.grid(alpha=0.3, which="both")
                a.legend(fontsize=6)
        out = os.path.join(args.out, f"bias_noise_3d_{meth}_{prior}.png")
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"figura: {out}")


def summary_planes(df):
    """Scomposizione per piano (stack, tutte le frequenze) su tutta la griglia di lam_in."""
    if "canc_stack_all" not in df:
        print("\ncsv senza colonne per piano: rilancia senza --plot-only")
        return
    print("\nbias per piano (stack, tutte le frequenze); canc << 1 = errori dei piani che si cancellano nei dati")
    print(f"{'run':14s} {'lam_out':>7s} {'lam_in':>9s} {'PSNR in':>7s} {'eps2 in':>9s} {'eps2 out':>9s} "
          f"{'eps2 tot':>9s} {'canc':>6s} {'canc cf':>7s} {'relx in':>7s} {'relx out':>8s} "
          f"{'mass in':>7s} {'mass out':>8s}")
    for (meth, prior, lo), g in df.groupby(["method", "prior", "lam_out"]):
        for _, r in g.sort_values("lam_in").iterrows():
            print(f"{meth + '+' + prior:14s} {lo:7.3g} {r['lam_in']:9.3g} {r['psnr_in']:7.2f} "
                  f"{r['eps2_in_stack_all']:9.2e} {r['eps2_out_stack_all']:9.2e} {r['eps2_stack_all']:9.2e} "
                  f"{r['canc_stack_all']:6.3f} {r['canc_confocal_all']:7.3f} {r['relx_in']:7.3f} "
                  f"{r['relx_out']:8.3f} {r['mass_in']:7.3f} {r['mass_out']:8.3f}")


def plot_planes(df, args):
    """
    Per <method>_<prior>: eps2 per piano e totale (stack / confocal, tutte le frequenze),
    cancellazione fra piani (tutte le frequenze e banda), errore relativo e massa per piano su x.
    """
    if "canc_stack_all" not in df:
        return
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
    for (meth, prior), g in df[df["lam_in"] > 0].groupby(["method", "prior"]):
        lam_outs = sorted(g["lam_out"].unique())
        fig, axs = plt.subplot_mosaic([["e_stack", "e_confocal"], ["c_stack", "c_confocal"],
                                       ["relx", "mass"]], figsize=(14, 12), sharex=True,
                                      layout="constrained")
        for c, lo in zip(itertools.cycle(colors), lam_outs):
            s = g[g["lam_out"] == lo].sort_values("lam_in")
            li = s["lam_in"].values
            kw = dict(color=c, marker=".", ms=3)
            for sm in SUMS:
                for pl, col in [("in", f"eps2_in_{sm}_all"), ("out", f"eps2_out_{sm}_all"),
                                ("tot", f"eps2_{sm}_all")]:
                    axs[f"e_{sm}"].plot(li, s[col], PSTYLE[pl], label=f"lam_out={lo:g}, {pl}", **kw)
                for b in BANDS:
                    axs[f"c_{sm}"].plot(li, s[f"canc_{sm}_{b}"], STYLE[b], label=f"lam_out={lo:g}, {b}", **kw)
            for pl in ("in", "out"):
                axs["relx"].plot(li, s[f"relx_{pl}"], PSTYLE[pl], label=f"lam_out={lo:g}, {pl}", **kw)
                axs["mass"].plot(li, s[f"mass_{pl}"], PSTYLE[pl], label=f"lam_out={lo:g}, {pl}", **kw)
            for a in axs.values():
                a.axvline(li[int(np.nanargmax(s["psnr_in"].values))], color=c, ls=":", lw=0.8)
        for sm in SUMS:
            axs[f"e_{sm}"].set_yscale("log")
            axs[f"e_{sm}"].set_ylabel("eps2 = E_bias / E_rumore")
            axs[f"e_{sm}"].set_title(f"{meth}+{prior} - {sm}, tutte le frequenze "
                                     f"(- in, -- out, : somma dei piani)", fontsize=9)
            axs[f"c_{sm}"].axhline(1, color="k", lw=0.6)
            axs[f"c_{sm}"].set_ylabel("canc = E(d_in + d_out) / (E(d_in) + E(d_out))")
            axs[f"c_{sm}"].set_title(f"{sm}: cancellazione fra piani (- tutte, -- banda OTF)", fontsize=9)
        axs["relx"].set_yscale("log")
        axs["relx"].set_ylabel("||x_p - gt_p|| / ||gt_p||")
        axs["relx"].set_title("errore relativo su x (- in, -- out)", fontsize=9)
        axs["mass"].axhline(1, color="k", lw=0.6)
        axs["mass"].set_ylabel("sum x_p / sum gt_p")
        axs["mass"].set_title("intensità totale per piano (- in, -- out)", fontsize=9)
        for name in ("relx", "mass"):
            axs[name].set_xlabel("lambda a fuoco")
        for a in axs.values():
            a.set_xscale("log")
            a.grid(alpha=0.3, which="both")
            a.legend(fontsize=6)
        out = os.path.join(args.out, f"bias_planes_3d_{meth}_{prior}.png")
        fig.savefig(out, dpi=120, bbox_inches="tight")
        plt.close(fig)
        print(f"figura: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="Results/ism_results_3d_sweep")
    ap.add_argument("--band-thr", type=float, default=1e-3,
                    help="banda OTF: frequenze con |OTF| > band_thr * |OTF(0)|")
    ap.add_argument("--mc", type=int, default=30, help="realizzazioni Monte Carlo per sigma_W (<= 1: niente)")
    ap.add_argument("--lam-max", type=float, default=0.05,
                    help="zona utile per la tabella riassuntiva: 0 < lam_in <= lam_max")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="Results/WP_saved_3d")
    ap.add_argument("--plot-only", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    args.csv = os.path.join(args.out, "bias_noise_3d.csv")
    df = pd.read_csv(args.csv) if args.plot_only else compute(args)
    summary(df, args.lam_max)
    summary_planes(df)
    plot(df, args)
    plot_planes(df, args)


if __name__ == "__main__":
    main()
