#%%
"""
Figura delle ricostruzioni 3D simulate (tubulina, 2 piani) al lambda scelto dal minimo di W,
con lam_out fissato (default 0), più baseline. Tutto sulla stessa misura y (seed 0 dello sweep).

Colonne: GT | somma rumorosa | RL k=5 | RL k=1000 | ProjGD (lambda=0) | ProxGD-l1 | MD-l1 | PGD-TV | MD-TV
Righe:   a fuoco | a fuoco (crop) | fuori fuoco
Per ogni pannello PSNR e MicroSSIM del piano rispetto alla GT (PSNR come nel solver: x / max x).
lambda: argmin della W salvata dal solver nello sweep (--wsel stack = 25 detector, confocal =
detector sommati; maschera 'masked', tutte le frequenze), sulla griglia di lam_in del seed 0.

    python fig_3d_recon.py                       # W stack, lam_out 0
    python fig_3d_recon.py --wsel confocal --scale gt --cmap magma
    python fig_3d_recon.py --panels              # anche un PDF per pannello (layout LaTeX)

Output: Images_pdf/fig_3d_recon_lamout<lo>_W<wsel>.pdf (+ .png) e tabella stampata.
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
import torch
from deepinv.loss.metric import PSNR
from microssim import micro_structural_similarity

import ISM.analysis.Graph_lib as gr

PX_UM = 0.040
FOLDERS = ["Results/ism_results_3d_sweep", "Results/ism_results_3d_seeds/seed0"]
# RL sulla stessa y dello sweep (rl_on_sweep_y.py); i vecchi ..._iter1000.pth usano un'altra misura
RL = {5: "Results/ism_results/ism_3D_sim_rl_tubulin_lam0_iter5_seed0.pth",
      1000: "Results/ism_results/ism_3D_sim_rl_tubulin_lam0_iter1000_seed0.pth"}
# (etichetta, metodo, prior) dei metodi regolarizzati, nell'ordine delle colonne
METHODS = [("ProxGD-$\\ell_1$", "prox", "l1"), ("MD-$\\ell_1$", "md", "l1"),
           ("PGD-TV", "pgd", "tv"), ("MD-TV", "md", "tv")]
_psnr = PSNR()


def sweep(method, prior, lo):
    """{lam_in: file} della griglia del seed 0 (cartelle in FOLDERS, symlink contati una volta)."""
    out = {}
    for fo in FOLDERS:
        for f in glob.glob(f"{fo}/ism_3D_sim_{method}_{prior}_tubulin_lamin*_lamout{lo:g}.pth"):
            li = float(re.search(r"lamin([0-9.e+-]+)_", f).group(1))
            out.setdefault(li, os.path.realpath(f))
    return dict(sorted(out.items()))


def load(f):
    d = torch.load(f, map_location="cpu", weights_only=False)
    return d["results"], d["dataset"]


PSNR_RAW = True      # main(): --psnr raw (default) / norm


def metrics(x, g):
    """
    PSNR e MicroSSIM di un piano (N, N).
    raw  (default): PSNR rispetto alla GT = flux * immagine, nelle stesse unità della ricostruzione,
                    senza riscalare; picco = max della GT (come add_psnr_raw_3d.py, usata nel paper)
    norm          : x e gt normalizzati ciascuno al proprio massimo (come nel solver)
    """
    x, g = x.float(), g.float()
    if PSNR_RAW:
        p = float(10 * torch.log10(g.double().max() ** 2 / torch.mean((x.double() - g.double()) ** 2)))
    else:
        p = _psnr(g[None, None] / g.max(), x[None, None] / x.max().clamp_min(1e-12)).item()
    m = float(micro_structural_similarity(g.numpy().astype(np.float32), x.numpy().astype(np.float32)))
    return p, m


def sci(v):
    """lambda in notazione scientifica per mathtext."""
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    return f"{v / 10 ** e:.2f}\\times10^{{{e}}}"


def save_panel(path, im, vmax, cmap, colorbar=True):
    """
    Un pannello come PDF per il layout LaTeX, disegnato con gr.ShowImg (libreria ISM, stile delle
    altre figure del paper): colorbar a destra con il minimo (0) e il massimo scritti DENTRO la
    barra, scalebar in basso. Le etichette stanno dentro la barra, quindi tutti i PDF hanno la
    stessa dimensione e le immagini restano allineate nella tabella LaTeX.
    """
    f2, a2 = plt.subplots(figsize=(2, 2))
    gr.ShowImg(torch.as_tensor(np.asarray(im, dtype=np.float32)), PX_UM, vmin=torch.tensor(0.0),
               vmax=torch.tensor(float(vmax)), fig=f2, ax=a2, colorbar=colorbar, cmap=cmap)
    f2.savefig(path, bbox_inches="tight", pad_inches=0.01, dpi=300)
    plt.close(f2)


def lam_mean_W(root, method, prior, lo, col="W_stack_masked_standard"):
    """lambda = media dei lambda* (argmin di W) dei singoli seed, al punto di griglia più vicino
    (lam_select.py, come fig_wp_3d_seeds.py; lam_out fissato)."""
    import re
    import pandas as pd
    from lam_select import lam_star_seeds
    fs = sorted(glob.glob(os.path.join(root, "seed*", "wp_from_saved_3d.csv")))
    assert fs, f"nessun csv in {root}/seed*/"
    df = pd.concat([pd.read_csv(f).assign(seed=int(re.search(r"seed(\d+)", f).group(1))) for f in fs])
    df = df[(df["method"] == method) & (df["prior"] == prior) & np.isclose(df["lam_out"], lo)]
    st = lam_star_seeds(df, col=col)
    print(f"  {method}+{prior}: media dei lambda* di {st['n_seed']} seed = {st['mean']:.4g} "
          f"(std {st['std']:.3g}) -> griglia {st['lam']:.4g}")
    return st["lam"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lam-out", type=float, default=0.0)
    ap.add_argument("--wsel", default="stack", choices=["stack", "confocal"])
    ap.add_argument("--crop", type=int, nargs=3, default=[40, 50, 100], metavar=("RIGA0", "COL0", "LATO"),
                    help="crop: riga e colonna iniziali e lato in px (default come nel notebook)")
    ap.add_argument("--scale", default="each", choices=["each", "gt"],
                    help="each: ogni pannello fino al proprio percentile --pct; gt: scala della GT per piano")
    ap.add_argument("--pct", type=float, default=99.7)
    ap.add_argument("--cmap", default="hot")
    ap.add_argument("--out", default="Images_pdf")
    ap.add_argument("--panels", action="store_true", help="salva anche ogni pannello come PDF separato")
    ap.add_argument("--no-colorbar", dest="colorbar", action="store_false",
                    help="senza colorbar (default: colorbar sottile per pannello, 0 e massimo della scala)")
    ap.add_argument("--title", action="store_true", help="titolo in alto (per l'articolo basta la didascalia)")
    ap.add_argument("--lam-mean", default=None, metavar="ROOT",
                    help="lambda = media dei lambda* (argmin di W) dei seed (ROOT/seed*/wp_from_saved_3d.csv, "
                         "colonna W_stack_masked_standard), invece dell'argmin del solo seed 0")
    ap.add_argument("--psnr", default="raw", choices=["raw", "norm"],
                    help="raw: rispetto a flux*x senza riscalare (paper); norm: normalizzata per il max")
    args = ap.parse_args()
    global PSNR_RAW
    PSNR_RAW = args.psnr == "raw"
    lo = args.lam_out
    wkey = "whiteness" if args.wsel == "stack" else "whiteness_confocal"

    # --- colonne: (titolo, sottotitolo, x (1, 2, N, N) o None, y somma o None) ---
    r0, ds0 = load(sweep("pgd", "tv", lo)[0.0])
    gt, y = ds0["ground_truth"].float(), ds0["noise_image"].float()
    cols = [("Ground truth", "", gt, None), ("Noisy sum", "", None, y.sum(0)[0])]
    for k, f in RL.items():
        r, ds = load(f)
        assert torch.equal(ds["noise_image"].float(), y), f"{f}: y diversa da quella dello sweep"
        cols.append((f"RL ($k={k}$)", "", r["x_result"].float(), None))
    cols.append(("ProjGD", "$\\lambda=0$", r0["x_result"].float(), None))

    print(f"lambda scelto: media dei lambda* dei seed ({args.lam_mean}), lam_out={lo:g}" if args.lam_mean
          else f"lambda scelto: argmin W {args.wsel} (masked), lam_out={lo:g}, seed 0")
    print(f"{'metodo':12s} {'n_lam':>5s} {'lam minW':>9s} {'lam maxPSNR':>11s} {'PSNR in':>7s} {'MS in':>6s} "
          f"{'PSNR out':>8s} {'MS out':>6s}")
    for label, m, p in METHODS:
        files = sweep(m, p, lo)
        if not files:
            print(f"{m}+{p}: nessun run con lam_out={lo:g}, colonna saltata")
            continue
        W = {li: load(f)[0][wkey] for li, f in files.items()}
        ps = {li: float(load(f)[0]["psnr"][-1]) for li, f in files.items()}
        if args.lam_mean:
            lm = lam_mean_W(args.lam_mean, m, p, lo)
            li = min((k for k in W if k > 0), key=lambda k: abs(np.log10(k) - np.log10(lm)))
            assert np.isclose(li, lm, rtol=1e-3), f"{m}+{p}: lambda {lm} della W media non nello sweep"
        else:
            li = min(W, key=W.get)
        x = load(files[li])[0]["x_result"].float()
        pin, min_ = metrics(x[0, 1], gt[0, 1])
        pout, mout = metrics(x[0, 0], gt[0, 0])
        warn = "" if len(files) >= 26 else f"  ATTENZIONE: griglia incompleta ({len(files)}/26)"
        print(f"{m + '+' + p:12s} {len(files):5d} {li:9.4g} {max(ps, key=ps.get):11.4g} {pin:7.2f} {min_:6.3f} "
              f"{pout:8.2f} {mout:6.3f}{warn}")
        cols.append((label, f"$\\lambda={sci(li)}$", x, None))

    # --- figura ---
    r0c, c0c, n = args.crop
    rows = [("In focus", 1, False), ("In focus (crop)", 1, True), ("Out of focus", 0, False)]
    # pannelli quadrati senza bande vuote: altezza calcolata dalla larghezza delle celle
    # cella = immagine + colorbar sottile a destra; altezza delle righe = lato dell'immagine
    w, head, left_in = 1.35, 0.42, 0.25                        # pollici: cella, intestazione, etichette
    cb_frac, cb_pad = 0.045, 0.02                              # colorbar: frazione della cella, pad (pollici)
    gap_w, gap_h = (0.17 if args.colorbar else 0.03), 0.03     # spazio per le etichette della colorbar
    h_img = w * (1 - cb_frac) - cb_pad if args.colorbar else w
    nr, nc = len(rows), len(cols)
    W = nc * w * (1 + gap_w) + left_in
    H = nr * h_img * (1 + gap_h) + head
    fig, axs = plt.subplots(nr, nc, figsize=(W, H), gridspec_kw=dict(wspace=gap_w, hspace=gap_h))
    fig.subplots_adjust(left=left_in / W, right=1 - 0.01 / W, bottom=0.01 / H, top=1 - head / H)
    panels = []
    for j, (title, sub, x, ysum) in enumerate(cols):
        axs[0, j].set_title(title + (f"\n{sub}" if sub else "\n "), fontsize=7.5, pad=2)
        for i, (rlab, p, is_crop) in enumerate(rows):
            ax = axs[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j == 0:
                ax.set_ylabel(rlab, fontsize=7.5)
            if ysum is not None:
                img = ysum if p == 1 else None
            else:
                img = x[0, p]
            cax = (make_axes_locatable(ax).append_axes("right", size=f"{100 * cb_frac / (1 - cb_frac):.1f}%",
                                                       pad=cb_pad) if args.colorbar else None)
            if img is None:
                ax.set_facecolor("white")
                if cax is not None:
                    cax.axis("off")
                continue
            sl = (slice(r0c, r0c + n), slice(c0c, c0c + n)) if is_crop else (slice(None), slice(None))
            im = img[sl].numpy()
            ref = (gt[0, p][sl].numpy() if args.scale == "gt" and ysum is None else im)
            vmax = np.percentile(ref, args.pct)
            h = ax.imshow(im, cmap=args.cmap, vmin=0, vmax=vmax, interpolation="nearest")
            if cax is not None:
                cb = fig.colorbar(h, cax=cax, ticks=[0, vmax])
                cb.ax.set_yticklabels(["0", f"{vmax:.0f}" if vmax >= 10 else f"{vmax:.2g}"], fontsize=5)
                cb.ax.tick_params(length=1.5, width=0.4, pad=1)
                cb.outline.set_linewidth(0.3)
            panels.append((title, rlab, im, vmax))
            if not is_crop and p == 1:                  # riquadro del crop solo sul piano a fuoco
                ax.add_patch(Rectangle((c0c - 0.5, r0c - 0.5), n, n, fill=False, ec="white", lw=0.6))
            if j > 0:                                   # metriche rispetto alla GT del piano
                gp = gt[0, p]
                ps, ms = metrics(img, gp) if not is_crop else (None, None)
                if not is_crop:
                    print(f"  {title:16s} {rlab:14s} PSNR {args.psnr} {ps:6.2f}  MicroSSIM {ms:.3f}")
                    ax.text(0.03, 0.03, f"{ps:.2f} dB\nMS {ms:.3f}", transform=ax.transAxes, fontsize=5.8,
                            color="white", va="bottom", ha="left",
                            bbox=dict(boxstyle="square,pad=0.15", fc="black", alpha=0.55, lw=0))
            if j == 0:                                  # scalebar sulla GT
                L_um = 2.0 if not is_crop else 1.0
                L = L_um / PX_UM
                H = im.shape[0]
                ax.plot([H * 0.95 - L, H * 0.95], [H * 0.93] * 2, color="white", lw=1.5, solid_capstyle="butt")
                ax.text(H * 0.95 - L / 2, H * 0.88, f"{L_um:g} µm", color="white", fontsize=5.8,
                        ha="center", va="bottom")
    if args.title:
        fig.suptitle(f"Simulated tubulin, two planes: $\\lambda$ from min $W$ ({args.wsel}, masked), "
                     f"$\\lambda_{{out}}={lo:g}$", fontsize=8, y=1.0, va="bottom")
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"fig_3d_recon_lamout{lo:g}_W{args.wsel}" + ("_lammean" if args.lam_mean else ""))
    fig.savefig(base + ".pdf", bbox_inches="tight", dpi=300)
    fig.savefig(base + ".png", bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"figura: {base}.pdf (+ .png)")

    if args.panels:
        pdir = base + "_panels"
        os.makedirs(pdir, exist_ok=True)
        for title, rlab, im, vmax in panels:
            name = re.sub(r"[^A-Za-z0-9]+", "_", f"{title}_{rlab}").strip("_")
            save_panel(os.path.join(pdir, f"{name}.pdf"), im, vmax, args.cmap, args.colorbar)
        print(f"pannelli: {pdir}/")


if __name__ == "__main__":
    main()
