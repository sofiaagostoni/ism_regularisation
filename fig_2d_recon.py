#%%
"""
Figura delle ricostruzioni 2D simulate (tub_level, un piano) al lambda scelto dal minimo di W,
gemella di fig_3d_recon.py. Tutto sulla stessa misura y (seed 0 dello sweep 2D, ism_sweep_2d.py).

Colonne: GT | somma rumorosa | RL k=5 | RL k=K | ProjGD (lambda=0) | ProxGD-l1 | MD-l1 | PGD-TV | MD-TV
Righe:   immagine | crop
Per ogni pannello PSNR e MicroSSIM rispetto alla GT (PSNR come nel solver: x / max x).
lambda: argmin della W salvata dal solver nello sweep (--wsel stack = 25 detector, confocal =
detector sommati; maschera 'masked', tutte le frequenze), sulla griglia del seed 0.
RL: ism_2D_sim_rl_tubulin_iter<k>.pth nella cartella dello sweep (ism_sweep_2d.py --rl-iters).

    python fig_2d_recon.py --panels             # figura + un PDF per pannello (layout LaTeX)
    python fig_2d_recon.py --rl 5 10000

Output: Images_pdf/fig_2d_recon_W<wsel>.pdf (+ .png, + _panels/) e tabella stampata.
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
METHODS = [("ProxGD-$\\ell_1$", "prox", "l1"), ("MD-$\\ell_1$", "md", "l1"),
           ("PGD-TV", "pgd", "tv"), ("MD-TV", "md", "tv")]
_psnr = PSNR()


def sweep(folder, method, prior):
    out = {}
    for f in glob.glob(f"{folder}/ism_2D_sim_{method}_{prior}_tubulin_lam*.pth"):
        out[float(re.search(r"_lam([0-9.e+-]+)\.pth$", f).group(1))] = f
    return dict(sorted(out.items()))


def load(f):
    d = torch.load(f, map_location="cpu", weights_only=False)
    return d["results"], d["dataset"]


def metrics(x, g):
    x, g = x.float(), g.float()
    # PSNR raw (come nel paper): GT = flux * immagine, stesse unità della ricostruzione, picco = max GT
    p = float(10 * torch.log10(g.double().max() ** 2 / torch.mean((x.double() - g.double()) ** 2)))
    m = float(micro_structural_similarity(g.numpy().astype(np.float32), x.numpy().astype(np.float32)))
    return p, m


def sci(v):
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


def lam_mean_W(root, method, prior, col="W_stack_masked_standard"):
    """lambda = media dei lambda* (argmin di W) dei singoli seed, al punto di griglia più vicino
    (lam_select.py, come fig_wp_3d_seeds.py)."""
    import re
    import pandas as pd
    from lam_select import lam_star_seeds
    fs = sorted(glob.glob(os.path.join(root, "seed*", "wp_from_saved_3d.csv")))
    assert fs, f"nessun csv in {root}/seed*/"
    df = pd.concat([pd.read_csv(f).assign(seed=int(re.search(r"seed(\d+)", f).group(1))) for f in fs])
    df = df[(df["method"] == method) & (df["prior"] == prior)]
    st = lam_star_seeds(df, col=col)
    print(f"  {method}+{prior}: media dei lambda* di {st['n_seed']} seed = {st['mean']:.4g} "
          f"(std {st['std']:.3g}) -> griglia {st['lam']:.4g}")
    return st["lam"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="Results/ism_results_2d_seeds/seed0")
    ap.add_argument("--wsel", default="stack", choices=["stack", "confocal"])
    ap.add_argument("--rl", type=int, nargs="+", default=[5, 10000], help="iterazioni RL da mostrare")
    ap.add_argument("--crop", type=int, nargs=3, default=[40, 50, 100], metavar=("RIGA0", "COL0", "LATO"))
    ap.add_argument("--pct", type=float, default=99.7)
    ap.add_argument("--cmap", default="hot")
    ap.add_argument("--out", default="Images_pdf")
    ap.add_argument("--panels", action="store_true", help="salva anche ogni pannello come PDF separato")
    ap.add_argument("--no-colorbar", dest="colorbar", action="store_false")
    ap.add_argument("--lam-mean", default=None, metavar="ROOT",
                    help="lambda = media dei lambda* (argmin di W) dei seed (ROOT/seed*/wp_from_saved_3d.csv, "
                         "colonna W_stack_masked_standard), invece dell'argmin del solo seed della figura")
    args = ap.parse_args()
    wkey = "whiteness" if args.wsel == "stack" else "whiteness_confocal"

    r0, ds0 = load(sweep(args.folder, "pgd", "tv")[0.0])
    gt, y = ds0["ground_truth"].float().squeeze(), ds0["noise_image"].float()
    cols = [("Ground truth", "", gt), ("Noisy sum", "", y.sum(0).squeeze())]
    for k in args.rl:
        f = os.path.join(args.folder, f"ism_2D_sim_rl_tubulin_iter{k}.pth")
        if not os.path.exists(f):
            print(f"manca {f} (ism_sweep_2d.py --rl-iters {k}): colonna saltata")
            continue
        r, ds = load(f)
        assert torch.equal(ds["noise_image"].float(), y), f"{f}: y diversa da quella dello sweep"
        cols.append((f"RL ($k={k}$)", "", r["x_result"].float().squeeze()))
    cols.append(("ProjGD", "$\\lambda=0$", r0["x_result"].float().squeeze()))

    print(f"lambda scelto: media dei lambda* dei seed ({args.lam_mean})" if args.lam_mean
          else f"lambda scelto: argmin W {args.wsel} (masked), seed 0")
    print(f"{'metodo':12s} {'n_lam':>5s} {'lam minW':>9s} {'lam maxPSNR':>11s} {'PSNR':>6s} {'MS':>6s}")
    for label, m, p in METHODS:
        files = {li: f for li, f in sweep(args.folder, m, p).items() if li > 0}
        if not files:
            print(f"{m}+{p}: nessun run, colonna saltata")
            continue
        res = {li: load(f)[0] for li, f in files.items()}
        if args.lam_mean:
            lm = lam_mean_W(args.lam_mean, m, p)
            li = min(res, key=lambda k: abs(np.log10(k) - np.log10(lm)))
            assert np.isclose(li, lm, rtol=1e-3), f"{m}+{p}: lambda {lm} della W media non nello sweep"
        else:
            li = min(res, key=lambda k: res[k][wkey])
        lp = max(res, key=lambda k: float(res[k]["psnr"][-1]))
        x = res[li]["x_result"].float().squeeze()
        ps, ms = metrics(x, gt)
        warn = "" if len(files) >= 25 else f"  ATTENZIONE: griglia incompleta ({len(files)}/25)"
        print(f"{m + '+' + p:12s} {len(files):5d} {li:9.4g} {lp:11.4g} {ps:6.2f} {ms:6.3f}{warn}")
        cols.append((label, f"$\\lambda={sci(li)}$", x))

    r0c, c0c, n = args.crop
    rows = [("Full", False), ("Crop", True)]
    w, head, left_in = 1.35, 0.42, 0.25
    cb_frac, cb_pad = 0.045, 0.02
    gap_w, gap_h = (0.17 if args.colorbar else 0.03), 0.03
    h_img = w * (1 - cb_frac) - cb_pad if args.colorbar else w
    nr, nc = len(rows), len(cols)
    Wd, H = nc * w * (1 + gap_w) + left_in, nr * h_img * (1 + gap_h) + head
    fig, axs = plt.subplots(nr, nc, figsize=(Wd, H), gridspec_kw=dict(wspace=gap_w, hspace=gap_h))
    fig.subplots_adjust(left=left_in / Wd, right=1 - 0.01 / Wd, bottom=0.01 / H, top=1 - head / H)
    panels = []
    for j, (title, sub, img) in enumerate(cols):
        axs[0, j].set_title(title + (f"\n{sub}" if sub else "\n "), fontsize=7.5, pad=2)
        for i, (rlab, is_crop) in enumerate(rows):
            ax = axs[i, j]
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if j == 0:
                ax.set_ylabel(rlab, fontsize=7.5)
            cax = (make_axes_locatable(ax).append_axes("right", size=f"{100 * cb_frac / (1 - cb_frac):.1f}%",
                                                       pad=cb_pad) if args.colorbar else None)
            sl = (slice(r0c, r0c + n), slice(c0c, c0c + n)) if is_crop else (slice(None), slice(None))
            im = img[sl].numpy()
            vmax = np.percentile(im, args.pct)
            h = ax.imshow(im, cmap=args.cmap, vmin=0, vmax=vmax, interpolation="nearest")
            if cax is not None:
                cb = fig.colorbar(h, cax=cax, ticks=[0, vmax])
                cb.ax.set_yticklabels(["0", f"{vmax:.0f}" if vmax >= 10 else f"{vmax:.2g}"], fontsize=5)
                cb.ax.tick_params(length=1.5, width=0.4, pad=1)
                cb.outline.set_linewidth(0.3)
            panels.append((title, rlab, im, vmax))
            if not is_crop:
                ax.add_patch(Rectangle((c0c - 0.5, r0c - 0.5), n, n, fill=False, ec="white", lw=0.6))
                if j > 0:
                    ps, ms = metrics(img, gt)
                    print(f"  {title:16s} PSNR raw {ps:6.2f}  MicroSSIM {ms:.3f}")
                    ax.text(0.03, 0.03, f"{ps:.2f} dB\nMS {ms:.3f}", transform=ax.transAxes, fontsize=5.8,
                            color="white", va="bottom", ha="left",
                            bbox=dict(boxstyle="square,pad=0.15", fc="black", alpha=0.55, lw=0))
            if j == 0:
                L_um = 2.0 if not is_crop else 1.0
                L, Hh = L_um / PX_UM, im.shape[0]
                ax.plot([Hh * 0.95 - L, Hh * 0.95], [Hh * 0.93] * 2, color="white", lw=1.5, solid_capstyle="butt")
                ax.text(Hh * 0.95 - L / 2, Hh * 0.88, f"{L_um:g} µm", color="white", fontsize=5.8,
                        ha="center", va="bottom")
    os.makedirs(args.out, exist_ok=True)
    base = os.path.join(args.out, f"fig_2d_recon_W{args.wsel}" + ("_lammean" if args.lam_mean else ""))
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
