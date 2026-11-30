#%%
"""
Versione "racconto" della figura RL vs ProxGD-l1 sui dati reali (separata dal paper).

    Riga 1: immagine intera di ProxGD-l1 (lambda* della RWP) con il riquadro del crop, poi i crop
            della STESSA zona per RL k = 10, 100, 1000, 10000 e per ProxGD-l1, ognuno incorniciato
            col colore della sua serie (blu dal chiaro allo scuro al crescere di k, arancione ProxGD).
    Riga 2: (a) gap normalizzato del funzionale, (F_k - F_fin) / (F_0 - F_fin), per RL e ProxGD-l1
            sugli stessi assi (adimensionale): l'obiettivo scende sempre, anche quando RL peggiora;
            (b) concentrazione dell'intensità: frazione dell'intensità totale del piano a fuoco nei
            pixel più luminosi (top --top %), per RL ai k mostrati e per ProxGD-l1: RL concentra i
            fotoni in pochi pixel al crescere di k (semi-convergenza visibile senza ground truth).

    python fig_real_convergence_story.py --real 02_TUB --crop 512 484 200
Output: Images_pdf/curves/conv_<real>_story.pdf (+ .png). CPU, nessun solve.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

import ISM.analysis.Graph_lib as gr
from fig_real_recon import auto_crop, load, sweep

KS = [10, 100, 1000, 10000]
C_RL = ["#9ec5f2", "#5a9fe8", "#257de0", "#11427a"]      # rampa blu: k crescente
C_PROX = "#f47230"
CMAP = "magma"
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})


def top_fraction(img, pct):
    v = np.sort(img.ravel())[::-1]
    n = max(1, int(round(v.size * pct / 100)))
    return float(v[:n].sum() / max(v.sum(), 1e-12))


def frame(ax, color, lw=2.5):
    for s in ax.spines.values():
        s.set_visible(True); s.set_edgecolor(color); s.set_linewidth(lw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="02_TUB")
    ap.add_argument("--crop", type=int, nargs=3, default=None, metavar=("RIGA0", "COL0", "LATO"))
    ap.add_argument("--crop-um", type=float, default=10.0)
    ap.add_argument("--pct", type=float, default=99.7, help="scala dei pannelli (percentile)")
    ap.add_argument("--top", type=float, default=1.0, help="percentuale di pixel più luminosi per (b)")
    ap.add_argument("--out", default="Images_pdf/curves")
    a = ap.parse_args()
    folder = f"Results/ism_results_3d_real_{a.real}"
    px = float(torch.load(f"Data/Real_data/{a.real}_data.pth", map_location="cpu",
                          weights_only=False)["metadati"].dx)

    rl = {k: load(os.path.join(folder, f"ism_3D_real_rl_{a.real}_iter{k}.pth"))[0] for k in KS}
    files = {li: f for li, f in sweep(folder, a.real, "prox", "l1").items() if li > 0}
    W = {li: load(f)[0]["whiteness"] for li, f in files.items()}
    lam = min(W, key=W.get)
    prox = load(files[lam])[0]
    im_rl = {k: rl[k]["x_result"].float()[0, 1].numpy() for k in KS}
    im_px = prox["x_result"].float()[0, 1].numpy()
    if a.crop:
        rc, cc, n = a.crop
    else:
        n = int(round(a.crop_um / px)); rc, cc = auto_crop(im_px, n)
    print(f"{a.real}: ProxGD-l1 lambda* = {lam:.4g}, crop --crop {rc} {cc} {n}")

    fig = plt.figure(figsize=(7.4, 4.3))
    gs = fig.add_gridspec(2, 1, height_ratios=[0.62, 1.0], hspace=0.12)
    # riga 1: i crop della stessa zona, RL k crescente + ProxGD-l1, ognuno col colore della serie
    top = gs[0].subgridspec(1, 5, wspace=0.12)
    crops = [(f"RL, $k={k}$", im_rl[k], C_RL[i]) for i, k in enumerate(KS)] + [("ProxGD-$\\ell_1$", im_px, C_PROX)]
    for j, (title, im, col) in enumerate(crops):
        cr = im[rc:rc + n, cc:cc + n]
        axc = fig.add_subplot(top[j])
        gr.ShowImg(torch.as_tensor(cr), px, vmin=torch.tensor(0.0), vmax=torch.tensor(float(np.percentile(cr, a.pct))),
                   fig=fig, ax=axc, cmap=CMAP)
        axc.axis("on"); axc.set_xticks([]); axc.set_yticks([])
        frame(axc, col)
        axc.set_title(title, fontsize=8.5, color="#191919", pad=4)

    # riga 2: immagine intera con il riquadro | (a) discesa del funzionale | (b) concentrazione
    bottom = gs[1].subgridspec(1, 3, width_ratios=[0.85, 1, 1], wspace=0.42)
    ax = fig.add_subplot(bottom[0])
    gr.ShowImg(torch.as_tensor(im_px), px, vmin=torch.tensor(0.0), vmax=torch.tensor(float(np.percentile(im_px, a.pct))),
               fig=fig, ax=ax, cmap=CMAP)
    ax.add_patch(Rectangle((cc - 0.5, rc - 0.5), n, n, fill=False, ec="white", lw=1.2))
    ax.set_title(f"ProxGD-$\\ell_1$, $\\lambda^*={lam:.3g}$", fontsize=8.5)

    # (a) frazione della discesa totale del funzionale già percorsa: (F_0 - F_k) / (F_0 - F_fin)
    axa = fig.add_subplot(bottom[1])
    f_rl = torch.as_tensor(rl[10000]["funct"]).double().numpy()
    f_px = torch.as_tensor(prox["funct"]).double().numpy()
    for f, lab, col in [(f_rl, "RL", C_RL[2]), (f_px, "ProxGD-$\\ell_1$", C_PROX)]:
        frac = 100 * (f[0] - f) / (f[0] - f[-1])
        axa.plot(np.arange(1, len(f) + 1), frac, color=col, lw=2, label=lab)
    frac_rl = 100 * (f_rl[0] - f_rl) / (f_rl[0] - f_rl[-1])
    for i, k in enumerate(KS):
        axa.plot(k, frac_rl[min(k, len(f_rl)) - 1], "o", ms=7, color=C_RL[i], mec="white", mew=1.5, zorder=5)
    axa.set_xscale("log"); axa.set_ylim(0, 105)
    axa.set_xlabel("Iteration $k$"); axa.set_ylabel("objective decrease (% of total)")
    axa.set_title("(a) objective keeps decreasing", loc="left")
    axa.grid(True, color="#e6e6e6", lw=0.6); axa.legend(frameon=False, loc="lower right")

    # (b) concentrazione dell'intensità nei pixel più luminosi
    axb = fig.add_subplot(bottom[2])
    conc = [100 * top_fraction(im_rl[k], a.top) for k in KS]
    axb.plot(KS, conc, color=C_RL[2], lw=2, zorder=3, label="RL")
    for i, k in enumerate(KS):
        axb.plot(k, conc[i], "o", ms=7, color=C_RL[i], mec="white", mew=1.5, zorder=5)
    cp = 100 * top_fraction(im_px, a.top)
    axb.axhline(cp, color=C_PROX, lw=2, ls="--", label="ProxGD-$\\ell_1$")
    axb.set_xscale("log"); axb.set_xlabel("RL iteration $k$")
    axb.set_ylabel(f"intensity in brightest {a.top:g}% of pixels (%)")
    axb.set_title("(b) ...while photons pile up", loc="left")
    axb.grid(True, color="#e6e6e6", lw=0.6); axb.legend(frameon=False, loc="upper left")
    print("concentrazione top {:g}%: ".format(a.top) + ", ".join(f"RL k={k}: {c:.1f}%" for k, c in zip(KS, conc))
          + f", ProxGD-l1: {cp:.1f}%")

    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, f"conv_{a.real}_story")
    fig.savefig(base + ".pdf", bbox_inches="tight"); fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {base}.pdf (+ .png)")


if __name__ == "__main__":
    main()
