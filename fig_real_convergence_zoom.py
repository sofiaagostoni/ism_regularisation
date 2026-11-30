#%%
"""
Figura RL vs ProxGD-l1 sui dati reali con gli STESSI contenuti della figura del paper
(RL a k = 10, 100, 1000, 10000; funzionale di RL con i k segnati; ProxGD-l1 a lambda* e il suo
funzionale), impaginata in modo più ordinato e con zoom "inset" collegati al riquadro.

    Riga 1: RL a k = 10, 100, 1000, 10000: immagine intera (gr.ShowImg: colorbar + scalebar) con lo
            zoom della zona del riquadro in un angolo, collegato al riquadro da due linee; cornice
            dello zoom col colore di k (rampa blu), lo stesso dei pallini nel grafico (a).
    Riga 2: (a) funzionale di RL vs iterazioni (asse log) con i k segnati | (b) ProxGD-l1 a
            convergenza, stessa impaginazione (cornice arancione) | (c) funzionale di ProxGD-l1 vs
            iterazioni con la soluzione segnata.
Lo zoom usa la stessa scala di colori dell'immagine intera (nessuna colorbar in più).

    python fig_real_convergence_zoom.py --real 02_TUB --crop 512 484 200
    python fig_real_convergence_zoom.py --real 02_TUB --crop 512 484 200 --inset-loc lower-left
Output: Images_pdf/curves/conv_<real>_zoom.pdf (+ .png). CPU, nessun solve.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1.inset_locator import mark_inset
import numpy as np
import torch

import ISM.analysis.Graph_lib as gr
from fig_real_recon import auto_crop, load, sweep

KS = [10, 100, 1000, 10000]
C_RL = ["#9ec5f2", "#5a9fe8", "#257de0", "#11427a"]      # rampa blu: k crescente
C_PROX = "#f47230"
C_LINE = "#257de0"
CMAP = "magma"
INSET = {"upper-left": ([0.02, 0.50, 0.48, 0.48], 1, 3), "lower-left": ([0.02, 0.02, 0.48, 0.48], 2, 4),
         "upper-right": ([0.50, 0.50, 0.48, 0.48], 1, 3), "lower-right": ([0.50, 0.02, 0.48, 0.48], 2, 4)}
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False})


def panel(fig, ax, img, crop, px, pct, color, title, inset_loc):
    """Immagine intera con gr.ShowImg e zoom inset della zona crop = (riga0, col0, lato)."""
    rc, cc, n = crop
    vmax = float(np.percentile(img, pct))
    gr.ShowImg(torch.as_tensor(img), px, vmin=torch.tensor(0.0), vmax=torch.tensor(vmax), fig=fig, ax=ax, cmap=CMAP)
    ax.set_title(title, fontsize=8.5, pad=3)
    rect, l1, l2 = INSET[inset_loc]
    axin = ax.inset_axes(rect)
    axin.imshow(img, cmap=CMAP, vmin=0, vmax=vmax, interpolation="nearest")
    axin.set_xlim(cc - 0.5, cc + n - 0.5)
    axin.set_ylim(rc + n - 0.5, rc - 0.5)
    axin.set_xticks([]); axin.set_yticks([])
    for s in axin.spines.values():
        s.set_visible(True); s.set_edgecolor(color); s.set_linewidth(2.2)
    mark_inset(ax, axin, loc1=l1, loc2=l2, fc="none", ec="white", lw=0.8)
    return axin


def curve(ax, f, title, ylabel, color, marks, mark_colors, label):
    it = np.arange(1, len(f) + 1)
    ax.plot(it, f, color=color, lw=2, label=label)
    for k, c in zip(marks, mark_colors):
        k = min(k, len(f))
        ax.plot(k, f[k - 1], "o", ms=7, color=c, mec="white", mew=1.5, zorder=5)
    ax.set_xscale("log")
    ax.set_xlabel("Iteration $k$"); ax.set_ylabel(ylabel)
    ax.set_title(title, loc="left")
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="02_TUB")
    ap.add_argument("--crop", type=int, nargs=3, default=None, metavar=("RIGA0", "COL0", "LATO"))
    ap.add_argument("--crop-um", type=float, default=10.0)
    ap.add_argument("--inset-loc", default="upper-left", choices=list(INSET))
    ap.add_argument("--pct", type=float, default=99.7)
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
        crop = tuple(a.crop)
    else:
        n = int(round(a.crop_um / px)); crop = (*auto_crop(im_px, n), n)
    print(f"{a.real}: ProxGD-l1 lambda* = {lam:.4g}, crop --crop {crop[0]} {crop[1]} {crop[2]}")

    fig = plt.figure(figsize=(7.4, 4.6))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.05], hspace=0.30)
    top = gs[0].subgridspec(1, 4, wspace=0.18)
    for j, k in enumerate(KS):
        panel(fig, fig.add_subplot(top[j]), im_rl[k], crop, px, a.pct, C_RL[j], f"RL, $k={k}$", a.inset_loc)

    bottom = gs[1].subgridspec(1, 3, width_ratios=[1.15, 0.95, 1.15], wspace=0.38)
    f_rl = torch.as_tensor(rl[10000]["funct"]).double().numpy()
    curve(fig.add_subplot(bottom[0]), f_rl, "(a) RL", "$\\Phi^{s^2\\mathrm{ISM}}(\\mathbf{x}^k)$",
          C_LINE, KS, C_RL, "RL")
    panel(fig, fig.add_subplot(bottom[1]), im_px, crop, px, a.pct, C_PROX,
          f"(b) ProxGD-$\\ell_1$, $\\lambda^*={lam:.3g}$", a.inset_loc)
    f_px = torch.as_tensor(prox["funct"]).double().numpy()
    curve(fig.add_subplot(bottom[2]), f_px, "(c) ProxGD-$\\ell_1$",
          "$\\Phi^{s^2\\mathrm{ISM}}(\\mathbf{x}^k)+\\lambda\\|\\mathbf{x}_1^k\\|_1$",
          C_PROX, [len(f_px)], [C_PROX], "ProxGD-$\\ell_1$")

    os.makedirs(a.out, exist_ok=True)
    base = os.path.join(a.out, f"conv_{a.real}_zoom")
    fig.savefig(base + ".pdf", bbox_inches="tight"); fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {base}.pdf (+ .png)")


if __name__ == "__main__":
    main()
