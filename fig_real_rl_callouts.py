#%%
"""
Figura "a richiami" (separata dal paper): il funzionale di RL in funzione delle iterazioni al
centro, i k = 10, 100, 1000, 10000 segnati sulla curva e, da ciascun punto, due linee (un cono)
verso il crop della stessa zona a quel k: k = 10 e k = 100 sopra il grafico, k = 1000 sotto,
k = 10000 a destra. Colore del punto, delle linee e della cornice del crop = colore di k (rampa
blu). Stesso stile per ProxGD-l1: il suo funzionale con un solo richiamo, la soluzione a
convergenza al lambda* della RWP.
Crop con gr.ShowImg (colorbar + scalebar), ognuno con la propria scala (percentile --pct).

    python fig_real_rl_callouts.py --real 02_TUB --crop 512 484 200
Output: Images_pdf/curves/conv_<real>_rl_callouts.pdf e conv_<real>_prox_callout.pdf (+ .png).
CPU, nessun solve.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle
import numpy as np
import torch

import ISM.analysis.Graph_lib as gr
from fig_real_recon import auto_crop, load, sweep

KS = [10, 100, 1000, 10000]
NAMES = {"02_TUB": "Tubulin", "03_H3": "Histone", "02_vimentine": "Vimentin"}
C_RL = ["#8fbcf0", "#4f97e6", "#1f6fcc", "#11427a"]      # rampa blu: k crescente
C_CURVE = "#9c9c9c"
C_PROX = "#f47230"
CMAP = "magma"
W_IN, H_IN = 7.2, 6.4                                    # pollici della figura
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "axes.spines.top": False, "axes.spines.right": False})


def crop_axes(fig, x, y, side_in, img, px, pct, color, title):
    """Crop in un riquadro quadrato di lato side_in pollici con l'angolo in basso a sinistra in
    (x, y) (frazione della figura); gr.ShowImg aggiunge colorbar e scalebar."""
    fw, fh = fig.get_size_inches()
    w, h = side_in / fw, side_in / fh
    ax = fig.add_axes([x, y, w, h])
    gr.ShowImg(torch.as_tensor(np.ascontiguousarray(img)), px, vmin=torch.tensor(0.0),
               vmax=torch.tensor(float(np.percentile(img, pct))), fig=fig, ax=ax, cmap=CMAP)
    ax.axis("on"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_edgecolor(color); s.set_linewidth(2.4)
    ax.set_title(title, fontsize=8.5, color="#191919", pad=3)
    return ax


def cone(fig, ax_curve, xy, ax_img, side, color):
    """Due linee dal punto xy (coordinate dati del grafico) ai due angoli del crop sul lato `side`."""
    corners = {"bottom": [(0, 0), (1, 0)], "top": [(0, 1), (1, 1)], "left": [(0, 0), (0, 1)]}[side]
    for c in corners:
        fig.add_artist(ConnectionPatch(xyA=xy, coordsA=ax_curve.transData, xyB=c, coordsB=ax_img.transAxes,
                                       color=color, lw=1.0, alpha=0.85, zorder=-1))


def style_curve(ax, ylabel):
    ax.set_facecolor("none")              # le linee dei richiami (sotto) restano visibili fino ai punti
    ax.set_xscale("log")
    ax.set_xlabel("Iteration $k$"); ax.set_ylabel(ylabel)
    ax.grid(True, color="#e6e6e6", lw=0.6)
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="02_TUB")
    ap.add_argument("--crop", type=int, nargs=3, default=None, metavar=("RIGA0", "COL0", "LATO"))
    ap.add_argument("--crop-um", type=float, default=10.0)
    ap.add_argument("--pct", type=float, default=99.7)
    ap.add_argument("--side", type=float, default=1.55, help="lato dei crop (pollici)")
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
    if a.crop:
        rc, cc, n = a.crop
    else:
        im = prox["x_result"].float()[0, 1].numpy()
        n = int(round(a.crop_um / px)); rc, cc = auto_crop(im, n)
    crop = lambda r: r["x_result"].float()[0, 1].numpy()[rc:rc + n, cc:cc + n]
    print(f"{a.real}: ProxGD-l1 lambda* = {lam:.4g}, crop --crop {rc} {cc} {n} ({n * px:.1f} um)")
    os.makedirs(a.out, exist_ok=True)

    # ---------------- RL: curva al centro, 4 richiami ----------------
    fig = plt.figure(figsize=(W_IN, H_IN))
    axc = fig.add_axes([0.11, 0.34, 0.56, 0.34])                 # grafico al centro
    f = torch.as_tensor(rl[10000]["funct"]).double().numpy()
    it = np.arange(1, len(f) + 1)
    axc.plot(it, f, color=C_CURVE, lw=2.2, zorder=2)
    style_curve(axc, "$\\Phi^{s^2\\mathrm{ISM}}(\\mathbf{x}^k)$")
    axc.set_title(f"{NAMES.get(a.real, a.real)}: Richardson--Lucy, the objective keeps decreasing",
                  fontsize=8.5, loc="left", pad=6)
    # posizione dei crop (frazione della figura): k=10, 100 sopra; k=1000 sotto; k=10000 a destra
    places = {10: (0.10, 0.74, "bottom"), 100: (0.40, 0.74, "bottom"),
              1000: (0.33, 0.015, "top"), 10000: (0.72, 0.40, "left")}
    for i, k in enumerate(KS):
        x, y, side = places[k]
        axi = crop_axes(fig, x, y, a.side, crop(rl[k]), px, a.pct, C_RL[i], f"$k={k}$")
        xy = (k, f[min(k, len(f)) - 1])
        cone(fig, axc, xy, axi, side, C_RL[i])
        axc.plot(*xy, "o", ms=9, color=C_RL[i], mec="white", mew=1.8, zorder=5)
    base = os.path.join(a.out, f"conv_{a.real}_rl_callouts")
    fig.savefig(base + ".pdf", bbox_inches="tight"); fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {base}.pdf (+ .png)")

    # ---------------- RL e ProxGD-l1 sovrapposti: stesso asse (log), 4 + 1 richiami ----------------
    fig = plt.figure(figsize=(W_IN, H_IN))
    axc = fig.add_axes([0.11, 0.34, 0.56, 0.34])
    f_rl = torch.as_tensor(rl[10000]["funct"]).double().numpy()
    f_px = torch.as_tensor(prox["funct"]).double().numpy()
    axc.plot(np.arange(1, len(f_rl) + 1), f_rl, color=C_CURVE, lw=2.2, zorder=2, label="RL: $\\Phi^{s^2\\mathrm{ISM}}$")
    axc.plot(np.arange(1, len(f_px) + 1), f_px, color=C_PROX, lw=2.2, zorder=2, alpha=0.8,
             label=f"ProxGD-$\\ell_1$ ($\\lambda^*={lam:.3g}$): $\\Phi^{{s^2\\mathrm{{ISM}}}}+\\lambda\\|\\mathbf{{x}}_1\\|_1$")
    style_curve(axc, "objective")
    axc.set_yscale("log")
    axc.legend(frameon=False, loc="upper right", fontsize=7)
    axc.set_title(f"{NAMES.get(a.real, a.real)}: RL vs ProxGD-$\\ell_1$", fontsize=8.5, loc="left", pad=6)
    places = {10: (0.10, 0.74, "bottom"), 100: (0.40, 0.74, "bottom"),
              1000: (0.33, 0.015, "top"), 10000: (0.72, 0.53, "left")}
    for i, k in enumerate(KS):
        x, y, side = places[k]
        axi = crop_axes(fig, x, y, a.side, crop(rl[k]), px, a.pct, C_RL[i], f"RL, $k={k}$")
        xy = (k, f_rl[min(k, len(f_rl)) - 1])
        cone(fig, axc, xy, axi, side, C_RL[i])
        axc.plot(*xy, "o", ms=9, color=C_RL[i], mec="white", mew=1.8, zorder=5)
    axi = crop_axes(fig, 0.72, 0.13, a.side, crop(prox), px, a.pct, C_PROX,
                    f"ProxGD-$\\ell_1$, $k={len(f_px)}$")
    xy = (len(f_px), f_px[-1])
    cone(fig, axc, xy, axi, "left", C_PROX)
    axc.plot(*xy, "o", ms=9, color=C_PROX, mec="white", mew=1.8, zorder=5)
    base = os.path.join(a.out, f"conv_{a.real}_overlay")
    fig.savefig(base + ".pdf", bbox_inches="tight"); fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {base}.pdf (+ .png)")

    # ---------------- RL e ProxGD-l1 affiancati: due grafici con la propria scala ----------------
    fig = plt.figure(figsize=(7.6, 6.4))
    side_in = 1.4
    ax_rl = fig.add_axes([0.08, 0.38, 0.38, 0.26])
    ax_px = fig.add_axes([0.60, 0.38, 0.38, 0.26])
    f_rl = torch.as_tensor(rl[10000]["funct"]).double().numpy()
    f_px = torch.as_tensor(prox["funct"]).double().numpy()
    ax_rl.plot(np.arange(1, len(f_rl) + 1), f_rl, color=C_CURVE, lw=2.2, zorder=2)
    style_curve(ax_rl, "$\\Phi^{s^2\\mathrm{ISM}}(\\mathbf{x}^k)$")
    ax_rl.set_title("(a) Richardson--Lucy", fontsize=8.5, loc="left", pad=4)
    ax_px.plot(np.arange(1, len(f_px) + 1), f_px, color=C_CURVE, lw=2.2, zorder=2)
    style_curve(ax_px, "$\\Phi^{s^2\\mathrm{ISM}}(\\mathbf{x}^k)+\\lambda\\|\\mathbf{x}_1^k\\|_1$")
    ax_px.set_title(f"(b) ProxGD-$\\ell_1$, $\\lambda^*={lam:.3g}$ (RWP)", fontsize=8.5, loc="left", pad=4)
    # crop di RL: k=10, 100 sopra; k=1000, 10000 sotto il grafico (a)
    places = {10: (0.035, 0.70, "bottom"), 100: (0.265, 0.70, "bottom"),
              1000: (0.035, 0.025, "top"), 10000: (0.265, 0.025, "top")}
    for i, k in enumerate(KS):
        x, y, side = places[k]
        axi = crop_axes(fig, x, y, side_in, crop(rl[k]), px, a.pct, C_RL[i], f"$k={k}$")
        xy = (k, f_rl[min(k, len(f_rl)) - 1])
        cone(fig, ax_rl, xy, axi, side, C_RL[i])
        ax_rl.plot(*xy, "o", ms=9, color=C_RL[i], mec="white", mew=1.8, zorder=5)
    # crop di ProxGD-l1 sotto il grafico (b), dall'ultima iterata
    axi = crop_axes(fig, 0.70, 0.025, side_in, crop(prox), px, a.pct, C_PROX,
                    f"$k={len(f_px)}$" + (" (max. iter.)" if len(f_px) >= 10000 else " (converged)"))
    xy = (len(f_px), f_px[-1])
    cone(fig, ax_px, xy, axi, "top", C_PROX)
    ax_px.plot(*xy, "o", ms=9, color=C_PROX, mec="white", mew=1.8, zorder=5)
    # immagine intera di ProxGD-l1 (sopra il grafico b) con il riquadro della zona dei crop
    full = prox["x_result"].float()[0, 1].numpy()
    fw, fh = fig.get_size_inches()
    axf = fig.add_axes([0.70, 0.70, side_in / fw, side_in / fh])
    gr.ShowImg(torch.as_tensor(np.ascontiguousarray(full)), px, vmin=torch.tensor(0.0),
               vmax=torch.tensor(float(np.percentile(full, a.pct))), fig=fig, ax=axf, cmap=CMAP)
    axf.add_patch(Rectangle((cc - 0.5, rc - 0.5), n, n, fill=False, ec="white", lw=1.2))
    axf.set_title("full field of view", fontsize=8.5, pad=3)
    base = os.path.join(a.out, f"conv_{a.real}_sidebyside")
    fig.savefig(base + ".pdf", bbox_inches="tight"); fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {base}.pdf (+ .png)")

    # ---------------- ProxGD-l1: stessa grafica, un richiamo sulla soluzione ----------------
    fig = plt.figure(figsize=(W_IN, 3.4))
    axc = fig.add_axes([0.11, 0.17, 0.56, 0.66])
    f = torch.as_tensor(prox["funct"]).double().numpy()
    it = np.arange(1, len(f) + 1)
    axc.plot(it, f, color=C_CURVE, lw=2.2, zorder=2)
    style_curve(axc, "$\\Phi^{s^2\\mathrm{ISM}}(\\mathbf{x}^k)+\\lambda\\|\\mathbf{x}_1^k\\|_1$")
    axc.set_title(f"ProxGD-$\\ell_1$ ($\\lambda^*={lam:.3g}$, RWP): final iterate",
                  fontsize=8.5, loc="left", pad=6)
    axi = crop_axes(fig, 0.72, 0.17, a.side, crop(prox), px, a.pct, C_PROX, f"$k={len(f)}$" + (" (max. iter.)" if len(f) >= 10000 else " (converged)"))
    xy = (len(f), f[-1])
    cone(fig, axc, xy, axi, "left", C_PROX)
    axc.plot(*xy, "o", ms=9, color=C_PROX, mec="white", mew=1.8, zorder=5)
    base = os.path.join(a.out, f"conv_{a.real}_prox_callout")
    fig.savefig(base + ".pdf", bbox_inches="tight"); fig.savefig(base + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {base}.pdf (+ .png)")


if __name__ == "__main__":
    main()
