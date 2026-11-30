#%%
"""
Figure delle ricostruzioni s2ISM su dati REALI (02_TUB, 03_H3, 02_vimentine) dallo sweep di
run_real_3d_all.sh: immagine intera + crop, piano a fuoco, al lambda scelto dalla RWP
(minimo della W salvata dal solver: stack dei 25 detector, maschera 'masked', lam_out = 0).

Pannelli (un PDF ciascuno, con gr.ShowImg: colorbar + scalebar, per il layout LaTeX):
    Noisy sum | ProjGD (lambda=0) | RL k=5 | RL k=10000 | MD-l1 | ProxGD-l1 | MD-TV | PGD-TV
    <nome>_full.pdf (con il riquadro del crop) e <nome>_crop.pdf; con --out-of-focus anche il piano 0.
Più una figura riassuntiva (anteprima) e la misura (somma dei 25 detector) da sola, per la figura
dei dataset reali.

Crop: di default scelto in automatico, la finestra quadrata di lato --crop-um (micron) con più
struttura (deviazione standard locale della ricostruzione ProxGD-l1 a lambda*), lontana dai bordi;
oppure a mano con --crop RIGA0 COL0 LATO (pixel). Scala di ogni pannello: da 0 al percentile
--pct del pannello stesso (saturazione dei pochi pixel isolati molto luminosi).

    python fig_real_recon.py --real 03_H3
    python fig_real_recon.py --real 02_TUB --crop 300 420 160
    for r in 02_TUB 03_H3 02_vimentine; do python fig_real_recon.py --real $r; done

Output: Images_pdf/real_<nome>/ (pannelli, anteprima fig_real_<nome>.pdf/.png, measurement.pdf)
e la tabella dei lambda scelti. CPU, nessun solve.
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

import ISM.analysis.Graph_lib as gr

METHODS = [("MD-$\\ell_1$", "md", "l1"), ("ProxGD-$\\ell_1$", "prox", "l1"),
           ("MD-TV", "md", "tv"), ("PGD-TV", "pgd", "tv")]


def load(f):
    d = torch.load(f, map_location="cpu", weights_only=False)
    return d["results"], d["dataset"]


def sweep(folder, real, method, prior, lam_out=0.0):
    out = {}
    for f in glob.glob(f"{folder}/ism_3D_real_{method}_{prior}_{real}_lamin*_lamout{lam_out:g}.pth"):
        out[float(re.search(r"_lamin([0-9.e+-]+)_lamout", f).group(1))] = f
    return dict(sorted(out.items()))


def sci(v):
    if v == 0:
        return "0"
    e = int(np.floor(np.log10(abs(v))))
    return f"{v / 10 ** e:.2f}\\times10^{{{e}}}"


def auto_crop(img, side, margin=0.1):
    """Finestra side x side con la massima deviazione standard (struttura), lontana dai bordi."""
    a = img.astype(np.float64)
    H, W = a.shape
    ii = np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    ii2 = np.pad(a ** 2, ((1, 0), (1, 0))).cumsum(0).cumsum(1)
    s = lambda I, r, c: I[r + side, c + side] - I[r, c + side] - I[r + side, c] + I[r, c]
    r0, c0 = int(margin * H), int(margin * W)
    r1, c1 = H - side - int(margin * H), W - side - int(margin * W)
    if r1 <= r0 or c1 <= c0:
        return (H - side) // 2, (W - side) // 2
    rr, cc = np.meshgrid(np.arange(r0, r1 + 1, 4), np.arange(c0, c1 + 1, 4), indexing="ij")
    n = side * side
    mean = s(ii, rr, cc) / n
    var = s(ii2, rr, cc) / n - mean ** 2
    i = np.unravel_index(np.argmax(var), var.shape)
    return int(rr[i]), int(cc[i])


def save_panel(path, im, vmax, px_um, cmap, box=None):
    f, ax = plt.subplots(figsize=(3, 3))
    gr.ShowImg(torch.as_tensor(np.asarray(im, dtype=np.float32)), px_um, vmin=torch.tensor(0.0),
               vmax=torch.tensor(float(vmax)), fig=f, ax=ax, cmap=cmap)
    if box is not None:
        r, c, n = box
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), n, n, fill=False, ec="white", lw=1.0))
    f.savefig(path, bbox_inches="tight", pad_inches=0.01, dpi=300)
    plt.close(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default="03_H3")
    ap.add_argument("--folder", default=None, help="default: Results/ism_results_3d_real_<real>")
    ap.add_argument("--wsel", default="stack", choices=["stack", "confocal"])
    ap.add_argument("--rl", type=int, nargs="+", default=[5, 10000])
    ap.add_argument("--crop", type=int, nargs=3, default=None, metavar=("RIGA0", "COL0", "LATO"))
    ap.add_argument("--crop-um", type=float, default=4.0, help="lato del crop automatico (micron)")
    ap.add_argument("--pct", type=float, default=99.7)
    ap.add_argument("--cmap", default="magma", help="dati reali: colormap diversa dai simulati (hot)")
    ap.add_argument("--out-of-focus", action="store_true", help="anche i pannelli del piano fuori fuoco")
    ap.add_argument("--out", default=None, help="default: Images_pdf/real_<real>")
    a = ap.parse_args()
    folder = a.folder or f"Results/ism_results_3d_real_{a.real}"
    out = a.out or f"Images_pdf/real_{a.real}"
    os.makedirs(out, exist_ok=True)
    wkey = "whiteness" if a.wsel == "stack" else "whiteness_confocal"

    meta = torch.load(f"Data/Real_data/{a.real}_data.pth", map_location="cpu", weights_only=False)["metadati"]
    px_um = float(meta.dx)                     # pixel in micron (prepare_ism_data: pxsize = dx * 1e3 nm)

    # --- colonne: (nome file, titolo, ricostruzione (1, 2, N, N) o None, immagine 2D o None) ---
    r0, ds0 = load(sweep(folder, a.real, "pgd", "tv")[0.0])
    ysum = ds0["noise_image"].float().sum(0).squeeze().numpy()
    cols = [("noisy_sum", "Noisy sum", None, ysum), ("projgd_lam0", "ProjGD ($\\lambda=0$)", r0["x_result"], None)]
    for k in a.rl:
        f = os.path.join(folder, f"ism_3D_real_rl_{a.real}_iter{k}.pth")
        if os.path.exists(f):
            cols.append((f"rl{k}", f"RL $k={k}$", load(f)[0]["x_result"], None))
        else:
            print(f"manca {f}: colonna saltata")
    print(f"{a.real}: lambda scelto = argmin W {a.wsel} (masked), lam_out = 0")
    for label, m, p in METHODS:
        files = {li: f for li, f in sweep(folder, a.real, m, p).items() if li > 0}
        if not files:
            print(f"  {m}+{p}: nessuna run, colonna saltata")
            continue
        W = {li: load(f)[0][wkey] for li, f in files.items()}
        li = min(W, key=W.get)
        edge = "  (AL BORDO della griglia)" if li in (min(W), max(W)) else ""
        print(f"  {m}+{p}: {len(files)} lambda, lambda* = {li:.4g}{edge}")
        cols.append((f"{m}_{p}", f"{label} ($\\lambda={sci(li)}$)", load(files[li])[0]["x_result"], None))

    planes = [(1, "")] + ([(0, "_out")] if a.out_of_focus else [])
    # crop: automatico sulla ProxGD-l1 (o sulla prima ricostruzione disponibile)
    ref = next((x for name, _, x, _ in cols if name == "prox_l1"), None)
    ref = ref if ref is not None else next(x for _, _, x, _ in cols if x is not None)
    ref_img = ref.float()[0, 1].numpy()
    if a.crop:
        rc, cc, n = a.crop
    else:
        n = max(16, int(round(a.crop_um / px_um)))
        rc, cc = auto_crop(ref_img, n)
    print(f"crop: riga {rc}, colonna {cc}, lato {n} px ({n * px_um:.2f} um)  ->  --crop {rc} {cc} {n}")

    previews = []
    for name, title, x, img2d in cols:
        for p, suf in planes:
            im = img2d if img2d is not None else x.float()[0, p].numpy()
            if img2d is not None and p == 0:
                continue                                    # la misura non ha piani
            crop = im[rc:rc + n, cc:cc + n]
            vmax, vmax_c = np.percentile(im, a.pct), np.percentile(crop, a.pct)
            save_panel(os.path.join(out, f"{name}{suf}_full.pdf"), im, vmax, px_um, a.cmap, box=(rc, cc, n))
            save_panel(os.path.join(out, f"{name}{suf}_crop.pdf"), crop, vmax_c, px_um, a.cmap)
            if p == 1:
                previews.append((title, im, vmax, crop, vmax_c))
    save_panel(os.path.join(out, "measurement.pdf"), ysum, np.percentile(ysum, a.pct), px_um, a.cmap)

    # --- anteprima: righe alterne intera / crop, 4 colonne ---
    nc = 4
    nr = int(np.ceil(len(previews) / nc))
    fig, axs = plt.subplots(2 * nr, nc, figsize=(3.2 * nc, 3.2 * 2 * nr))
    for ax in axs.flat:
        ax.axis("off")
    for i, (title, im, vmax, crop, vmax_c) in enumerate(previews):
        r, c = divmod(i, nc)
        gr.ShowImg(torch.as_tensor(im), px_um, vmin=torch.tensor(0.0), vmax=torch.tensor(float(vmax)),
                   fig=fig, ax=axs[2 * r, c], cmap=a.cmap)
        axs[2 * r, c].add_patch(Rectangle((cc - 0.5, rc - 0.5), n, n, fill=False, ec="white", lw=1.0))
        axs[2 * r, c].set_title(title, fontsize=10)
        gr.ShowImg(torch.as_tensor(crop), px_um, vmin=torch.tensor(0.0), vmax=torch.tensor(float(vmax_c)),
                   fig=fig, ax=axs[2 * r + 1, c], cmap=a.cmap)
    fig.tight_layout()
    base = os.path.join(out, f"fig_real_{a.real}")
    fig.savefig(base + ".pdf", dpi=200)
    fig.savefig(base + ".png", dpi=120)
    plt.close(fig)
    print(f"pannelli e anteprima in {out}/")


if __name__ == "__main__":
    main()
