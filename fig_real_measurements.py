#%%
"""
Misure dei dati REALI per il paper: somma dei 25 detector (conteggi grezzi del SPAD, nessuna
normalizzazione), un PDF per dataset con gr.ShowImg (colorbar + scalebar, stesso stile delle altre
figure). Colormap dei dati reali diversa da quella dei simulati ('hot'): default REAL_CMAP.

    python fig_real_measurements.py                         # 02_TUB, 02_vimentine, 03_H3
    python fig_real_measurements.py --reals 03_H3 --pct 99.9

Output: Images_pdf/real_measurements/<nome>_measurement.pdf (+ .png). CPU, legge solo i dati.
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import ISM.analysis.Graph_lib as gr

REAL_CMAP = "magma"          # dati reali (i simulati usano 'hot')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reals", nargs="+", default=["02_TUB", "02_vimentine", "03_H3"])
    ap.add_argument("--pct", type=float, default=99.8, help="massimo della scala = percentile della somma")
    ap.add_argument("--cmap", default=REAL_CMAP)
    ap.add_argument("--out", default="Images_pdf/real_measurements")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for r in a.reals:
        d = torch.load(f"Data/Real_data/{r}_data.pth", map_location="cpu", weights_only=False)
        y = d["measurment"].double()
        integer = bool(torch.equal(y, y.round()))
        s = y.sum(0).squeeze().float()                  # (N, N): somma dei 25 detector
        px_um = float(d["metadati"].dx)
        vmax = float(np.percentile(s.numpy(), a.pct))
        f, ax = plt.subplots(figsize=(4, 4))
        gr.ShowImg(s, px_um, vmin=torch.tensor(0.0), vmax=torch.tensor(vmax), fig=f, ax=ax, cmap=a.cmap)
        base = os.path.join(a.out, f"{r}_measurement")
        f.savefig(base + ".pdf", bbox_inches="tight", pad_inches=0.01, dpi=300)
        f.savefig(base + ".png", bbox_inches="tight", pad_inches=0.01, dpi=150)
        plt.close(f)
        print(f"{r}: {tuple(s.shape)} px, pixel {px_um * 1e3:.1f} nm, conteggi totali {float(y.sum()):.4g}, "
              f"max somma {float(s.max()):.0f} (scala fino al {a.pct:g}° percentile = {vmax:.0f}), "
              f"y intera: {integer} -> {base}.pdf")


if __name__ == "__main__":
    main()
