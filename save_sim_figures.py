#%%
"""
PDF di ground truth, PSF e misure y simulate, a un piano (2D) e a due piani (3D), nello stile di
Graph_lib (ShowImg con scalebar e colorbar, ShowDataset per i 25 detector).

  2D: GT e PSF da prepare_ism_data(tub_level, Nz=1); y = misura salvata in --y2d
      (default: quella dei risultati 2D, Results/ism_results/ism_2D_sim_pgd_tubulin_lam0.pth)
  3D: GT e PSF da prepare_ism_data(tub_3D, Nz=2); y = misura del seed 0 dello sweep 3D
      (--y3d, default Results/ism_results_3d_sweep/measurement_seed0_flux20.pth)
      Piani: 1 = a fuoco ("in"), 0 = fuori fuoco ("out").

    CUDA_VISIBLE_DEVICES="" python save_sim_figures.py [--out Images_pdf/sim_data]

Output (<out>): gt_2D, gt_3D_in, gt_3D_out, psf_2D_detectors, psf_2D_sum,
psf_3D_{in,out}_detectors, psf_3D_{in,out}_sum, y_2D_sum, y_2D_detectors, y_3D_sum,
y_3D_detectors (.pdf). PSF ritagliate al centro (--psf-crop px, default 40 = 1.6 um).
"""
import argparse
import contextlib
import io
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

import ISM.analysis.Graph_lib as gr
from opt_functions.Data_manager.generate_measurments import prepare_ism_data

PXSIZE = 40          # nm


def save(fig, out, name):
    path = os.path.join(out, f"{name}.pdf")
    fig.savefig(path, format="pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"salvato: {path}")


def show_img(img, out, name, clabel=None):
    fig, ax = gr.ShowImg(img.cpu(), PXSIZE * 1e-3, clabel=clabel)
    save(fig, out, name)


def show_dataset(dset, out, name, normalize):
    fig = gr.ShowDataset(dset.cpu(), normalize=normalize)
    save(fig, out, name)


def norm_max(t):
    """PSF sommata normalizzata al massimo (scala 0-1: ShowImg arrotonda i tick a interi e la sua
    opzione integer_values=False va in errore)."""
    return t / t.max()


def crop(t, n):
    """Ritaglio centrale n x n sulle ultime due dimensioni (n = 0: nessun ritaglio)."""
    if not n:
        return t
    h, w = t.shape[-2:]
    i, j = (h - n) // 2, (w - n) // 2
    return t[..., i:i + n, j:j + n]


def load_sim(nz, path, device):
    with contextlib.redirect_stdout(io.StringIO()):
        return prepare_ism_data(is_real=False, real_name="tubulin", load_path=path, phantom_type="tubulin",
                                Nx=256, Ny=256, Nz=nz, pxsize=PXSIZE, flux=20, device=device,
                                show_plots=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="Images_pdf/sim_data")
    ap.add_argument("--y2d", default="Results/ism_results/ism_2D_sim_pgd_tubulin_lam0.pth")
    ap.add_argument("--y3d", default="Results/ism_results_3d_sweep/measurement_seed0_flux20.pth")
    ap.add_argument("--psf-crop", type=int, default=40,
                    help="lato (px) del ritaglio centrale delle PSF (0 = PSF intera)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ---------- 2D (un piano) ----------
    ds = load_sim(1, "Data/Simul_data/tub_level.pth", device)
    gt, psf = ds["ground_truth"], crop(ds["PSF"], args.psf_crop)   # gt (1, 1, N, N); PSF (25, 1, h, w)
    y = torch.load(args.y2d, map_location="cpu", weights_only=False)["dataset"]["noise_image"]
    print(f"2D: gt {tuple(gt.shape)}, PSF {tuple(psf.shape)}, y {tuple(y.shape)} (da {args.y2d})")
    show_img(gt.reshape(1, 1, *gt.shape[-2:]), args.out, "gt_2D")
    show_dataset(psf.reshape(psf.shape[0], 1, *psf.shape[-2:]), args.out, "psf_2D_detectors", normalize=False)
    show_img(norm_max(psf.reshape(psf.shape[0], 1, *psf.shape[-2:]).sum(0)), args.out, "psf_2D_sum", clabel="norm.")
    show_img(y.sum(0), args.out, "y_2D_sum", clabel="counts")
    show_dataset(y, args.out, "y_2D_detectors", normalize=True)

    # ---------- 3D (due piani) ----------
    ds = load_sim(2, "Data/Simul_data/tub_3D.pth", device)
    gt, psf = ds["ground_truth"], crop(ds["PSF"], args.psf_crop)   # gt (1, 2, N, N); PSF (25, 2, h, w)
    y = torch.load(args.y3d, map_location="cpu", weights_only=False)["noise_image"]
    print(f"3D: gt {tuple(gt.shape)}, PSF {tuple(psf.shape)}, y {tuple(y.shape)} (da {args.y3d})")
    for p, tag in [(1, "in"), (0, "out")]:
        show_img(gt[:, p].unsqueeze(1), args.out, f"gt_3D_{tag}")
        show_dataset(psf[:, p:p + 1], args.out, f"psf_3D_{tag}_detectors", normalize=False)
        show_img(norm_max(psf[:, p:p + 1].sum(0)), args.out, f"psf_3D_{tag}_sum", clabel="norm.")
    show_img(y.sum(0), args.out, "y_3D_sum", clabel="counts")
    show_dataset(y, args.out, "y_3D_detectors", normalize=True)


if __name__ == "__main__":
    main()
