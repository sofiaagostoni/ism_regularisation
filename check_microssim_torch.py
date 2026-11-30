#%%
"""
Verifica di opt_functions/Solver_functions/microssim_torch.py contro la libreria microssim,
su ricostruzioni salvate (nessun nuovo solve): per ogni file e per ciascun piano confronta
MicroSSIM e alpha (ri_factor) della libreria (CPU) con quelli torch, su x grezza e su
x / max (come nel solver), e misura i tempi.

    python check_microssim_torch.py
    python check_microssim_torch.py --folder Results/ism_results_3d_sweep --n 12 --device cuda
"""
import argparse
import glob
import os
import time

import numpy as np
import torch
from microssim import MicroSSIM, micro_structural_similarity

from opt_functions.Solver_functions.microssim_torch import micro_ssim_torch


def lib(gt, x):
    a, b = (t.squeeze().detach().cpu().numpy().astype(np.float32) for t in (gt, x))
    m = MicroSSIM().fit(a, b)
    return float(m.score(a, b)), float(m.get_parameters()["ri_factor"]), float(micro_structural_similarity(a, b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="Results/ism_results_3d_seeds/seed1")
    ap.add_argument("--n", type=int, default=12, help="file da controllare (distribuiti sulla griglia)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--reps", type=int, default=200, help="ripetizioni per il tempo torch")
    args = ap.parse_args()
    dev = torch.device(args.device)
    sync = (lambda: torch.cuda.synchronize(dev)) if dev.type == "cuda" else (lambda: None)

    files = sorted(glob.glob(os.path.join(args.folder, "ism_3D_sim_*.pth")))
    if not files:
        raise SystemExit(f"nessun file in {args.folder}")
    files = [files[i] for i in np.unique(np.linspace(0, len(files) - 1, args.n).round().astype(int))]

    rows, t_lib, t_torch = [], [], []
    print(f"{'file':60s} {'piano':5s} {'norm':4s} {'MS lib':>9s} {'MS torch':>9s} {'diff':>9s} "
          f"{'alpha lib':>9s} {'alpha tch':>9s}")
    for f in files:
        d = torch.load(f, map_location=dev, weights_only=False)
        x, gt = d["results"]["x_result"].to(dev).float(), d["dataset"]["ground_truth"].to(dev).float()
        for p in (1, 0):
            for norm in (False, True):
                g, xp = gt[:, p:p + 1], x[:, p:p + 1]
                if norm:
                    g, xp = g / g.max(), xp / xp.max()
                t0 = time.perf_counter()
                ms_l, a_l, ms_l2 = lib(g, xp)
                t_lib.append(time.perf_counter() - t0)
                sync(); t0 = time.perf_counter()
                ms_t, a_t = micro_ssim_torch(g, xp, return_alpha=True)
                sync(); t_torch.append(time.perf_counter() - t0)
                ms_t, a_t = ms_t.item(), a_t.item()
                rows.append((ms_l, ms_t, a_l, a_t, abs(ms_l - ms_l2)))
                print(f"{os.path.basename(f)[:60]:60s} {p:5d} {str(norm)[0]:4s} {ms_l:9.6f} {ms_t:9.6f} "
                      f"{ms_t - ms_l:9.2e} {a_l:9.5f} {a_t:9.5f}")

    r = np.array(rows)
    print(f"\n{len(r)} confronti: |MS torch - MS lib| max {np.abs(r[:, 1] - r[:, 0]).max():.2e}, "
          f"media {np.abs(r[:, 1] - r[:, 0]).mean():.2e}")
    print(f"alpha: |rel diff| max {np.abs(r[:, 3] / r[:, 2] - 1).max():.2e}")
    print(f"(controllo: fit+score vs micro_structural_similarity, max diff {r[:, 4].max():.1e})")

    # tempo per chiamata: libreria (CPU, include il trasferimento) e torch (warm, a regime)
    g, xp = gt[:, 1:2] / gt[:, 1:2].max(), x[:, 1:2] / x[:, 1:2].max()
    for _ in range(5):
        micro_ssim_torch(g, xp)
    sync(); t0 = time.perf_counter()
    out = torch.empty(args.reps, device=dev, dtype=torch.float64)
    for i in range(args.reps):
        out[i] = micro_ssim_torch(g, xp)
    sync(); t_loop = (time.perf_counter() - t0) / args.reps
    print(f"\ntempo per chiamata: libreria {1e3 * np.median(t_lib):.1f} ms (mediana), "
          f"torch {1e3 * np.median(t_torch[2:]):.2f} ms (singola, sincronizzata), "
          f"torch {1e3 * t_loop:.2f} ms (in loop senza sync, come nel solver, {args.device})")


if __name__ == "__main__":
    main()
