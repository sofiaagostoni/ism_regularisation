#%%
"""
Residual whiteness W(lambda) dallo sweep 2D di ism_sweep_2d.py (nessun nuovo solve), gemello
di wp_from_saved_3d.py: stesse W, stesse colonne del csv (così wp_seeds e fig_wp_3d_seeds.py
leggono anche il 2D).

Per ogni file ism_2D_sim_<method>_<prior>_tubulin_lam<lam>.pth:
    y          = dataset['noise_image']               (25, 1, N, N)
    lambda_hat = A x + b                               (A, b ricostruiti con prepare_ism_data, Nz = 1)
    W          = M_eff * whiteness_measure(Z), Z con 'masked' / 'whole'
      stack    : Z sullo stack dei 25 detector, FFT 3D
      confocal : detector sommati (sum_j y_j vs sum_j lambda_hat_j), Z (N, N), FFT 2D
più la W oracolo (x = ground truth), PSNR (x / max vs gt / max, come nel solver) e MicroSSIM
(micro_structural_similarity(gt, x), default della libreria). Nel csv: psnr_in / microssim_in
(l'unico piano), lam_in = lambda, lam_out = 0, come nel csv 3D.
Controllo: clean_image salvato vs A gt + b ricostruito (clean_relerr ~ 0).

    python wp_from_saved_2d.py --folder Results/ism_results_2d_seeds/seed0 --out Results/WP_saved_2d_seeds/seed0

Incrementale: il csv tiene le righe dei file già elaborati (stesso mtime); --recompute per tutti.
Output: <out>/wp_from_saved_3d.csv (stesso nome del 3D, per riusare gli script dei seed).
"""
import argparse
import contextlib
import glob
import io
import os
import re

import numpy as np
import pandas as pd
import torch
from deepinv.loss.metric import PSNR
from microssim import micro_structural_similarity

from opt_functions.Data_manager.generate_measurments import prepare_ism_data
from opt_functions.Solver_functions.whiteness import compute_whiteness, poisson_mean

PATTERN = re.compile(r"ism_2D_sim_(?P<method>[a-z]+)_(?P<prior>[a-z0-9]+)_tubulin_lam(?P<lam>[0-9.e+-]+)\.pth$")
_psnr = PSNR()


def build_physics(flux, device, cache={}):
    if flux not in cache:
        with contextlib.redirect_stdout(io.StringIO()):
            ds = prepare_ism_data(is_real=False, real_name="tubulin",
                                  load_path="Data/Simul_data/tub_level.pth", phantom_type="tubulin",
                                  Nx=256, Ny=256, Nz=1, pxsize=40, flux=flux, device=device,
                                  show_plots=False, normalization_y=False)
        cache[flux] = (ds["physics"], ds["back_vec"].to(device))
    return cache[flux]


def psnr(x, gt):
    return _psnr(gt / gt.max(), x / x.max().clamp_min(1e-12)).item()


def microssim(x, gt):
    a, b = (t.squeeze().detach().cpu().numpy().astype(np.float32) for t in (x, gt))
    return float(micro_structural_similarity(b, a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder", default="Results/ism_results_2d_seeds/seed0")
    ap.add_argument("--out", default="Results/WP_saved_2d_seeds/seed0")
    ap.add_argument("--masks", nargs="+", default=["masked", "whole"])
    ap.add_argument("--sums", nargs="+", default=["stack", "confocal"])
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--recompute", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    csv = os.path.join(args.out, "wp_from_saved_3d.csv")
    device = torch.device(args.device)

    all_files = sorted(f for f in glob.glob(os.path.join(args.folder, "ism_2D_sim_*.pth"))
                       if PATTERN.search(os.path.basename(f)))
    mtime = {os.path.basename(f): os.path.getmtime(f) for f in all_files}
    old = pd.read_csv(csv) if os.path.exists(csv) and not args.recompute else None
    wanted = [f"W_{s}_{m}_standard" for s in args.sums for m in args.masks]
    if old is not None and not set(wanted) <= set(old.columns):
        print("csv esistente senza tutte le colonne richieste: ricalcolo tutto")
        old = None
    if old is not None:
        old = old[old["file"].map(mtime).eq(old["mtime"])]
    done = set() if old is None else set(old["file"])
    files = [f for f in all_files if os.path.basename(f) not in done]
    print(f"{len(all_files)} file: {len(done)} già nel csv, {len(files)} da elaborare")

    rows, oracle = [], {}
    for n, f in enumerate(files):
        try:
            d = torch.load(f, map_location=device, weights_only=False)
        except Exception as e:          # es. file che lo sweep sta ancora scrivendo
            print(f"[{n + 1}/{len(files)}] salto {os.path.basename(f)} (non leggibile: {e})")
            continue
        h, r, ds = d["hparams"], d["results"], d["dataset"]
        flux = h.get("flux", 20)
        physics, back = build_physics(flux, device)
        y = ds["noise_image"].to(device).float()
        x = r["x_result"].to(device).float()
        gt = ds["ground_truth"].to(device).float()
        with torch.no_grad():
            clean = ds["clean_image"].to(device).float()
            relerr = (torch.linalg.norm(poisson_mean(gt, physics, back, False) - clean)
                      / torch.linalg.norm(clean)).item()
            row = {"file": os.path.basename(f), "mtime": mtime[os.path.basename(f)],
                   "method": h["method"], "prior": h["prior"],
                   "lam_in": float(h["lam"]), "lam_out": 0.0, "flux": flux,
                   "psnr_in": psnr(x, gt), "microssim_in": microssim(x, gt),
                   "psnr_raw_in": float(10 * torch.log10(gt.double().max() ** 2 / torch.mean((x.double() - gt.double()) ** 2))),
                   "n_iter": int(torch.as_tensor(r["funct"]).numel()),
                   "W_solver_stack": r.get("whiteness"), "W_solver_confocal": r.get("whiteness_confocal"),
                   "clean_relerr": relerr, "y_sum": float(y.sum()), "y_sqsum": float((y ** 2).sum())}
            for sm in args.sums:
                for mask in args.masks:
                    kw = dict(mask_type=mask, mode="standard", confocal=(sm == "confocal"))
                    key = f"{sm}_{mask}_standard"
                    W, zm = compute_whiteness(x, y, physics, back, False, **kw)
                    row[f"W_{key}"], row[f"zmean_{sm}_{mask}"] = W.item(), zm.item()
                    ok = (row["y_sum"], row["y_sqsum"], key)
                    if ok not in oracle:
                        oracle[ok] = compute_whiteness(gt, y, physics, back, False, **kw)[0].item()
                    row[f"Wtrue_{key}"] = oracle[ok]
        rows.append(row)
        print(f"[{n + 1}/{len(files)}] {row['method']}+{row['prior']} lam={row['lam_in']:.4g}  "
              f"PSNR={row['psnr_in']:.2f}  MicroSSIM={row['microssim_in']:.3f}  "
              + "  ".join(f"{k}={v:.4g}" for k, v in row.items() if k.startswith("W_"))
              + f"  clean_relerr={relerr:.1e}")

    df = pd.concat([t for t in (old, pd.DataFrame(rows)) if t is not None and not t.empty], ignore_index=True)
    if df.empty:
        raise SystemExit(f"nessun file in {args.folder}")
    df = df.sort_values(["method", "prior", "lam_in"])
    df.to_csv(csv, index=False)
    n_y = df[["y_sum", "y_sqsum"]].drop_duplicates().shape[0]
    print(f"csv: {csv}\nmisure y distinte: {n_y}  |  max clean_relerr: {df['clean_relerr'].max():.2e}")
    if n_y > 1:
        print("ATTENZIONE: le run non hanno tutte la stessa y: le curve non sono confrontabili")


if __name__ == "__main__":
    main()
