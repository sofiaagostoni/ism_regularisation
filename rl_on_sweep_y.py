#%%
"""
Richardson-Lucy 3D (stesso codice di ism_solver.py: classe Pgd, algorithm="rl") sulla misura y
del seed 0 dello sweep 3D (Results/ism_results_3d_sweep/measurement_seed0_flux20.pth), per avere
baseline RL confrontabili con le ricostruzioni dello sweep.

    CUDA_VISIBLE_DEVICES="" python rl_on_sweep_y.py --iters 5 1000

Output: Results/ism_results/ism_3D_sim_rl_tubulin_lam0_iter<k>_seed0.pth (stesse chiavi di ism_solver.py).
"""
import argparse
import os
from types import SimpleNamespace

import torch

from ism_sweep_3d import load_data, to_cpu
from opt_functions.Solver_functions.Kulback_libler import KL, KL_metric
from opt_functions.Solver_functions.projected_gradient import Pgd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, nargs="+", default=[1000])
    ap.add_argument("--tol", type=float, default=1e-7, help="come in ism_solver.py")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_data(SimpleNamespace(real=None, seed=0, flux=20, out="Results/ism_results_3d_sweep"), device)
    kl = KL(back=dataset["back_vec"])
    clean = {k: to_cpu(dataset[k]) for k in ("noise_image", "ground_truth", "clean_image")}
    clean["meta"] = None
    for k in args.iters:
        params = {"max_iter": k, "tollerance": args.tol, "Lip_reg": dataset["L_th"], "x_init": dataset["x_init"],
                  "physics": dataset["physics"], "ground_truth": dataset["ground_truth"],
                  "back": dataset["back_vec"], "lam": 0, "data_fid": kl.forward_25_3D,
                  "grad_data_fid": kl.grad_25_3D, "single_data_fid": KL_metric,
                  "prior": None, "prox": None, "prior_grad": None}
        res = Pgd(params, algorithm="rl", is_3d=True, is_realdata=False).solve(y=dataset["noise_image"])
        res = {kk: to_cpu(v) for kk, v in res.items()}
        hp = {"Nz": 2, "pxsize": 40, "IS_REAL": False, "IS_3D": True, "flux": 20, "seed": 0, "lam": 0,
              "real_name": "tubulin", "path": "Data/Simul_data/tub_3D.pth", "method": "rl", "max_iter": k,
              "measurement": "Results/ism_results_3d_sweep/measurement_seed0_flux20.pth"}
        out = f"Results/ism_results/ism_3D_sim_rl_tubulin_lam0_iter{k}_seed0.pth"
        torch.save({"hparams": hp, "results": res, "dataset": clean}, out)
        print(f"RL k={k}: {len(res['funct'])} iterazioni, PSNR a fuoco {float(res['psnr'][-1]):.2f} -> {out}")


if __name__ == "__main__":
    main()
