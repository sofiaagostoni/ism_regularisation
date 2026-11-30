#%%
"""
Sweep 2D simulato (tub_level, un piano, flux 20), gemello di ism_sweep_3d.py: stessa griglia
di lambda (0 + logspace(-4, 0, 25)), stesso solver (Pgd_Backtracking, stessa tolleranza e
max_iter), stessi metodi (pgd + TV, md + TV, prox + L1, md + L1).

    R(x) = lam * R0(x)          (R0 = TV smooth (TVLoss) o L1 (l1Loss), solver con lam = lam)

Il solver salva per ogni run anche la whiteness dell'iterata finale (results['whiteness'] =
stack dei 25 detector, results['whiteness_confocal'] = detector sommati; maschera 'masked',
tutte le frequenze). Le altre maschere e la W oracolo: wp_from_saved_2d.py.

Stessa misura y per tutte le run di un seed: la prima esecuzione la salva in
<out>/measurement_seed<seed>_flux<flux>.pth, le successive la ricaricano (anche da altri
processi/GPU), quindi metodi diversi dello stesso seed possono girare in parallelo.

    python ism_sweep_2d.py --method pgd                          # pgd + TV, seed 0
    python ism_sweep_2d.py --method md --prior l1 --seed 3 --out Results/ism_results_2d_seeds/seed3
    python ism_sweep_2d.py --rl-iters 5 1000                     # solo baseline RL sulla stessa y

Output: <out>/ism_2D_sim_<method>_<prior>_tubulin_lam<lam>.pth (chiavi hparams, results,
dataset come ism_sweep_3d.py; hparams['lam_in'] = lam, hparams['lam_out'] = 0 per
compatibilità con l'analisi 3D) e, con --rl-iters, <out>/ism_2D_sim_rl_tubulin_iter<k>.pth.
Le run già presenti vengono saltate (--overwrite per rifarle).
"""
import argparse
import os
import time

import torch

from opt_functions.Data_manager.generate_measurments import prepare_ism_data
from opt_functions.Solver_functions.Kulback_libler import KL, KL_metric
from opt_functions.Solver_functions.projected_gradient import Pgd, Pgd_Backtracking
from opt_functions.Solver_functions.regularizations import TVLoss, l1Loss, tresholding

DEFAULT_PRIOR = {"pgd": "tv", "md": "tv", "prox": "l1"}


def to_cpu(v):
    return v.detach().cpu() if isinstance(v, torch.Tensor) else v


def load_data(args, device):
    """Dataset 2D; la misura y (e x_init, L_th, che dipendono da y) viene condivisa via file."""
    torch.manual_seed(args.seed)
    dataset = prepare_ism_data(is_real=False, real_name="tubulin",
                               load_path="Data/Simul_data/tub_level.pth", phantom_type="tubulin",
                               Nx=256, Ny=256, Nz=1, pxsize=40, flux=args.flux, device=device,
                               show_plots=False, normalization_y=False)   # y in conteggi di Poisson, come nel 3D
    meas_path = os.path.join(args.out, f"measurement_seed{args.seed}_flux{args.flux}.pth")
    if os.path.exists(meas_path):
        m = torch.load(meas_path, map_location=device, weights_only=False)
        for k in ("noise_image", "x_init", "L_th"):
            dataset[k] = m[k].to(device) if isinstance(m[k], torch.Tensor) else m[k]
        print(f"misura y caricata da {meas_path}")
    else:
        torch.save({k: to_cpu(dataset[k]) for k in ("noise_image", "x_init", "L_th")}, meas_path)
        print(f"misura y salvata in {meas_path}")
    y = dataset["noise_image"]
    if not torch.equal(y, y.round()):           # deve essere in conteggi di Poisson (niente normalizzazione)
        raise SystemExit(f"y non intera (max {y.max().item():.4g}): misura riscalata, la whiteness di Poisson non vale")
    return dataset


def prior_fns(kind):
    """(prior, prior_grad, prox) 2D per R0 = 'tv' o 'l1'."""
    if kind == "tv":
        tv = TVLoss()
        return tv.forward, tv.grad, None
    l1 = l1Loss()
    return l1.forward, l1.grad, tresholding


def run_rl(args, dataset, kl, clean_dataset):
    """Baseline Richardson-Lucy sulla stessa y dello sweep (come rl_on_sweep_y.py, 2D)."""
    for k in args.rl_iters:
        save_path = os.path.join(args.out, f"ism_2D_sim_rl_tubulin_iter{k}.pth")
        if os.path.exists(save_path) and not args.overwrite:
            print(f"RL k={k}: esiste, salto: {save_path}")
            continue
        params = {"max_iter": k, "tollerance": 1e-7, "Lip_reg": dataset["L_th"], "x_init": dataset["x_init"],
                  "physics": dataset["physics"], "ground_truth": dataset["ground_truth"],
                  "back": dataset["back_vec"], "lam": 0, "data_fid": kl.forward_25,
                  "grad_data_fid": kl.grad_25, "single_data_fid": KL_metric,
                  "prior": None, "prox": None, "prior_grad": None}
        res = Pgd(params, algorithm="rl", is_3d=False, is_realdata=False).solve(y=dataset["noise_image"])
        res = {kk: to_cpu(v) for kk, v in res.items()}
        hp = {"Nz": 1, "pxsize": 40, "IS_REAL": False, "IS_3D": False, "flux": args.flux, "seed": args.seed,
              "lam": 0, "real_name": "tubulin", "path": "Data/Simul_data/tub_level.pth", "method": "rl",
              "max_iter": k}
        torch.save({"hparams": hp, "results": res, "dataset": clean_dataset}, save_path)
        print(f"RL k={k}: {len(res['funct'])} iterazioni, PSNR {float(res['psnr'][-1]):.2f} -> {save_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="pgd", choices=["pgd", "prox", "md"])
    ap.add_argument("--prior", default=None, choices=["tv", "l1"],
                    help="default: tv per pgd/md, l1 per prox")
    ap.add_argument("--lam", type=float, nargs="+",
                    default=[0.0] + torch.logspace(-4, 0, 25).tolist(),
                    help="griglia di lambda (default: 0 + logspace(-4, 0, 25), come lo sweep 3D)")
    ap.add_argument("--max-iter", type=int, default=10000)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--flux", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="Results/ism_results_2d_seeds/seed0")
    ap.add_argument("--rl-iters", type=int, nargs="+", default=None,
                    help="solo baseline RL sulla y del seed (es. 5 1000), niente sweep")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    prior_kind = args.prior or DEFAULT_PRIOR[args.method]
    os.makedirs(args.out, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_data(args, device)
    kl = KL(back=dataset["back_vec"])
    clean_dataset = {k: to_cpu(dataset[k]) for k in ("noise_image", "ground_truth", "clean_image")}
    clean_dataset["meta"] = None

    if args.rl_iters:
        run_rl(args, dataset, kl, clean_dataset)
        return

    prior, prior_grad, prox = prior_fns(prior_kind)
    print(f"{args.method} + {prior_kind}, seed {args.seed}: {len(args.lam)} run")
    for n, lam in enumerate(args.lam):
        save_path = os.path.join(args.out, f"ism_2D_sim_{args.method}_{prior_kind}_tubulin_lam{lam:.4g}.pth")
        if os.path.exists(save_path) and not args.overwrite:
            print(f"[{n + 1}/{len(args.lam)}] esiste, salto: {save_path}")
            continue
        parameters = {
            "max_iter": args.max_iter,
            "tollerance": args.tol,
            "Lip_reg": dataset["L_th"],
            "x_init": dataset["x_init"],
            "physics": dataset["physics"],
            "ground_truth": dataset["ground_truth"],
            "back": dataset["back_vec"],
            "lam": lam,
            "data_fid": kl.forward_25,
            "grad_data_fid": kl.grad_25,
            "single_data_fid": KL_metric,
            "prior": prior,
            "prior_grad": prior_grad if args.method != "prox" else None,
            "prox": prox if args.method == "prox" else None,
        }
        # md: cfg_prior != "l1" -> il line search usa KL + prior (come nello sweep 3D)
        solver = Pgd_Backtracking(parameters, algorithm=args.method, is_3d=False,
                                  is_realdata=False, cfg_prior=prior_kind)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = solver.solve(y=dataset["noise_image"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        results = {k: to_cpu(v) for k, v in results.items()}

        hparams = {"Nz": 1, "pxsize": 40, "IS_REAL": False, "IS_3D": False, "flux": args.flux,
                   "seed": args.seed, "path": "Data/Simul_data/tub_level.pth", "real_name": "tubulin",
                   "method": args.method, "prior": prior_kind, "lam": lam, "lam_in": lam, "lam_out": 0.0,
                   "max_iter": args.max_iter, "tollerance": args.tol, "time_s": elapsed,
                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
        torch.save({"hparams": hparams, "results": results, "dataset": clean_dataset}, save_path)
        psnr = results["psnr"][-1].item() if results["psnr"] is not None and len(results["psnr"]) else float("nan")
        print(f"[{n + 1}/{len(args.lam)}] lam={lam:.4g}  iter={len(results['funct'])}  PSNR={psnr:.2f}  "
              f"W stack={results['whiteness']:.4g}  W confocal={results['whiteness_confocal']:.4g}  "
              f"{elapsed:.0f}s -> {save_path}")


if __name__ == "__main__":
    main()
