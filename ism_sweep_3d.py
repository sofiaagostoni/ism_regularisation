#%%
"""
Sweep 3D simulato (tub_3D, 2 piani: 0 = fuori fuoco, 1 = a fuoco, flux 20):
lambda A FUOCO su una griglia, lambda FUORI FUOCO fissato (default: 0 e 1e-3).

    R(x) = lam_in * R0(x_in) + lam_out * R0(x_out)       (PlaneWeightedPrior, R0 = TV o L1)

Il solver (Pgd_Backtracking) salva per ogni run anche la whiteness dell'iterata finale
(results['whiteness'] = stack dei 25 detector, results['whiteness_confocal'] = detector
sommati; maschera 'masked', tutte le frequenze). Le altre maschere e la W oracolo:
wp_from_saved_3d.py.

Stessa misura y per tutte le run: la prima esecuzione la salva in
<out>/measurement_seed<seed>_flux<flux>.pth, le successive la ricaricano (anche da altri
processi/GPU), quindi si può dividere lo sweep per lam_out.

    python ism_sweep_3d.py                                   # pgd + TV, lam_out = 0 e 1e-3
    CUDA_VISIBLE_DEVICES=0 python ism_sweep_3d.py --lam-out 0      # in parallelo su due GPU
    CUDA_VISIBLE_DEVICES=1 python ism_sweep_3d.py --lam-out 1e-3
    python ism_sweep_3d.py --method prox                     # prox + L1
    python ism_sweep_3d.py --lam-in 0.001 0.01 0.1           # griglia a mano

Dati reali (nessuna ground truth, y fissata):
    python ism_sweep_3d.py --real 02_TUB --method md --lam-out 1e-3 --lam-in ...
    -> Results/ism_results_3d_real_02_TUB/ism_3D_real_<method>_<prior>_02_TUB_lamin<..>_lamout<..>.pth
    (whiteness: wp_real_3d.py)

Output: <out>/ism_3D_sim_<method>_<prior>_tubulin_lamin<lam_in>_lamout<lam_out>.pth
con le stesse chiavi dei file di Results/ism_results (hparams, results, dataset).
Le run già presenti vengono saltate (--overwrite per rifarle).

Con lam_out = 0 la prior coincide con TVLoss.forward_3D / grad_3D (solo piano a fuoco).
I risultati 3D pgd/md salvati prima del 23/11/2026 (Results/ism_results) usavano il vecchio
grad_3D, che per broadcasting applicava il gradiente TV del piano a fuoco anche al piano 0.
"""
import argparse
import os
import time

import torch

from opt_functions.Data_manager.generate_measurments import prepare_ism_data
from opt_functions.Solver_functions.Kulback_libler import KL, KL_metric
from opt_functions.Solver_functions.projected_gradient import Pgd, Pgd_Backtracking
from opt_functions.Solver_functions.regularizations import PlaneWeightedPrior

DEFAULT_PRIOR = {"pgd": "tv", "md": "tv", "prox": "l1"}


def to_cpu(v):
    return v.detach().cpu() if isinstance(v, torch.Tensor) else v


def load_data(args, device):
    """Dataset 3D; la misura y (e x_init, L_th, che dipendono da y) viene condivisa via file.
    Con --real: dati reali Data/Real_data/<real>_data.pth (y fissata, nessuna ground truth)."""
    if args.real:
        dataset = prepare_ism_data(is_real=True, real_name=args.real, Nz=2, device=device, show_plots=False)
        y = dataset["noise_image"]
        if not torch.equal(y, y.round()):       # conteggi del SPAD: nessuna normalizzazione di y
            raise SystemExit(f"{args.real}: y non intera (max {y.max().item():.4g}): misura riscalata, "
                             "la whiteness di Poisson non vale")
        return dataset
    torch.manual_seed(args.seed)
    dataset = prepare_ism_data(is_real=False, real_name="tubulin",
                               load_path="Data/Simul_data/tub_3D.pth", phantom_type="tubulin",
                               Nx=256, Ny=256, Nz=2, pxsize=40, flux=args.flux, device=device,
                               show_plots=False)
    meas_path = os.path.join(args.out, f"measurement_seed{args.seed}_flux{args.flux}.pth")
    if os.path.exists(meas_path):
        m = torch.load(meas_path, map_location=device, weights_only=False)
        for k in ("noise_image", "x_init", "L_th"):
            dataset[k] = m[k].to(device) if isinstance(m[k], torch.Tensor) else m[k]
        print(f"misura y caricata da {meas_path}")
    else:
        torch.save({k: to_cpu(dataset[k]) for k in ("noise_image", "x_init", "L_th")}, meas_path)
        print(f"misura y salvata in {meas_path}")
    return dataset


def run_rl(args, dataset, kl, clean_dataset, device):
    """Richardson-Lucy 3D sulla stessa y (come rl_on_sweep_y.py), una run per k; salva anche
    results['funct'] (KL a ogni iterazione) per le curve di semi-convergenza."""
    name = args.real or "tubulin"
    kind = "real" if args.real else "sim"
    for k in args.rl_iters:
        save_path = os.path.join(args.out, f"ism_3D_{kind}_rl_{name}_iter{k}.pth")
        if os.path.exists(save_path) and not args.overwrite:
            print(f"RL k={k}: esiste, salto: {save_path}")
            continue
        params = {"max_iter": k, "tollerance": 1e-7, "Lip_reg": dataset["L_th"], "x_init": dataset["x_init"],
                  "physics": dataset["physics"], "ground_truth": dataset["ground_truth"],
                  "back": dataset["back_vec"], "lam": 0, "data_fid": kl.forward_25_3D,
                  "grad_data_fid": kl.grad_25_3D, "single_data_fid": KL_metric,
                  "prior": None, "prox": None, "prior_grad": None}
        t0 = time.perf_counter()
        res = Pgd(params, algorithm="rl", is_3d=True, is_realdata=bool(args.real)).solve(y=dataset["noise_image"])
        res = {kk: to_cpu(v) for kk, v in res.items()}
        hp = {"Nz": 2, "IS_REAL": bool(args.real), "IS_3D": True, "real_name": name, "method": "rl",
              "lam": 0, "max_iter": k, "flux": None if args.real else args.flux,
              "seed": None if args.real else args.seed, "time_s": time.perf_counter() - t0}
        torch.save({"hparams": hp, "results": res, "dataset": clean_dataset}, save_path)
        print(f"RL k={k}: {len(res['funct'])} iterazioni, {hp['time_s']:.0f}s -> {save_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", default="pgd", choices=["pgd", "prox", "md"])
    ap.add_argument("--prior", default=None, choices=["tv", "l1"],
                    help="default: tv per pgd/md, l1 per prox")
    ap.add_argument("--lam-out", type=float, nargs="+", default=[0.0, 1e-3],
                    help="lambda fuori fuoco (fissato), uno sweep per valore")
    ap.add_argument("--lam-in", type=float, nargs="+",
                    default=[0.0] + torch.logspace(-4, 0, 25).tolist(),
                    help="griglia del lambda a fuoco (default: 0 + logspace(-4, 0, 25))")
    ap.add_argument("--max-iter", type=int, default=10000)
    ap.add_argument("--tol", type=float, default=1e-5)
    ap.add_argument("--whiteness-every", type=int, default=0,
                    help="> 0: whiteness anche ogni n iterazioni (results['whiteness_hist'])")
    ap.add_argument("--flux", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None,
                    help="default: Results/ism_results_3d_sweep (simulato), "
                         "Results/ism_results_3d_real_<real> (con --real)")
    ap.add_argument("--real", default=None,
                    help="dati reali 3D, es. 02_TUB (Data/Real_data/<real>_data.pth): niente "
                         "ground truth, quindi niente PSNR; --flux e --seed ignorati")
    ap.add_argument("--rl-iters", type=int, nargs="+", default=None,
                    help="solo baseline Richardson-Lucy sulla stessa y (es. 5 10 100 1000 10000), niente "
                         "sweep: <out>/ism_3D_<sim|real>_rl_<nome>_iter<k>.pth")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--timing", action="store_true",
                    help="per misurare i tempi: il solver non calcola a ogni iterazione le metriche "
                         "rispetto alla ground truth (PSNR, SSIM, ...), che non fanno parte dell'algoritmo")
    args = ap.parse_args()
    prior_kind = args.prior or DEFAULT_PRIOR[args.method]
    args.out = args.out or (f"Results/ism_results_3d_real_{args.real}" if args.real
                            else "Results/ism_results_3d_sweep")
    os.makedirs(args.out, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset = load_data(args, device)
    kl = KL(back=dataset["back_vec"])
    clean_dataset = {k: to_cpu(dataset[k]) for k in ("noise_image", "ground_truth", "clean_image")}
    clean_dataset["meta"] = None

    if args.rl_iters:
        run_rl(args, dataset, kl, clean_dataset, device)
        return

    runs = [(lo, li) for lo in args.lam_out for li in args.lam_in]
    print(f"{args.method} + {prior_kind}: {len(runs)} run "
          f"(lam_out = {args.lam_out}, {len(args.lam_in)} lam_in)")

    for n, (lam_out, lam_in) in enumerate(runs):
        tag = f"real_{args.method}_{prior_kind}_{args.real}" if args.real else f"sim_{args.method}_{prior_kind}_tubulin"
        save_path = os.path.join(args.out, f"ism_3D_{tag}_lamin{lam_in:.4g}_lamout{lam_out:.4g}.pth")
        if os.path.exists(save_path) and not args.overwrite:
            print(f"[{n + 1}/{len(runs)}] esiste, salto: {save_path}")
            continue

        prior = PlaneWeightedPrior(lam_in, lam_out, kind=prior_kind)
        parameters = {
            "max_iter": args.max_iter,
            "tollerance": args.tol,
            "Lip_reg": dataset["L_th"],
            "x_init": dataset["x_init"],
            "physics": dataset["physics"],
            "ground_truth": dataset["ground_truth"],
            "back": dataset["back_vec"],
            "lam": 1.0,                          # i lambda per piano sono dentro la prior
            "lam_lipschitz": prior.lam_max,
            "data_fid": kl.forward_25_3D,
            "grad_data_fid": kl.grad_25_3D,
            "single_data_fid": KL_metric,
            "prior": prior.forward,
            "prior_grad": prior.grad if args.method != "prox" else None,
            "prox": prior.prox if args.method == "prox" else None,
            "whiteness_every": args.whiteness_every,
        }
        # md: cfg_prior != "l1" -> il line search usa KL + prior (stesso funzionale del passo)
        solver = Pgd_Backtracking(parameters, algorithm=args.method, is_3d=True,
                                  is_realdata=bool(args.real) or args.timing, cfg_prior=prior_kind)

        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        results = solver.solve(y=dataset["noise_image"])
        if device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0
        results = {k: to_cpu(v) for k, v in results.items()}

        hparams = {"Nz": 2, "pxsize": 40, "IS_REAL": bool(args.real), "IS_3D": True,
                   "flux": None if args.real else args.flux, "seed": None if args.real else args.seed,
                   "path": f"Data/Real_data/{args.real}_data.pth" if args.real else "Data/Simul_data/tub_3D.pth",
                   "real_name": args.real or "tubulin",
                   "method": args.method, "prior": prior_kind, "lam": lam_in,
                   "lam_in": lam_in, "lam_out": lam_out, "max_iter": args.max_iter,
                   "tollerance": args.tol, "time_s": elapsed, "timing_mode": args.timing,
                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"}
        torch.save({"hparams": hparams, "results": results, "dataset": clean_dataset}, save_path)

        psnr = results["psnr"][-1].item() if results["psnr"] is not None and len(results["psnr"]) else float("nan")
        print(f"[{n + 1}/{len(runs)}] lam_in={lam_in:.4g} lam_out={lam_out:.4g}  "
              f"iter={len(results['funct'])}  PSNR(a fuoco)={psnr:.2f}  "
              f"W stack={results['whiteness']:.4g}  W confocal={results['whiteness_confocal']:.4g}  "
              f"{elapsed:.0f}s -> {save_path}")


if __name__ == "__main__":
    main()
