#%%
"""
Grafici del paper che mancavano (rifatti sui risultati nuovi). Nessun solve, CPU.

  convergence   dati reali (default 02_TUB): RL a k = 10, 100, 1000, 10000 (intera + crop), KL di RL
                in funzione delle iterazioni con i k segnati, ProxGD-l1 a lambda* (intera + crop) e il
                suo funzionale in funzione delle iterazioni (vecchia Fig. "RL vs ProxGD-l1").
                Serve: ism_sweep_3d.py --real <nome> --rl-iters 10 100 1000 10000 (run_real_3d_all.sh)
  stepsize      dati reali (default 03_H3): passo adattivo alpha_k = 1 / L_k del backtracking nelle prime
                --iters iterazioni, a lambda*, (a) ProxGD-l1 e PGD-TV, (b) MD-l1 e MD-TV, con il limite
                inferiore teorico 1 / L_th (vecchia Fig. "Adaptive backtracking").
  rmse          simulato 3D (seed 0, lam_out 0): RMSE del piano a fuoco rispetto a F x_GT (senza
                normalizzare, results['rmse_raw']) in funzione delle iterazioni, per i 4 metodi a
                lambda* e RL (vecchia Fig. "RMSE evolution"). Serve la cartella --rmse-folder con
                le run rifatte dal solver aggiornato (vedi il comando nel messaggio / README).

lambda* = argmin della W salvata dal solver (stack dei 25 detector, masked), lam_out = 0.

    python fig_paper_curves.py --only convergence --real 02_TUB
    python fig_paper_curves.py --only stepsize --real 03_H3
    python fig_paper_curves.py --only rmse
Output: Images_pdf/curves/ (PDF + PNG).
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
import torch

import ISM.analysis.Graph_lib as gr
from fig_real_recon import auto_crop, load, save_panel, sweep

# palette categoriale (ordine fisso) e testo
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
C_BOUND = "#666666"
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
                     "axes.spines.top": False, "axes.spines.right": False})


def pick(folder, real, method, prior, kind="real", key="whiteness"):
    """(lambda*, file) con la W minima, lambda > 0, lam_out = 0."""
    if kind == "real":
        files = {li: f for li, f in sweep(folder, real, method, prior).items() if li > 0}
    else:
        import glob, re
        files = {}
        for f in glob.glob(f"{folder}/ism_3D_sim_{method}_{prior}_tubulin_lamin*_lamout0.pth"):
            li = float(re.search(r"_lamin([0-9.e+-]+)_lamout", f).group(1))
            if li > 0:
                files[li] = f
    if not files:
        raise SystemExit(f"nessuna run {method}+{prior} in {folder}")
    W = {li: load(f)[0][key] for li, f in files.items()}
    li = min(W, key=W.get)
    return li, files[li]


def style(ax):
    ax.grid(True, which="major", color="#e6e6e6", lw=0.6)


def convergence(a, out):
    folder = f"Results/ism_results_3d_real_{a.real}"
    meta = torch.load(f"Data/Real_data/{a.real}_data.pth", map_location="cpu", weights_only=False)["metadati"]
    px = float(meta.dx)
    ks = [10, 100, 1000, 10000]
    rl = {k: load(os.path.join(folder, f"ism_3D_real_rl_{a.real}_iter{k}.pth"))[0] for k in ks}
    li, fprox = pick(folder, a.real, "prox", "l1")
    prox = load(fprox)[0]
    ref = prox["x_result"].float()[0, 1].numpy()
    n = max(16, int(round(a.crop_um / px)))
    rc, cc = a.crop[:2] if a.crop else auto_crop(ref, n)
    n = a.crop[2] if a.crop else n
    print(f"crop: --crop {rc} {cc} {n};  ProxGD-l1 lambda* = {li:.4g}")

    for name, x in [(f"rl{k}", rl[k]["x_result"]) for k in ks] + [("prox_l1", prox["x_result"])]:
        im = x.float()[0, 1].numpy()
        crop = im[rc:rc + n, cc:cc + n]
        save_panel(os.path.join(out, f"conv_{a.real}_{name}_full.pdf"), im, np.percentile(im, a.pct), px,
                   "magma", box=(rc, cc, n))
        save_panel(os.path.join(out, f"conv_{a.real}_{name}_crop.pdf"), crop, np.percentile(crop, a.pct), px, "magma")

    # KL di RL vs iterazioni (run con 10000 iterazioni), k segnati
    f_rl = torch.as_tensor(rl[10000]["funct"]).double().numpy()
    it = np.arange(1, len(f_rl) + 1)
    fig, ax = plt.subplots(figsize=(4.2, 3.0), constrained_layout=True)
    ax.plot(it, f_rl, color=C[0], lw=2, label="RL")
    kk = [k for k in ks if k <= len(f_rl)]
    ax.plot(kk, f_rl[np.array(kk) - 1], "o", color=C[1], ms=7, mec="white", mew=1.5, label="$k$ shown", zorder=5)
    for k in kk:
        ax.annotate(f"$k={k}$", (k, f_rl[k - 1]), textcoords="offset points", xytext=(4, 6), fontsize=8)
    ax.set_xscale("log"); ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("$\\Phi^{s^2\\mathrm{ISM}}(\\mathbf{x}^k)$")
    ax.legend(frameon=False); style(ax)
    fig.savefig(os.path.join(out, f"conv_{a.real}_rl_objective.pdf")); fig.savefig(os.path.join(out, f"conv_{a.real}_rl_objective.png"), dpi=200)
    plt.close(fig)

    # funzionale di ProxGD-l1 a lambda* vs iterazioni
    f_p = torch.as_tensor(prox["funct"]).double().numpy()
    it = np.arange(1, len(f_p) + 1)
    fig, ax = plt.subplots(figsize=(4.2, 3.0), constrained_layout=True)
    ax.plot(it, f_p, color=C[0], lw=2, label=f"ProxGD-$\\ell_1$, $\\lambda^*={li:.3g}$")
    ax.plot(it[-1], f_p[-1], "o", color=C[1], ms=7, mec="white", mew=1.5, label="solution (convergence)", zorder=5)
    ax.set_xscale("log"); ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("$\\Phi^{s^2\\mathrm{ISM}}(\\mathbf{x}^k)+\\lambda\\|\\mathbf{x}_1^k\\|_1$")
    ax.legend(frameon=False); style(ax)
    fig.savefig(os.path.join(out, f"conv_{a.real}_prox_objective.pdf")); fig.savefig(os.path.join(out, f"conv_{a.real}_prox_objective.png"), dpi=200)
    plt.close(fig)
    print(f"convergence: {out}/conv_{a.real}_*")


def stepsize(a, out):
    folder = f"Results/ism_results_3d_real_{a.real}"
    groups = [("a", [("ProxGD-$\\ell_1$", "prox", "l1"), ("PGD-TV", "pgd", "tv")]),
              ("b", [("MD-$\\ell_1$", "md", "l1"), ("MD-TV", "md", "tv")])]
    fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0), constrained_layout=True, sharey=True)
    for ax, (tag, meths) in zip(axs, groups):
        bounds = []
        for i, (label, m, p) in enumerate(meths):
            li, f = pick(folder, a.real, m, p)
            r = load(f)[0]
            L = np.array([float(v) for v in r["L_history"]])[:a.iters]
            ax.plot(np.arange(len(L)), 1.0 / L, color=C[i], lw=1.5, label=f"{label} ($\\lambda^*={li:.3g}$)")
            bounds.append(1.0 / float(r["L_th"]))
            print(f"stepsize {m}+{p}: lambda* {li:.4g}, {len(r['L_history'])} iterazioni, "
                  f"alpha in [{(1 / L).min():.3g}, {(1 / L).max():.3g}], 1/L_th = {bounds[-1]:.3g}")
        ax.axhline(min(bounds), color=C_BOUND, ls="--", lw=1.2, label="lower bound $1/L_{th}$")
        ax.set_yscale("log"); ax.set_xlabel("Iteration $k$"); style(ax)
        ax.set_title(f"({tag})")
        ax.legend(frameon=False, loc="best")
    axs[0].set_ylabel("Step size $\\alpha_k$")
    fig.savefig(os.path.join(out, f"stepsize_{a.real}.pdf")); fig.savefig(os.path.join(out, f"stepsize_{a.real}.png"), dpi=200)
    plt.close(fig)
    print(f"stepsize: {out}/stepsize_{a.real}.pdf")


def rmse(a, out):
    folder = a.rmse_folder
    series = [("PGD-TV", "pgd", "tv"), ("ProxGD-$\\ell_1$", "prox", "l1"), ("MD-TV", "md", "tv"),
              ("MD-$\\ell_1$", "md", "l1")]
    fig, ax = plt.subplots(figsize=(5.2, 3.4), constrained_layout=True)
    curves = []
    for i, (label, m, p) in enumerate(series):
        li, f = pick(folder, None, m, p, kind="sim")
        curves.append((f"{label} ($\\lambda^*={li:.3g}$)", load(f)[0], C[i]))
    f_rl = os.path.join(folder, "ism_3D_sim_rl_tubulin_iter1000.pth")
    if os.path.exists(f_rl):
        curves.append(("RL", load(f_rl)[0], C[4]))
    for label, r, c in curves:
        y = r.get("rmse_raw")
        if y is None:
            raise SystemExit(f"{label}: results['rmse_raw'] assente: rifai la run con il solver aggiornato")
        y = torch.as_tensor(y).double().numpy()[:a.iters]
        ax.plot(np.arange(1, len(y) + 1), y, color=c, lw=1.6, label=label)
    ax.set_yscale("log"); ax.set_xlabel("Iteration $k$")
    ax.set_ylabel("RMSE in focus (vs. $F\\mathbf{x}_{1,\\mathrm{GT}}$)")
    ax.legend(frameon=False, fontsize=7.5); style(ax)
    fig.savefig(os.path.join(out, "rmse_3d.pdf")); fig.savefig(os.path.join(out, "rmse_3d.png"), dpi=200)
    plt.close(fig)
    print(f"rmse: {out}/rmse_3d.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="+", default=["convergence", "stepsize", "rmse"],
                    choices=["convergence", "stepsize", "rmse"])
    ap.add_argument("--real", default=None, help="default: 02_TUB per convergence, 03_H3 per stepsize")
    ap.add_argument("--iters", type=int, default=500, help="iterazioni mostrate (stepsize, rmse)")
    ap.add_argument("--crop", type=int, nargs=3, default=None, metavar=("RIGA0", "COL0", "LATO"))
    ap.add_argument("--crop-um", type=float, default=6.0)
    ap.add_argument("--pct", type=float, default=99.7)
    ap.add_argument("--rmse-folder", default="Results/ism_results_3d_rmse")
    ap.add_argument("--out", default="Images_pdf/curves")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    real = a.real
    for what in a.only:
        if what == "convergence":
            a.real = real or "02_TUB"; convergence(a, a.out)
        elif what == "stepsize":
            a.real = real or "03_H3"; stepsize(a, a.out)
        else:
            rmse(a, a.out)


if __name__ == "__main__":
    main()
