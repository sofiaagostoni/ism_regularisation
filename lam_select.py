"""
Scelta di lambda con la RWP su più realizzazioni del rumore (seed).

Regola del paper: per ogni seed lambda*_s = argmin_lambda W_s(lambda) (la RWP vera e propria, una
per misura); il lambda riportato è la MEDIA ARITMETICA dei lambda*_s, arrotondata al punto più
vicino della griglia (distanza in log10, la griglia è logaritmica), perché le ricostruzioni
esistono solo sulla griglia. NON è l'argmin della W media sui seed.

    from lam_select import lam_star_seeds
    s = lam_star_seeds(df)    # df: una (method, prior[, lam_out]), colonne seed, lam_in, W
    s["lam"]                  # lambda della griglia da usare
    s["mean"], s["std"]       # media e std (ddof=1) dei lambda*_s
    s["per_seed"]             # lambda*_s, ordinati per seed
"""
import numpy as np

WCOL = "W_stack_masked_standard"


def lam_star_seeds(df, col=WCOL, lam_col="lam_in", seed_col="seed"):
    d = df[df[lam_col] > 0].copy()
    d["_lam"] = d[lam_col].round(10)
    piv = d.pivot_table(index=seed_col, columns="_lam", values=col, aggfunc="first").sort_index(axis=1)
    grid = piv.columns.values.astype(float)
    W = piv.values
    per_seed = grid[np.nanargmin(W, axis=1)]
    mean = float(per_seed.mean())
    std = float(per_seed.std(ddof=1)) if len(per_seed) > 1 else 0.0
    lam = float(grid[np.argmin(np.abs(np.log10(grid) - np.log10(mean)))])
    return {"lam": lam, "mean": mean, "std": std, "per_seed": per_seed, "grid": grid,
            "n_seed": len(per_seed)}
