"""
MicroSSIM in torch, tutta sul device dei tensori (nessuna sincronizzazione con la CPU, si può
chiamare a ogni iterazione del solver). Stessa definizione di
microssim.micro_structural_similarity(gt, pred) con i parametri di default (microssim 0.0.2):

  1. normalizzazione: o_gt, o_pred = percentile bg_percentile (3) di gt e pred,
     M = max(gt - o_gt), gt_n = (gt - o_gt) / M, pred_n = (pred - o_pred) / M,
     R = max(gt_n) - min(gt_n)
  2. alpha (ri_factor) = argmax_alpha mean SSIM_alpha, con gli elementi da filtro UNIFORME 7x7
     (come MicroSSIM.fit -> get_global_ri_factor, che usa gaussian_weights=False)
  3. MicroSSIM = mean SSIM_alpha con gli elementi da filtro GAUSSIANO (sigma 1.5, truncate 3.5,
     finestra 11x11), come MicroSSIM.score

  SSIM_alpha = (2a ux uy + C1)(2a vxy + C2) / ((ux^2 + a^2 uy^2 + C1)(vx + a^2 vy + C2)),
  C1 = (0.01 R)^2, C2 = (0.03 R)^2, covarianze campionarie (NP / (NP - 1)); il bordo di
  (finestra - 1) / 2 pixel è scartato come nella libreria, quindi il padding dei filtri non
  conta: qui le convoluzioni sono "valid".

Unica differenza voluta: la libreria trova alpha con scipy BFGS partendo da 1 (massimo
locale); qui con una ricerca a griglia in log10(alpha) raffinata n_rounds volte (n_grid
punti per giro, alpha in [10^-3, 10^3] al primo giro), tutta su GPU. Con un solo massimo i
due coincidono entro la tolleranza (5 giri: passo finale ~3e-6 decadi).
Verifica contro la libreria: check_microssim_torch.py.
"""
import torch
import torch.nn.functional as F

_KERNELS = {}


def _kernel(kind, device, dtype):
    key = (kind, device, dtype)
    if key not in _KERNELS:
        if kind == "uniform":                       # scipy.ndimage.uniform_filter(size=7)
            k = torch.full((7,), 1.0 / 7, dtype=torch.float64)
        else:                                       # scipy gaussian_filter, sigma 1.5, truncate 3.5
            sigma, truncate = 1.5, 3.5
            r = int(truncate * sigma + 0.5)
            x = torch.arange(-r, r + 1, dtype=torch.float64)
            k = torch.exp(-0.5 * (x / sigma) ** 2)
            k = k / k.sum()
        _KERNELS[key] = k.to(device=device, dtype=dtype)
    return _KERNELS[key]


def _elements(x, y, k1d, R):
    """ux, uy, vxy, vx, vy, C1, C2 (regione valida), come compute_ssim_elements della libreria."""
    n = k1d.numel()
    cov = n * n / (n * n - 1)
    f = torch.stack([x, y, x * x, y * y, x * y])[:, None]               # (5, 1, H, W)
    f = F.conv2d(F.conv2d(f, k1d.view(1, 1, n, 1)), k1d.view(1, 1, 1, n))[:, 0]
    ux, uy, uxx, uyy, uxy = f
    return ux, uy, cov * (uxy - ux * uy), cov * (uxx - ux * ux), cov * (uyy - uy * uy), \
        (0.01 * R) ** 2, (0.03 * R) ** 2


def _ssim_map(a, ux, uy, vxy, vx, vy, C1, C2):
    return ((2 * a * ux * uy + C1) * (2 * a * vxy + C2)
            / ((ux ** 2 + a ** 2 * uy ** 2 + C1) * (vx + a ** 2 * vy + C2)))


def _ri_factor(el, n_grid=33, n_rounds=5, log10_range=(-3.0, 3.0)):
    """argmax_alpha mean SSIM_alpha: griglia in log10(alpha) raffinata attorno al migliore."""
    ux = el[0]
    g = torch.linspace(0, 1, n_grid, device=ux.device, dtype=torch.float64)
    lo = torch.tensor(log10_range[0], device=ux.device, dtype=torch.float64)
    hi = torch.tensor(log10_range[1], device=ux.device, dtype=torch.float64)
    for _ in range(n_rounds):
        la = lo + (hi - lo) * g                                          # (n_grid,)
        a = (10 ** la).to(ux.dtype)[:, None, None]
        best = la[_ssim_map(a, *el).mean(dim=(1, 2), dtype=torch.float64).argmax()]
        step = (hi - lo) / (n_grid - 1)
        lo, hi = best - step, best + step
    return 10 ** best


def micro_ssim_torch(gt, pred, bg_percentile=3, n_grid=33, n_rounds=5, return_alpha=False):
    """
    MicroSSIM fra due immagini 2D (dimensioni unitarie ammesse, es. (1, 1, H, W)).
    Ritorna un tensore 0-d sul device (float64); con return_alpha anche alpha.
    """
    gt, pred = gt.squeeze(), pred.squeeze()
    if gt.ndim != 2 or gt.shape != pred.shape:
        raise ValueError(f"servono due immagini 2D della stessa forma (gt {tuple(gt.shape)}, "
                         f"pred {tuple(pred.shape)})")
    if not gt.is_floating_point():
        gt = gt.float()
    pred = pred.to(gt.dtype)
    q = bg_percentile / 100.0
    o_gt, o_pred = torch.quantile(gt.flatten(), q), torch.quantile(pred.flatten(), q)
    M = (gt - o_gt).max()
    g, p = (gt - o_gt) / M, (pred - o_pred) / M
    R = g.max() - g.min()

    alpha = _ri_factor(_elements(g, p, _kernel("uniform", g.device, g.dtype), R), n_grid, n_rounds)
    el = _elements(g, p, _kernel("gauss", g.device, g.dtype), R)
    s = _ssim_map(alpha.to(g.dtype), *el).mean(dtype=torch.float64)
    return (s, alpha) if return_alpha else s
