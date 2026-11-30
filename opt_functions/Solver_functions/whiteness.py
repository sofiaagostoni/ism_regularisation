"""
Residual Whiteness Principle (RWP) per dati Poisson ISM.

Modulo autonomo (importa solo torch): lo usano sia white_opt_pnp.py (RWP_PNP) sia
projected_gradient.py (whiteness dentro il solver), senza import circolari.

    lambda_hat = A x + b          media stimata sul detector stack (25, 1, N, N)
    Z          = standardizzazione di y rispetto a lambda_hat   ('whole' / 'masked' / 'masked_eps')
    W          = M_eff * sum |FZ|^4 / (sum |FZ|^2)^2            (~ 2 per rumore bianco con 'standard')
"""
import math

import torch


# ---------------------------------------------------------------------------
# Standardizzazioni
# ---------------------------------------------------------------------------

def standardize(Y, lam):
    """Z = (Y - lam) / sqrt(lam)  (lam: tensore o scalare)."""
    lam = torch.as_tensor(lam, device=Y.device, dtype=Y.dtype)
    return (Y - lam) / torch.sqrt(lam)


def T_fun(lam):
    """T(lam) = 1 / (1 - exp(-lam)), calcolato in float64."""
    lam64 = lam.to(torch.float64)
    return (1.0 / (1.0 - torch.exp(-lam64))).to(torch.float32)


def V_fun(lam):
    """V(lam) = (1 - (1+lam) exp(-lam)) / (1 - exp(-lam))^2, calcolato in float64."""
    lam64 = lam.to(torch.float64)
    exp_neg_lam = torch.exp(-lam64)
    num = 1.0 - (1.0 + lam64) * exp_neg_lam + 1e-10
    den = (1.0 - exp_neg_lam) ** 2 + 2e-10
    return (num / den).to(torch.float32)


def compute_truncation_stats_eps(lam, eps):
    """Media e varianza di una Poisson(lam) troncata a valori > eps (vettorizzato)."""
    lam64 = lam.to(torch.float64)
    lam_safe = torch.clamp(lam64, min=1e-12)
    k = int(math.floor(eps))

    z = torch.arange(k + 1, dtype=torch.float64, device=lam.device)
    lam_ext = lam_safe.unsqueeze(-1)
    prob_z = torch.exp(-lam_ext + z * torch.log(lam_ext) - torch.lgamma(z + 1.0))

    S0 = prob_z.sum(dim=-1)
    S1 = (z * prob_z).sum(dim=-1)
    S2 = ((z ** 2) * prob_z).sum(dim=-1)

    T_eps = 1.0 / (1.0 - S0 + 1e-12)
    E_eps = T_eps * (lam64 - S1)
    Var_eps = torch.clamp(T_eps * (lam64 * (1.0 + lam64) - S2) - E_eps ** 2, min=1e-12)
    return E_eps.to(torch.float32), Var_eps.to(torch.float32)


def standardize_unbiased_masked(Y, lam):
    """z_+(U) (Sez. 4.5): Z = (Y - lam T) / sqrt(lam V) sui pixel con Y > 0, 0 altrove."""
    T = T_fun(lam)
    V = V_fun(lam)
    Z = (Y - lam * T) / torch.sqrt(lam * V)
    return torch.where(Y > 0, Z, torch.zeros_like(Z))


def standardize_unbiased_masked_eps(Y, lam, eps):
    """Come masked, ma troncamento a Y > eps."""
    E_eps, Var_eps = compute_truncation_stats_eps(lam, eps)
    Z = (Y - E_eps) / torch.sqrt(Var_eps)
    return torch.where(Y > eps, Z, torch.zeros_like(Z))


def standardize_residual(Y, lam, mask_type="masked", eps=None):
    """Dispatch sulle tre standardizzazioni."""
    if mask_type == "masked":
        return standardize_unbiased_masked(Y, lam)
    if mask_type == "whole":
        return standardize(Y, lam)
    if mask_type == "masked_eps":
        if eps is None:
            raise ValueError("mask_type='masked_eps' richiede eps (soglia di troncamento).")
        return standardize_unbiased_masked_eps(Y, lam, eps)
    raise ValueError(f"Metodo di masking non riconosciuto: {mask_type}")


# ---------------------------------------------------------------------------
# Misura di whiteness
# ---------------------------------------------------------------------------

def otf_band_mask(physics, x_like, n_det, confocal, rel_thr=1e-3):
    """
    Maschera booleana (N, N), in coordinate fftshift, delle frequenze spaziali dove il modello
    ha energia: |OTF(k)| > rel_thr * |OTF(0)|. Fuori da questa banda A(x - x_hat) è nullo
    qualunque sia x_hat, quindi il residuo è solo rumore e diluisce W.
    - x_like: tensore con la shape dell'incognita (1, Nz, N, N) (Nz = 1 in 2D).
    - stack   : unione sulle OTF dei singoli detector e dei piani.
    - confocal: OTF della somma dei detector (stesso modello di compute_whiteness con
                confocal=True), unione sui piani.
    """
    with torch.no_grad():
        delta = torch.zeros_like(x_like)
        delta[..., 0, 0] = 1.0
        A = physics(delta.repeat(n_det, 1, 1, 1))           # (n_det, Nz, N, N): PSF per detector/piano
        if confocal:
            A = A.sum(0, keepdim=True)
        otf = torch.abs(torch.fft.fft2(A.double()))
        rel = otf / otf[..., :1, :1].clamp_min(1e-300)     # DC in [0, 0] prima dello shift
        mask = (rel > rel_thr).flatten(0, -3).any(0)
    return torch.fft.fftshift(mask)


def whiteness_measure(Z: torch.Tensor, mode="standard", cutoff=0.10, band_mask=None):
    """
    W(Z) nel dominio delle frequenze (condizioni periodiche).

    - Z: tensore 3D (detector, m1, m2) per lo stack ISM, o 2D (m1, m2) per il confocale
      (dimensioni singleton vengono rimosse; FFT su tutti gli assi rimasti).
    - mode: "standard" (tutte le frequenze), "highpass" (azzera il blocco centrale
      delle basse frequenze, ampio `cutoff` * dimensione per asse) o "band" (solo le
      frequenze spaziali in `band_mask`, vedi otf_band_mask; per lo stack la maschera 2D
      vale per tutte le frequenze lungo l'asse dei detector).
    Ritorna (wh, M_eff): W = M_eff * wh.
    """
    Z = Z.squeeze()
    if Z.ndim not in (2, 3):
        raise ValueError(f"Z deve essere 2D o 3D dopo lo squeeze, ma ha shape {Z.shape}")

    mag_sq = torch.abs(torch.fft.fftshift(torch.fft.fftn(Z))) ** 2
    M_eff = Z.numel()

    if mode == "highpass":
        block, n_cut = [], 1
        for s in mag_sq.shape:
            r = max(1, int(s * cutoff / 2))
            block.append(slice(s // 2 - r, s // 2 + r))
            n_cut *= 2 * r
        mag_sq[tuple(block)] = 0.0
        M_eff = M_eff - n_cut
    elif mode == "band":
        if band_mask is None:
            raise ValueError("mode='band' richiede band_mask (vedi otf_band_mask).")
        m = band_mask.to(mag_sq.device).bool().expand_as(mag_sq)
        mag_sq = mag_sq * m
        M_eff = int(m.sum())
    elif mode != "standard":
        raise ValueError(f"mode deve essere 'standard', 'highpass' o 'band', non {mode}")

    numerator = torch.sum(mag_sq ** 2)
    denominator = torch.sum(mag_sq) ** 2
    if denominator == 0:
        raise ValueError("Denominatore uguale a zero: Z è nullo o il taglio è troppo grande.")
    return numerator / denominator, M_eff


def poisson_mean(x, physics, back_vec, is_3d):
    """
    lambda_hat = A x + b sul detector stack (25, 1, N, N), come in KL.forward_25 / forward_25_3D:
    in 3D i piani vengono sommati PRIMA di aggiungere il background (una sola volta).
    """
    b = back_vec.view(-1, 1, 1, 1)
    Ax = physics(x.repeat(b.shape[0] // x.shape[0], 1, 1, 1))   # un'immagine per detector
    if is_3d:
        Ax = Ax.sum(1, keepdim=True)
    return Ax + b


def compute_whiteness(x_curr, noise_image, physics, back_vec, is_3d, mask_type="masked",
                      mode="standard", cutoff=0.10, eps=None, confocal=False, band_mask=None):
    """
    Whiteness del residuo per la ricostruzione x_curr.
    confocal=False: W sullo stack dei 25 detector (25, N, N).
    confocal=True : prima si sommano i detector, sum_j y_j vs sum_j lambda_hat_j
                    (somma di Poisson = Poisson), poi W sul residuo (N, N) (FFT 2D).
    mode='band'   : band_mask da otf_band_mask con lo stesso valore di confocal.
    Ritorna (W, Z_mean) con W = M_eff * whiteness_measure(Z) (tensori scalari).
    """
    with torch.no_grad():
        lambda_d = poisson_mean(x_curr, physics, back_vec, is_3d)
        y = noise_image
        if confocal:
            y, lambda_d = y.sum(0, keepdim=True), lambda_d.sum(0, keepdim=True)
        Z = standardize_residual(y, lambda_d, mask_type=mask_type, eps=eps)
        wh, M_eff = whiteness_measure(Z, mode=mode, cutoff=cutoff, band_mask=band_mask)
    return M_eff * wh, Z.mean()
