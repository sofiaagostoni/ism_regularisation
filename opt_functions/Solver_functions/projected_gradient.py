import torch
import deepinv as dinv
from deepinv.utils.plotting import plot
from deepinv.loss.metric import SSIM, MSE, PSNR, LPIPS
from .metrics import *
from tqdm import tqdm
# from microssim import MicroSSIM, micro_structural_similarity
from skimage.metrics import structural_similarity
import torch
import math
from tqdm import tqdm
from .whiteness import compute_whiteness
from .microssim_torch import micro_ssim_torch
from.metrics import *

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

ssim = SSIM()



def Bregman_h(x, u, eps = 1e-8):
    log_term = -torch.log(x + eps) + torch.log(u + eps)
    term1 = torch.sum(log_term, dim=(1, 2, 3))
    dot_term = (-1 / (u + eps)) * (x - u)
    term2 = torch.sum(dot_term, dim=(1, 2, 3))
    return term1 - term2

def crop_center(img, cropx, cropy):
    y, x = img.shape[2], img.shape[3]
    startx = x // 2 - (cropx // 2)
    starty = y // 2 - (cropy // 2)
    return img[:,:,starty : starty + cropy, startx : startx + cropx]


def identity(x, sigma):
    return x


class BaseISMSolver:
    """
    Gestisce il ciclo, le metriche e unifica la matematica PGD/PROX.
    Le sottoclassi implementeranno solo il _step() specifico.
    """
    def __init__(self, parameters, algorithm="pgd", is_3d=False, is_realdata=False, cfg_prior = None):
        self.params = parameters
        self.algorithm = algorithm.lower()
        self.is_3d = is_3d
        self.is_realdata = is_realdata
        self.device = parameters["x_init"].device
        self.back = parameters["back"]
        self.cfg_prior = cfg_prior
        
        self.max_iter = parameters["max_iter"]
        self.lam = parameters["lam"]
        self.L_max = parameters["Lip_reg"]
        self.tollerance = parameters["tollerance"]
        self.physics = parameters["physics"]
        self.data_fid = parameters["data_fid"]
        self.grad_data_fid = parameters["grad_data_fid"]
        self.prior = parameters["prior"]
        
        # --- NUOVO: Callback e intervallo ---
        self.callback = parameters.get("callback", None)
        self.log_interval = parameters.get("log_interval", 100) # Default: log ogni 100 iterazioni

        # --- MicroSSIM (solo dati simulati, piano a fuoco nel 3D) ---
        # microssim_every = n > 0: ogni n iterazioni in results['microssim'] (NaN altrove), su GPU
        # (microssim_torch.py, stessa definizione della libreria microssim); 0 = mai.
        # results['microssim_final'] = MicroSSIM dell'iterata finale, sempre.
        self.ms_every = parameters.get("microssim_every", 1)

        # --- Whiteness del residuo ---
        # Calcolata SEMPRE sull'iterata finale, stack e confocale:
        #   results['whiteness'] / ['z_mean']                     stack dei 25 detector
        #   results['whiteness_confocal'] / ['z_mean_confocal']   detector sommati
        # whiteness_every = n > 0: anche ogni n iterazioni (results['whiteness_hist'], NaN altrove;
        # stack o confocale secondo whiteness_confocal).
        self.wh_every = parameters.get("whiteness_every", 0)
        self.wh_kwargs = dict(mask_type=parameters.get("whiteness_mask", "masked"),
                              mode=parameters.get("whiteness_mode", "standard"),
                              cutoff=parameters.get("whiteness_cutoff", 0.10),
                              eps=parameters.get("whiteness_eps", None),
                              confocal=parameters.get("whiteness_confocal", False))

    def _whiteness(self, x, y):
        return compute_whiteness(x, y, self.physics, self.back, self.is_3d, **self.wh_kwargs)

    def _effective_L_max(self):
        """Restituisce L_max effettivo in base all'algoritmo."""
        if self.algorithm == "pgd":
            # lam_lipschitz: peso massimo della TV se la prior ha i lambda al suo interno
            # (es. PlaneWeightedPrior con lam = 1); di default lam
            lam_L = self.params.get("lam_lipschitz", self.lam)
            return self.params["Lip_reg"] + 8 * lam_L / 1e-2
        if self.algorithm == 'md':
            return torch.norm(self.y,1).sum().item()
        return self.L_max


    def _get_candidate_and_metrics(self, x_curr, tau, y, lam):
            # Ricalcoliamo direttamente qui dentro senza flag "precomputed"
            g_data = self.grad_data_fid(y, x_curr, self.physics)
            
            if self.algorithm == "pgd":
                g_prior = lam * self.params["prior_grad"](x_curr)
                g_tot = g_data + g_prior
                
                x_next = torch.clamp(x_curr - tau * g_tot, min=0.0)
                
                # Loss totale
                f_y_eval = self.data_fid(y, x_curr, self.physics) + lam * self.prior(x_curr)
                f_x_next = self.data_fid(y, x_next, self.physics) + lam * self.prior(x_next)
                g_for_dot = g_tot
                
            elif self.algorithm == "prox":
                x_next = torch.clamp(self.params["prox"](x_curr - tau * g_data, lam, tau), min=0.0)
                
                # Per i metodi prossimali il line search si fa SOLO sulla parte liscia
                f_y_eval = self.data_fid(y, x_curr, self.physics)
                f_x_next = self.data_fid(y, x_next, self.physics)
                g_for_dot = g_data
                
            elif self.algorithm == "md":
                g_prior = lam * self.params["prior_grad"](x_curr)
                g_tot = g_data + g_prior
                
                x_next = x_curr / (1 + tau * x_curr * g_tot)
                
                if self.cfg_prior == "l1":
                    f_y_eval = self.data_fid(y, x_curr, self.physics) 
                    f_x_next = self.data_fid(y, x_next, self.physics) 
                else:
                    # Loss totale
                    f_y_eval = self.data_fid(y, x_curr, self.physics) + lam * self.prior(x_curr)
                    f_x_next = self.data_fid(y, x_next, self.physics) + lam * self.prior(x_next)
                    
                g_for_dot = g_tot
                
            elif self.algorithm =="rl":
                
                x_next = (self.physics.A_adjoint( y / (self.physics(x_curr) + self.back.view(25,1,1,1)))) * x_curr
                x_next = x_next.sum(0).unsqueeze(0)
                g_for_dot = None
                f_y_eval = self.data_fid(y, x_curr, self.physics) 
                f_x_next = self.data_fid(y, x_next, self.physics)
                
            else:
                raise ValueError(f"Algoritmo {self.algorithm} non supportato.")
            
            return x_next, g_for_dot, f_y_eval, f_x_next


    def _step(self, state, y, lam, back):
        raise NotImplementedError("Scegli un solver specifico (es. Fast_Solver_Backtracking)")

    def solve(self, y):
        state = {
            'x_curr': self.params["x_init"].clone(),
            'x_prev': self.params["x_init"].clone(),
            'tau_k': 1e-3,
            # 'tau_k': 1.0 / self.L_max,
            't_k': 1.0,
            'L_history': []
        }
        self.y = y
        
        
        
        funct = torch.zeros(self.max_iter, device=self.device)
        iter_err = torch.zeros(self.max_iter, device=self.device)
        # --- All'inizio del metodo o prima del loop ---
            
        count_low_err = 0  # Inizializza il contatore
        patience = 10      # Numero di iterate richieste
        
        if not self.is_realdata:
            diff_fid = torch.zeros(self.max_iter, device=self.device)
            psnr_vec = torch.zeros(self.max_iter, device=self.device)
            ssim_vec = torch.zeros(self.max_iter, device=self.device)
            norm2_vec = torch.zeros(self.max_iter, device=self.device)
            # RMSE senza normalizzazione: ||x - gt|| / sqrt(N) sul piano a fuoco (gt = flux * immagine,
            # stesse unità della ricostruzione), coerente con la PSNR raw
            rmse_raw_vec = torch.zeros(self.max_iter, device=self.device)
            ms_vec = torch.full((self.max_iter,), float('nan'), device=self.device, dtype=torch.float64)

        wh_hist = (torch.full((self.max_iter,), float('nan'), device=self.device)
                   if self.wh_every > 0 else None)

        for k in tqdm(range(self.max_iter), desc=f"iter_{self.__class__.__name__}_{self.algorithm.upper()}"):
            
            # --- CHIAMATA AL METODO SPECIFICO DEL SOLVER ---
            state = self._step(state, y)
            x_next = state['x_curr']
            x_prev = state['x_prev'] 

            # --- METRICHE ---
            if 'f_x_next' in state:
                funct[k] = state['f_x_next']
            else:
                funct[k] = self.data_fid(y, x_next, self.physics) + self.lam * self.prior(x_next)
            
            x_prev_err = x_prev[:, 1:2] if self.is_3d else x_prev
            x_next_err = x_next[:, 1:2] if self.is_3d else x_next
            iter_err[k] = torch.norm(x_prev_err - x_next_err, 'fro') / (torch.norm(x_prev_err, 'fro'))

            if not self.is_realdata:
                x_gt = self.params["ground_truth"]
                # print(x_gt.shape)
                x_gt_norm = (x_gt[:, 1:2] if self.is_3d else x_gt) / (x_gt[:, 1:2] if self.is_3d else x_gt).max()
                x_next_norm = (x_next_err if self.is_3d else x_next) / (x_next_err if self.is_3d else x_next).max()

                diff_fid[k] = self.params["single_data_fid"]((x_gt[:, 1:2] if self.is_3d else x_gt) , (x_next_err if self.is_3d else x_next))
                psnr_vec[k] = psnr(x_gt_norm, x_next_norm)
                ssim_vec[k] = ssim(x_gt_norm, x_next_norm)
                norm2_vec[k] = torch.linalg.norm(x_gt_norm - x_next_norm)
                x_gt_in = x_gt[:, 1:2] if self.is_3d else x_gt
                rmse_raw_vec[k] = torch.sqrt(torch.mean((x_next_err - x_gt_in) ** 2))
                if self.ms_every > 0 and k % self.ms_every == 0:
                    ms_vec[k] = micro_ssim_torch(x_gt_norm, x_next_norm)

            if wh_hist is not None and k % self.wh_every == 0:
                wh_hist[k], _ = self._whiteness(x_next, y)

            # --- CALLBACK (es. wandb) ---
            if self.callback is not None and (k % self.log_interval == 0 or k == self.max_iter - 1):
                current_metrics = {"Functional": funct[k].item(), "Iter_Error": iter_err[k].item()}
                if not self.is_realdata:
                    current_metrics.update({"PSNR": psnr_vec[k].item(), "SSIM": ssim_vec[k].item(),
                                            "NORM2": norm2_vec[k].item(), "KL_METRIC": diff_fid[k].item()})
                    if not torch.isnan(ms_vec[k]):
                        current_metrics["MICROSSIM"] = ms_vec[k].item()
                if wh_hist is not None and not torch.isnan(wh_hist[k]):
                    current_metrics["WHITENESS"] = wh_hist[k].item()
                self.callback(iteration=k, x_curr=x_next, metrics=current_metrics)

            # # --- CONVERGENZA ---
            if iter_err[k] < self.tollerance:
                print(f"Convergence reached at iter = {k}")
                funct, iter_err = funct[:k], iter_err[:k]
                if wh_hist is not None:
                    wh_hist = wh_hist[:k]
                if not self.is_realdata:
                    diff_fid, psnr_vec, ssim_vec, norm2_vec = diff_fid[:k], psnr_vec[:k], ssim_vec[:k], norm2_vec[:k]
                    ms_vec, rmse_raw_vec = ms_vec[:k], rmse_raw_vec[:k]
                break
            


            # ... dentro il loop delle iterazioni (indice k) ...

            # --- CONTROLLO CONVERGENZA ---
            # if iter_err[k] < self.tollerance:
            #     count_low_err += 1
            # else:
            #     count_low_err = 0  # Reset se l'errore torna sopra la soglia

            # if count_low_err >= patience:
            #     print(f"Convergence reached: error below tolerance for {patience} consecutive iterations at iter = {k}")
                
            #     # Tagliamo i vettori alla posizione corrente
            #     # Usiamo k+1 per includere l'ultima iterazione calcolata
            #     funct, iter_err = funct[:k+1], iter_err[:k+1]
                
            #     if not self.is_realdata:
            #         diff_fid = diff_fid[:k+1]
            #         psnr_vec = psnr_vec[:k+1]
            #         ssim_vec = ssim_vec[:k+1]
            #     break

        # iterata finale: whiteness dello stack (25 detector) e confocale (detector sommati)
        wh_cfg = {k: v for k, v in self.wh_kwargs.items() if k != "confocal"}
        whiteness, z_mean = compute_whiteness(state['x_curr'], y, self.physics, self.back, self.is_3d,
                                              confocal=False, **wh_cfg)
        whiteness_conf, z_mean_conf = compute_whiteness(state['x_curr'], y, self.physics, self.back,
                                                        self.is_3d, confocal=True, **wh_cfg)
        ms_final = None
        if not self.is_realdata:
            x_gt = self.params["ground_truth"]
            x_fin = state['x_curr'][:, 1:2] if self.is_3d else state['x_curr']
            ms_final = micro_ssim_torch(x_gt[:, 1:2] if self.is_3d else x_gt, x_fin).item()

        return {'x_result': state['x_curr'], 'funct': funct, 'iter_err': iter_err,
                'whiteness': whiteness.item(), 'z_mean': z_mean.item(),
                'whiteness_confocal': whiteness_conf.item(), 'z_mean_confocal': z_mean_conf.item(),
                'whiteness_hist': wh_hist,
                'whiteness_cfg': dict(self.wh_kwargs), 'L_history': state['L_history'], 'L_th': self._effective_L_max(),  
                'diff_fid': None if self.is_realdata else diff_fid,
                'psnr': None if self.is_realdata else psnr_vec,
                'ssim': None if self.is_realdata else ssim_vec,
                'microssim': None if self.is_realdata else ms_vec,
                'microssim_final': ms_final,
                'norm2':None if self.is_realdata else norm2_vec,
                'rmse_raw': None if self.is_realdata else rmse_raw_vec}


# ==========================================
# 2. I 4 SOLVER ESPLICITI (La Dinamica)
# ==========================================

class Pgd(BaseISMSolver):
    def _step(self, state, y):
        x_curr = state['x_curr']
        tau = 1.0 / self._effective_L_max()
        x_next, _, _, f_x_next = self._get_candidate_and_metrics(x_curr, tau, y, self.lam)
        
        state['x_prev'] = x_curr
        state['x_curr'] = x_next
        state['f_x_next'] = f_x_next # Salviamo la loss!
        return state
    
class RichLucy(BaseISMSolver):
    def _step(self, state, y):
        x_curr = state['x_curr']
        tau = 1.0 / self._effective_L_max()
        x_next, _, _, f_x_next = self._get_candidate_and_metrics(x_curr, tau, y, self.lam)
        
        state['x_prev'] = x_curr
        state['x_curr'] = x_next
        state['f_x_next'] = f_x_next # Salviamo la loss!
        return state
    
class Pgd_Backtracking(BaseISMSolver):
    # Aggiungiamo l'init per avere delta, s ed eta come attributi di classe
    def __init__(self, parameters, algorithm="pgd", is_3d=False, is_realdata=False, s=1.0, eta=2, delta=0.9, cfg_prior = "l1"):
        super().__init__(parameters, algorithm, is_3d, is_realdata, cfg_prior)
        self.s = s
        self.eta = eta
        self.delta = delta

    def _step(self, state, y):
        x_curr = state['x_curr']
        tau_k = state['tau_k']
        tau_candidate = min(tau_k / self.delta, 1.0 / self.s)
        L_candidate = 1.0 / tau_candidate
        loop_count = 0

        while True:
            tau = 1.0 / L_candidate
            x_next, g_for_dot, f_y_eval, f_x_next = self._get_candidate_and_metrics(
                x_curr, tau, y, self.lam
            )
            diff_x = x_next - x_curr
            grad_dot = torch.sum(g_for_dot * diff_x)
            sqnorm = torch.sum(diff_x ** 2)

            if self.algorithm == "pgd" or self.algorithm == "prox":
                dist = (L_candidate / 2.0) * sqnorm + grad_dot
            elif self.algorithm == "md":
                dist = - (0.8 / tau) * Bregman_h(x_next, x_curr)

            if f_x_next <= f_y_eval + dist:
                break

            L_candidate *= self.eta
            loop_count += 1

            if L_candidate >= self._effective_L_max() or loop_count > 50:
                L_candidate = self._effective_L_max()
                tau = 1.0 / L_candidate
                x_next, _, _, f_x_next = self._get_candidate_and_metrics(
                    x_curr, tau, y, self.lam
                )
                break

        # --- SALVATAGGIO L ---
        state['L_history'].append(L_candidate)
        state['x_prev'] = x_curr
        state['x_curr'] = x_next
        state['tau_k'] = tau
        state['f_x_next'] = f_x_next
        return state


class Pgd_Fast(BaseISMSolver):
    """Accelerazione di Nesterov (FISTA), nessun backtracking."""
    
    def _step(self, state, y):
        x_curr = state['x_curr']
        x_prev = state['x_prev']
        t_k = state['t_k']
        tau = 1.0 / self._effective_L_max()
        
        t_next = (1.0 + math.sqrt(1.0 + 4.0 * (t_k ** 2))) / 2.0
        beta = (t_k - 1.0) / t_next
        y_eval = x_curr + beta * (x_curr - x_prev)
        
        x_next, _, _, f_x_next = self._get_candidate_and_metrics(y_eval, tau, y, self.lam)
        
        state['x_prev'] = x_curr
        state['x_curr'] = x_next
        state['t_k'] = t_next
        state['f_x_next'] = f_x_next # Salviamo la loss!
        return state
    
    
class Pgd_Fast_Backtracking(BaseISMSolver):
    def __init__(self, parameters, algorithm="pgd", is_3d=False, is_realdata=False, s=1.0, eta=2, delta=0.9):
        super().__init__(parameters, algorithm, is_3d, is_realdata)
        self.s = s
        self.eta = eta
        self.delta = delta

    def _step(self, state, y):
        x_curr = state['x_curr']
        x_prev = state['x_prev']
        tau_k = state['tau_k']
        t_k = state['t_k']
        
        tau_candidate = min(tau_k / self.delta, 1.0 / self.s)
        L_candidate = 1.0 / tau_candidate
        
        loop_count = 0
        while True:
            tau = 1.0 / L_candidate
            
            # Calcolo inerzia
            t_next = (1.0 + math.sqrt(1.0 + 4.0 * (tau_k / tau) * (t_k ** 2))) / 2.0
            beta = (t_k - 1.0) / t_next
            
            # 1. FIX FISICO: Proiettiamo l'estrapolazione sul dominio positivo
            # Evita che y_eval negativo faccia esplodere i logaritmi della KL
            y_eval = torch.clamp(x_curr + beta * (x_curr - x_prev), min=0.0)
            
            # Richiesta passo e metriche (PGD o PROX)
            x_next, g_for_dot, f_y_eval, f_x_next = self._get_candidate_and_metrics(y_eval, tau, y, self.lam)
            
            # Controllo discesa
            diff_x = x_next - y_eval
            grad_dot = torch.sum(g_for_dot * diff_x)
            sqnorm = torch.sum(diff_x ** 2)
            
            if f_x_next <= f_y_eval + grad_dot + (L_candidate / 2.0) * sqnorm:
                break
                
            # Restringi passo
            L_candidate *= self.eta
            loop_count += 1
            
            if L_candidate >= self._effective_L_max() or loop_count > 50:
                L_candidate = self._effective_L_max()
                tau = 1.0 / L_candidate
                
                t_next = (1.0 + math.sqrt(1.0 + 4.0 * (tau_k / tau) * (t_k ** 2))) / 2.0
                beta = (t_k - 1.0) / t_next
                y_eval = torch.clamp(x_curr + beta * (x_curr - x_prev), min=0.0) # Clamp anche qui
                
                x_next, _, _, f_x_next = self._get_candidate_and_metrics(y_eval, tau, y, self.lam)
                break
                
        # 2. FIX MATEMATICO: RESTART ADATTIVO
        # Controlliamo se stiamo oscillando: se la direzione dell'aggiornamento
        # è opposta a quella dell'inerzia, abbiamo superato la buca!
        if torch.sum((x_curr - x_prev) * (x_next - x_curr)) < 0:
            t_next = 1.0  # Azzeriamo l'inerzia per la prossima iterazione
            state['x_prev'] = x_next # Dimentichiamo il passato
        else:
            state['x_prev'] = x_curr

        state['x_curr'] = x_next
        state['tau_k'] = tau
        state['t_k'] = t_next
        state['f_x_next'] = f_x_next
        
        return state