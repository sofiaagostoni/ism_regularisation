
import torch
import deepinv as dinv
import numpy as np
from torch import nn


# gradient and laplacian

def grad(image):
    """
    Calcola il gradiente (grad_x, grad_y) con differenze finite backward
    e condizioni al bordo periodiche
    
    Restituisce:
    - grad_x: Derivata parziale rispetto a x, stessa forma di image (1, C, n1, n2).
    - grad_y: Derivata parziale rispetto a y, stessa forma di image (1, C, n1, n2).
    - laplacian: Laplaciano dell'immagine, stessa forma di image (1, C, n1, n2).
    """
    # Forward differences (f(x+1,y) - f(x,y))

    grad_x = torch.roll(image, shifts=-1, dims=2) - image  # x-axis
    grad_y = torch.roll(image, shifts=-1, dims=3) - image  # y-axis

    return grad_x, grad_y

def divergen(grad_1, grad_2):
    # Compute divergence using backward finite differences with periodic boundary conditions
    div_1 = grad_1 - torch.roll(grad_1, shifts=1, dims=2)  # Difference along x (axis 2)
    div_2 = grad_2 - torch.roll(grad_2, shifts=1, dims=3)  # Difference along y (axis 3)
    
    div = div_1 + div_2
    return div

def laplacian(image):
    """ 
    compute divergence of the gradient of the image 
    """
    # Calcolo del Laplaciano: somma delle derivate seconde

    grad_x, grad_y = grad(image)  # Calcola il gradiente
    laplac = divergen(grad_x, grad_y)  # Calcola la divergenza del gradiente
    return laplac


# TV reg

class TVLoss(nn.Module):
    def __init__(self, tv_loss_weight=1.0, eps=1e-2):
        super().__init__()
        self.tv_loss_weight = tv_loss_weight
        self.eps = eps
        
    def forward(self, x):
        # differenze orizzontali e verticali
        dx = x[:, :, 1:, :] - x[:, :, :-1, :]
        dy = x[:, :, :, 1:] - x[:, :, :, :-1]
        tv = torch.sqrt(dx[:, :, :, :-1]**2 + dy[:, :, :-1, :]**2 + self.eps)
        return self.tv_loss_weight * tv.sum(dim=(1, 2, 3))
    
    def grad(self, x):
        """
        Calcola il gradiente tramite autograd senza mantenere il grafo.
        """
        x = x.clone().requires_grad_(True)
        loss = self.forward(x)
        grad = torch.autograd.grad(
            outputs=loss.sum(), inputs=x, retain_graph=False
        )[0]
        return grad
    
    def forward_3D(self, x):

        x = x[:,1].unsqueeze(1)
        grad_x, grad_y = grad(x)
        norm_gradient = grad_x**2 + grad_y**2  # Modulo quadrato del gradiente

        tot_var = torch.sum(torch.sqrt(norm_gradient + self.eps**2 ))

        return tot_var
    
    def grad_3D(self, x):
        """
        Gradiente di forward_3D (TV solo sul piano a fuoco, indice 1), con la forma di x:
        zero sul piano fuori fuoco. Prima restituiva (1, 1, N, N), che nel solver veniva
        sommato per broadcasting a ENTRAMBI i piani (TV del piano a fuoco anche sul piano 0).
        """
        x_in = x[:, 1:2]

        grad_x, grad_y = grad(x_in)
        norm_gradient = grad_x**2 + grad_y**2  # Modulo quadrato del gradiente

        denom = torch.sqrt( norm_gradient + self.eps**2)

        tv_grad = torch.zeros_like(x)
        tv_grad[:, 1:2] = - divergen(grad_x / denom, grad_y / denom)
        return tv_grad


def tresholding (x_input, lam, tau):
    T = torch.sign(x_input) * torch.max(torch.abs(x_input)-lam*tau,torch.tensor(0))
    return T

def tresholding_3D(x_input, lam, tau):
    # Creiamo una copia del tensore per non sporcare il dato originale
    x_prox = x_input.clone()
    
    # Applichiamo il thresholding SOLO alla prima colonna (x_1, indice 0)
    x_prox[:, 1:2] = tresholding(x_input[:, 1:2], lam, tau)
    
    # La seconda colonna (x_2, indice 1) rimane già uguale grazie al .clone()
    
    return x_prox

eps_tv = 1e-6



# Tikhonov reg order 1

def tik_0(x, lam ):
    f = lam * 0.5 * torch.norm(x) ** 2
    return f

def grad_tik_0(x, lam):
    grad = lam * x
    return grad



# sobolev reg (tikhonov order 2)

def sobolev(image):
    """
    Applica la regolarizzazione di Sobolev di ordine 1 (Tikhonov) 
    """
    grad_x, grad_y = grad(image)
    norm_gradient = grad_x**2 + grad_y**2  # Modulo quadrato del gradiente
    
    sobolev_energy =  0.5 * torch.sum(norm_gradient)  # Funzione di regolarizzazione
    return sobolev_energy

def sobolev_grad(image):
    """
    Calcola il gradiente della regolarizzazione di Sobolev
    """
    laplacian_image = laplacian(image)
    sobolev_grad = - laplacian_image
    
    return sobolev_grad

class l1Loss(nn.Module): 
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # differenze orizzontali e verticali
        return torch.norm(x, p=1)
    
    def forward_3D(self, x):
        x = x[:,1:2]
        
        return torch.norm(x, p=1)
    
    def grad(self,x):

        return torch.ones_like(x)
    
    def grad_3D(self,x):
        # gradiente di forward_3D (L1 solo sul piano a fuoco), con la forma di x:
        # zero sul piano fuori fuoco (prima (1, 1, N, N) -> broadcasting su entrambi i piani)
        g = torch.zeros_like(x)
        g[:, 1:2] = 1.0
        return g




eps_l1=1e-6

def l1_smooth_energy(image):
    """
    Regolarizzazione L1 lisciata: ∑ sqrt(|grad u|^2 + eps)
    """
    return torch.sqrt(image**2 + eps_l1**2).sum()


def l1_smooth_grad(image):
    """
    Gradiente della regolarizzazione L1 lisciata:
    -div( grad u / sqrt(|grad u|^2 + eps) )
    """
    return image / torch.sqrt(image**2 + eps_l1**2)





class PlaneWeightedPrior:
    """
    Prior 3D con un lambda per piano, per x di forma (1, 2, N, N)
    (piano 0 = fuori fuoco, piano 1 = a fuoco, come in generate_meas_ism_3D):

        R(x) = lam_in * R0(x[:, 1]) + lam_out * R0(x[:, 0])

    R0 = 'tv' (TV smooth sqrt(|grad x|^2 + eps^2), come TVLoss.forward_3D) o 'l1'.
    I pesi sono DENTRO la prior: usare il solver con lam = 1 e lam_lipschitz = self.lam_max.
    Con lam_out = 0 equivale a TVLoss.forward_3D / grad_3D (solo piano a fuoco) con lam = lam_in.
    """
    def __init__(self, lam_in, lam_out, kind="tv", eps=1e-2):
        if kind not in ("tv", "l1"):
            raise ValueError(f"kind deve essere 'tv' o 'l1', non {kind}")
        self.lam_in, self.lam_out = float(lam_in), float(lam_out)
        self.kind, self.eps = kind, eps
        self.lam_max = max(self.lam_in, self.lam_out)
        self._w = torch.tensor([self.lam_out, self.lam_in]).view(1, 2, 1, 1)

    def weights(self, x):
        return self._w.to(device=x.device, dtype=x.dtype)

    def forward(self, x):
        if self.kind == "tv":
            gx, gy = grad(x)
            per_pixel = torch.sqrt(gx ** 2 + gy ** 2 + self.eps ** 2)
        else:
            per_pixel = x.abs()
        return (self.weights(x) * per_pixel).sum()

    def grad(self, x):
        if self.kind == "tv":
            gx, gy = grad(x)
            denom = torch.sqrt(gx ** 2 + gy ** 2 + self.eps ** 2)
            g = -divergen(gx / denom, gy / denom)
        else:
            g = torch.ones_like(x)          # come l1Loss.grad (x >= 0)
        return self.weights(x) * g

    def prox(self, z, lam, tau):
        """Soft-thresholding per piano (L1): soglia lam * tau * lam_piano."""
        t = self.weights(z) * lam * tau
        return torch.sign(z) * torch.clamp(z.abs() - t, min=0.0)
