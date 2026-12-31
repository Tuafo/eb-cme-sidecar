"""Fair baselines on the EXACT SAME frozen hidden states and residual targets as the EB-CME sidecar.

  (1) Static-Sigma_0 ablation (arXiv:2602.21204 linear-attention control): `static_sigma0(cme)`
  (2) kNN-LM (Khandelwal et al. 2020): exact causal cosine cache + routed bank, probability interpolation
  (3) Online 1-step DeltaNet fast-weight sidecar (same RKHS features, unit-norm keys)
  (4) Online Head-SGD TTT: low-rank (U-basis) residual head trained by chunked online SGD on the true CE
"""
from __future__ import annotations

import copy

import torch
import torch.nn.functional as F

from .cme import EmpiricalBayesCME
from .sparse_router import SparseRoutedMemory


def static_sigma0(cme: EmpiricalBayesCME) -> EmpiricalBayesCME:
    s = copy.copy(cme)
    s.static_ablation = True
    s.revert()
    return s


class KNNLM:
    def __init__(self, mu: torch.Tensor, k: int = 32) -> None:
        self.mu, self.k = mu.float(), int(k)
        self.bank: SparseRoutedMemory | None = None

    def unit(self, H: torch.Tensor) -> torch.Tensor:
        return F.normalize(H.float() - self.mu, dim=-1)

    @torch.no_grad()
    def stream_stats(self, H: torch.Tensor, ytok: torch.Tensor):
        """Exact strictly-causal cache (s < t): top-k sims [B,T,k] and target-hit mask [B,T,k]."""
        Z = self.unit(H)
        T = Z.shape[1]
        S = (Z @ Z.mT).masked_fill(~torch.ones(T, T, dtype=torch.bool, device=Z.device).tril(-1), float("-inf"))
        top, idx = S.topk(min(self.k, T), dim=-1)
        hits = ytok.gather(1, idx.flatten(1)).view_as(idx) == ytok[..., None]
        return top, hits

    @staticmethod
    def p_target(top: torch.Tensor, hits: torch.Tensor, tau: float):
        w = torch.softmax(top / tau, -1).nan_to_num(0.0)
        return (w * hits).sum(-1), torch.isfinite(top[..., 0])

    @staticmethod
    def mix_nll(logp_y: torch.Tensor, p_knn: torch.Tensor, valid: torch.Tensor, lam: float) -> torch.Tensor:
        p = (1 - lam) * logp_y.exp() + lam * p_knn
        return torch.where(valid, -p.clamp(min=1e-30).log(), -logp_y)

    def reset(self, device) -> None:
        self.bank = SparseRoutedMemory(self.mu.shape[0], device=device)

    def write(self, H: torch.Tensor, Y=None, ytok: torch.Tensor | None = None) -> None:
        self.bank.insert(self.unit(H), ytok)

    @torch.no_grad()
    def read_logp(self, H: torch.Tensor, logp: torch.Tensor, tau: float, lam: float) -> torch.Tensor:
        """Full-vocab interpolated log-probs for queries H [N,d] given base log-probs [N,V]."""
        if self.bank is None or len(self.bank) == 0:
            return logp
        sc, vals, _ = self.bank.search(self.unit(H), k=self.k)
        w = torch.softmax(sc / tau, -1).nan_to_num(0.0)
        pk = torch.zeros_like(logp).scatter_add_(1, vals.clamp(min=0), w)
        mixed = ((1 - lam) * logp.exp() + lam * pk).clamp(min=1e-30).log()
        valid = torch.isfinite(sc[:, 0])[:, None]
        return torch.where(valid, mixed, logp)


class DeltaNet:
    """S_t = S_{t-1} + beta (y_t - S_{t-1} k_t) k_t^T;  prediction at t uses S_{t-1} (strictly causal)."""

    def __init__(self, phi, r: int, beta: float = 0.5) -> None:
        self.phi, self.r, self.beta, self.S = phi, int(r), float(beta), None

    def keys(self, H: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.phi(H).float(), dim=-1)

    @torch.no_grad()
    def stream(self, H: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        K, Yf = self.keys(H), Y.float()
        B, T, m = K.shape
        S = torch.zeros(B, self.r, m, device=K.device)
        out = torch.empty(B, T, self.r, device=K.device)
        for t in range(T):
            k = K[:, t, :, None]
            o = (S @ k)[..., 0]
            out[:, t] = o
            S = S + self.beta * (Yf[:, t] - o)[..., None] @ k.mT
        return out

    def reset(self, device) -> None:
        self.S = None

    @torch.no_grad()
    def write(self, H: torch.Tensor, Y: torch.Tensor, ytok=None) -> None:
        K, Yf = self.keys(H), Y.float()
        if self.S is None:
            self.S = torch.zeros(self.r, K.shape[-1], device=K.device)
        for i in range(K.shape[0]):
            self.S = self.S + self.beta * torch.outer(Yf[i] - self.S @ K[i], K[i])

    def read(self, H: torch.Tensor) -> torch.Tensor:
        K = self.keys(H)
        return K @ self.S.T if self.S is not None else torch.zeros(K.shape[0], self.r, device=K.device)


class HeadSGD:
    """Online TTT of a rank-r residual head dz = U M x, x = unit(h - mu), by chunked SGD on the adapted CE."""

    def __init__(self, U: torch.Tensor, W_out: torch.Tensor, mu: torch.Tensor, lr: float = 0.1, chunk: int = 16) -> None:
        self.U, self.W, self.mu, self.lr, self.chunk, self.M = U, W_out, mu.float(), float(lr), int(chunk), None

    def x(self, H: torch.Tensor) -> torch.Tensor:
        return F.normalize(H.float() - self.mu, dim=-1)

    def _step(self, H, ytok, M):
        X = self.x(H)
        z = H.float() @ self.W.T + (X @ M.mT) @ self.U.T
        lp = z.log_softmax(-1)
        nll = -lp.gather(-1, ytok[..., None])[..., 0]
        g = (lp.exp() @ self.U - self.U[ytok])  # dCE/dv in U-basis
        return nll, M - self.lr * (g.mT @ X) / H.shape[-2]

    @torch.no_grad()
    def stream(self, H: torch.Tensor, ytok: torch.Tensor) -> torch.Tensor:
        B, T, d = H.shape
        M = torch.zeros(B, self.U.shape[1], d, device=H.device)
        nll = torch.empty(B, T, device=H.device)
        for c0 in range(0, T, self.chunk):  # predict chunk with M_{<c0}, then update (strictly causal)
            nll[:, c0 : c0 + self.chunk], M = self._step(H[:, c0 : c0 + self.chunk], ytok[:, c0 : c0 + self.chunk], M)
        return nll

    def reset(self, device) -> None:
        self.M = torch.zeros(self.U.shape[1], self.mu.shape[0], device=device)

    @torch.no_grad()
    def write(self, H: torch.Tensor, Y=None, ytok: torch.Tensor | None = None) -> None:
        for c0 in range(0, H.shape[0], self.chunk):
            _, self.M = self._step(H[c0 : c0 + self.chunk], ytok[c0 : c0 + self.chunk], self.M)

    def read(self, H: torch.Tensor) -> torch.Tensor:
        return self.x(H) @ self.M.T
