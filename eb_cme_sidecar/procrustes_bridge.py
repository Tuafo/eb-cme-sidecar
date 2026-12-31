"""Cross-Model Memory Teleportation (`ProcrustesMemoryBridge`).

Aligns hidden states of a TARGET LLM to a SOURCE LLM on shared anchor tokens (same tokenizer), using either
scaled orthogonal Procrustes in matched PCA subspaces or a regularized Ridge (CCA-style) map, chosen by
held-out anchor reconstruction error. The learned EB-CME memory is then transported with ZERO retraining:
the target featurizer is the pull-back phi_tgt = phi_src o T, so the source sufficient statistics (G, R),
prior Sigma_0 and gamma are *exactly* the sufficient statistics of the teleported target memory.
Value vectors live in a basis of the shared vocabulary, so decoded logit deltas transfer verbatim.
"""
from __future__ import annotations

import copy

import torch

from .cme import EmpiricalBayesCME


def _pca(Xc: torch.Tensor, k: int) -> torch.Tensor:
    ev, Q = torch.linalg.eigh((Xc.T @ Xc).double())
    return Q[:, -k:].float()


def rotate_memory_stats(G: torch.Tensor, R: torch.Tensor, Q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp64 orthogonal conjugation (G', R') = (Q^T G Q, Q^T R) for feature-basis transport."""
    Qd = Q.to(G.device, torch.float64)
    G_rot = Qd.T @ G.double() @ Qd
    return (0.5 * (G_rot + G_rot.T)).to(G.dtype), (Qd.T @ R.double()).to(R.dtype)


class ProcrustesMemoryBridge:
    def __init__(self, k: int = 256, mode: str = "auto", ridge_grid: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0),
                 seed: int = 0) -> None:
        self.k, self.mode, self.ridge_grid, self.seed = int(k), str(mode), ridge_grid, int(seed)
        self.M = self.mu_t = self.mu_s = None
        self.chosen = ""
        self.report: dict = {}

    def _fit(self, Ht: torch.Tensor, Hs: torch.Tensor, mode: str, lam_rel: float = 0.1):
        mu_t, mu_s = Ht.mean(0), Hs.mean(0)
        Xt, Xs = Ht - mu_t, Hs - mu_s
        if mode == "procrustes":
            k = min(self.k, Xt.shape[1], Xs.shape[1], Xt.shape[0] - 1)
            Pt, Ps = _pca(Xt, k), _pca(Xs, k)
            A, Bm = Xt @ Pt, Xs @ Ps
            U, S, Vh = torch.linalg.svd((A.T @ Bm).double())
            scale = float(S.sum() / (A.double() ** 2).sum())
            M = scale * Pt @ (U @ Vh).float() @ Ps.T
        elif mode == "ridge":
            C = (Xt.T @ Xt).double()
            lam = lam_rel * float(C.diagonal().mean().clamp(min=1e-12))
            M = torch.linalg.solve(C + lam * torch.eye(C.shape[0], dtype=C.dtype, device=C.device), (Xt.T @ Xs).double()).float()
        elif mode == "random":  # null control: random orthogonal map with matched scale
            g = torch.Generator().manual_seed(self.seed + 7)
            k = min(Xt.shape[1], Xs.shape[1])
            Q, _ = torch.linalg.qr(torch.randn(k, k, generator=g))
            Pt, Ps = _pca(Xt, k), _pca(Xs, k)
            M = (Xs.norm() / Xt.norm().clamp(min=1e-12)) * Pt @ Q.to(Xt.device) @ Ps.T
        else:
            raise ValueError(mode)
        return M, mu_t, mu_s

    @torch.no_grad()
    def fit(self, H_tgt: torch.Tensor, H_src: torch.Tensor) -> "ProcrustesMemoryBridge":
        """Fit T: target-space -> source-space on paired anchors H_tgt [N, d_t], H_src [N, d_s]."""
        Ht, Hs = H_tgt.float(), H_src.float()
        n_tr = int(0.8 * Ht.shape[0])
        cands = ([("procrustes", 0.0)] + [("ridge", lv) for lv in self.ridge_grid]
                 if self.mode == "auto" else [(self.mode, self.ridge_grid[1] if self.mode == "ridge" else 0.0)])
        best = None
        for md, lv in cands:
            M, mt, ms = self._fit(Ht[:n_tr], Hs[:n_tr], md, lv)
            pred = (Ht[n_tr:] - mt) @ M + ms
            err = float(((pred - Hs[n_tr:]) ** 2).sum() / ((Hs[n_tr:] - ms) ** 2).sum().clamp(min=1e-12))
            key = md if md != "ridge" else f"ridge_{lv}"
            self.report[key] = err
            best = min(best or (err, md, lv), (err, md, lv), key=lambda t: t[0])
        _, self.chosen, best_lv = best
        self.M, self.mu_t, self.mu_s = self._fit(Ht, Hs, self.chosen, best_lv)
        return self

    def map(self, H_tgt: torch.Tensor) -> torch.Tensor:
        return (H_tgt.float() - self.mu_t) @ self.M + self.mu_s

    def teleport(self, src: EmpiricalBayesCME, d_tgt: int) -> EmpiricalBayesCME:
        """Return a target-model EB-CME carrying the source memory (G, R, Sigma_0, gamma) with zero retraining."""
        tele = copy.copy(src)
        tele.G, tele.R, tele.d_in, tele.pre = src.G.clone(), src.R.clone(), int(d_tgt), self.map
        return tele
