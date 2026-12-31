"""Repaired live-resolvent Empirical-Bayes Conditional Mean Embedding (EB-CME) memory.

Model (single head, fp64 sufficient statistics):
    v_hat(x) = phi(x)^T (gamma * Sigma_0 + G)^{-1} R,   G = sum_s w_s phi(k_s) phi(k_s)^T,  R = sum_s w_s phi(k_s) y_s^T

Fixes vs. marulho-v2 `EmpiricalBayesCME` (operators.py:431-859, lm/attention.py:170-191):
  (a) Exact causal alignment: keys are the UNSHIFTED states h_s paired with their own targets y_s = x_{s+1}.
      The query at step t sees every pair with s < t, i.e. it INCLUDES the freshest observed transition
      (h_{t-1}, x_t) and never mixes shifted values with unshifted keys.
  (b) Zero dummy-slot pollution: any padding / dummy slot (e.g. a shifted slot 0) is removed with an explicit
      weight mask that zeroes its feature row, so phi(0) > 0 can never leak into G_{<t} or R_{<t}.
  (c) Nonlinear Laplace-RBF features on the whitened unit sphere, LOO-PRESS gamma selection, exact `0.0`-drift
      revert, certified additive/subtractive unlearning, and exact hat-matrix epistemic leverage.
"""
from __future__ import annotations

from typing import Callable

import torch
import torch.nn.functional as F

GAMMA_GRID = (0.25, 1.0, 4.0, 16.0, 64.0, 256.0, 1024.0)


def safe_cholesky(A: torch.Tensor) -> torch.Tensor:
    """Batched Cholesky with escalating diagonal jitter only if the factorization fails."""
    A = 0.5 * (A + A.transpose(-1, -2))
    L, info = torch.linalg.cholesky_ex(A)
    if not bool((info > 0).any()):
        return L
    scale = A.diagonal(dim1=-2, dim2=-1).mean(-1).clamp(min=1e-12)[..., None, None]
    eye = torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)
    for jit in (1e-10, 1e-8, 1e-6, 1e-4):
        L, info = torch.linalg.cholesky_ex(A + jit * scale * eye)
        if not bool((info > 0).any()):
            return L
    raise RuntimeError("safe_cholesky: matrix is not positive definite")


class EmpiricalBayesCME:
    def __init__(self, d_in: int, d_val: int, m_feat: int = 256, d_proj: int = 128, chunk_size: int = 64,
                 gamma: float | None = None, static_ablation: bool = False,
                 dtype: torch.dtype = torch.float64, seed: int = 0) -> None:
        self.d_in, self.d_val, self.m, self.d_proj = int(d_in), int(d_val), int(m_feat), int(d_proj)
        self.chunk, self.gamma_arg, self.static_ablation = int(chunk_size), gamma, bool(static_ablation)
        self.dtype, self.seed = dtype, int(seed)
        self.pre: Callable[[torch.Tensor], torch.Tensor] | None = None  # optional input bridge (teleportation)
        self.mu = self.P = self.L_k = self.W_rff = self.Sigma0 = self.G = self.R = None
        self.g_bw, self.gamma, self.press = 1.0, 1.0 if gamma is None else float(gamma), {}

    # ------------------------------------------------------------------ features
    def sphere(self, H: torch.Tensor) -> torch.Tensor:
        H = H.float() if self.pre is None else self.pre(H.float())
        return F.normalize((H.to(self.dtype) - self.mu) @ self.P, dim=-1)

    def phi(self, H: torch.Tensor) -> torch.Tensor:
        """Multi-scale Laplace-RBF RKHS features: spherical landmarks + Bochner Cauchy/Gaussian RFF."""
        shp = H.shape[:-1]
        Z = self.sphere(H.reshape(-1, H.shape[-1]))
        parts = []
        if self.L_k.shape[0] > 0:
            d = (2.0 - 2.0 * (Z @ self.L_k.T)).clamp(min=0.0).sqrt()
            gd = self.g_bw * d
            parts.append((0.5 * torch.exp(-gd) + 0.5 * torch.exp(-gd * gd)) / (self.L_k.shape[0] ** 0.5))
        if self.W_rff.shape[1] > 0:
            ang = Z @ self.W_rff
            s = (self.W_rff.shape[1] ** -0.5)
            parts.extend([torch.cos(ang) * s, torch.sin(ang) * s])
        return torch.cat(parts, -1).reshape(*shp, self.m)

    @torch.no_grad()
    def fit(self, H: torch.Tensor, Y: torch.Tensor, seg_len: int = 256) -> "EmpiricalBayesCME":
        """Calibrate featurizer, empirical prior Sigma_0 and gamma (LOO-PRESS) on held-out calibration pairs."""
        gen = torch.Generator().manual_seed(self.seed)
        Hf, dev = H.reshape(-1, self.d_in).to(self.dtype), H.device
        N = Hf.shape[0]
        self.mu = Hf.mean(0)
        sub = (Hf - self.mu)[torch.randperm(N, generator=gen)[: min(N, 16384)].to(dev)].double()
        ev, Q = torch.linalg.eigh(sub.T @ sub / sub.shape[0])
        k = min(self.d_proj, self.d_in)
        ev_k = ev[-k:].clamp(min=0.0)
        # Shrinkage PCA whitening prevents tiny calibration eigenvalues from amplifying OOD noise
        self.P = (Q[:, -k:] / (ev_k + 0.05 * ev_k.mean().clamp(min=1e-12)).sqrt()).to(self.dtype)
        Z = self.sphere(Hf)
        m_rff_pairs = (3 * self.m) // 8  # 75% multi-scale Laplace+RBF RFF (uniform sphere coverage), 25% landmarks
        m_land = self.m - 2 * m_rff_pairs
        self.L_k = Z[torch.randperm(N, generator=gen)[:m_land].to(dev)].clone()
        if self.L_k.shape[0] < m_land:
            extra = F.normalize(torch.randn(m_land - self.L_k.shape[0], k, generator=gen), dim=-1).to(dev, self.dtype)
            self.L_k = torch.cat([self.L_k, extra], 0)
        dist = (2.0 - 2.0 * (Z[:2048] @ self.L_k.T)).clamp(min=0.0).sqrt()
        self.g_bw = float(1.5 / dist.median().clamp(min=1e-3))
        # Bochner frequencies: half RBF (Gaussian), half Laplace (multivariate Cauchy = N / |N0|), 2 scales
        g_gauss = torch.randn(k, m_rff_pairs, generator=gen, dtype=torch.float64)
        half = m_rff_pairs // 2
        if half > 0:
            cauchy_den = torch.randn(1, half, generator=gen, dtype=torch.float64).abs().clamp(min=0.25)
            g_gauss[:, :half] = g_gauss[:, :half] / cauchy_den
        scales = torch.tensor([1.5, 4.0], dtype=torch.float64)
        sc = scales[torch.arange(m_rff_pairs) % 2][None, :]
        self.W_rff = (g_gauss * sc).to(dev, self.dtype)
        Phi = self.phi(Hf)
        S0 = Phi.T @ Phi / N
        self.Sigma0 = 0.95 * S0 + 0.05 * S0.diagonal().mean() * torch.eye(self.m, dtype=self.dtype, device=dev)
        if self.gamma_arg is None:
            self.gamma = self._press_gamma(Phi, Y.reshape(N, -1).to(self.dtype), seg_len)
        self.revert()
        return self

    def _press_gamma(self, Phi: torch.Tensor, Y: torch.Tensor, seg_len: int) -> float:
        """Exact closed-form LOO-PRESS: e_i = (y_i - yhat_i) / (1 - h_ii) averaged over stream-sized segments."""
        L = max(8, min(seg_len, Phi.shape[0]))
        S = min(16, Phi.shape[0] // L)
        Ps, Ys = Phi[: S * L].reshape(S, L, self.m), Y[: S * L].reshape(S, L, -1)
        G, Rr = Ps.mT @ Ps, Ps.mT @ Ys
        best, self.press = (float("inf"), GAMMA_GRID[0]), {}
        for gv in GAMMA_GRID:
            Lc = safe_cholesky(gv * self.Sigma0 + G)
            yhat = Ps @ torch.cholesky_solve(Rr, Lc)
            h = (torch.linalg.solve_triangular(Lc, Ps.mT, upper=False) ** 2).sum(-2)
            press = float((((Ys - yhat) / (1.0 - h).clamp(min=1e-6)[..., None]) ** 2).mean())
            self.press[gv] = press
            best = min(best, (press, gv))
        return float(best[1])

    # ------------------------------------------------------------------ memory state
    def prior(self) -> torch.Tensor:
        return self.gamma * self.Sigma0

    def revert(self, snap: tuple[torch.Tensor, torch.Tensor] | None = None) -> None:
        """Restore an exact snapshot (or the empty memory): logits drift is exactly 0.0."""
        if snap is None:
            dev = self.Sigma0.device
            self.G = torch.zeros(self.m, self.m, dtype=self.dtype, device=dev)
            self.R = torch.zeros(self.m, self.d_val, dtype=self.dtype, device=dev)
        else:
            self.G, self.R = snap[0].clone(), snap[1].clone()

    def snapshot(self) -> tuple[torch.Tensor, torch.Tensor]:
        return self.G.clone(), self.R.clone()

    @torch.no_grad()
    def stats(self, H: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor | None = None):
        Phi, Yd = self.phi(H).reshape(-1, self.m), Y.reshape(-1, self.d_val).to(self.dtype)
        if mask is not None:
            w = mask.reshape(-1, 1).to(self.dtype)
            Phi, Yd = Phi * w, Yd * w
        return Phi.T @ Phi, Phi.T @ Yd

    def adapt(self, H: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        G, R = self.stats(H, Y, mask)
        self.G, self.R = self.G + G, self.R + R  # out-of-place: shallow copies stay independent

    def unlearn(self, H_forget: torch.Tensor, Y_forget: torch.Tensor, mask: torch.Tensor | None = None) -> None:
        """Certified exact unlearning: (G, R) <- (G - G_f, R - R_f) == retraining without the forget set."""
        G, R = self.stats(H_forget, Y_forget, mask)
        self.G, self.R = self.G - G, self.R - R

    def _factor(self) -> torch.Tensor:
        return safe_cholesky(self.prior() if self.static_ablation else self.prior() + self.G)

    @torch.no_grad()
    def predict(self, H: torch.Tensor) -> torch.Tensor:
        Phi = self.phi(H)
        return Phi @ torch.cholesky_solve(self.R, self._factor())

    @torch.no_grad()
    def leverage(self, H: torch.Tensor, prior_only: bool = False) -> torch.Tensor:
        """Exact hat-matrix epistemic leverage h(x*) = phi^T (gamma Sigma_0 + G)^{-1} phi."""
        Lc = safe_cholesky(self.prior()) if prior_only else self._factor()
        Phi = self.phi(H).reshape(-1, self.m)
        return (torch.linalg.solve_triangular(Lc, Phi.T, upper=False) ** 2).sum(0).reshape(H.shape[:-1])

    # ------------------------------------------------------------------ exact causal streaming
    @torch.no_grad()
    def causal_forward(self, Hq: torch.Tensor, Hk: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor | None = None,
                       use_state: bool = False, return_leverage: bool = False):
        """out_t = phi(q_t)^T (P + G_0 + sum_{s<t} w_s phi_s phi_s^T)^{-1} (R_0 + sum_{s<t} w_s phi_s y_s^T).

        Hq, Hk: [B, T, d]; Y: [B, T, r] with (Hk[s], Y[s]) = (h_s, residual of target x_{s+1}); mask: [B, T] in {0,1}.
        Vectorized chunked-Cholesky Woodbury: every leading principal block of chol(I + F_k^T F_k) is the Cholesky
        factor of the corresponding leading block, giving all T exact resolvents without a Python token loop.
        """
        B, T, _ = Hq.shape
        Pq = self.phi(Hq)
        Pk = Pq if Hk is Hq else self.phi(Hk)
        Yd = Y.to(self.dtype)
        if mask is not None:
            w = mask.to(self.dtype)[..., None]
            Pk, Yd = Pk * w, Yd * w
        dev, m, r = Pq.device, self.m, Yd.shape[-1]
        G = (self.G if use_state else torch.zeros_like(self.G)).expand(B, m, m)
        Rc = (self.R if use_state else torch.zeros_like(self.R)).expand(B, m, r)
        out = torch.empty(B, T, r, dtype=self.dtype, device=dev)
        lev = torch.empty(B, T, dtype=self.dtype, device=dev)
        L_static = safe_cholesky(self.prior()) if self.static_ablation else None
        for c0 in range(0, T, self.chunk):
            c1 = min(T, c0 + self.chunk)
            c = c1 - c0
            pk, pq, yb = Pk[:, c0:c1], Pq[:, c0:c1], Yd[:, c0:c1]
            L0 = L_static if self.static_ablation else safe_cholesky(self.prior() + G)
            Fm = torch.linalg.solve_triangular(L0, torch.cat([pk.mT, pq.mT, Rc], -1), upper=False)
            Fk, Fq, Fr = Fm[..., :c], Fm[..., c:2 * c], Fm[..., 2 * c:]
            base = Fq.mT @ Fr
            Sqk = Fq.mT @ Fk  # [B, c(t), c(s)]
            if self.static_ablation:  # linear-attention control: fixed metric, no live resolvent
                out[:, c0:c1] = base + torch.tril(Sqk, -1) @ yb
                lev[:, c0:c1] = (Fq * Fq).sum(-2)
            else:
                E0 = yb - Fk.mT @ Fr
                Lb = safe_cholesky(torch.eye(c, dtype=self.dtype, device=dev) + Fk.mT @ Fk)
                sol = torch.linalg.solve_triangular(Lb, torch.cat([E0, Sqk.mT], -1), upper=False)
                Z, Qp = sol[..., :r], sol[..., r:]  # Qp[s, t]
                out[:, c0:c1] = base + torch.tril(Qp.mT, -1) @ Z
                lev[:, c0:c1] = (Fq * Fq).sum(-2) - torch.triu(Qp, 1).pow(2).sum(-2)
            G = G + pk.mT @ pk
            Rc = Rc + pk.mT @ yb
        return (out, lev) if return_leverage else out
