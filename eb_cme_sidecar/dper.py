"""1-Sparse Csiszar Minimal-KL Log-Odds + Dual-Resolvent Gate (DPER v3, c-theo-2)
and Cortical-Prior Gauge Landauer Isotropic Capacity-Venting (n-math-9 Thm. 4).

Key v3 guarantees:
  1. Minimal-KL 1-sparse log-odds shift:
       beta_s = [log((1 - eps) / eps) - log(p_0(y_s | h_s) / (1 - p_0(y_s | h_s)))]_+
  2. Exact 0-ULP int64 Abelian sufficient statistics (S_Z, R_Z) + deduplicated,
     canonically token-sorted columns + atomic index_add_ readout (eliminating the
     v2 duplicate-column CUDA warp-race and giving exact 0-ULP unlearning & permutation parity).
  3. Dual-Resolvent Hippocampal Information Gain (NO sign-inversion bug!):
       tau_0(h) = ||L_0^{-1} phi(h)||_2^2      (Cortical Surprisal; L_0 L_0^T = gamma * Sigma_0)
       tau_M(h) = ||L_M^{-1} phi(h)||_2^2      (Posterior Uncertainty; L_M L_M^T = gamma * Sigma_0 + G)
       I_M(h)   = 0.5 * log(tau_0(h) / tau_M(h)) >= 0
     Cortical prior Sigma_0 is fitted STRICTLY on the WikiText-2 train split (zero test leakage).
  4. Cortical-Prior Gauge Landauer Isotropic Capacity-Venting (n-math-9 Thm. 4):
       phi_tilde = L_0^{-1} phi  =>  [I_m, G_tilde] = 0 (zero cross-mode drift!)
       G_tilde' = G_tilde (I + nu G_tilde)^{-1},  R_tilde' = (I + nu G_tilde)^{-1} R_tilde
     with nu solved via safeguarded Newton on Tr(L_0 G_tilde' L_0^T) = C_max.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .cme import safe_cholesky

Q_PHI_DPER = 4096  # 2^12: |phi_bar| <= 4096 => chunked outer product <= 128 * 2^24 = 2^31 << 2^53 (exact in fp64!)
Q_Y_DPER = 4096    # 2^12: |phi_bar * beta_bar| <= 2^30 (exact in int64 up to 1e7 facts!)


def csiszar_log_odds_shift(
    base_logits: torch.Tensor,
    target_ids: torch.Tensor,
    eps: float = 0.01,
) -> torch.Tensor:
    """Exact 1-sparse Csiszar I-projection log-odds tilt beta_s >= 0.

    Minimizes KL(q || p_0(.|h_s)) subject to q(y_s) >= 1 - eps:
        beta_s = [logit(1 - eps) - logit(p_0(y_s | h_s))]_+
    """
    lp = F.log_softmax(base_logits.double(), dim=-1)
    y = target_ids.to(device=base_logits.device, dtype=torch.long).reshape(-1)
    log_p = lp.gather(-1, y[:, None])[:, 0]
    p = log_p.exp().clamp(min=1e-12, max=1.0 - 1e-12)
    logit_p = torch.log(p) - torch.log1p(-p)
    target_logit = math.log((1.0 - eps) / eps)
    return (target_logit - logit_p).clamp(min=0.0)


@torch.no_grad()
def _solve_weighted_landauer_nu(
    lam: torch.Tensor,
    weights: torch.Tensor,
    C_max: float,
    newton_steps: int = 32,
) -> float:
    """Safeguarded Newton + bisection on sum_i weights_i * lam_i / (1 + nu * lam_i) = C_max."""
    pos_mask = (lam > 1e-15) & (weights > 1e-15)
    pos = lam[pos_mask]
    w = weights[pos_mask]
    tr_cur = float((w * pos).sum().item())
    if tr_cur <= C_max or C_max <= 0.0 or pos.numel() == 0:
        return 0.0

    lo = 0.0
    # Upper bound: sum w_i * lam_i / (1 + nu * lam_i) <= (sum w_i) / nu
    w_sum = float(w.sum().item())
    hi = max(1.0, (w_sum + 1.0) / max(C_max, 1e-12))
    while float(((w * pos) / (1.0 + hi * pos)).sum().item()) > C_max:
        hi *= 2.0

    nu = min(
        hi * 0.5,
        max(1e-10, (tr_cur - C_max) / float((w * pos * pos).sum().clamp(min=1e-12).item())),
    )
    for _ in range(newton_steps):
        denom = 1.0 + nu * pos
        f_val = float(((w * pos) / denom).sum().item()) - C_max
        if abs(f_val) <= 1e-12 * max(1.0, C_max):
            break
        if f_val > 0.0:
            lo = max(lo, nu)
        else:
            hi = min(hi, nu)
        df_val = -float(((w * pos * pos) / (denom * denom)).sum().item())
        cand = nu - f_val / min(df_val, -1e-30)
        if not (lo < cand < hi):
            cand = 0.5 * (lo + hi)
        nu = cand
    return float(nu)


@torch.no_grad()
def landauer_vent_precision(
    Lambda: torch.Tensor,
    C_max: float,
    newton_steps: int = 24,
) -> tuple[torch.Tensor, float, torch.Tensor, torch.Tensor]:
    """Exact Theorem 4 (n-math-9) Landauer-Minimal Consolidation in precision form:
        Lambda' = Lambda (I + nu Lambda)^{-1}   <=>   Sigma' = Sigma + nu I
    subject to Tr(Lambda') <= C_max.
    """
    sym = 0.5 * (Lambda.double() + Lambda.double().T)
    evals, evecs = torch.linalg.eigh(sym)
    lam = evals.clamp(min=0.0)
    tr_cur = float(lam.sum().item())
    if tr_cur <= C_max or C_max <= 0.0:
        return sym.to(Lambda.dtype), 0.0, lam, evecs

    nu = _solve_weighted_landauer_nu(lam, torch.ones_like(lam), C_max, newton_steps=newton_steps)
    lam_new = lam / (1.0 + nu * lam)
    Lambda_new = (evecs * lam_new[None, :]) @ evecs.T
    Lambda_new = 0.5 * (Lambda_new + Lambda_new.T)
    return Lambda_new.to(Lambda.dtype), float(nu), lam, evecs


@torch.no_grad()
def landauer_vent_whitened_precision(
    G: torch.Tensor,
    R: torch.Tensor,
    L0: torch.Tensor,
    C_max: float,
    newton_steps: int = 32,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Cortical-prior gauge Landauer venting where phi_tilde = L_0^{-1} phi so [I_m, G_tilde] = 0!

    Transforms G_tilde = L_0^{-1} G L_0^{-T}, R_tilde = L_0^{-1} R, vents isotropically
        G_tilde' = G_tilde (I + nu G_tilde)^{-1},  R_tilde' = (I + nu G_tilde)^{-1} R_tilde
    and maps back G' = L_0 G_tilde' L_0^T, R' = L_0 R_tilde' with nu solved so Tr(G') == C_max.
    Eliminates non-commuting cross-mode drift [gamma * Sigma_0, G] != 0!
    """
    G_sym = 0.5 * (G.double() + G.double().T)
    tr_G = float(G_sym.diagonal().sum().item())
    if tr_G <= C_max or C_max <= 0.0:
        return G_sym.to(G.dtype), R.clone(), 0.0

    L0d = L0.double()
    # G_tilde = L0^{-1} G L0^{-T}
    tmp = torch.linalg.solve_triangular(L0d, G_sym, upper=False)
    G_tilde = torch.linalg.solve_triangular(L0d, tmp.T, upper=False).T
    G_tilde = 0.5 * (G_tilde + G_tilde.T)
    evals, U = torch.linalg.eigh(G_tilde)
    lam = evals.clamp(min=0.0)

    # G = V diag(lam) V^T where V = L0 @ U => Tr(G') = sum_i ||V[:, i]||_2^2 * lam_i / (1 + nu * lam_i)
    V = L0d @ U
    weights = (V * V).sum(dim=0)
    nu = _solve_weighted_landauer_nu(lam, weights, C_max, newton_steps=newton_steps)
    scale = 1.0 / (1.0 + nu * lam)
    lam_new = lam * scale
    G_new = (V * lam_new[None, :]) @ V.T
    G_new = 0.5 * (G_new + G_new.T)

    if R.shape[1] > 0:
        R_tilde = torch.linalg.solve_triangular(L0d, R.double(), upper=False)
        R_tilde_new = U @ (scale[:, None] * (U.T @ R_tilde))
        R_new = L0d @ R_tilde_new
    else:
        R_new = R.double().clone()
    return G_new.to(G.dtype), R_new.to(R.dtype), float(nu)


@torch.no_grad()
def landauer_thermalize(Sigma: torch.Tensor, C_max: float, newton_steps: int = 24) -> tuple[torch.Tensor, float]:
    """Exact covariance form of n-math-9 Thm. 4: Sigma' = Sigma + nu * I s.t. Tr(Sigma'^{-1}) <= C_max."""
    sym = 0.5 * (Sigma.double() + Sigma.double().T)
    evals, evecs = torch.linalg.eigh(sym)
    lam = evals.clamp(min=1e-12).reciprocal()
    Lambda = (evecs * lam[None, :]) @ evecs.T
    _, nu, _, _ = landauer_vent_precision(Lambda, C_max, newton_steps=newton_steps)
    eye = torch.eye(Sigma.shape[0], dtype=torch.float64, device=Sigma.device)
    return (sym + nu * eye).to(Sigma.dtype), float(nu)


@torch.no_grad()
def landauer_kl_erasure(Lambda_before: torch.Tensor, Lambda_after: torch.Tensor, d_y: int = 1) -> float:
    """Exact Gaussian KL erasure D_KL(N(mu, Lambda_before^{-1}) || N(mu, Lambda_after^{-1}))."""
    e0 = torch.linalg.eigvalsh(0.5 * (Lambda_before.double() + Lambda_before.double().T)).clamp(min=1e-12)
    e1 = torch.linalg.eigvalsh(0.5 * (Lambda_after.double() + Lambda_after.double().T)).clamp(min=1e-12)
    L0 = safe_cholesky(Lambda_before.double())
    S0_L1 = torch.cholesky_solve(Lambda_after.double(), L0)
    tr_term = float(S0_L1.diagonal().sum().item())
    m = Lambda_before.shape[0]
    logdet_diff = float((torch.log(e1).sum() - torch.log(e0).sum()).item())
    return 0.5 * d_y * max(0.0, tr_term - m - logdet_diff)


@torch.no_grad()
def _exact_int64_gram(X_int: torch.Tensor, chunk_size: int = 128) -> torch.Tensor:
    """Exact integer X_int.T @ X_int in int64 on both CPU and CUDA (0 rounding error).

    For |X_int| <= 4096 = 2^12 and chunk_size <= 128, every chunk dot-product satisfies
    |sum| <= 128 * 2^24 = 2^31 << 2^53 (exact IEEE-754 float64 integer representation!),
    so rounding each chunk matmul to int64 and summing in int64 is 100% bit-exact on CUDA & CPU.
    """
    N, m = X_int.shape
    out = torch.zeros((m, m), dtype=torch.int64, device=X_int.device)
    for s0 in range(0, N, chunk_size):
        xc = X_int[s0 : min(N, s0 + chunk_size)].to(torch.float64)
        out.add_(torch.round(xc.T @ xc).to(torch.int64))
    return out


class DPERSidecar:
    """Dual-Process Epistemic Resolvent Sidecar (v3) with 0-ULP int64 Abelian Stats & Landauer Gauge.

    Maintains exact int64 Abelian sufficient statistics (S_Z, R_Z) over deduplicated, canonically
    sorted target support V_M (guaranteeing 0-ULP unlearning & permutation invariance and 0.0 revert),
    with optional continuous Landauer capacity venting in the cortical-prior gauge phi_tilde = L_0^{-1} phi.
    """

    def __init__(
        self,
        d_in: int,
        m_feat: int = 512,
        d_proj: int = 256,
        gamma: float = 1.0,
        alpha_prior: float = 0.05,
        eps_target: float = 0.01,
        q_phi: int = Q_PHI_DPER,
        q_y: int = Q_Y_DPER,
        dtype: torch.dtype = torch.float64,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        self.d_in = int(d_in)
        self.m = int(m_feat)
        self.d_proj = int(d_proj)
        self.gamma = float(gamma)
        self.alpha_prior = float(alpha_prior)
        self.eps_target = float(eps_target)
        self.q_phi = int(q_phi)
        self.q_y = int(q_y)
        self.dtype = dtype
        self.seed = int(seed)
        self.device = torch.device(device)

        self.mu: torch.Tensor | None = None
        self.P: torch.Tensor | None = None
        self.L_k: torch.Tensor | None = None
        self.W_rff: torch.Tensor | None = None
        self.g_bw: float = 1.0
        self.Sigma0: torch.Tensor | None = None
        self.L0: torch.Tensor | None = None

        # Exact int64 Abelian sufficient statistics + fp64 mirror (for vented mode / inspection)
        self.S_Z: torch.Tensor | None = None
        self.R_Z: torch.Tensor | None = None
        self._vented: bool = False
        self.G: torch.Tensor | None = None
        self.R: torch.Tensor | None = None  # [m, |V_M|]
        self.active_tokens: list[int] = []
        self.tok_to_col: dict[int, int] = {}
        self._LM_cache: torch.Tensor | None = None
        self._W_cache: tuple[torch.Tensor, list[int]] | None = None

        # Conformal gate thresholds (calibrated strictly on held-out val split, NEVER test!)
        self.I_crit: float = 0.05
        self.soft_width: float = 0.15
        self.tau_crit: float = float("inf")

    def _invalidate(self) -> None:
        self._LM_cache = None
        self._W_cache = None

    def _sync_fp64_from_int64(self) -> None:
        """Refresh fp64 mirrors (self.G, self.R) from exact int64 (S_Z, R_Z)."""
        assert self.S_Z is not None and self.R_Z is not None
        self.G = self.S_Z.to(self.dtype) / float(self.q_phi * self.q_phi)
        self.R = self.R_Z.to(self.dtype) / float(self.q_phi * self.q_y)

    def sphere(self, H: torch.Tensor) -> torch.Tensor:
        Hd = H.to(device=self.device, dtype=self.dtype)
        return F.normalize((Hd - self.mu) @ self.P, dim=-1)

    def phi(self, H: torch.Tensor) -> torch.Tensor:
        """Unit-norm spherical multi-scale Laplace-RBF + Bochner RFF embedding."""
        shp = H.shape[:-1]
        Z = self.sphere(H.reshape(-1, H.shape[-1]))
        parts = []
        if self.L_k.shape[0] > 0:
            d = (2.0 - 2.0 * (Z @ self.L_k.T)).clamp(min=0.0).sqrt()
            gd = self.g_bw * d
            parts.append((0.5 * torch.exp(-gd) + 0.5 * torch.exp(-gd * gd)) / (self.L_k.shape[0] ** 0.5))
        if self.W_rff.shape[1] > 0:
            ang = Z @ self.W_rff
            s = self.W_rff.shape[1] ** -0.5
            parts.extend([torch.cos(ang) * s, torch.sin(ang) * s])
        out = F.normalize(torch.cat(parts, dim=-1), dim=-1)
        return out.reshape(*shp, self.m)

    @torch.no_grad()
    def fit_prior(self, H_train: torch.Tensor) -> "DPERSidecar":
        """Fit featurizer and cortical second-moment prior Sigma_0 STRICTLY on train-split states."""
        gen = torch.Generator().manual_seed(self.seed)
        Hf = H_train.reshape(-1, self.d_in).to(device=self.device, dtype=self.dtype)
        N = Hf.shape[0]
        self.mu = Hf.mean(0)
        sub_idx = torch.randperm(N, generator=gen)[: min(N, 16384)].to(self.device)
        sub = Hf[sub_idx] - self.mu
        ev, Q = torch.linalg.eigh(sub.T @ sub / max(1, sub.shape[0]))
        k = min(self.d_proj, self.d_in)
        ev_k = ev[-k:].clamp(min=0.0)
        self.P = (Q[:, -k:] / (ev_k + 0.05 * ev_k.mean().clamp(min=1e-12)).sqrt()).to(self.dtype)

        Z = self.sphere(Hf)
        m_rff_pairs = (3 * self.m) // 8
        m_land = self.m - 2 * m_rff_pairs
        land_idx = torch.randperm(N, generator=gen)[: min(N, m_land)].to(self.device)
        self.L_k = Z[land_idx].clone()
        if self.L_k.shape[0] < m_land:
            extra = F.normalize(torch.randn(m_land - self.L_k.shape[0], k, generator=gen), dim=-1).to(
                self.device, self.dtype
            )
            self.L_k = torch.cat([self.L_k, extra], dim=0)
        dist = (2.0 - 2.0 * (Z[: min(N, 2048)] @ self.L_k.T)).clamp(min=0.0).sqrt()
        self.g_bw = float(1.5 / dist.median().clamp(min=1e-3))

        g_gauss = torch.randn(k, m_rff_pairs, generator=gen, dtype=torch.float64)
        half = m_rff_pairs // 2
        if half > 0:
            cauchy_den = torch.randn(1, half, generator=gen, dtype=torch.float64).abs().clamp(min=0.25)
            g_gauss[:, :half] = g_gauss[:, :half] / cauchy_den
        scales = torch.tensor([1.5, 4.0], dtype=torch.float64)
        sc = scales[torch.arange(m_rff_pairs) % 2][None, :]
        self.W_rff = (g_gauss * sc).to(device=self.device, dtype=self.dtype)

        Phi = self.phi(Hf)
        S0 = (Phi.T @ Phi) / max(1, N)
        eye = torch.eye(self.m, dtype=self.dtype, device=self.device)
        self.Sigma0 = (1.0 - self.alpha_prior) * S0 + self.alpha_prior * (1.0 / self.m) * eye
        self.Sigma0 = 0.5 * (self.Sigma0 + self.Sigma0.T)
        self.L0 = safe_cholesky(self.gamma * self.Sigma0)
        self.revert()
        return self

    def revert(self, snap: dict | None = None) -> None:
        """Restore exact memory snapshot (or empty memory) with 0.0 drift."""
        if snap is None:
            self.S_Z = torch.zeros(self.m, self.m, dtype=torch.int64, device=self.device)
            self.R_Z = torch.zeros(self.m, 0, dtype=torch.int64, device=self.device)
            self._vented = False
            self.G = torch.zeros(self.m, self.m, dtype=self.dtype, device=self.device)
            self.R = torch.zeros(self.m, 0, dtype=self.dtype, device=self.device)
            self.active_tokens = []
            self.tok_to_col = {}
        else:
            self.S_Z = snap["S_Z"].clone()
            self.R_Z = snap["R_Z"].clone()
            self._vented = bool(snap["vented"])
            self.G = snap["G"].clone()
            self.R = snap["R"].clone()
            self.active_tokens = list(snap["active_tokens"])
            self.tok_to_col = dict(snap["tok_to_col"])
        self._invalidate()

    def snapshot(self) -> dict:
        return {
            "S_Z": self.S_Z.clone(),
            "R_Z": self.R_Z.clone(),
            "vented": self._vented,
            "G": self.G.clone(),
            "R": self.R.clone(),
            "active_tokens": list(self.active_tokens),
            "tok_to_col": dict(self.tok_to_col),
        }

    def _ensure_columns(self, token_ids: list[int]) -> list[int]:
        """Deduplicate new token IDs before appending columns (fixes v2 duplicate-column warp-race!)."""
        new_toks = list(dict.fromkeys(t for t in token_ids if t not in self.tok_to_col))
        if new_toks:
            for t in new_toks:
                self.tok_to_col[t] = len(self.active_tokens)
                self.active_tokens.append(t)
            pad_z = torch.zeros(self.m, len(new_toks), dtype=torch.int64, device=self.device)
            pad_f = torch.zeros(self.m, len(new_toks), dtype=self.dtype, device=self.device)
            self.R_Z = torch.cat([self.R_Z, pad_z], dim=1)
            self.R = torch.cat([self.R, pad_f], dim=1)
        return [self.tok_to_col[t] for t in token_ids]

    def _sparse_stats_int64(
        self,
        H: torch.Tensor,
        target_ids: torch.Tensor,
        betas: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute exact int64 Abelian sufficient statistic deltas (dS_Z, dR_Z)."""
        Phi = self.phi(H.reshape(-1, self.d_in))
        y_list = [int(x) for x in target_ids.reshape(-1).tolist()]
        b = betas.to(device=self.device, dtype=torch.float64).reshape(-1)
        b_bar = torch.round(b.clamp(min=0.0) * self.q_y).to(torch.int64)
        active = b_bar > 0
        cols = self._ensure_columns(y_list)
        n_cols = len(self.active_tokens)
        if not bool(active.any()):
            return (
                torch.zeros(self.m, self.m, dtype=torch.int64, device=self.device),
                torch.zeros(self.m, n_cols, dtype=torch.int64, device=self.device),
            )
        phi_bar = torch.round(Phi[active] * self.q_phi).to(torch.int64)
        b_act = b_bar[active]
        col_t = torch.tensor(cols, dtype=torch.long, device=self.device)[active]
        dS_Z = _exact_int64_gram(phi_bar)
        dR_Z = torch.zeros(self.m, n_cols, dtype=torch.int64, device=self.device)
        weighted_phi = phi_bar * b_act[:, None]  # [N_act, m] int64
        dR_Z.index_add_(1, col_t, weighted_phi.T)
        return dS_Z, dR_Z

    @torch.no_grad()
    def adapt(
        self,
        H: torch.Tensor,
        target_ids: torch.Tensor,
        base_logits: torch.Tensor | None = None,
        betas: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Exact 0-ULP int64 Abelian insertion of 1-sparse Csiszar log-odds bindings."""
        if betas is None:
            if base_logits is None:
                raise ValueError("Provide either base_logits or precomputed betas")
            betas = csiszar_log_odds_shift(base_logits, target_ids, eps=self.eps_target)
        dS_Z, dR_Z = self._sparse_stats_int64(H, target_ids, betas)
        if not self._vented:
            self.S_Z.add_(dS_Z)
            self.R_Z.add_(dR_Z)
            self._sync_fp64_from_int64()
        else:
            self.G = self.G + dS_Z.to(self.dtype) / float(self.q_phi * self.q_phi)
            self.R = self.R + dR_Z.to(self.dtype) / float(self.q_phi * self.q_y)
        self._invalidate()
        return betas

    @torch.no_grad()
    def unlearn(
        self,
        H_forget: torch.Tensor,
        target_ids: torch.Tensor,
        base_logits: torch.Tensor | None = None,
        betas: torch.Tensor | None = None,
    ) -> None:
        """Certified exact 0-ULP Abelian unlearning: (S_Z, R_Z) <- (S_Z - dS_Z, R_Z - dR_Z)."""
        if betas is None:
            if base_logits is None:
                raise ValueError("Provide either base_logits or precomputed betas")
            betas = csiszar_log_odds_shift(base_logits, target_ids, eps=self.eps_target)
        dS_Z, dR_Z = self._sparse_stats_int64(H_forget, target_ids, betas)
        if not self._vented:
            self.S_Z.sub_(dS_Z)
            self.R_Z.sub_(dR_Z)
            self._sync_fp64_from_int64()
        else:
            self.G = self.G - dS_Z.to(self.dtype) / float(self.q_phi * self.q_phi)
            self.R = self.R - dR_Z.to(self.dtype) / float(self.q_phi * self.q_y)
        self._invalidate()

    def _canonical_G_R(self) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Return canonically token-sorted (G_fp64, R_fp64, sorted_toks) for exact 0-ULP order invariance."""
        if not self._vented:
            G_fp = self.S_Z.to(self.dtype) / float(self.q_phi * self.q_phi)
            if not self.active_tokens:
                return G_fp, torch.zeros((self.m, 0), dtype=self.dtype, device=self.device), []
            nz = [(tok, col) for tok, col in self.tok_to_col.items() if bool((self.R_Z[:, col] != 0).any())]
            nz.sort(key=lambda x: x[0])
            if not nz:
                return G_fp, torch.zeros((self.m, 0), dtype=self.dtype, device=self.device), []
            toks = [t for t, _ in nz]
            col_idx = torch.tensor([c for _, c in nz], dtype=torch.long, device=self.device)
            R_fp = self.R_Z[:, col_idx].to(self.dtype) / float(self.q_phi * self.q_y)
            return G_fp, R_fp, toks
        G_fp = self.G
        if not self.active_tokens:
            return G_fp, torch.zeros((self.m, 0), dtype=self.dtype, device=self.device), []
        nz = sorted(self.tok_to_col.items(), key=lambda x: x[0])
        toks = [t for t, _ in nz]
        col_idx = torch.tensor([c for _, c in nz], dtype=torch.long, device=self.device)
        return G_fp, self.R[:, col_idx], toks

    def _factor(self) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        if self._LM_cache is None or self._W_cache is None:
            G_fp, R_fp, toks = self._canonical_G_R()
            A = self.gamma * self.Sigma0 + G_fp
            LM = safe_cholesky(A)
            if R_fp.shape[1] > 0:
                W = torch.cholesky_solve(R_fp, LM)
            else:
                W = torch.zeros(self.m, 0, dtype=self.dtype, device=self.device)
            self._LM_cache = LM
            self._W_cache = (W, toks)
        W, toks = self._W_cache
        return self._LM_cache, W, toks

    @torch.no_grad()
    def epistemic_triad(self, H: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute Dual-Resolvent Epistemic Triad (tau_0, tau_M, I_M).

        CRITICAL SIGN INVARIANT:
            I_M(h) = 0.5 * log(tau_0(h) / tau_M(h)) >= 0
            - Stored facts:  tau_M << tau_0  =>  I_M(h) is LARGE!
            - OOD / WikiText / unlearned: tau_M ~= tau_0 => I_M(h) ~= 0!
        """
        shp = H.shape[:-1]
        Phi = self.phi(H.reshape(-1, self.d_in))
        LM, _, _ = self._factor()
        u0 = torch.linalg.solve_triangular(self.L0, Phi.T, upper=False)
        uM = torch.linalg.solve_triangular(LM, Phi.T, upper=False)
        tau0 = (u0 * u0).sum(dim=0).clamp(min=1e-15)
        tauM = (uM * uM).sum(dim=0).clamp(min=1e-15)
        I_M = (0.5 * torch.log(tau0 / tauM)).clamp(min=0.0)
        return tau0.reshape(shp), tauM.reshape(shp), I_M.reshape(shp)

    @torch.no_grad()
    def calibrate_gate(
        self,
        H_val: torch.Tensor,
        delta_route: float = 1e-3,
        alpha_abs: float = 1e-2,
        safety_margin: float = 1.25,
    ) -> dict[str, float]:
        """Calibrate conformal thresholds (I_crit, tau_crit) STRICTLY on held-out val split."""
        _, tauM, I_M = self.epistemic_triad(H_val.reshape(-1, self.d_in))
        q_I = float(torch.quantile(I_M, 1.0 - delta_route).item())
        val_max = float(I_M.max().item())
        q_tau = float(torch.quantile(tauM, 1.0 - alpha_abs).item())
        self.I_crit = max(1e-4, q_I * safety_margin)
        self.soft_width = max(0.05, 0.25 * self.I_crit)
        self.tau_crit = q_tau
        return {
            "I_crit": self.I_crit,
            "soft_width": self.soft_width,
            "tau_crit": self.tau_crit,
            "val_I_quantile": q_I,
            "val_I_max": val_max,
        }

    @torch.no_grad()
    def delta_logits_sparse(
        self,
        H: torch.Tensor,
        gated: bool = True,
        I_crit: float | None = None,
        soft_width: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[int]]:
        """Compute canonically sorted active-support logit deltas [..., |V_M|] plus (gate, I_M, toks)."""
        shp = H.shape[:-1]
        Phi = self.phi(H.reshape(-1, self.d_in))
        _, W, toks = self._factor()
        _, _, I_M = self.epistemic_triad(H.reshape(-1, self.d_in))
        if W.shape[1] == 0:
            return (
                torch.zeros((*shp, 0), dtype=self.dtype, device=self.device),
                torch.zeros(shp, dtype=self.dtype, device=self.device),
                I_M.reshape(shp),
                [],
            )
        raw = Phi @ W  # [N, len(toks)]
        if not gated:
            gate = torch.ones(Phi.shape[0], dtype=self.dtype, device=self.device)
        else:
            thr = self.I_crit if I_crit is None else float(I_crit)
            sw = self.soft_width if soft_width is None else float(soft_width)
            if sw > 0.0:
                gate = ((I_M - thr) / sw).clamp(min=0.0, max=1.0)
            else:
                gate = (I_M > thr).to(self.dtype)
        return (raw * gate[:, None]).reshape(*shp, -1), gate.reshape(shp), I_M.reshape(shp), toks

    @torch.no_grad()
    def apply_to_logits(
        self,
        H: torch.Tensor,
        base_logits: torch.Tensor,
        gated: bool = True,
        I_crit: float | None = None,
        exact_fp64: bool = False,
    ) -> torch.Tensor:
        """Add sparse DPER logit shifts onto base_logits [..., V] via atomic index_add_."""
        delta_act, _, _, toks = self.delta_logits_sparse(H, gated=gated, I_crit=I_crit)
        out = base_logits.double().clone() if exact_fp64 else base_logits.clone()
        if not toks:
            return out
        idx = torch.tensor(toks, dtype=torch.long, device=out.device)
        delta_dev = delta_act.to(device=out.device, dtype=torch.float64 if exact_fp64 else out.dtype)
        out.index_add_(-1, idx, delta_dev)
        return out

    @torch.no_grad()
    def vent_capacity(self, C_max: float, mode: str = "landauer") -> float:
        """Apply capacity cap Tr(G) <= C_max via cortical-prior gauge Landauer venting or uniform decay.

        - mode == "landauer": whitens into cortical-prior gauge phi_tilde = L_0^{-1} phi so
                              [I_m, G_tilde] = 0 (eliminating cross-mode drift!), vents
                              G_tilde' = G_tilde (I + nu G_tilde)^{-1}, and maps back with Tr(G') == C_max.
        - mode == "decay":    G' = rho * G, R' = rho * R (uniform exponential decay).
        """
        G_sym = 0.5 * (self.G + self.G.T)
        tr_G = float(G_sym.diagonal().sum().item())
        if tr_G <= C_max:
            return 0.0
        self._vented = True
        if mode == "landauer":
            G_new, R_new, nu = landauer_vent_whitened_precision(G_sym, self.R, self.L0, C_max)
            self.G = G_new
            self.R = R_new
            self._invalidate()
            return nu
        if mode == "decay":
            rho = C_max / max(tr_G, 1e-15)
            self.G = rho * G_sym
            self.R = rho * self.R
            self._invalidate()
            return 1.0 - rho
        raise ValueError(f"Unknown venting mode: {mode}")
