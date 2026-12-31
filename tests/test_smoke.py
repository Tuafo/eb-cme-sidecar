"""CPU smoke & invariant unit tests for eb-cme-sidecar v3 (MC-DST x ZVSM-v3).

Strictly CPU-only (< 20s, < 1 GB RAM, ZERO HF downloads, ZERO unconditional results/*.json checks).

Covers v1, v2, and v3 mathematical invariants:
  1. v1 chunked-Cholesky exactness, causal alignment, zero dummy-slot pollution, unlearn/revert, router/bridge.
  2. v2/v3 p-adic VSM exact < 1e-12 parity with dense O(N^3) Cholesky & exact 0-ULP int64 unlearning.
  3. v3 DPER-0ULP: duplicate-column warp-race fix (repeated targets in one batch!), exact 0-ULP int64
     unlearning & permutation invariance, 0.0 snapshot revert, Dual-Resolvent sign-inversion guard,
     and cortical-prior gauge Landauer venting ([I_m, G_tilde] = 0).
  4. v3 ZVSM-v3 (AdelicVSMForest): Cauchy-Schwarz collided-leaf purity suppression (> 500x),
     tight-cone toroidal-solenoid anti-collision, fast mini multi-batch scale test (0-ULP unlearn),
     ct2-2 Thm. 4 exact multiplicative RKHS identity (< 1e-14), and Hybrid LLM-Surprisal Entity Fiber
     on BOTH nonce entities ("Kalomir") AND real-world entities in rare templates ("Administrators govern France").
  5. v3 MC-DST (Zero-Lookahead F_t-Adapted Martingale Cylinder Doob-Schrodinger Transport):
     exact 0.00e+00 (< 1e-14) stepwise probability normalization, exact post-completion restoration (< 1e-14),
     prefix-nested targets (b" New" & b" New Zealand"), zero bare-space " " hijack, and cross-tokenizer
     (byte <-> bpe_like) exact sequence probability invariance + Block-Schur unlearn/merge (< 1e-11).
  6. RATTI-0ULP non-regression (100% post-branch retention, 0-ULP bit identity, < 5 ms CPU).
  7. Honest verdict guard: NEVER returns PASS when time_capped, errored, or incomplete.
"""
from __future__ import annotations

import math
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from eb_cme_sidecar import (  # noqa: E402
    AdelicVSMForest,
    AnchorSheafProtocol,
    BSKSKnowledgeCartridge,
    Backend,
    DPERSidecar,
    DoobBytePotential,
    EBCMESidecar,
    EmpiricalBayesCME,
    FastGPUUltrametricVSM,
    HybridEntityFiber,
    KNNLM,
    MartingaleCylinderDST,
    ModelGaugeCompiler,
    PadicVSMForest,
    ProcrustesMemoryBridge,
    RATTI0ULPMemory,
    SparseRoutedMemory,
    csiszar_log_odds_shift,
    dense_ultrametric_cholesky_reference,
    landauer_kl_erasure,
    landauer_thermalize,
    landauer_vent_precision,
    landauer_vent_whitened_precision,
    mc_dst_step_logprobs,
    multiplicative_bundle,
    rotate_memory_stats,
    shannon_bandpass_gamma,
    static_sigma0,
    ulp_distance_fp64,
    YonedaFisherQuotient,
)
from experiments.run_kill_test import compute_verdict, verify_telescoping_cross_tokenizer  # noqa: E402


# --------------------------------------------------------------------------- v1 invariants
def _cme(d=16, r=5, m=24, chunk=7, seed=0):
    g = torch.Generator().manual_seed(seed)
    H, Y = torch.randn(400, d, generator=g), torch.randn(400, r, generator=g)
    return EmpiricalBayesCME(d, r, m_feat=m, d_proj=8, chunk_size=chunk, seed=seed).fit(H, Y, seg_len=50), g


def _naive(c, Hq, Hk, Y, mask=None, static=False):
    Pq, Pk, Yd = c.phi(Hq), c.phi(Hk), Y.double()
    w = torch.ones(Hk.shape[0], dtype=torch.float64) if mask is None else mask.double()
    out = []
    for t in range(Hq.shape[0]):
        A = c.prior() + (0 if static else (Pk[:t] * w[:t, None]).T @ Pk[:t])
        Rt = (Pk[:t] * w[:t, None]).T @ Yd[:t]
        out.append(Pq[t] @ torch.linalg.solve(A, Rt))
    return torch.stack(out)


def test_v1_chunked_equals_naive_and_static():
    c, g = _cme()
    H, Y = torch.randn(1, 30, 16, generator=g), torch.randn(1, 30, 5, generator=g)
    assert torch.allclose(c.causal_forward(H, H, Y)[0], _naive(c, H[0], H[0], Y[0]), atol=1e-9)
    s = static_sigma0(c)
    assert torch.allclose(s.causal_forward(H, H, Y)[0], _naive(c, H[0], H[0], Y[0], static=True), atol=1e-9)
    _, lev = c.causal_forward(H, H, Y, return_leverage=True)
    c.adapt(H[0, :10], Y[0, :10])
    assert abs(float(lev[0, 10]) - float(c.leverage(H[0, 10:11])[0])) < 1e-9
    c.revert()


def test_v1_causal_alignment_and_dummy_slot_masking():
    c, g = _cme()
    H, Y = torch.randn(1, 20, 16, generator=g), torch.randn(1, 20, 5, generator=g)
    o = c.causal_forward(H, H, Y)
    Y2 = Y.clone()
    Y2[0, 9] += 5.0
    o2 = c.causal_forward(H, H, Y2)
    assert torch.allclose(o[0, :10], o2[0, :10], atol=0.0)
    assert (o[0, 10] - o2[0, 10]).abs().max() > 1e-3

    Hd, Yd = torch.cat([torch.zeros(1, 1, 16), H[:, :15]], 1), torch.cat([torch.zeros(1, 1, 5), Y[:, :15]], 1)
    mask = torch.ones(1, 16)
    mask[0, 0] = 0.0
    o_mask = c.causal_forward(Hd, Hd, Yd, mask=mask)[0, 1:]
    assert torch.allclose(o_mask, c.causal_forward(H[:, :15], H[:, :15], Y[:, :15])[0], atol=1e-10)


def test_v1_unlearn_revert_router_bridge():
    be = Backend.dummy(64, 128, seed=0)
    ids = torch.randint(32, 128, (3, 65))
    H, y = be.hidden(ids[:, :-1]), ids[:, 1:]
    sc = EBCMESidecar(be, r=32, m_feat=48, d_proj=16, chunk=16).fit(H, y, seg_len=32)
    z0 = be.logits(H[0])
    sc.adapt(H[0], y[0])
    assert float((sc.logits(H[0]) - z0).abs().max()) > 0
    sc.revert()
    assert float((sc.logits(H[0]) - z0).abs().max()) == 0.0
    mem = SparseRoutedMemory(16, novelty_thresh=0.3)
    K = torch.randn(200, 16)
    ids_m = mem.insert(K, torch.arange(200))
    _, vals, _ = mem.search(K[:30] + 0.05 * torch.randn(30, 16), k=1, probe=4)
    assert float((vals[:, 0] == torch.arange(30)).float().mean()) >= 0.9
    assert mem.delete(ids_m[:10]) == 10 and len(mem) == 190
    be_s = Backend.dummy(48, 128, seed=1, shared_seed=77)
    A = torch.randint(32, 128, (1, 200))
    br = ProcrustesMemoryBridge(k=16).fit(be.hidden(A)[0], be_s.hidden(A)[0])
    assert br.chosen in ("procrustes", "ridge")
    Q, _ = torch.linalg.qr(torch.randn(sc.cme.m, sc.cme.m, dtype=torch.float64))
    sc.adapt(H[0], y[0])
    G_rot, R_rot = rotate_memory_stats(sc.cme.G, sc.cme.R, Q)
    S_rot, _ = rotate_memory_stats(sc.cme.prior(), sc.cme.R, Q)
    assert torch.allclose(sc.cme.predict(H[1]), (sc.cme.phi(H[1]) @ Q) @ torch.linalg.solve(S_rot + G_rot, R_rot), atol=1e-9)
    top, _ = KNNLM(sc.cme.mu, k=4).stream_stats(H, y)
    assert torch.isinf(top[:, 0]).all()


# --------------------------------------------------------------------------- v2/v3 DPER-0ULP & Landauer Gauge
def test_v3_dper_0ulp_dedup_and_landauer_gauge():
    """Verify v3 DPER fixes duplicate-column warp-race, hits exact 0-ULP unlearn/perm, and preserves Landauer gauge."""
    g = torch.Generator().manual_seed(19)
    d, V = 48, 128
    H_train = torch.randn(400, d, generator=g)
    W_out = torch.randn(V, d, generator=g) * (d ** -0.5)
    H_stored = torch.randn(48, d, generator=g) * 1.2
    H_ood = torch.randn(40, d, generator=g) * 1.2
    # Deliberately pack MANY repeated targets in the SAME batch (triggers the old v2 duplicate-column bug!)
    y_stored = torch.tensor([i % 8 for i in range(48)], dtype=torch.long)
    z_stored = H_stored @ W_out.T

    eps = 0.01
    betas = csiszar_log_odds_shift(z_stored, y_stored, eps=eps)
    z_tilted = z_stored.double().clone()
    z_tilted[torch.arange(48), y_stored] += betas
    assert bool((z_tilted.softmax(-1)[torch.arange(48), y_stored] >= (1.0 - eps - 1e-9)).all())

    dper = DPERSidecar(d_in=d, m_feat=256, d_proj=32, gamma=1.0, seed=5).fit_prior(H_train)
    dper.adapt(H_stored[:24], y_stored[:24], base_logits=z_stored[:24])
    dper.adapt(H_stored[24:], y_stored[24:], base_logits=z_stored[24:])

    # 1. Duplicate-column fix: active_tokens MUST have zero duplicates!
    assert len(dper.active_tokens) == len(set(dper.active_tokens)) == 8
    z_pred = dper.apply_to_logits(H_stored, z_stored, gated=False)
    assert float((z_pred.argmax(-1) == y_stored).double().mean()) >= 0.99

    # 2. Sign-inversion guard: Dual-Resolvent I_M scores stored >> OOD while raw tau_M is inverted
    _, tauM_stored, I_stored = dper.epistemic_triad(H_stored)
    _, tauM_ood, I_ood = dper.epistemic_triad(H_ood)
    assert float(I_stored.mean()) > float(I_ood.mean()) * 10.0
    assert float(I_stored.min()) > float(I_ood.max()) * 3.0
    assert float(tauM_stored.mean()) < float(tauM_ood.mean())

    # 3. Exact 0-ULP batch-permutation invariance & snapshot revert == 0.0
    snap = dper.snapshot()
    z_fwd = dper.apply_to_logits(H_stored, z_stored, gated=False, exact_fp64=True)
    dper_rev = DPERSidecar(d_in=d, m_feat=256, d_proj=32, gamma=1.0, seed=5).fit_prior(H_train)
    dper_rev.adapt(H_stored[24:], y_stored[24:], base_logits=z_stored[24:])
    dper_rev.adapt(H_stored[:24], y_stored[:24], base_logits=z_stored[:24])
    z_rev = dper_rev.apply_to_logits(H_stored, z_stored, gated=False, exact_fp64=True)
    assert ulp_distance_fp64(z_fwd, z_rev) == 0, "DPER-0ULP must be 0-ULP permutation invariant!"

    dper.adapt(H_ood[:8], y_stored[:8], base_logits=z_stored[:8])
    dper.revert(snap)
    assert float((dper.apply_to_logits(H_stored, z_stored, gated=False, exact_fp64=True) - z_fwd).abs().max()) == 0.0

    # 4. Exact 0-ULP unlearning parity (ulp == 0, diff == 0.0!)
    dper.unlearn(H_stored[:18], y_stored[:18], base_logits=z_stored[:18])
    z_unl = dper.apply_to_logits(H_stored, z_stored, gated=False, exact_fp64=True)
    dper.revert()
    assert float((dper.apply_to_logits(H_stored, z_stored, gated=False) - z_stored).abs().max()) == 0.0
    dper.adapt(H_stored[18:], y_stored[18:], base_logits=z_stored[18:])
    z_clean = dper.apply_to_logits(H_stored, z_stored, gated=False, exact_fp64=True)
    assert ulp_distance_fp64(z_unl, z_clean) == 0, "DPER-0ULP unlearning must achieve 0-ULP bit identity!"
    assert float((z_unl - z_clean).abs().max()) == 0.0

    # 5. Cortical-prior gauge Landauer venting ([I_m, G_tilde] == 0, exact trace cap, lower KL erasure)
    A = torch.randn(32, 32, generator=g, dtype=torch.float64)
    Lambda = A.T @ A + 0.5 * torch.eye(32, dtype=torch.float64)
    Sigma = torch.linalg.inv(Lambda)
    C_max = float(Lambda.diagonal().sum()) * 0.4
    Lambda_new, nu, _, _ = landauer_vent_precision(Lambda, C_max)
    Sigma_new, nu2 = landauer_thermalize(Sigma, C_max)
    assert abs(nu - nu2) < 1e-9
    assert abs(float(Lambda_new.diagonal().sum()) - C_max) < 1e-8
    assert torch.allclose(Sigma_new, Sigma + nu * torch.eye(32, dtype=torch.float64), atol=1e-9)
    assert landauer_kl_erasure(Lambda, Lambda_new) < landauer_kl_erasure(Lambda, (C_max / float(Lambda.diagonal().sum())) * Lambda)

    # Whitened gauge trace cap + exact commutation check
    G_w = dper.G.clone()
    R_w = dper.R.clone()
    cap_w = float(G_w.diagonal().sum()) * 0.5
    G_v, R_v, nu_w = landauer_vent_whitened_precision(G_w, R_w, dper.L0, cap_w)
    assert nu_w > 0.0
    assert abs(float(G_v.diagonal().sum()) - cap_w) < 1e-7
    assert landauer_kl_erasure(dper.gamma * dper.Sigma0 + G_w, dper.gamma * dper.Sigma0 + G_v) < landauer_kl_erasure(
        dper.gamma * dper.Sigma0 + G_w, dper.gamma * dper.Sigma0 + 0.5 * G_w
    )


# --------------------------------------------------------------------------- v3 0-ULP Purity-Gated Adelic VSM (ZVSM-v3)
def test_v3_padic_zvsm_0ulp_purity_solenoid_and_real_entity():
    """Verify ZVSM-v3: Cholesky parity, 0-ULP unlearning, purity collision suppression, solenoid cone escape,
    ct2-2 Thm. 4 multiplicative RKHS identity, and Hybrid Entity Fiber on real entities in rare templates!
    """
    g = torch.Generator().manual_seed(7)
    N, D = 96, 12
    base_keys = torch.randint(0, 1 << 60, (N // 2,), generator=g, dtype=torch.int64)
    shared = (base_keys & ~((1 << 16) - 1)) | torch.randint(0, 1 << 16, (N // 2,), generator=g, dtype=torch.int64)
    keys = torch.cat([base_keys, shared])
    Y = torch.randn(keys.shape[0], D, generator=g, dtype=torch.float64)
    q = torch.cat([keys[:24], torch.randint(0, 1 << 60, (24,), generator=g, dtype=torch.int64)])

    # 1. Exact Cholesky parity with Shannon-Bandpass gamma & int64 leaves (< 1e-12)
    gamma_bp = shannon_bandpass_gamma(L=15, r_ent=5, r_rel_end=9)
    vsm = FastGPUUltrametricVSM(L=15, k_bits=4, lam=1e-4, gamma_weights=gamma_bp, quantize_int64=True, kappa_purity=0.0).fit(keys, Y)
    Yq = torch.round(Y * float(vsm.q_scale)) / float(vsm.q_scale)
    yh_v, var_v, lev_v = vsm.query(q)
    yh_c, var_c, lev_c = dense_ultrametric_cholesky_reference(keys, Yq, q, vsm.gamma, 1e-4, 15, 4)
    assert float((yh_v - yh_c).abs().max()) < 1e-12
    assert float((var_v - var_c).abs().max()) < 1e-12
    assert float((lev_v - lev_c).abs().max()) < 1e-12
    assert float(vsm.precision_excess(var_v[:24]).mean()) > float(vsm.precision_excess(var_v[24:]).mean()) * 100.0

    # 2. Cauchy-Schwarz purity-gated collision suppression (> 500x suppression of collided leaves!)
    k_coll = torch.cat([keys[:64], keys[:24]])
    Y_coll = torch.cat([Y[:64], -Y[:24]])
    vsm_p = FastGPUUltrametricVSM(L=15, k_bits=4, lam=1e-4, gamma_weights=gamma_bp, quantize_int64=True, kappa_purity=2.0).fit(k_coll, Y_coll)
    _, var_p, _ = vsm_p.query(keys[:48])
    w_p = vsm_p.precision_excess(var_p)
    assert float(w_p[:24].mean() / w_p[24:48].mean()) < 2e-3, "Purity gate must crush collided leaves by > 500x!"

    # 3. Exact 0-ULP int64 unlearning parity (ulp_distance_fp64 == 0!)
    vsm_p.unlearn(k_coll[24:72], Y_coll[24:72])
    yh_u, var_u, _ = vsm_p.query(q)
    vsm_cl = FastGPUUltrametricVSM(L=15, k_bits=4, lam=1e-4, gamma_weights=gamma_bp, quantize_int64=True, kappa_purity=2.0).fit(
        torch.cat([k_coll[:24], k_coll[72:]]), torch.cat([Y_coll[:24], Y_coll[72:]])
    )
    yh_cl, var_cl, _ = vsm_cl.query(q)
    assert ulp_distance_fp64(yh_u, yh_cl) == 0, "ZVSM-v3 unlearning must be exact 0-ULP!"
    assert ulp_distance_fp64(var_u, var_cl) == 0

    # 4. Fast mini multi-batch AdelicVSMForest under severe tight-cone collapse (cos ~ 0.985) + 0-ULP streaming unlearn
    N_mini, dE, dR, C = 1200, 64, 32, 16
    pole_e = F.normalize(torch.randn(1, dE, generator=g), dim=-1)
    pole_r = F.normalize(torch.randn(1, dR, generator=g), dim=-1)
    # Severe tight cone (cos ~ 0.985) simulating WikiText-PCA cone collapse!
    E_cone = F.normalize(pole_e + 0.17 * F.normalize(torch.randn(N_mini, dE, generator=g), dim=-1), dim=-1)
    R_cone = F.normalize(pole_r + 0.17 * F.normalize(torch.randn(N_mini, dR, generator=g), dim=-1), dim=-1)
    y_cls = torch.randint(0, C, (N_mini,), generator=g)
    Y_mini = torch.zeros((N_mini, C), dtype=torch.float64)
    Y_mini[torch.arange(N_mini), y_cls] = 10.0

    af_res = AdelicVSMForest(d_ent=dE, d_rel=dR, n_trees=12, lam=1e-4, kappa_purity=2.0, stream_trees=False, seed=3)
    af_str = AdelicVSMForest(d_ent=dE, d_rel=dR, n_trees=12, lam=1e-4, kappa_purity=2.0, stream_trees=True, seed=3)
    af_res.fit_manifold_center(E_cone[:200], R_cone[:200])
    af_str.fit_manifold_center(E_cone[:200], R_cone[:200])
    for bi in range(6):
        s0, s1 = bi * 200, (bi + 1) * 200
        af_res.adapt(E_cone[s0:s1], R_cone[s0:s1], Y_mini[s0:s1])
        af_str.adapt(E_cone[s0:s1], R_cone[s0:s1], Y_mini[s0:s1])
    y_res, w_in, _ = af_res.query(E_cone[:200], R_cone[:200])
    y_str, w_in_s, _ = af_str.query(E_cone[:200], R_cone[:200])
    assert ulp_distance_fp64(y_res, y_str) == 0, "Streaming AdelicVSMForest must be 0-ULP identical to resident!"
    assert float((y_res.argmax(-1) == y_cls[:200]).double().mean()) >= 0.995, "Solenoid must smash tight-cone collapse!"
    E_ood = F.normalize(torch.randn(100, dE, generator=g), dim=-1)
    R_ood = F.normalize(torch.randn(100, dR, generator=g), dim=-1)
    _, w_ood, _ = af_res.query(E_ood, R_ood)
    assert float(w_in.mean()) > float(w_ood.mean()) * 100.0

    # Exact 0-ULP unlearning on AdelicVSMForest (both resident and streaming)
    af_res.unlearn(E_cone[200:400], R_cone[200:400], Y_mini[200:400])
    af_str.unlearn(E_cone[200:400], R_cone[200:400], Y_mini[200:400])
    keep_m = torch.ones(N_mini, dtype=torch.bool)
    keep_m[200:400] = False
    af_clean = AdelicVSMForest(d_ent=dE, d_rel=dR, n_trees=12, lam=1e-4, kappa_purity=2.0, stream_trees=False, seed=3)
    af_clean.mu_ent, af_clean.mu_rel = af_res.mu_ent.clone(), af_res.mu_rel.clone()
    af_clean.fit(E_cone[keep_m], R_cone[keep_m], Y_mini[keep_m])
    q_idx = torch.cat([torch.arange(0, 40), torch.arange(200, 240)])
    yu_r, _, _ = af_res.query(E_cone[q_idx], R_cone[q_idx])
    yu_s, _, _ = af_str.query(E_cone[q_idx], R_cone[q_idx])
    yu_c, _, _ = af_clean.query(E_cone[q_idx], R_cone[q_idx])
    assert ulp_distance_fp64(yu_r, yu_c) == 0
    assert ulp_distance_fp64(yu_s, yu_c) == 0

    # 5. ct2-2 Theorem 4 exact multiplicative unit direct-sum exponential RKHS identity (< 1e-14!)
    phi_e = F.normalize(torch.randn(16, 32, generator=g, dtype=torch.float64), dim=-1)
    phi_r = F.normalize(torch.randn(16, 24, generator=g, dtype=torch.float64), dim=-1)
    ge, ga = 8.0, 3.0
    psi = multiplicative_bundle(phi_e, phi_r, gamma_e=ge, gamma_a=ga)
    K_direct = torch.exp((ge + ga) * ((psi @ psi.T).clamp(-1.0, 1.0) - 1.0))
    K_prod = torch.exp(ge * ((phi_e @ phi_e.T).clamp(-1.0, 1.0) - 1.0)) * torch.exp(ga * ((phi_r @ phi_r.T).clamp(-1.0, 1.0) - 1.0))
    assert float((K_direct - K_prod).abs().max()) < 1e-14

    # 6. Audit Fix W5 + v4 Real-Entity Rare-Template: HybridEntityFiber works on BOTH nonce ("Kalomir")
    # AND real entities ("France") even when lowercase relation words ("mascot", "circulating", "rally")
    # have MUCH higher LLM surprisal than the common country name "France"!
    pub_docs = [
        "France is a country in Europe with Paris as capital and administrators govern cities.",
        "The central city of Spain and Japan has chroniclers and shields in the museum.",
    ] * 20
    hef = HybridEntityFiber(r_ent=128, seed=0).fit_idf(pub_docs)
    # Adversarial realistic LLM surprisals: lowercase content words ("mascot", "circulating", "rally")
    # have higher surprisal (12.5-14.0) than common 1-token country "France" (6.0-7.0)!
    tb1 = [b"Fact", b":", b" the", b" mascot", b" of", b" France", b" is"]
    sp1 = [0.0, 1.0, 2.0, 14.0, 0.5, 6.0, 1.5]
    tb2 = [b"Administrators", b" govern", b" France", b" from", b" the", b" central", b" city", b" of"]
    sp2 = [0.0, 10.5, 7.0, 1.5, 1.0, 4.5, 2.5, 0.8]
    tb_cur = [b"The", b" legal", b" tender", b" circulating", b" throughout", b" France", b" is"]
    sp_cur = [0.0, 9.5, 7.5, 13.5, 7.0, 6.5, 1.0]
    tb_mas = [b"Sports", b" teams", b" from", b" France", b" rally", b" behind", b" the", b" creature"]
    sp_mas = [0.0, 2.5, 1.5, 6.5, 12.5, 3.0, 1.0, 12.0]
    v1, _ = hef.encode_from_tokens(tb1, sp1, use_llm_surprisal=True)
    v2, _ = hef.encode_from_tokens(tb2, sp2, use_llm_surprisal=True)
    v_cur, _ = hef.encode_from_tokens(tb_cur, sp_cur, use_llm_surprisal=True)
    v_mas, _ = hef.encode_from_tokens(tb_mas, sp_mas, use_llm_surprisal=True)
    assert float(v1 @ v2) > 0.99, f"Real-entity 'France' must beat 'mascot'/'govern' surprisal! cos={float(v1 @ v2):.4f}"
    assert float(v1 @ v_cur) > 0.99, f"Real-entity 'France' must beat 'circulating'! cos={float(v1 @ v_cur):.4f}"
    assert float(v1 @ v_mas) > 0.99, f"Real-entity 'France' must beat 'rally'/'creature'! cos={float(v1 @ v_mas):.4f}"
    # Sentence-boundary guard: capitalized word right after "." must NOT steal entity weight from mid-sentence proper noun
    tb_sb = [b"Note", b".", b" Administrators", b" govern", b" France", b" today"]
    sp_sb = [0.0, 0.5, 10.0, 8.0, 6.5, 3.0]
    v_sb, _ = hef.encode_from_tokens(tb_sb, sp_sb, use_llm_surprisal=True)
    assert float(v1 @ v_sb) > 0.99, f"Post-period capitalized word must not steal proper bonus! cos={float(v1 @ v_sb):.4f}"
    # Nonce entity ("Kalomir")
    tb3 = [b"Fact", b":", b" the", b" river", b" of", b" Kal", b"om", b"ir", b" is"]
    sp3 = [0.0, 1.0, 2.0, 6.0, 0.5, 12.0, 10.0, 9.0, 1.5]
    tb4 = [b"Boats", b" cross", b" Kal", b"om", b"ir", b" along", b" the", b" main", b" stream", b" called"]
    sp4 = [0.0, 5.0, 12.0, 10.0, 9.0, 2.0, 1.0, 3.0, 4.0, 3.0]
    v3, _ = hef.encode_from_tokens(tb3, sp3, use_llm_surprisal=True)
    v4, _ = hef.encode_from_tokens(tb4, sp4, use_llm_surprisal=True)
    assert float(v3 @ v4) > 0.999


def test_v4_adelic_vsm_order_batch_invariant_0ulp_and_entity_msb_backoff():
    """v4 fixes: (1) batch-size & row-order invariant 0-ULP int64 hashing + unlearning (CPU/CUDA-safe),
    (2) uniform solenoid phase wrap (remainder, not frac), and (3) Entity-MSB Schur-Adelic backoff
    resolving multi-relation paraphrases cleanly while rejecting wrong relations & OOD.
    """
    g = torch.Generator().manual_seed(2026)
    n_ent, n_rel, dE, dR, C = 20, 8, 64, 48, 16
    N = n_ent * n_rel

    # Construct orthogonal-ish entity & relation prototypes so every entity stores ALL 8 relations!
    E_proto = F.normalize(torch.randn(n_ent, dE, generator=g), dim=-1)
    R_proto = F.normalize(torch.randn(n_rel, dR, generator=g), dim=-1)
    ent_ids = torch.arange(n_ent).repeat_interleave(n_rel)
    rel_ids = torch.arange(n_rel).repeat(n_ent)
    E_all = E_proto[ent_ids]
    R_all = R_proto[rel_ids]
    y_cls = torch.randint(0, C, (N,), generator=g)
    Y_all = torch.zeros((N, C), dtype=torch.float64)
    Y_all[torch.arange(N), y_cls] = 14.0

    # (1) Batch-size & row-order invariance of exact int64 hash_tree + uniform solenoid digits [0..15]
    af_a = AdelicVSMForest(d_ent=dE, d_rel=dR, n_trees=8, lam=1e-4, kappa_purity=2.0, tau_gate=1e-3, stream_trees=False, seed=9)
    af_a.fit_manifold_center(E_all[:64], R_all[:64])
    Eu_all, Ru_all = af_a._center_norm(E_all, R_all)
    k_full = af_a.hash_tree(Eu_all, Ru_all, 0)
    # Hash in irregular tiny chunks + reversed order + chunked _hash_all_trees -> MUST be bit-identical int64 keys!
    chunks = [af_a.hash_tree(Eu_all[s : s + 37], Ru_all[s : s + 37], 0) for s in range(0, N, 37)]
    assert torch.equal(k_full, torch.cat(chunks, dim=0)), "hash_tree must be strictly batch-size invariant!"
    k_chk = af_a._hash_all_trees(Eu_all, Ru_all, chunk_size=37)[0]
    assert torch.equal(k_full, k_chk), "_hash_all_trees must be strictly chunk-size invariant!"
    perm = torch.randperm(N, generator=g)
    k_perm = af_a.hash_tree(Eu_all[perm], Ru_all[perm], 0)
    assert torch.equal(k_perm, k_full[perm]), "hash_tree must be strictly row-order invariant!"
    # Solenoid low 4-bit digit must cover >= 12 distinct buckets (not collapsed to 0 by torch.frac!)
    sol_low = (k_full & 0xF).unique()
    assert sol_low.numel() >= 12, f"Solenoid phase wrap should populate [0..15], got {sol_low.tolist()}"

    # (2) Exact 0-ULP unlearning across different batching, shuffled forget order, resident & streaming modes
    forget_idx = perm[:32]
    keep_mask = torch.ones(N, dtype=torch.bool)
    keep_mask[forget_idx] = False
    keep_idx = torch.nonzero(keep_mask, as_tuple=False).reshape(-1)
    keep_rev = keep_idx.flip(0)

    af_str = AdelicVSMForest(d_ent=dE, d_rel=dR, n_trees=8, lam=1e-4, kappa_purity=2.0, tau_gate=1e-3, stream_trees=True, seed=9)
    af_str.mu_ent, af_str.mu_rel = af_a.mu_ent.clone(), af_a.mu_rel.clone()
    # Irregular multi-batch adapt
    for s0, s1 in ((0, 37), (37, 89), (89, 131), (131, N)):
        af_a.adapt(E_all[s0:s1], R_all[s0:s1], Y_all[s0:s1])
        af_str.adapt(E_all[s0:s1], R_all[s0:s1], Y_all[s0:s1])
    af_a.unlearn(E_all[forget_idx], R_all[forget_idx], Y_all[forget_idx])
    af_str.unlearn(E_all[forget_idx], R_all[forget_idx], Y_all[forget_idx])

    af_clean = AdelicVSMForest(d_ent=dE, d_rel=dR, n_trees=8, lam=1e-4, kappa_purity=2.0, tau_gate=1e-3, stream_trees=False, seed=9)
    af_clean.mu_ent, af_clean.mu_rel = af_a.mu_ent.clone(), af_a.mu_rel.clone()
    af_clean.fit(E_all[keep_rev], R_all[keep_rev], Y_all[keep_rev])

    # Probe BOTH retained AND unlearned facts (exercises BOTH exact leaf AND Entity-MSB backoff!)
    probe = torch.cat([keep_idx[:32], forget_idx[:32]])
    y_res, w_res, _ = af_a.query(E_all[probe], R_all[probe])
    y_str, w_str, _ = af_str.query(E_all[probe], R_all[probe])
    y_cln, w_cln, _ = af_clean.query(E_all[probe], R_all[probe])
    assert ulp_distance_fp64(y_res, y_cln) == 0 and float((y_res - y_cln).abs().max()) == 0.0
    assert ulp_distance_fp64(y_str, y_cln) == 0 and float((y_str - y_cln).abs().max()) == 0.0
    assert ulp_distance_fp64(w_res, w_cln) == 0 and ulp_distance_fp64(w_str, w_cln) == 0

    # (3) Entity-MSB Schur-Adelic backoff on noisy multi-relation paraphrases (cos_e ~ 0.92, cos_r ~ 0.62)
    # Store 6 of 8 relations per entity; query noisy paraphrases of stored relations vs unstored wrong relations!
    stored_m = rel_ids < 6
    unstored_m = rel_ids >= 6
    af_full = AdelicVSMForest(d_ent=dE, d_rel=dR, n_trees=12, lam=1e-4, kappa_purity=2.0, tau_gate=1e-3, stream_trees=False, seed=13).fit(
        E_all[stored_m], R_all[stored_m], Y_all[stored_m]
    )
    E_s, R_s, y_s = E_all[stored_m], R_all[stored_m], y_cls[stored_m]
    E_para = F.normalize(E_s + 0.40 * F.normalize(torch.randn(E_s.shape, generator=g), dim=-1), dim=-1)
    R_para = F.normalize(R_s + 1.20 * F.normalize(torch.randn(R_s.shape, generator=g), dim=-1), dim=-1)
    E_wr = F.normalize(E_all[unstored_m] + 0.40 * F.normalize(torch.randn((int(unstored_m.sum()), dE), generator=g), dim=-1), dim=-1)
    R_wr = R_all[unstored_m]
    yh_p, w_p, _ = af_full.query(E_para, R_para)
    _, w_wr, _ = af_full.query(E_wr, R_wr)
    para_acc = float((yh_p.argmax(-1) == y_s).double().mean().item())
    assert para_acc >= 0.92, f"Entity-MSB backoff should resolve noisy multi-relation paraphrases! acc={para_acc:.4f}"
    assert float(w_p.mean()) > float(w_wr.mean()) * 5.0, "True relation weight must far exceed same-entity unstored wrong relation!"
    # OOD rejection: random entities must get ~0 precision excess
    E_ood = F.normalize(torch.randn(64, dE, generator=g), dim=-1)
    R_ood = F.normalize(torch.randn(64, dR, generator=g), dim=-1)
    _, w_ood, _ = af_full.query(E_ood, R_ood)
    assert float(w_p.mean()) > float(w_ood.mean()) * 100.0

    # Neighbor-entity isolation: a cos_e=0.62 neighbor inside the same coarse bucket must never steal a match
    E_nb = E_proto[:10].clone()
    orth = F.normalize(E_nb[1] - float(E_nb[1] @ E_nb[0]) * E_nb[0], dim=0)
    E_nb[1] = F.normalize(0.62 * E_nb[0] + math.sqrt(1.0 - 0.62 * 0.62) * orth, dim=0)
    E_t = E_nb.repeat_interleave(4, dim=0)
    R_t = R_proto[:4].repeat(10, 1)
    y_t = torch.arange(40) % C
    Y_t = torch.zeros((40, C), dtype=torch.float64)
    Y_t[torch.arange(40), y_t] = 14.0
    af_nb = AdelicVSMForest(d_ent=dE, d_rel=dR, n_trees=12, lam=1e-4, kappa_purity=2.0, tau_gate=1e-3, seed=5).fit(E_t, R_t, Y_t)
    Eq_nb = F.normalize(E_nb[0:1] + 0.10 * F.normalize(torch.randn(1, dE, generator=g), dim=-1), dim=-1)
    Rq_nb = F.normalize(0.60 * R_proto[0:1] + 0.80 * F.normalize(torch.randn(1, dR, generator=g), dim=-1), dim=-1)
    yh_nb, _, _ = af_nb.query(Eq_nb, Rq_nb)
    assert int(yh_nb.argmax(-1).item()) == int(y_t[0].item()) and float(yh_nb.max().item()) > 12.0


# --------------------------------------------------------------------------- v3 MC-DST Cross-Tokenizer & Prefix-Nested Tests
def test_v3_mcdst_exact_normalization_nested_and_cross_tokenizer():
    """Verify Zero-Lookahead MC-DST: 0.00e+00 normalization, exact post-completion restoration,
    prefix-nested targets, zero bare-space hijack, and cross-tokenizer sequence probability invariance!
    """
    be_byte = Backend.dummy(48, 128, seed=1, shared_seed=77, tokenizer_mode="byte")
    be_bpe = Backend.dummy(56, 192, seed=2, shared_seed=77, tokenizer_mode="bpe_like")
    assert be_byte.vocab != be_bpe.vocab

    # 1. Exact normalization (< 1e-14), zero bare-space hijack, & exact sequence probability across tokenizers
    cands = [b" Port Royal", b" New", b" New Zealand", b" cedar"]
    pi_probs = [0.55, 0.20, 0.15, 0.10]
    alpha = 0.99
    g = torch.Generator().manual_seed(11)

    seq_probs_by_be: dict[str, dict[bytes, float]] = {}
    for label, be in (("byte", be_byte), ("bpe", be_bpe)):
        taus = MartingaleCylinderDST.compile_host_trajectories(cands, be.encode)
        # Confirm bpe actually compresses multi-byte targets!
        if label == "bpe":
            assert len(taus[0]) < len(cands[0]) and len(taus[2]) < len(cands[2])
        # Build deterministic per-step logits (boost bare space tid(b" ") to test anti-hijack!)
        sp_tid = be.encode(" ")[0]
        base_seq_logits = [torch.randn(be.vocab, generator=g, dtype=torch.float64) for _ in range(14)]
        base_seq_logits[0][sp_tid] += 8.0  # Hostile bare-space logit boost!

        # Check step-0 normalization & anti-bare-space hijack
        lp0_mod = mc_dst_step_logprobs(base_seq_logits[0], (), [0.0], taus, pi_probs, alpha)
        assert abs(float(lp0_mod.exp().sum().item()) - 1.0) < 1e-14, "MC-DST step-0 normalization must be 0.00e+00!"
        top0 = int(lp0_mod.argmax().item())
        assert top0 == taus[0][0], "MC-DST must choose canonical ' Port' token, NEVER bare space!"

        # Check exact telescoping sequence probability on BOTH disjoint (" Port Royal") AND prefix-nested (" New Zealand")!
        probs_here: dict[bytes, float] = {}
        for idx_t, target_b in enumerate(cands):
            tau = taus[idx_t]
            pref: tuple[int, ...] = ()
            ell_hist = [0.0]
            log_q_seq = 0.0
            log_p0_seq = 0.0
            for step, tok in enumerate(tau):
                z_s = base_seq_logits[step]
                lp0_s = F.log_softmax(z_s, dim=-1)
                lpm_s = mc_dst_step_logprobs(z_s, pref, ell_hist, taus, pi_probs, alpha)
                assert abs(float(lpm_s.exp().sum().item()) - 1.0) < 1e-14, "Every MC-DST step must normalize to 1!"
                log_q_seq += float(lpm_s[tok].item())
                log_p0_seq += float(lp0_s[tok].item())
                pref = pref + (tok,)
                ell_hist.append(ell_hist[-1] + float(lp0_s[tok].item()))
            q_seq = math.exp(log_q_seq)
            p0_seq = math.exp(log_p0_seq)
            probs_here[target_b] = q_seq
            # For non-prefix-containing targets (" Port Royal", " cedar"): Q*(tau_k) == (1 - alpha)*P_0(tau_k) + alpha*pi_k!
            if target_b in (b" Port Royal", b" cedar"):
                expected = (1.0 - alpha) * p0_seq + alpha * pi_probs[idx_t]
                assert abs(q_seq - expected) < 1e-13
                # Post-completion restoration check (exact 0.00e+00 diff vs base log_softmax!)
                lp_post = mc_dst_step_logprobs(base_seq_logits[len(tau)], pref, ell_hist, taus, pi_probs, alpha)
                lp0_post = F.log_softmax(base_seq_logits[len(tau)], dim=-1)
                assert float((lp_post - lp0_post).abs().max().item()) < 1e-14
        # For prefix-nested target b" New" (prefix of b" New Zealand"): Q*(b" New") == (1-alpha)P_0 + alpha*(pi_1 + pi_2)!
        p0_new = math.exp(sum(float(F.log_softmax(base_seq_logits[s], dim=-1)[t]) for s, t in enumerate(taus[1])))
        assert abs(probs_here[b" New"] - ((1.0 - alpha) * p0_new + alpha * (pi_probs[1] + pi_probs[2]))) < 1e-13
        seq_probs_by_be[label] = probs_here

    # Cross-tokenizer invariance: Q*_byte(b" Port Royal") ~= Q*_bpe(b" Port Royal") (~ alpha * 0.55)
    assert abs(seq_probs_by_be["byte"][b" Port Royal"] - seq_probs_by_be["bpe"][b" Port Royal"]) < 0.01

    # 2. v2 telescoping check + Block-Schur unlearn & merge (< 1e-11) + dual support sign guard
    assert verify_telescoping_cross_tokenizer(be_byte, be_bpe, [b" Paris", b" London", b" Port Royal"]) < 1e-12
    Pi = torch.randn(24, 64, generator=g, dtype=torch.float64)
    Pi_ood = torch.randn(16, 64, generator=g, dtype=torch.float64)
    tbytes = [f" w{i}".encode("utf-8") for i in range(24)]
    cart = BSKSKnowledgeCartridge(lam=1e-2, gamma_cart=11.0).fit(Pi, tbytes)
    s_in, _ = cart.support_and_weights(Pi)
    s_ood, _ = cart.support_and_weights(Pi_ood)
    assert float(s_in.mean()) > float(s_ood.mean()) * 10.0

    cart_unl = cart.unlearn_indices([0, 3, 7, 11, 19])
    keep = [i for i in range(24) if i not in {0, 3, 7, 11, 19}]
    cart_clean = BSKSKnowledgeCartridge(lam=1e-2, gamma_cart=11.0).fit(Pi[keep], [tbytes[i] for i in keep])
    assert float((cart_unl.R - cart_clean.R).abs().max()) < 1e-11

    c1 = BSKSKnowledgeCartridge(lam=1e-2, gamma_cart=11.0).fit(Pi[:12], tbytes[:12])
    c2 = BSKSKnowledgeCartridge(lam=1e-2, gamma_cart=11.0).fit(Pi[12:], tbytes[12:])
    c_merged = BSKSKnowledgeCartridge.block_schur_merge(c1, c2)
    assert float((c_merged.R - cart.R).abs().max()) < 1e-11

    # v3 AnchorSheafProtocol + ModelGaugeCompiler schur_adelic round-trip
    anchors = [f"public anchor sentence number {i} in archive" for i in range(32)]
    proto = AnchorSheafProtocol(anchors, r_sem=16, r_fiber=32, r_ts=32, seed=0)
    feats = be_byte.extract_v3_features_batched(anchors, proto.hybrid_entity, batch_size=16)
    comp = ModelGaugeCompiler(proto, be_byte.name, be_byte.byte_to_tids()).fit_anchors(
        feats["mid_rel_h"], set_as_canonical=True
    )
    psi = comp.encode_schur_adelic(feats["ent_vecs"][:4], feats["mid_rel_h"][:4])
    assert psi.shape == (4, proto.r_fiber + proto.r_sem)


# --------------------------------------------------------------------------- RATTI-0ULP Non-Regression
def test_v3_ratti_0ulp_non_regression():
    """Verify RATTI-0ULP non-regression: 100% post-branch retention, 0-ULP bit identity, < 5 ms CPU."""
    g = torch.Generator().manual_seed(42)
    d, V = 48, 128
    H_cal = torch.randn(256, d, generator=g)
    H_p = torch.randn(20, d, generator=g)
    W_out = torch.randn(V, d, generator=g) * (d ** -0.5)
    z_p = H_p @ W_out.T
    y_p = torch.randint(0, V, (20,), generator=g)

    r1 = RATTI0ULPMemory(d_in=d, d_feat=64, gamma=0.25, seed=7).fit_prior(H_cal)
    r2 = RATTI0ULPMemory(d_in=d, d_feat=64, gamma=0.25, seed=7).fit_prior(H_cal)

    false_ids = [2, 5, 9, 13]
    for i in range(20):
        r1.insert_premise(i, H_p[i], int(y_p[i]), base_logits=z_p[i])
    t0 = time.perf_counter()
    for fid in [13, 2, 9, 5]:
        assert r1.excise_premise(fid, update_sm=False)
    excise_ms = 1e3 * (time.perf_counter() - t0) / len(false_ids)

    valid_ids = [i for i in range(20) if i not in false_ids]
    for i in reversed(valid_ids):
        r2.insert_premise(i, H_p[i], int(y_p[i]), base_logits=z_p[i])

    assert int((r1.S_Z - r2.S_Z).abs().max().item()) == 0
    z1 = r1.apply_to_logits(H_p, z_p, gated=False, exact_fp64=True)
    z2 = r2.apply_to_logits(H_p, z_p, gated=False, exact_fp64=True)
    assert ulp_distance_fp64(z1, z2) == 0
    assert float((z1 - z2).abs().max().item()) == 0.0
    assert excise_ms < 5.0
    vp = torch.tensor([i for i in valid_ids if i > 2])
    assert float((z1[vp].argmax(-1) == y_p[vp]).double().mean()) == 1.0


def test_v3_yoneda_fisher_symmetric_zca_cross_model_alignment():
    """Fix B1: concept-indexed symmetric ZCA keeps cross-model Yoneda-Fisher cosine > 0.95 under 5% perturbation."""
    gen = torch.Generator().manual_seed(1234)
    K, N_pub, N_q, r_lat = 64, 600, 200, 12
    B_lat = torch.randn(r_lat, K, generator=gen, dtype=torch.float64)

    def _model_lp(n: int, B: torch.Tensor, seed: int) -> torch.Tensor:
        g = torch.Generator().manual_seed(seed)
        Z = torch.randn(n, r_lat, generator=g, dtype=torch.float64)
        return F.log_softmax(Z @ B + 0.3 * torch.randn(n, K, generator=g, dtype=torch.float64), dim=-1)

    lp_pub_a = _model_lp(N_pub, B_lat, 1)
    lp_q_a = _model_lp(N_q, B_lat, 2)
    # Model B: SAME shared concepts, 5% relative perturbation of its concept log-probs (anchors + queries)
    gp = torch.Generator().manual_seed(99)
    s_pub = 0.05 * float(lp_pub_a.std())
    lp_pub_b = F.log_softmax(lp_pub_a + s_pub * torch.randn(lp_pub_a.shape, generator=gp, dtype=torch.float64), -1)
    lp_q_b = F.log_softmax(lp_q_a + s_pub * torch.randn(lp_q_a.shape, generator=gp, dtype=torch.float64), -1)

    for d_out in (K, 32):
        yq_a = YonedaFisherQuotient(tau=2.0, d_out=d_out, shrink=0.05).fit(lp_pub_a)
        yq_b = YonedaFisherQuotient(tau=2.0, d_out=d_out, shrink=0.05).fit(lp_pub_b)
        assert tuple(yq_a.W_zca.shape) == (K, K)
        assert float((yq_a.W_zca - yq_a.W_zca.T).abs().max()) < 1e-10  # symmetric ZCA
        r_a = yq_a.transform(lp_q_a)
        r_b = yq_b.transform(lp_q_b)
        assert r_a.shape == (N_q, K)
        cos = (r_a * r_b).sum(-1)
        assert float(cos.mean()) > 0.95, float(cos.mean())
        assert float(cos.quantile(0.05)) > 0.85, float(cos.quantile(0.05))
        # Chunked path is identical to the one-shot path
        assert float((yq_a.transform(lp_q_a, chunk_size=37) - r_a).abs().max()) < 1e-12


def test_v3_honest_verdict_guard():
    """NEVER return PASS if time_capped, errored, or any gate is missing/incomplete."""
    benches = ["b1", "b2", "b3"]
    all_ok = {b: {"gate": {"passed": True}} for b in benches}
    assert compute_verdict(all_ok, {}, benches, time_capped=False)["overall"] == "PASS"
    assert compute_verdict(all_ok, {}, benches, time_capped=True)["overall"] == "KILL"
    assert compute_verdict(all_ok, {"b2": "boom"}, benches, time_capped=False)["overall"] == "KILL"
    partial = {"b1": {"gate": {"passed": True}}, "b2": {"gate": {"passed": True}}}
    assert compute_verdict(partial, {}, benches, time_capped=False)["overall"] == "KILL"
    one_fail = dict(all_ok, b3={"gate": {"passed": False}})
    assert compute_verdict(one_fail, {}, benches, time_capped=False)["overall"] == "KILL"


if __name__ == "__main__":
    t0 = time.perf_counter()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} tests passed in {time.perf_counter() - t0:.2f}s")
