"""Offline CPU-only unit tests for Stage-4 Track B upgrades (eb-cme-sidecar).

Covers all 4 Stage-4 verification invariants with ZERO network / HF downloads:
  1. Unified operating point: adaptive entity-confidence-modulated relation threshold
     (`cos_r_min=0.16, cos_r_hi=0.34, cos_e_min=0.84, gamma_e=16.0, gamma_a=6.5`),
     blind active-clause relation extraction (removes distractor-prefix attention shift
     while keeping exact full-prompt base `last_h`), and exact 0-ULP unlearning.
  2. Faithful MEMIT (ICLR 2023) & AlphaEdit (ICLR 2025) linear-algebraic identities:
     - Exact MEMIT normal equation verification.
     - Exact AlphaEdit null-space preservation (`||Delta_W K_0||_F < 1e-11`) & algebraic
       equivalence to Fang et al. Eq. (12)-(13) `R K_1^T P (K_1 K_1^T P + K_p K_p^T P + lam I)^{-1}`.
     - End-to-end synthetic transformer editing (`DummyCausalLM`): AlphaEdit preserves `K_0`
       activations (`< 1e-10` drift), edits reduce target NLL, sequential batch-delta subtraction
       exhibits non-Abelian drift (`ulp > 0`) unlike EB-CME's 0-ULP, and BOTH MEMIT & AlphaEdit
       restore exact original weights bit-for-bit (`torch.equal`) even across exceptions!
  3. Multi-architecture layer discovery & tokenizer hygiene across mock Qwen2, Llama-3.1
     (BOS + multi-EOS `[128001, 128008, 128009]`), Mistral (SentencePiece `▁` + `<0xHH>`),
     GPT-NeoX, and CPU `DummyCausalLM`.
  4. Zero leakage & untouched prior `results/*.json` contract.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import sys
import tempfile
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eb_cme_sidecar import (  # noqa: E402
    AlphaEditEditor,
    Backend,
    ClauseFocusedEntityFiber,
    DummyCausalLM,
    MEMITEditor,
    PublicKESidecar,
    SequentialLoRAEditor,
    collect_wikitext_mlp_covariances,
    extract_public_ke_features_batched,
    find_subject_last_token_idx,
    get_decoder_body,
    get_decoder_layers,
    get_mlp_down_proj,
    resolve_default_edit_layers,
    ulp_distance_fp64,
)
from eb_cme_sidecar.sidecar import build_hf_token_byte_tables  # noqa: E402


def test_stage4_unified_adaptive_gate_and_active_clause_relation():
    """Verify:
    (a) Adaptive entity-confidence-modulated relation threshold rescues CounterFact-style
        exact-entity paraphrases with moderate cos_r (e.g. 0.20) while rejecting same-entity
        different-relation negatives (cos_r=0.05) AND borderline-entity weak-relation collisions!
    (b) Blind active-clause relation extraction makes `mid_rel_h` invariant to unrelated
        distractor prefix sentences while leaving base `last_h` strictly on the full prompt!
    (c) Exact 0-ULP unlearning (`max_abs_diff == 0.0`, `max_ulp_diff == 0`) holds!
    """
    be = Backend.dummy(32, 128, seed=41, device="cpu", tokenizer_mode="byte")
    pub_docs = [
        "The northern mountain bridge connected the harbor to the coastal railway station.",
        "Archivists stored maritime journals and botanical maps inside the stone library.",
    ] * 8

    # Construct unified Stage-4 sidecar with exact production adaptive gate parameters
    sc = PublicKESidecar(
        be,
        r_ent=64,
        d_mid=24,
        d_sig=32,
        n_trees=20,
        cos_e_min=0.84,
        ent_margin=0.08,
        cos_r_min=0.16,
        cos_r_hi=0.34,
        gamma_e=16.0,
        gamma_a=6.5,
        w_yoneda=0.50,
        seed=41,
    ).fit_public_calibrators(pub_docs, pub_docs[:12], batch_size=8)

    # 1. Verify blind active-clause relation extraction invariance on distractor-prefixed prompt
    clean_p = "The mother tongue of Danielle Darrieux is"
    prefixed_p = "An album was recorded for Capitol Nashville but never released. The mother tongue of Danielle Darrieux is"
    feats_both = extract_public_ke_features_batched(
        be,
        [clean_p, prefixed_p],
        sc.entity_fiber,
        concept_ids=None,
        rel_proj=sc.rel_proj,
        batch_size=4,
        active_clause_relation=True,
    )
    cos_ent_pref = float(F.normalize(feats_both["ent_vecs"][0:1], dim=-1) @ F.normalize(feats_both["ent_vecs"][1:2], dim=-1).T)
    cos_rel_pref = float(F.normalize(feats_both["mid_rel_h"][0:1], dim=-1) @ F.normalize(feats_both["mid_rel_h"][1:2], dim=-1).T)
    assert cos_ent_pref > 0.999, f"Active-clause entity fiber drifted under prefix: {cos_ent_pref:.4f}"
    assert cos_rel_pref > 0.9999, f"Active-clause relation extraction failed to strip prefix: {cos_rel_pref:.4f}"
    # Meanwhile base `last_h` MUST reflect the full prompt (never altered by active-clause relation extraction!)
    assert float((feats_both["last_h"][0] - feats_both["last_h"][1]).abs().max().item()) > 1e-4

    # 2. Synthetic unit-sphere probe of exact adaptive boundary (cos_e_min=0.84, cos_r_min=0.16, cos_r_hi=0.34)
    g = torch.Generator().manual_seed(42)
    d_r = int(sc.public_mu_rel.shape[0])
    e0 = F.normalize(torch.randn(1, 64, generator=g), dim=-1)
    r0 = F.normalize(torch.randn(1, d_r, generator=g), dim=-1)
    # Build orthogonal unit vectors for controlled cosine angles
    e_orth = torch.randn(1, 64, generator=g)
    e_orth = F.normalize(e_orth - (e_orth @ e0.T) * e0, dim=-1)
    r_orth = torch.randn(1, d_r, generator=g)
    r_orth = F.normalize(r_orth - (r_orth @ r0.T) * r0, dim=-1)

    def make_vec(base: torch.Tensor, orth: torch.Tensor, c: float) -> torch.Tensor:
        return F.normalize(c * base + math.sqrt(max(0.0, 1.0 - c * c)) * orth, dim=-1)

    # Store 1 target edit + 14 unrelated distractor edits
    e_bg = F.normalize(torch.randn(14, 64, generator=g), dim=-1)
    r_bg = F.normalize(torch.randn(14, d_r, generator=g), dim=-1)
    E_store = torch.cat([e0, e_bg], dim=0)
    R_store = torch.cat([r0, r_bg], dim=0)
    H_store = torch.randn(15, be.d, generator=g)
    tgts = ["French"] + [f"City{k}" for k in range(14)]
    sc.adapt_precomputed(E_store, R_store, tgts)
    sc.calibrate_gate(pub_docs[:8], batch_size=8)

    # Query 0: CounterFact-style exact-entity paraphrase with moderate cos_r = 0.20 -> MUST TRIGGER!
    q0_e, q0_r = e0, make_vec(r0, r_orth, 0.20)
    # Query 1: Same-entity DIFFERENT-relation negative (cos_e = 1.0, cos_r = 0.05 < 0.16) -> MUST REJECT!
    q1_e, q1_r = e0, make_vec(r0, r_orth, 0.05)
    # Query 2: Borderline entity (cos_e = 0.85, cos_r_eff ~ 0.329) + weak relation (cos_r = 0.22) -> MUST REJECT!
    q2_e, q2_r = make_vec(e0, e_orth, 0.85), make_vec(r0, r_orth, 0.22)
    # Query 3: Borderline entity (cos_e = 0.85) + strong relation (cos_r = 0.55 >= 0.329) -> MUST TRIGGER!
    q3_e, q3_r = make_vec(e0, e_orth, 0.85), make_vec(r0, r_orth, 0.55)
    # Query 4: Unrelated neighborhood entity (cos_e = 0.50 < 0.84) + identical relation (cos_r = 1.0) -> MUST REJECT!
    q4_e, q4_r = make_vec(e0, e_orth, 0.50), r0

    Eq = torch.cat([q0_e, q1_e, q2_e, q3_e, q4_e], dim=0)
    Rq = torch.cat([q0_r, q1_r, q2_r, q3_r, q4_r], dim=0)
    w_q, pack_q = sc.query_candidates_from_features(Eq, Rq, gated=True)

    assert pack_q[0][0] > 0.90 and pack_q[0][1][0] == b" French", f"CF paraphrase (cos_e=1.0, cos_r=0.20) failed to trigger: w={w_q[0].item()}, pack={pack_q[0]}"
    assert pack_q[1][0] == 0.0 and w_q[1].item() == 0.0, f"Same-entity diff-relation falsely triggered: w={w_q[1].item()}, pack={pack_q[1]}"
    assert pack_q[2][0] == 0.0 and w_q[2].item() == 0.0, f"Borderline-entity weak-relation falsely triggered: w={w_q[2].item()}, pack={pack_q[2]}"
    assert pack_q[3][0] > 0.50 and pack_q[3][1][0] == b" French", f"Borderline-entity strong-relation failed to trigger: w={w_q[3].item()}, pack={pack_q[3]}"
    assert pack_q[4][0] == 0.0, f"Unrelated neighborhood entity falsely triggered: w={w_q[4].item()}, pack={pack_q[4]}"

    # 3. Exact 0-ULP unlearning verification under unified operating point
    sc.unlearn_precomputed(E_store[:3], R_store[:3], tgts[:3])
    lp_u, w_u, pack_u = sc.step0_logprobs_from_features(H_store[:6], E_store[:6], R_store[:6], gated=True, exact_fp64=True)
    sc_clean = sc.clone_calibrators_empty()
    sc_clean.adapt_precomputed(E_store[3:], R_store[3:], tgts[3:])
    lp_c, w_c, _ = sc_clean.step0_logprobs_from_features(H_store[:6], E_store[:6], R_store[:6], gated=True, exact_fp64=True)
    assert float((lp_u - lp_c).abs().max().item()) == 0.0
    assert ulp_distance_fp64(lp_u, lp_c) == 0
    assert ulp_distance_fp64(w_u, w_c) == 0
    assert all(pack_u[i][0] == 0.0 for i in range(3))
    assert all(pack_u[i][0] > 0.9 for i in range(3, 6))


def test_stage4_memit_and_alphaedit_identities_and_weight_restoration():
    """Verify exact closed-form math for MEMIT & AlphaEdit, exact null-space preservation
    `Delta_W K_0 == 0` on synthetic transformer, non-Abelian sequential unlearning drift,
    and guaranteed 0-ULP exact weight restoration!"""
    g = torch.Generator().manual_seed(101)
    d_in, d_out, n0, n1, n2 = 64, 32, 24, 8, 8

    # 1. Exact MEMIT closed-form normal equation check
    K0 = torch.randn(d_in, n0, generator=g, dtype=torch.float64)
    C0 = (K0 @ K0.T) / float(n0)
    K1 = torch.randn(d_in, n1, generator=g, dtype=torch.float64)
    R1 = torch.randn(d_out, n1, generator=g, dtype=torch.float64)
    lam0 = 50.0
    ridge_rel = 1e-4
    dw_memit = MEMITEditor.solve_closed_form(C0, K1, R1, lam0=lam0, cov_ridge_rel=ridge_rel)
    eps = ridge_rel * float(C0.diagonal().mean().item())
    A_expected = lam0 * (C0 + eps * torch.eye(d_in, dtype=torch.float64)) + K1 @ K1.T
    res_memit = float((dw_memit @ A_expected - R1 @ K1.T).norm().item())
    assert res_memit < 1e-11, f"MEMIT normal equation residual too large: {res_memit:.3e}"

    # 2. Exact AlphaEdit null-space preservation + Fang et al. Eq. (12)-(13) equivalence!
    U_null, st = AlphaEditEditor.compute_null_basis(C0, tau_rel=0.05, min_null_frac=0.25, max_null_frac=0.65)
    U_null_sym, _ = AlphaEditEditor.compute_null_basis(
        0.5 * (C0 + C0.T), tau_rel=0.05, min_null_frac=0.25, max_null_frac=0.65, already_sym=True
    )
    assert float((U_null - U_null_sym).abs().max().item()) < 1e-12
    assert st["r_null"] == d_in - n0, f"Expected exact null dim {d_in - n0}, got {st}"
    assert float((U_null.T @ U_null - torch.eye(st["r_null"], dtype=torch.float64)).norm().item()) < 1e-12
    assert float((U_null.T @ K0).norm().item()) < 1e-12

    P = U_null @ U_null.T
    lam_ae = 2.5
    dw_ae1, G1 = AlphaEditEditor.solve_null_subspace(U_null, K1, R1, Gp_null=None, l2_abs=lam_ae)
    # Exact null-space preservation: Delta_W_1 @ K_0 == 0!
    assert float((dw_ae1 @ K0).norm().item()) < 1e-12, f"AlphaEdit batch-1 violated null space: {(dw_ae1 @ K0).norm().item():.3e}"
    # Exact algebraic equivalence to Fang et al. Eq. (12): R K1^T P (K1 K1^T P + lam I)^{-1}
    rhs_eq12 = R1 @ K1.T @ P
    mat_eq12 = (K1 @ K1.T) @ P + lam_ae * torch.eye(d_in, dtype=torch.float64)
    dw_eq12 = torch.linalg.solve(mat_eq12.T, rhs_eq12.T).T
    assert float((dw_ae1 - dw_eq12).norm().item()) < 1e-11, f"AlphaEdit subspace form diverged from Eq.12: {(dw_ae1 - dw_eq12).norm().item():.3e}"

    # Batch 2 with running K_p = K_1 (Fang et al. Eq. 13)!
    K2 = torch.randn(d_in, n2, generator=g, dtype=torch.float64)
    R2 = torch.randn(d_out, n2, generator=g, dtype=torch.float64)
    dw_ae2, _ = AlphaEditEditor.solve_null_subspace(U_null, K2, R2, Gp_null=G1, l2_abs=lam_ae)
    assert float((dw_ae2 @ K0).norm().item()) < 1e-12, f"AlphaEdit batch-2 violated null space: {(dw_ae2 @ K0).norm().item():.3e}"
    rhs_eq13 = R2 @ K2.T @ P
    mat_eq13 = (K2 @ K2.T + K1 @ K1.T) @ P + lam_ae * torch.eye(d_in, dtype=torch.float64)
    dw_eq13 = torch.linalg.solve(mat_eq13.T, rhs_eq13.T).T
    assert float((dw_ae2 - dw_eq13).norm().item()) < 1e-11, f"AlphaEdit batch-2 diverged from Eq.13: {(dw_ae2 - dw_eq13).norm().item():.3e}"

    # 3. End-to-end synthetic 3-layer transformer test (DummyCausalLM):
    #    resolve_default_edit_layers == [0, 1] (multi-layer distributed edit, leaving layer 2 after l_star=1!)
    be_2l = Backend.dummy(32, 128, seed=7, device="cpu", tokenizer_mode="byte")
    assert resolve_default_edit_layers(be_2l._model_ref) == [0]

    model_3l = DummyCausalLM(d=32, vocab=128, n_layer=3, seed=7).eval()
    enc_byte = lambda s: [min(127, b) for b in s.encode("utf-8", errors="ignore")]
    be = Backend(
        model_3l,
        model_3l.head.weight.detach().float(),
        enc_byte,
        "dummy3-d32-s7",
        "cpu",
        mid_last_fn=model_3l.forward_with_mid,
        multi_mid_last_fn=model_3l.forward_with_multi_mid,
        pad_id=0,
        _model_ref=model_3l,
    )
    layers = resolve_default_edit_layers(be._model_ref)
    assert layers == [0, 1]
    orig_w = {l: get_mlp_down_proj(get_decoder_layers(be._model_ref)[l])[2].weight.detach().clone() for l in layers}

    # Collect low-rank K0 (32 tokens < d_in = 128) -> guarantees exact non-trivial null space!
    pub_texts = ["The river flows east through the quiet northern valley past old bridges."]
    cov_pack = collect_wikitext_mlp_covariances(
        be, pub_texts, layers=layers, max_tokens=32, seq_len=32, batch_size=2, probe_tokens=32
    )
    prompts = [
        "Elena Rostova speaks",
        "Marcus Vance lives in",
        "Kenji plays",
        "Nadia visits",
    ]
    subjects = ["Elena Rostova", "Marcus Vance", "Kenji", "Nadia"]
    targets_new = ["French", "Japan", "tennis", "Norway"]
    targets_true = ["Arabic", "Spain", "hockey", "Egypt"]

    # Base NLL before editing
    with MEMITEditor(
        be,
        C0=cov_pack["C0"],
        layers=layers,
        mom2_update_weight=1.0,
        clamp_norm_factor=2.0,
        v_num_grad_steps=20,
        z_batch_size=4,
    ) as memit:
        base_nll = memit.score_target_pair_nll(prompts, targets_new, targets_true)["nll_new"]
        st_m = memit.fit_sequential(prompts, subjects, targets_new, batch_size=2, record_first_batch_delta=True)
        edited_nll_m = memit.score_target_pair_nll(prompts, targets_new, targets_true)["nll_new"]
        drift_m = memit.measure_preserved_drift(cov_pack["K0_probe"])
        # Editing must meaningfully decrease target NLL!
        assert sum(edited_nll_m) < sum(base_nll) - 0.3, f"MEMIT failed to reduce NLL: {sum(base_nll):.2f} -> {sum(edited_nll_m):.2f}"
        # Sequential unlearning via batch-1 delta subtraction must show non-zero ULP drift vs clean re-edit!
        memit.apply_deltas(st_m["first_batch_delta"], sign=-1.0)
        lp_sub = memit.step0_logprobs_fp64(prompts)
        memit.restore_weights()
        memit.fit_sequential(prompts[2:], subjects[2:], targets_new[2:], batch_size=2)
        lp_clean = memit.step0_logprobs_fp64(prompts)
        assert ulp_distance_fp64(lp_sub, lp_clean) > 0, "Expected non-Abelian sequential drift for MEMIT!"

    # Verify EXACT bit-for-bit weight restoration after MEMIT exits!
    for l in layers:
        w_now = get_mlp_down_proj(get_decoder_layers(be._model_ref)[l])[2].weight.detach()
        assert torch.equal(w_now, orig_w[l]), f"MEMIT mutated base weight at layer {l}!"

    # AlphaEdit on the exact same synthetic transformer + exact exception-safe restore!
    try:
        with AlphaEditEditor(
            be,
            C0=cov_pack["C0"],
            layers=layers,
            clamp_norm_factor=2.0,
            v_num_grad_steps=20,
            z_batch_size=4,
        ) as ae:
            ae.fit_sequential(prompts, subjects, targets_new, batch_size=2)
            edited_nll_a = ae.score_target_pair_nll(prompts, targets_new, targets_true)["nll_new"]
            drift_a = ae.measure_preserved_drift(cov_pack["K0_probe"])
            assert sum(edited_nll_a) < sum(base_nll) - 0.3, f"AlphaEdit failed to reduce NLL: {sum(base_nll):.2f} -> {sum(edited_nll_a):.2f}"
            # Exact null-space preservation on K0_probe (at fp32 nn.Linear cast eps ~4e-8, >1,000x below MEMIT!)
            assert drift_a["max_preserved_drift_ratio"] < 1e-6, f"AlphaEdit violated K0 null space: {drift_a}"
            assert drift_a["mean_preserved_drift_ratio"] < 1e-2 * drift_m["mean_preserved_drift_ratio"]
            raise RuntimeError("simulated crash inside AlphaEdit context")
    except RuntimeError as err:
        assert "simulated crash" in str(err)

    # Verify EXACT bit-for-bit weight restoration even after exception!
    for l in layers:
        w_now = get_mlp_down_proj(get_decoder_layers(be._model_ref)[l])[2].weight.detach()
        assert torch.equal(w_now, orig_w[l]), f"AlphaEdit failed to restore weight at layer {l} after exception!"


def test_stage4_multi_architecture_detection_and_tokenizer_hygiene():
    """Verify multi-architecture layer detection (Qwen2, Llama-3.1, Mistral, GPT-NeoX, Dummy),
    SentencePiece + GPT-2 byte-BPE table building, BOS prompt encoding, and subject localization."""
    # Build minimal structural stubs matching Qwen2 / Llama / Mistral / GPT-NeoX
    class _MLP(nn.Module):
        def __init__(self, attr: str, d_in: int, d_out: int):
            super().__init__()
            setattr(self, attr, nn.Linear(d_in, d_out, bias=False))

    class _Block(nn.Module):
        def __init__(self, attr: str, d_in: int, d_out: int):
            super().__init__()
            self.mlp = _MLP(attr, d_in, d_out)

    class _Body(nn.Module):
        def __init__(self, n_layers: int, attr: str, d_in: int, d_out: int):
            super().__init__()
            self.layers = nn.ModuleList([_Block(attr, d_in, d_out) for _ in range(n_layers)])

    class _Qwen2OrLlamaOrMistral(nn.Module):
        def __init__(self, n_layers: int):
            super().__init__()
            self.model = _Body(n_layers, "down_proj", 32, 16)

    class _GPTNeoX(nn.Module):
        def __init__(self, n_layers: int):
            super().__init__()
            self.gpt_neox = _Body(n_layers, "dense_4h_to_h", 32, 16)

    m_qwen = _Qwen2OrLlamaOrMistral(28)
    m_llama = _Qwen2OrLlamaOrMistral(32)
    m_mistral = _Qwen2OrLlamaOrMistral(32)
    m_neox = _GPTNeoX(24)

    for m in (m_qwen, m_llama, m_mistral):
        assert get_decoder_body(m) is m.model
        assert len(get_decoder_layers(m)) == len(m.model.layers)
        parent, attr, lin = get_mlp_down_proj(get_decoder_layers(m)[4])
        assert parent is m.model.layers[4].mlp and attr == "down_proj" and isinstance(lin, nn.Linear)
        assert resolve_default_edit_layers(m) == [4, 5, 6, 7, 8]

    assert get_decoder_body(m_neox) is m_neox.gpt_neox
    _, attr_nx, lin_nx = get_mlp_down_proj(get_decoder_layers(m_neox)[4])
    assert attr_nx == "dense_4h_to_h" and isinstance(lin_nx, nn.Linear)
    assert resolve_default_edit_layers(m_neox) == [4, 5, 6, 7, 8]

    # Verify SequentialLoRAEditor attaches and cleanly removes across Llama/Mistral mock model
    be_stub = Backend(
        hidden_fn=lambda ids, attention_mask=None: torch.zeros(ids.shape[0], ids.shape[1], 16),
        W_out=torch.zeros(64, 16),
        encode=lambda s: [1, 2],
        name="mock-llama-3.1-8b",
        device="cpu",
        pad_id=0,
        bos_id=128000,
        eos_ids=frozenset({128001, 128008, 128009}),
        _model_ref=m_llama,
    )
    orig_down = m_llama.model.layers[-1].mlp.down_proj
    lora = SequentialLoRAEditor(be_stub, rank=4, n_edit_layers=4).attach()
    assert m_llama.model.layers[-1].mlp.down_proj is not orig_down
    assert len(lora._patched) == 4
    lora.remove()
    assert m_llama.model.layers[-1].mlp.down_proj is orig_down

    # Verify BOS prompt encoding keeps `.encode()` BOS-free while `.encode_prompt()` prepends BOS once
    assert be_stub.encode(" France") == [1, 2]
    assert be_stub.encode_prompt("Hello") == [128000, 1, 2]
    assert be_stub.eos_ids == frozenset({128001, 128008, 128009})

    # Verify SentencePiece `▁` + `<0xHH>` raw byte fallback AND GPT-2 `Ġ` byte BPE decoding
    class _FakeTok:
        all_special_ids = [0, 1, 2]

        def get_vocab(self):
            return {
                "<unk>": 0,
                "<s>": 1,
                "</s>": 2,
                "ĠFrance": 3,
                "▁Paris": 4,
                "<0x0A>": 5,
                "<0x20>": 6,
            }

    t2b, b2t = build_hf_token_byte_tables(_FakeTok(), 10)
    assert t2b[1] == b""  # special BOS skipped
    assert t2b[3] == b" France"
    assert t2b[4] == b" Paris"
    assert t2b[5] == b"\n"
    assert t2b[6] == b" "
    assert 3 in b2t[b" France"] and 4 in b2t[b" Paris"] and 5 in b2t[b"\n"]

    # Verify exact subject last-token localization WITH BOS prepended AND split multi-byte UTF-8!
    be_bos = Backend.dummy(16, 257, seed=1, device="cpu", tokenizer_mode="byte")
    be_bos.bos_id = 256
    # Map token IDs 0..255 to single raw bytes b'\x00'..b'\xff' (simulating byte-level BPE splitting
    # multi-byte UTF-8 characters like 'è' -> [0xc3, 0xa8], 'ç' -> [0xc3, 0xa7], 'ã' -> [0xc3, 0xa3]!)
    be_bos._tid_to_bytes = [bytes([i]) for i in range(256)] + [b""]
    be_bos.encode = lambda s: list(s.encode("utf-8"))

    p = "The mother tongue of Danielle Darrieux is"
    pids = be_bos.encode_prompt(p)
    assert pids[0] == 256 and len(pids) == 1 + len(p.encode("utf-8"))
    s_idx = find_subject_last_token_idx(be_bos, p, "Danielle Darrieux", pids)
    expected_idx = 1 + len(p[: p.index("Danielle Darrieux") + len("Danielle Darrieux")].encode("utf-8")) - 1
    assert s_idx == expected_idx, f"BOS subject index mismatch: got {s_idx}, expected {expected_idx}"
    assert be_bos.decode_token_bytes(pids[s_idx]) == b"x"

    # Split multi-byte UTF-8 names (where decoding single byte tokens individually returns "")!
    for prompt_u, subj_u, exp_last_byte in [
        ("The mother tongue of Mylène Farmer is", "Mylène Farmer", b"r"),
        ("François Truffaut was born in", "François Truffaut", b"t"),
        ("Château de Chambord is located in", "Château de Chambord", b"d"),
        ("São Paulo is located in the country of", "São Paulo", b"o"),
        ("The birthplace of René is", "René", b"\xa9"),  # 'é' = b'\xc3\xa9' split across 2 tokens!
    ]:
        pids_u = be_bos.encode_prompt(prompt_u)
        idx_u = find_subject_last_token_idx(be_bos, prompt_u, subj_u, pids_u)
        b_end_u = len(prompt_u[: prompt_u.rfind(subj_u) + len(subj_u)].encode("utf-8"))
        assert idx_u == 1 + b_end_u - 1, f"Split UTF-8 misalignment for {subj_u!r}: got {idx_u}, exp {1 + b_end_u - 1}"
        assert be_bos.decode_token_bytes(pids_u[idx_u]) == exp_last_byte


def test_stage4_memit_config_and_checkpoint_resume():
    """Verify MEMIT non-strawman ridge/C0 defaults and `--resume` per-benchmark checkpoint reuse."""
    from experiments.run_public_ke_benchmark import CFG, main as run_public_ke_main

    # Verify non-strawman MEMIT ridge and full-rank C0 budget defaults
    sig_init = inspect.signature(MEMITEditor.__init__)
    sig_solve = inspect.signature(MEMITEditor.solve_closed_form)
    assert sig_init.parameters["cov_ridge_rel"].default == 1e-4
    assert sig_solve.parameters["cov_ridge_rel"].default == 1e-4
    assert CFG["l4"]["we_cov_tokens"] >= 40960
    assert CFG["l4"]["n_train_docs"] >= 64

    # Verify `--resume` reuses pre-populated completed benchmarks without re-running them,
    # while executing any missing benchmarks cleanly!
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "resume_test.json")
        seed_payload = {
            "meta": {
                "suite": "public_ke_benchmark_stage4",
                "mode": "smoke",
                "model_requested": "dummy-d64-s0",
                "seed": 0,
                "blind_prompt_only": True,
                "zero_oracle_hops": True,
                "is_synthetic": True,
            },
            "results": {
                "1_counterfact": {"gate": {"passed": True, "rule": "sentinel"}, "sentinel_tag": "reused_cf"},
                "2_zsre": {"gate": {"passed": True, "rule": "sentinel"}, "sentinel_tag": "reused_zsre"},
            },
            "errors": {},
            "tracebacks": {},
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(seed_payload, f)

        rc = run_public_ke_main(
            ["--mode", "smoke", "--device", "cpu", "--seed", "0", "--resume", "--out", out_path]
        )
        assert rc == 0, f"Resume run failed with rc={rc}"
        resumed = json.loads(open(out_path, encoding="utf-8").read())
        assert resumed["verdict"]["overall"] == "PASS"
        assert resumed["meta"]["resumed_benchmarks"] == ["1_counterfact", "2_zsre"]
        # Reused sentinels must be preserved untouched while missing 3_mquake_cf_3k ran fresh!
        assert resumed["results"]["1_counterfact"]["sentinel_tag"] == "reused_cf"
        assert resumed["results"]["2_zsre"]["sentinel_tag"] == "reused_zsre"
        assert "multi_hop" in resumed["results"]["3_mquake_cf_3k"]

        # Running `--resume` a second time when all 3 are complete skips model load cleanly!
        rc2 = run_public_ke_main(
            ["--mode", "smoke", "--device", "cpu", "--seed", "0", "--resume", "--out", out_path]
        )
        assert rc2 == 0
        resumed2 = json.loads(open(out_path, encoding="utf-8").read())
        assert resumed2["meta"]["resumed_benchmarks"] == ["1_counterfact", "2_zsre", "3_mquake_cf_3k"]
        assert resumed2["verdict"]["overall"] == "PASS"


def test_stage4_l4_cpu_fallback_parity():
    """Verify L4-VRAM-safe CPU fallback device selector and exact numerical parity (< 1e-6)
    between CPU-fallback and standard execution paths for MEMIT & AlphaEdit."""
    import eb_cme_sidecar.weight_editors as we_mod

    gib = 1024 ** 3
    orig_is_avail = torch.cuda.is_available
    orig_mem_info = torch.cuda.mem_get_info
    orig_empty_cache = torch.cuda.empty_cache
    try:
        torch.cuda.is_available = lambda: True
        torch.cuda.empty_cache = lambda: None

        # Simulate Colab L4 (22.03 GiB total, 4.38 GiB free) -> MUST select CPU for eigh AND 7B/8B solves!
        torch.cuda.mem_get_info = lambda _dev=None: (int(4.38 * gib), int(22.03 * gib))
        qwen_c0_bytes = 18944 * 18944 * 4
        llama_c0_bytes = 14336 * 14336 * 4
        assert we_mod._choose_linalg_device(torch.device("cuda"), max(8 * gib, 6 * qwen_c0_bytes), min_total_vram_gb=32.0).type == "cpu"
        assert we_mod._choose_linalg_device(torch.device("cuda"), max(8 * gib, 6 * llama_c0_bytes), min_total_vram_gb=32.0).type == "cpu"
        assert we_mod._choose_linalg_device(torch.device("cuda"), 4 * qwen_c0_bytes + int(1.5 * gib)).type == "cpu"
        assert we_mod._choose_linalg_device(torch.device("cuda"), 4 * llama_c0_bytes + int(1.5 * gib)).type == "cpu"

        # Simulate A100-40GB (40 GiB total, 24 GiB free) -> selects CUDA for both eigh and layer solves!
        torch.cuda.mem_get_info = lambda _dev=None: (int(24.0 * gib), int(40.0 * gib))
        assert we_mod._choose_linalg_device(torch.device("cuda"), max(8 * gib, 6 * qwen_c0_bytes), min_total_vram_gb=32.0).type == "cuda"
        assert we_mod._choose_linalg_device(torch.device("cuda"), 4 * qwen_c0_bytes + int(1.5 * gib)).type == "cuda"
        # Explicit force_cpu always overrides to CPU
        assert we_mod._choose_linalg_device(torch.device("cuda"), 1024, force_cpu=True).type == "cpu"
    finally:
        torch.cuda.is_available = orig_is_avail
        torch.cuda.mem_get_info = orig_mem_info
        torch.cuda.empty_cache = orig_empty_cache

    # Exact parity check (< 1e-6) between force_linalg_cpu=True and force_linalg_cpu=False (fp32 AND fp64!)
    model_3l = DummyCausalLM(d=32, vocab=128, n_layer=3, seed=19).eval()
    enc_byte = lambda s: [min(127, b) for b in s.encode("utf-8", errors="ignore")]
    be = Backend(
        model_3l,
        model_3l.head.weight.detach().float(),
        enc_byte,
        "dummy3-l4-parity",
        "cpu",
        mid_last_fn=model_3l.forward_with_mid,
        multi_mid_last_fn=model_3l.forward_with_multi_mid,
        pad_id=0,
        _model_ref=model_3l,
    )
    layers = resolve_default_edit_layers(model_3l)
    pub_texts = ["The river flows east through the quiet northern valley past old bridges."]
    cov = collect_wikitext_mlp_covariances(be, pub_texts, layers=layers, max_tokens=32, seq_len=32, batch_size=2, probe_tokens=32)
    prompts = ["Elena Rostova speaks", "Marcus Vance lives in"]
    subjects = ["Elena Rostova", "Marcus Vance"]
    targets_new = ["French", "Japan"]

    for dt in (torch.float32, torch.float64):
        with MEMITEditor(be, C0=cov["C0"], layers=layers, mom2_update_weight=5.0, v_num_grad_steps=6, solve_dtype=dt, force_linalg_cpu=False) as m_std:
            m_std.fit_sequential(prompts, subjects, targets_new, batch_size=2)
            d_m_std = m_std.get_current_deltas()
            lp_m_std = m_std.step0_logprobs_fp64(prompts)
        with MEMITEditor(be, C0=cov["C0"], layers=layers, mom2_update_weight=5.0, v_num_grad_steps=6, solve_dtype=dt, force_linalg_cpu=True) as m_cpu:
            m_cpu.fit_sequential(prompts, subjects, targets_new, batch_size=2)
            d_m_cpu = m_cpu.get_current_deltas()
            lp_m_cpu = m_cpu.step0_logprobs_fp64(prompts)
        for l in layers:
            assert float((d_m_std[l] - d_m_cpu[l]).abs().max().item()) < 1e-6
        assert float((lp_m_std - lp_m_cpu).abs().max().item()) < 1e-6

        with AlphaEditEditor(be, C0=cov["C0"], layers=layers, v_num_grad_steps=6, solve_dtype=dt, force_linalg_cpu=False) as a_std:
            a_std.fit_sequential(prompts, subjects, targets_new, batch_size=2)
            d_a_std = a_std.get_current_deltas()
            lp_a_std = a_std.step0_logprobs_fp64(prompts)
        with AlphaEditEditor(be, C0=cov["C0"], layers=layers, v_num_grad_steps=6, solve_dtype=dt, force_linalg_cpu=True) as a_cpu:
            a_cpu.fit_sequential(prompts, subjects, targets_new, batch_size=2)
            d_a_cpu = a_cpu.get_current_deltas()
            lp_a_cpu = a_cpu.step0_logprobs_fp64(prompts)
            assert all(v == "cpu" for v in a_cpu.null_stats["eigh_devices"].values())
        for l in layers:
            assert float((d_a_std[l] - d_a_cpu[l]).abs().max().item()) < 1e-6
        assert float((lp_a_std - lp_a_cpu).abs().max().item()) < 1e-6


def test_stage4_extreme_value_val_calibration_and_10k_safeguard():
    """Verify the zero-test-leakage 10k-scale safeguard:
    (a) General-English `'i'` stopword hygiene blocks first-person prose collisions with
        titles like `'When I Was 17'` while preserving Roman numerals (`'World War I'`,
        `'Elizabeth I'`) and single-letter model suffixes (`'Ford Model A'`).
    (b) Dual-channel Yoneda-Fisher next-token cosine check rejects high-`cos_mid` / near-zero-`cos_yon`
        WikiText prose collisions AND same-entity different-relation collisions (e.g. Count Basie
        P1303 vs P136) while passing true paraphrases.
    (c) Store-size extreme-value margin `sqrt(log(max(1, N / ev_n0)))` has ZERO shift for
        `N <= ev_n0`, strictly tightens for `N > ev_n0` (mimicking `2k -> 10k`), AND preserves
        exact `0-ULP` unlearning (`max_abs_diff == 0.0`, `max_ulp_diff == 0`, `w_sum_ulp_diff == 0`)
        even when unlearning across `N > ev_n0`!
    (d) Val-only `calibrate_gate` applies finite-sample extreme-value safety factor (`3.0x` for
        `n_val <= 256`, smoothly tightening to `1.5x` at `n_val >= 1024`), scales `min_w_crit`
        with `ev_scale` for `N > ev_n0`, and matches cached `val_features` bit-for-bit.
    (e) `CFG["l4"]` uses `>= 32` WikiText-2 validation docs (`>= 1024` val prefixes), and fast
        `--only-cf-10k` / `--benchmarks` / `--no-rag` CLI modes pass cleanly end-to-end on CPU!
    """
    from experiments.run_public_ke_benchmark import CFG, main as run_public_ke_main

    # (a) First-person pronoun `'i'` stopword hygiene vs Roman numerals / model suffixes
    fiber = ClauseFocusedEntityFiber(r_ent=256, seed=11)
    assert [x[0] for x in fiber.extract_entity_spans_with_ranges("World War I is located in")[0]] == ["World War I"]
    assert [x[0] for x in fiber.extract_entity_spans_with_ranges("Elizabeth I was queen of")[0]] == ["Elizabeth I"]
    assert [x[0] for x in fiber.extract_entity_spans_with_ranges("Ford Model A is made by")[0]] == ["Ford Model A"]
    assert [x[0] for x in fiber.extract_entity_spans_with_ranges("I remember stopping where I bought books")[0]] == []
    cos_i_title = float(
        fiber.encode_text_only("I remember stopping someplace where I bought two books on")
        @ fiber.encode_text_only("When I Was 17 is to debut on")
    )
    assert cos_i_title < 0.84, f"First-person prose collided with 'When I Was 17': cos={cos_i_title:.4f}"

    # (b) & (c) Dual-channel Yoneda next-token filter + store-size extreme-value scaling + 0-ULP unlearning!
    be = Backend.dummy(32, 128, seed=53, device="cpu", tokenizer_mode="byte")
    pub_docs = [
        "The northern mountain bridge connected the harbor to the coastal railway station.",
        "Archivists stored maritime journals and botanical maps inside the stone library.",
    ] * 8
    d_mid = 20
    d_yon = 32
    d_rel = d_mid + d_yon
    sc = PublicKESidecar(
        be,
        r_ent=64,
        d_mid=d_mid,
        d_sig=32,
        n_trees=12,
        cos_e_min=0.84,
        ent_margin=0.08,
        cos_r_min=0.16,
        cos_r_hi=0.34,
        cos_yon_min=0.02,
        cos_yon_hi=0.16,
        ev_n0=10,
        ev_c_r=0.02,
        ev_c_y=0.05,
        gamma_e=18.0,
        gamma_a=7.0,
        w_yoneda=0.50,
        yoneda_tau=1.0,
        seed=53,
    ).fit_public_calibrators(pub_docs, pub_docs[:12], batch_size=8)
    # Match synthetic [d_mid || d_yon] split cleanly to the fitted public PCA rank
    d_mid = int(sc.rel_proj[1].shape[1])
    d_rel = d_mid + d_yon
    sc.public_mu_rel = torch.zeros(d_rel, dtype=torch.float64)

    g = torch.Generator().manual_seed(55)
    e0 = F.normalize(torch.randn(1, 64, generator=g), dim=-1)
    m0 = F.normalize(torch.randn(1, d_mid, generator=g), dim=-1)
    y0 = F.normalize(torch.randn(1, d_yon, generator=g), dim=-1)
    m_orth = torch.randn(1, d_mid, generator=g)
    m_orth = F.normalize(m_orth - (m_orth @ m0.T) * m0, dim=-1)
    y_orth = torch.randn(1, d_yon, generator=g)
    y_orth = F.normalize(y_orth - (y_orth @ y0.T) * y0, dim=-1)

    def make_r(cm: float, cy: float) -> torch.Tensor:
        rm = F.normalize(cm * m0 + math.sqrt(max(0.0, 1.0 - cm * cm)) * m_orth, dim=-1)
        ry = F.normalize(cy * y0 + math.sqrt(max(0.0, 1.0 - cy * cy)) * y_orth, dim=-1)
        return F.normalize(torch.cat([math.sqrt(0.5) * rm, math.sqrt(0.5) * ry], dim=-1), dim=-1)

    r0 = make_r(1.0, 1.0)
    # Build 50-item store (5x ev_n0=10 -> mimics 2k -> 10k exact log(5) extreme-value scaling!)
    e_bg = F.normalize(torch.randn(49, 64, generator=g), dim=-1)
    r_bg = F.normalize(torch.randn(49, d_rel, generator=g), dim=-1)
    E_50 = torch.cat([e0, e_bg], dim=0)
    R_50 = torch.cat([r0, r_bg], dim=0)
    H_50 = torch.randn(50, be.d, generator=g)
    tgts_50 = ["French"] + [f"City{k}" for k in range(49)]

    # Probe queries sharing exact entity e0:
    # q_true: true paraphrase (cm=0.50, cy=0.35 -> cr=0.425, passes BOTH at N<=ev_n0 and N=5*ev_n0!)
    # q_mid_only: WikiText topic collision (cm=0.74, cy=0.00 -> cr=0.37, REJECTED by dual-channel Yoneda!)
    # q_ev_border: same-entity diff-relation Count-Basie-like (cm=0.62, cy=0.056 -> cr=0.338):
    #   PASSES at N=10 (ev=0, cy_eff=0.020), REJECTED at N=50 (ev=sqrt(log 5)=1.269, cy_eff=0.083)!
    Eq_p = torch.cat([e0, e0, e0], dim=0)
    Rq_p = torch.cat([make_r(0.50, 0.35), make_r(0.74, 0.00), make_r(0.62, 0.056)], dim=0)

    # First check N = 10 == ev_n0 (zero EV shift!)
    sc.adapt_precomputed(E_50[:10], R_50[:10], tgts_50[:10])
    cal_small = sc.calibrate_gate(
        [], val_features={"E": F.normalize(torch.randn(64, 64, generator=g), dim=-1), "R": F.normalize(torch.randn(64, d_rel, generator=g), dim=-1)}
    )
    assert abs(cal_small["ev_scale"] - 0.0) < 1e-12
    assert abs(cal_small["ev_val_mult"] - 3.0) < 1e-12
    assert abs(cal_small["w_crit"] - 2.0) < 1e-12
    _, pack_10 = sc.query_candidates_from_features(Eq_p, Rq_p, gated=True)
    assert pack_10[0][0] > 0.90, f"True paraphrase failed at N=ev_n0: {pack_10[0]}"
    assert pack_10[1][0] == 0.0, f"High-cos_mid / zero-cos_yon WikiText collision not blocked: {pack_10[1]}"
    assert pack_10[2][0] > 0.50, f"Borderline query expected active at N=ev_n0 (ev=0): {pack_10[2]}"

    # Now scale to N = 50 = 5 * ev_n0 (exact 2k -> 10k extreme-value factor sqrt(log 5)!)
    sc.adapt_precomputed(E_50[10:], R_50[10:], tgts_50[10:])
    val_1024 = {
        "E": F.normalize(torch.randn(1024, 64, generator=g), dim=-1),
        "R": F.normalize(torch.randn(1024, d_rel, generator=g), dim=-1),
    }
    cal_large = sc.calibrate_gate([], val_features=val_1024)
    assert abs(cal_large["ev_scale"] - math.sqrt(math.log(5.0))) < 1e-12
    assert abs(cal_large["ev_val_mult"] - 1.5) < 1e-12
    assert cal_large["w_crit"] >= 2.0 * (1.0 + 0.15 * math.sqrt(math.log(5.0))) - 1e-12
    _, pack_50 = sc.query_candidates_from_features(Eq_p, Rq_p, gated=True)
    assert pack_50[0][0] > 0.90, f"True paraphrase failed at 5x scale: {pack_50[0]}"
    assert pack_50[1][0] == 0.0, f"WikiText mid-only collision leaked at 5x scale: {pack_50[1]}"
    assert pack_50[2][0] == 0.0, f"Count-Basie-like cy=0.056 collision NOT blocked at 5x scale: {pack_50[2]}"

    # Verify EXACT 0-ULP unlearning across N = 50 -> 45 (still above ev_n0=10 -> tests dynamic N_active EV parity!)
    sc.unlearn_precomputed(E_50[1:6], R_50[1:6], tgts_50[1:6])
    probe_idx = torch.tensor([0, 1, 2, 3, 6, 7, 25, 49], dtype=torch.long)
    lp_u, w_u, pack_u = sc.step0_logprobs_from_features(
        H_50[probe_idx], E_50[probe_idx], R_50[probe_idx], gated=True, exact_fp64=True
    )
    sc_clean = sc.clone_calibrators_empty()
    keep_E = torch.cat([E_50[:1], E_50[6:]], dim=0)
    keep_R = torch.cat([R_50[:1], R_50[6:]], dim=0)
    keep_t = tgts_50[:1] + tgts_50[6:]
    sc_clean.adapt_precomputed(keep_E, keep_R, keep_t)
    lp_c, w_c, _ = sc_clean.step0_logprobs_from_features(
        H_50[probe_idx], E_50[probe_idx], R_50[probe_idx], gated=True, exact_fp64=True
    )
    assert float((lp_u - lp_c).abs().max().item()) == 0.0
    assert ulp_distance_fp64(lp_u, lp_c) == 0
    assert ulp_distance_fp64(w_u, w_c) == 0
    assert all(pack_u[k][0] == 0.0 for k in (1, 2, 3))
    assert all(pack_u[k][0] > 0.9 for k in (0, 4, 5, 6, 7))

    # (d) Exact parity between calibrate_gate(val_prompts) and calibrate_gate(val_prompts, val_features=...)
    sc_p = PublicKESidecar(be, r_ent=64, d_mid=20, d_sig=32, n_trees=6, seed=59).fit_public_calibrators(
        pub_docs, pub_docs[:10], batch_size=8
    )
    sc_p.adapt(["Elena Rostova speaks", "Marcus Vance lives in"], ["French", "Japan"], batch_size=4)
    cached_vf = sc_p.extract_features(pub_docs[:8], batch_size=8)
    c1 = sc_p.calibrate_gate(pub_docs[:8], batch_size=8)
    c2 = sc_p.calibrate_gate(pub_docs[:8], batch_size=8, val_features=cached_vf)
    assert c1 == c2, f"Cached val_features calibration drifted: {c1} vs {c2}"

    # (e) Expanded L4 validation budget & fast `--only-cf-10k` CPU smoke CLI verification!
    assert CFG["l4"]["n_val_docs"] >= 32
    assert CFG["l4"]["n_val_prefixes"] >= 1024
    with tempfile.TemporaryDirectory() as td:
        out_cf10k = os.path.join(td, "cf10k_only.json")
        rc = run_public_ke_main(["--mode", "smoke", "--device", "cpu", "--seed", "0", "--only-cf-10k", "--out", out_cf10k])
        assert rc == 0, f"--only-cf-10k smoke failed with rc={rc}"
        payload = json.loads(open(out_cf10k, encoding="utf-8").read())
        assert payload["verdict"]["overall"] == "PASS"
        assert list(payload["results"].keys()) == ["1_counterfact"]
        assert payload["meta"]["flags"]["only_cf_10k"] is True
        assert payload["meta"]["flags"]["run_memit"] is False
        assert payload["meta"]["flags"]["run_alphaedit"] is False
        assert payload["meta"]["flags"]["run_lora"] is False
        assert payload["meta"]["flags"]["run_rag"] is False
        assert payload["meta"]["flags"]["run_scale_10k"] is True
        cf10 = payload["results"]["1_counterfact"]
        assert cf10["baselines"] == {}
        assert cf10["counterfact_10k_scale"]["zero_ulp_unlearning"]["max_ulp_diff"] == 0
        assert cf10["counterfact_10k_scale"]["gate_calibration_val"]["n_val"] > 0


def test_stage4_zero_leakage_and_prior_results_preserved():
    """Verify blind API contract, zero test leakage, and all prior result JSONs preserved intact."""
    for method_name in ("query_candidates", "score_target_pair_nll", "generate_greedy_batched"):
        sig = inspect.signature(getattr(PublicKESidecar, method_name))
        for forbidden in ("subject", "subjects", "relation_id", "case_id", "single_hops"):
            assert forbidden not in sig.parameters

    # Prior results JSON files MUST stay intact and non-empty!
    for fname in (
        "kill_test_v4_results.json",
        "public_ke_benchmark_results.json",
        "public_ke_benchmark_v2_results.json",
        "public_ke_benchmark_stage4_qwen_results.json",
        "public_ke_benchmark_stage4_llama_results.json",
    ):
        fpath = os.path.join(ROOT, "results", fname)
        assert os.path.isfile(fpath) and os.path.getsize(fpath) > 1000, f"Prior artifact missing/corrupted: {fpath}"


if __name__ == "__main__":
    t0 = time.perf_counter()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} Stage-4 upgrade tests passed in {time.perf_counter() - t0:.2f}s")
