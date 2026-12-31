"""CPU-only offline smoke & invariant tests for the Public LLM KE Benchmark Suite.

Strictly CPU-only, ZERO network/HuggingFace downloads, < 20s, < 1 GB RAM:
  1. CounterFact / zsRE / MQuAKE metric math, harmonic mean S, and answer alias matching.
  2. Strict blind prompt-only inference contract (NO subject/relation_id accepted at query time)
     and distractor-prefixed paraphrase / neighborhood isolation on real English structures.
  3. Exact 0-ULP unlearning (`max_abs_diff == 0.0`, `max_ulp_diff == 0`) on `PublicKESidecar`
     with multi-token arbitrary targets and multi-batch sequential insertion.
  4. Zero-oracle iterative multi-hop Chain-of-Edits (`MultiHopSidecarReasoner`) on 2/3/4-hop
     MQuAKE chains with deterministic subquestion-proposing mock LLM.
  5. Honest verdict guard (fails loudly on synthetic-in-l4, time_capped, errors, missing gates)
     and real-mode fail-loud guard (never silently falls back to synthetic data!).
  6. End-to-end `experiments/run_public_ke_benchmark.py --mode smoke --device cpu` execution.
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

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eb_cme_sidecar import (  # noqa: E402
    Backend,
    ClauseFocusedEntityFiber,
    MultiHopSidecarReasoner,
    PublicKESidecar,
    answer_matches,
    load_counterfact,
    load_mquake,
    load_zsre,
    normalize_answer,
    ulp_distance_fp64,
)
from eb_cme_sidecar.public_ke_adapter import (  # noqa: E402
    _MQUAKE_CONCISE_QA_PREFIX,
    _MQUAKE_DECOMP_PREFIX,
    _extract_concise_entity_answer,
    _question_to_declarative_bridge,
)
from experiments.run_public_ke_benchmark import (  # noqa: E402
    compute_counterfact_metrics,
    compute_public_ke_verdict,
    harmonic_mean,
    main as run_public_ke_main,
)


def test_public_ke_metric_math_and_answer_matching():
    # Exact Meng et al. CounterFact metric math
    es_new = [0.01, 0.02, 5.0, 0.05]
    es_true = [4.0, 3.0, 0.1, 2.0]
    ps_new = [0.1, 4.0]
    ps_true = [3.0, 0.2]
    ns_new = [5.0, 4.0, 0.2, 6.0]
    ns_true = [0.1, 0.3, 4.0, 0.1]
    m = compute_counterfact_metrics(es_new, es_true, ps_new, ps_true, ns_new, ns_true)
    assert abs(m["efficacy_score_ES"] - 0.75) < 1e-12
    assert abs(m["paraphrase_score_PS"] - 0.50) < 1e-12
    assert abs(m["neighborhood_specificity_NS"] - 0.75) < 1e-12
    expected_hm = 3.0 / (1.0 / 0.75 + 1.0 / 0.50 + 1.0 / 0.75)
    assert abs(m["harmonic_mean_S"] - expected_hm) < 1e-12
    assert harmonic_mean([0.0, 1.0, 1.0]) == 0.0
    assert m["efficacy_magnitude_EM"] > 0.0
    assert m["neighborhood_magnitude_NM"] > 0.0

    # Standard zsRE / MQuAKE answer normalization & alias matching
    assert normalize_answer("The University of Michigan!") == "university of michigan"
    assert answer_matches("Kolinda Grabar-Kitarović.", "Kolinda Grabar-Kitarović", ["Grabar-Kitarović"])
    assert answer_matches("The answer is Grabar-Kitarović", "Kolinda Grabar-Kitarović", ["Grabar-Kitarović"])
    assert not answer_matches("Donald Trump", "Kolinda Grabar-Kitarović", ["Grabar-Kitarović"])


def test_blind_clause_focused_entity_fiber_and_contract():
    # Verify blind API contract: query_candidates / score_target_pair_nll / generate_greedy_batched
    # MUST NOT accept subject or relation_id parameters!
    for method_name in ("query_candidates", "score_target_pair_nll", "generate_greedy_batched"):
        sig = inspect.signature(getattr(PublicKESidecar, method_name))
        for forbidden in ("subject", "subjects", "relation_id", "case_id", "single_hops"):
            assert forbidden not in sig.parameters, f"{method_name} must be strictly blind (found {forbidden})!"
    assert PublicKESidecar.blind_prompt_only is True
    assert MultiHopSidecarReasoner.zero_oracle_hops is True

    # Real CounterFact distractor-prefixed paraphrases vs neighborhoods + zsRE + MQuAKE lowercase entities
    fiber = ClauseFocusedEntityFiber(r_ent=256, seed=0).fit_idf(
        [
            "The country of France has Paris as its capital and Europe as continent.",
            "Universities and languages across Spain, Italy, and Japan are documented.",
        ]
        * 10
    )
    e_src = fiber.encode_text_only("The mother tongue of Danielle Darrieux is")
    e_para1 = fiber.encode_text_only("Shayna does this and Yossel goes still and dies. Danielle Darrieux, a native")
    e_para2 = fiber.encode_text_only("An album was recorded for Capitol Nashville but never released. Danielle Darrieux spoke the language")
    e_nb = fiber.encode_text_only("The mother tongue of Léon Blum is")
    assert float(e_src @ e_para1) > 0.99, f"Distractor prefix leaked into entity fiber: {float(e_src @ e_para1):.4f}"
    assert float(e_src @ e_para2) > 0.99, f"Distractor prefix leaked into entity fiber: {float(e_src @ e_para2):.4f}"
    assert float(e_src @ e_nb) < 0.35, f"Neighborhood entity collided: {float(e_src @ e_nb):.4f}"

    # Question + short pronoun tail ("... Lyon? It is")
    e_lyon = fiber.encode_text_only("What is the twin city of Lyon? It is")
    e_lyon_p = fiber.encode_text_only("Overall, however, critics liked the style. Lyon is a twin city of")
    assert float(e_lyon @ e_lyon_p) > 0.99

    # zsRE QA format + loc rejection
    e_zsrc = fiber.encode_text_only("Question: What university did Watts Humphrey attend?\nAnswer:")
    e_zrep = fiber.encode_text_only("Question: What university did Watts Humphrey take part in?\nAnswer:")
    e_zloc = fiber.encode_text_only("Question: nq question: who played desmond doss father in hacksaw ridge\nAnswer:")
    assert float(e_zsrc @ e_zrep) > 0.99
    assert float(e_zsrc @ e_zloc) < 0.35

    # MQuAKE lowercase entity ("basketball")
    e_b1 = fiber.encode_text_only("Question: Which country was basketball created in?\nAnswer:")
    e_b2 = fiber.encode_text_only("basketball was created in the country of")
    assert float(e_b1 @ e_b2) > 0.95


def test_public_ke_sidecar_0ulp_unlearning_and_multitoken():
    be = Backend.dummy(32, 128, seed=3, device="cpu", tokenizer_mode="byte")
    pub_docs = [
        "The north wind crossed the valley bridge near the harbor and station.",
        "Council members visited the archive library and museum in autumn.",
    ] * 8
    sc = PublicKESidecar(be, r_ent=64, d_mid=24, d_sig=32, n_trees=6, seed=5).fit_public_calibrators(
        pub_docs, pub_docs[:12], batch_size=8
    )

    cf_recs, meta = load_counterfact(n=16, seed=0, synthetic_smoke=True)
    assert meta["is_synthetic"] is True
    prompts = [r["requested_rewrite"]["prompt"].format(r["requested_rewrite"]["subject"]) for r in cf_recs]
    targets = [r["requested_rewrite"]["target_new"]["str"] for r in cf_recs]

    # Sequential multi-batch insertion (4 batches of 4)
    H_l, E_l, R_l = [], [], []
    for s0 in range(0, 16, 4):
        out = sc.adapt(prompts[s0 : s0 + 4], targets[s0 : s0 + 4], batch_size=8)
        H_l.append(out["features"]["last_h"])
        E_l.append(out["features"]["E"])
        R_l.append(out["features"]["R"])
    H_all = torch.cat(H_l, dim=0)
    E_all = torch.cat(E_l, dim=0)
    R_all = torch.cat(R_l, dim=0)
    sc.calibrate_gate(pub_docs[:8], batch_size=8)

    # Multi-token greedy generation on stored facts must match targets!
    gen_res = sc.generate_greedy_batched(prompts[:6], max_new_tokens=20, stop_strings=("\n", "."), gated=True, batch_size=8)
    acc = sum(1 for p, g in zip(gen_res["texts"], targets[:6]) if answer_matches(p, g)) / 6.0
    assert acc >= 0.83, f"Multi-token MC-DST recall too low: {acc:.3f}, preds={gen_res['texts']}"
    assert gen_res["mcdst_max_norm_err"] < 1e-12

    # Unlearn 5 edits from 16 -> MUST be EXACT 0-ULP bit-identical to clean 11-edit fit with ZERO private mu_ent/mu_rel leak!
    assert torch.equal(sc.forest.mu_ent.cpu(), sc.public_mu_ent), "forest.mu_ent must stay strictly public!"
    assert torch.equal(sc.forest.mu_rel.cpu(), sc.public_mu_rel), "forest.mu_rel must stay strictly public!"
    sc.unlearn_precomputed(E_all[:5], R_all[:5], targets[:5])
    probe = torch.tensor([0, 1, 2, 4, 5, 6, 9, 12, 15], dtype=torch.long)
    lp_unl, w_unl, pack_unl = sc.step0_logprobs_from_features(
        H_all[probe], E_all[probe], R_all[probe], gated=True, exact_fp64=True
    )

    # Clean retain sidecar uses ONLY public calibrators (NEVER touches forest state or forgotten prompts[:5]!)
    sc_clean = sc.clone_calibrators_empty()
    sc_clean.adapt_precomputed(E_all[5:], R_all[5:], targets[5:])
    assert torch.equal(sc_clean.forest.mu_ent.cpu(), sc.public_mu_ent)
    assert torch.equal(sc_clean.forest.mu_rel.cpu(), sc.public_mu_rel)
    lp_clean, w_clean, _ = sc_clean.step0_logprobs_from_features(
        H_all[probe], E_all[probe], R_all[probe], gated=True, exact_fp64=True
    )

    assert float((lp_unl - lp_clean).abs().max().item()) == 0.0
    assert ulp_distance_fp64(lp_unl, lp_clean) == 0
    assert ulp_distance_fp64(w_unl, w_clean) == 0
    # Unlearned probes [0, 1, 2, 4] must no longer trigger; retained probes must stay active!
    assert all(pack_unl[i][0] <= 1e-12 for i in range(4))
    assert all(pack_unl[i][0] > 0.5 for i in range(4, len(probe)))

    # Verify B-1 VRAM helper projects ONLY last-token hidden state [B, d] -> [B, V] (never [B, T, V]!)
    class _StubOut:
        def __init__(self, h, kv):
            self.last_hidden_state = h
            self.past_key_values = kv

    class _StubBody:
        def __call__(self, input_ids, attention_mask, position_ids, past_key_values, use_cache):
            B, T = input_ids.shape
            return _StubOut(torch.randn(B, T, be.d), ("kv_ok", T))

    class _StubHFModel:
        def __init__(self):
            self.model = _StubBody()

        def __call__(self, *args, **kwargs):
            raise AssertionError("Must call decoder body directly, never full model lm_head over all T tokens!")

    ids_s = torch.ones((4, 32), dtype=torch.long)
    mask_s = torch.ones((4, 32), dtype=torch.long)
    pos_s = torch.arange(32)[None, :].expand(4, -1)
    z_last, kv_out = PublicKESidecar._hf_last_token_logits_cached(_StubHFModel(), be, ids_s, mask_s, pos_s, None)
    assert tuple(z_last.shape) == (4, be.vocab) and kv_out == ("kv_ok", 32)


def test_multihop_zero_oracle_chain_of_edits():
    """Verify MultiHopSidecarReasoner chains edited + unedited parametric hops cleanly without oracle hops."""
    be = Backend.dummy(32, 128, seed=11, device="cpu", tokenizer_mode="byte")
    pub_docs = [
        "Countries in Europe and Asia have capitals, languages, and leaders.",
        "Sports like tennis and basketball originated in different nations.",
    ] * 8
    sc = PublicKESidecar(be, r_ent=64, d_mid=24, d_sig=32, n_trees=6, seed=11).fit_public_calibrators(
        pub_docs, pub_docs[:12], batch_size=8
    )

    mq_recs, meta = load_mquake(n=6, seed=0, synthetic_smoke=True)
    assert meta["hop_counts"] == {2: 2, 3: 2, 4: 2}
    two_hop_recs = [r for r in mq_recs if len(r["single_hops"]) == 2]
    edit_p, edit_t = [], []
    parametric_capitals = {
        "france": "Paris", "japan": "Tokyo", "brazil": "Brasilia", "norway": "Oslo",
        "egypt": "Cairo", "spain": "Madrid", "greece": "Athens", "canada": "Ottawa",
        "italy": "Rome", "sweden": "Stockholm",
    }
    for r in two_hop_recs:
        for rw in r["requested_rewrite"]:
            edit_p.append(f"Question: {rw['question']}\nAnswer:")
            edit_t.append(rw["target_new"]["str"])
    sc.adapt(edit_p, edit_t, batch_size=8)
    sc.calibrate_gate(pub_docs[:8], batch_size=8)

    def mock_llm_gen(prompts: list[str], max_new_tokens: int, stop_strings: tuple[str, ...]) -> list[str]:
        outs = []
        for p in prompts:
            if p.endswith("\nAnswer:"):
                # Single-hop base parametric LLM (does NOT know the edits -> sidecar MUST override hop 1!)
                if "What is the capital of " in p:
                    country = p.split("What is the capital of ", 1)[1].split("?")[0].strip().lower()
                    outs.append(parametric_capitals.get(country, "Unknown"))
                else:
                    outs.append("OldParametricCountry")
                continue
            # Inspect ONLY the active question block (after the last "Question:" header!)
            active_block = "Question:" + p.rsplit("Question:", 1)[-1]
            lines = active_block.splitlines()
            q_line = lines[0]
            sub_lines = [ln for ln in lines[1:] if ln.startswith("Subanswer:")]
            if lines[-1].strip().startswith("Final answer:"):
                outs.append(sub_lines[-1].split("Subanswer:", 1)[1].strip() if sub_lines else "")
            elif not sub_lines:
                person = q_line.split("where ", 1)[1].split(" holds")[0].strip()
                outs.append(f"Subquestion: What is the country of citizenship of {person}?")
            elif len(sub_lines) == 1:
                country = sub_lines[0].split("Subanswer:", 1)[1].strip()
                outs.append(f"Subquestion: What is the capital of {country}?")
            else:
                cap = sub_lines[-1].split("Subanswer:", 1)[1].strip()
                outs.append(f"Final answer: {cap}")
        return outs

    reasoner = MultiHopSidecarReasoner(be, sidecar=sc, max_hops=4, gen_fn=mock_llm_gen)
    res = reasoner.answer_questions_batched([r["questions"][0] for r in two_hop_recs], gated=True, batch_size=4)
    assert res["zero_oracle_hops"] is True
    assert all(h >= 1 for h in res["sidecar_hits"]), f"Expected blind sidecar hit on hop 1: {res}"
    for pred, rec in zip(res["answers"], two_hop_recs):
        assert answer_matches(pred, rec["new_answer"], rec.get("new_answer_alias")), (
            f"Multi-hop mismatch: pred={pred!r} vs expected={rec['new_answer']!r}, traces={res['traces_sample']}"
        )


def test_honest_verdict_and_no_silent_synthetic_fallback():
    benches = ["1_counterfact", "2_zsre", "3_mquake_cf_3k"]
    ok_res = {b: {"gate": {"passed": True}} for b in benches}
    meta_l4 = {"blind_prompt_only": True, "zero_oracle_hops": True, "is_synthetic": False}
    assert compute_public_ke_verdict(ok_res, {}, benches, False, "l4", meta_l4)["overall"] == "PASS"
    assert compute_public_ke_verdict(ok_res, {}, benches, True, "l4", meta_l4)["overall"] == "KILL"
    assert compute_public_ke_verdict(ok_res, {"2_zsre": "err"}, benches, False, "l4", meta_l4)["overall"] == "KILL"
    # Synthetic data in l4 mode MUST NEVER PASS!
    meta_bad = {"blind_prompt_only": True, "zero_oracle_hops": True, "is_synthetic": True}
    assert compute_public_ke_verdict(ok_res, {}, benches, False, "l4", meta_bad)["overall"] == "KILL"
    # Non-blind mode MUST NEVER PASS!
    meta_nonblind = {"blind_prompt_only": False, "zero_oracle_hops": True, "is_synthetic": False}
    assert compute_public_ke_verdict(ok_res, {}, benches, False, "l4", meta_nonblind)["overall"] == "KILL"
    # Real-mode loader must fail loudly (NEVER silently fall back to synthetic!) using offline stubbed urlopen
    import eb_cme_sidecar.public_datasets as pd_mod

    orig_urlopen = pd_mod.urllib.request.urlopen
    orig_sleep = pd_mod.time.sleep

    def _offline_fail(*args, **kwargs):
        raise OSError("offline unit test: simulated network failure")

    pd_mod.urllib.request.urlopen = _offline_fail
    pd_mod.time.sleep = lambda _s: None
    try:
        with tempfile.TemporaryDirectory() as td:
            try:
                pd_mod.load_counterfact(n=4, synthetic_smoke=False, cache_dir=td)
                raise AssertionError("load_counterfact(synthetic_smoke=False) MUST NOT silently fall back!")
            except RuntimeError as err:
                assert "NEVER silently falling back" in str(err)
    finally:
        pd_mod.urllib.request.urlopen = orig_urlopen
        pd_mod.time.sleep = orig_sleep


def test_stage3_entity_isolation_and_val_gate_calibration():
    """Stage-3 regression test: 10k-scale entity isolation, same-entity multi-relation unlearning
    (`forget_reversion_rate == 1.0`, `0-ULP`), and strict val-only `w_crit >= 3 * val_w_max` gate."""
    fiber = ClauseFocusedEntityFiber(r_ent=256, seed=0)

    # Distinct entities differing by numbers, years, titles, foreign articles, or lowercase modifiers
    distinct_pairs = [
        ("Nevada State Route 535 is in", "Nevada State Route 599, in"),
        ("2000 Summer Paralympics was held in", "1976 Summer Paralympics was held in"),
        ("Internet Explorer 10 is developed by", "Internet Explorer 5 is developed by"),
        ("Final Fantasy Legend III was created by", "Final Fantasy Legend II was created by"),
        ("The genre of La fiamma is", "La fanciulla del West was created in"),
        ("Sex and the City debuted on", "The original language of The Second Sex is"),
        ("Which city is the headquarter of University of Essex located in?", "Essex is located in"),
        ("Ford Model A is produced by", "Ford Model T is produced by"),
        ("Which sport is first baseman associated with?", "Which sport is second baseman associated with?"),
        ("Which country was acoustic music created in?", "Which country was country music created in?"),
    ]
    for a, b in distinct_pairs:
        cos_ab = float(fiber.encode_text_only(a) @ fiber.encode_text_only(b))
        assert cos_ab < 0.84, f"Distinct entities collided (cos={cos_ab:.4f}): {a!r} vs {b!r}"

    # Wh-contraction + middle-initial paraphrase invariance (zsRE / MQuAKE)
    assert float(
        fiber.encode_text_only("Question: Where did Michael Harbottle study or work?\nAnswer:")
        @ fiber.encode_text_only("Question: Where'd Michael Harbottle learn or work?\nAnswer:")
    ) > 0.99
    sp_init = [x[0] for x in fiber.extract_entity_spans_with_ranges("Which war was Delbert L. Bristol in?")[0]]
    assert sp_init == ["Delbert L Bristol"], f"Middle initial split unexpectedly: {sp_init}"

    # Same-entity different-relation unlearning isolation (simulating CF-10k Count Basie P1303 vs P136)
    be = Backend.dummy(32, 128, seed=17, device="cpu", tokenizer_mode="byte")
    pub_docs = [
        "The mountain river crossed the quiet harbor near northern cliffs in spring.",
        "Archivists cataloged historical scrolls and botanical drawings in the hall.",
    ] * 8
    sc = PublicKESidecar(
        be, r_ent=64, d_mid=24, d_sig=32, n_trees=12, cos_e_min=0.84, ent_margin=0.08, cos_r_min=0.25,
        gamma_e=26.0, gamma_a=13.0, seed=17
    ).fit_public_calibrators(pub_docs, pub_docs[:12], batch_size=8)

    g = torch.Generator().manual_seed(17)
    d_r = int(sc.public_mu_rel.shape[0])
    e_same = torch.nn.functional.normalize(torch.randn(1, 64, generator=g), dim=-1)
    e_other = torch.nn.functional.normalize(torch.randn(18, 64, generator=g), dim=-1)
    # Build 2 orthogonal relation vectors on the SAME entity + 18 distinct entities
    r1 = torch.nn.functional.normalize(torch.randn(1, d_r, generator=g), dim=-1)
    r2_raw = torch.randn(1, d_r, generator=g)
    r2 = torch.nn.functional.normalize(r2_raw - (r2_raw @ r1.T) * r1, dim=-1)
    r_other = torch.nn.functional.normalize(torch.randn(18, d_r, generator=g), dim=-1)

    E_all = torch.cat([e_same, e_same, e_other], dim=0)
    R_all = torch.cat([r1, r2, r_other], dim=0)
    H_all = torch.randn(20, be.d, generator=g)
    tgts = [f"Target{i}" for i in range(20)]
    sc.adapt_precomputed(E_all, R_all, tgts)
    cal = sc.calibrate_gate(pub_docs[:8], batch_size=8)
    assert cal["w_crit"] >= max(2.0, 3.0 * cal["val_w_max"] - 1e-12)

    # Unlearn edit 0 (e_same, r1) while retaining edit 1 (e_same, r2)!
    sc.unlearn_precomputed(E_all[:1], R_all[:1], tgts[:1])
    lp_u, w_u, pack_u = sc.step0_logprobs_from_features(H_all[:4], E_all[:4], R_all[:4], gated=True, exact_fp64=True)
    # Edit 0 must NOT cross-trigger onto edit 1 (same entity, orthogonal relation!), while edits 1..3 remain active!
    assert pack_u[0][0] <= 1e-12, f"Unlearned same-entity diff-relation edit falsely triggered: {pack_u[0]}, w={w_u[0].item()}"
    assert all(pack_u[k][0] > 0.5 for k in (1, 2, 3))

    # Exact 0-ULP verification vs clean retain fit!
    sc_clean = sc.clone_calibrators_empty()
    sc_clean.adapt_precomputed(E_all[1:], R_all[1:], tgts[1:])
    lp_c, w_c, _ = sc_clean.step0_logprobs_from_features(H_all[:4], E_all[:4], R_all[:4], gated=True, exact_fp64=True)
    assert float((lp_u - lp_c).abs().max().item()) == 0.0
    assert ulp_distance_fp64(lp_u, lp_c) == 0
    assert ulp_distance_fp64(w_u, w_c) == 0


def test_stage3_zsre_step0_stop_and_nested_decoding():
    """Stage-3 regression test: 1-token MC-DST targets MUST stop cleanly at Step 0 even when
    unrelated top-k runners-up are multi-token (prevents 'PhilippinesHuman:' suffix corruption!),
    while prefix-nested ('New' vs 'New Zealand') and long multi-token targets still decode cleanly."""
    # Direct trajectory-completion logic check (1-token + prefix-nested!)
    assert PublicKESidecar._is_completed_mcdst_trajectory((10,), [(10,), (20, 21, 22, 23)], [0.999, 0.001]) is True
    # Nested: 'New' winning -> stop at 'New' even though 'New Zealand' is low-prob runner-up
    assert PublicKESidecar._is_completed_mcdst_trajectory((10,), [(10,), (10, 11)], [0.998, 0.002]) is True
    # Nested: 'New Zealand' winning -> DO NOT stop at 'New', keep decoding!
    assert PublicKESidecar._is_completed_mcdst_trajectory((10,), [(10, 11), (10,)], [0.998, 0.002]) is False
    assert PublicKESidecar._is_completed_mcdst_trajectory((10, 11), [(10, 11), (10,)], [0.998, 0.002]) is True

    # End-to-end decoding with bpe_like tokenizer where " Paris" is 1 token and " Port Royal" is multi-token!
    be = Backend.dummy(32, 200, seed=29, device="cpu", tokenizer_mode="bpe_like")
    pub_docs = [
        "The north wind crossed the valley bridge near the harbor and station.",
        "Council members visited the archive library and museum in autumn.",
    ] * 8
    sc = PublicKESidecar(be, r_ent=64, d_mid=24, d_sig=32, n_trees=6, seed=29).fit_public_calibrators(
        pub_docs, pub_docs[:10], batch_size=8
    )
    prompts = [
        "Question: What city did Elena Rostova move to?\nAnswer:",
        "Question: Which port did Marcus Vance sail from?\nAnswer:",
        "Question: What long organization did Kenji Takahashi lead?\nAnswer:",
    ]
    targets = [
        "Par",  # 1-token in dummy bpe_like (" Pa" + "r"? wait: " Par" is 2 tokens; let's check single-token " Pa"!)
        "Port Royal",
        "International Organization for Standards",
    ]
    # Pick a genuine 1-token target in dummy bpe_like (" Pa" -> single merge token!)
    t_1tok = "Pa"
    assert len(be.encode(" " + t_1tok)) == 1
    targets[0] = t_1tok
    sc.adapt(prompts, targets, batch_size=8)
    sc.calibrate_gate(pub_docs[:8], batch_size=8)

    # Bias base LM head strongly toward 'H' (ord('H')) so any failure to stop at Step 0 would append "HHHH..."!
    with torch.no_grad():
        be.W_out[ord("H")] = be.W_out[ord("H")] + 15.0 * be.W_out.norm(dim=-1).mean()
        be._model_ref.head.weight.copy_(be.W_out)

    # Even with max_new_tokens=12, 1-token target MUST stop at Step 0 (exact "Pa", ZERO "H" suffix!)
    # AND long target (> 12 byte tokens!) MUST decode completely without truncating!
    out = sc.generate_greedy_batched(prompts, max_new_tokens=12, stop_strings=("\n",), gated=True, batch_size=4)
    assert out["texts"][0] == t_1tok, f"1-token target failed to stop at Step 0: got {out['texts'][0]!r}"
    assert answer_matches(out["texts"][1], targets[1]), f"Multi-token target mismatch: {out['texts'][1]!r}"
    assert answer_matches(out["texts"][2], targets[2]), f"Long (>12 tok) target truncated: {out['texts'][2]!r}"


def test_stage3_multihop_concise_chaining_and_loop_guard():
    """Stage-3 regression test: entity answer post-parser, syntactic declarative bridge,
    repeated-subquestion loop guard, and verbose base-answer multi-hop chaining."""
    # Post-parser cleaning on actual Stage-2 verbose failure patterns
    assert _extract_concise_entity_answer("the capital city of montenegro is podgorica. podgorica is the") == "podgorica"
    assert _extract_concise_entity_answer("Podgorica is the capital of Montenegro.") == "Podgorica"
    assert _extract_concise_entity_answer("Mylène Farmer is fluent in French and can speak, write, and sign") == "French"
    assert _extract_concise_entity_answer("Subanswer: Podgorica") == "Podgorica"
    assert _extract_concise_entity_answer("The answer is United States of America.") == "United States of America"
    assert _extract_concise_entity_answer("Michael D. Higgins") == "Michael D. Higgins"
    assert "trust every Subanswer" in _MQUAKE_DECOMP_PREFIX
    assert "bare entity name" in _MQUAKE_CONCISE_QA_PREFIX

    # Declarative bridge conversions
    assert _question_to_declarative_bridge("Who performed Jean-Luc Picard?") == "Jean-Luc Picard was performed by"
    assert _question_to_declarative_bridge("What is the country of citizenship of Roy Greenslade?") == "Roy Greenslade is a citizen of"
    assert _question_to_declarative_bridge("What is the capital of Montenegro?") == "The capital of Montenegro is"

    # End-to-end dual-form bridge + verbose base hop + loop guard test!
    be = Backend.dummy(32, 128, seed=31, device="cpu", tokenizer_mode="byte")
    pub_docs = [
        "European and Asian nations have distinct capitals, sports, and official languages.",
        "Historic archives list universities, cities, and biographies of authors.",
    ] * 8
    sc = PublicKESidecar(be, r_ent=64, d_mid=24, d_sig=32, n_trees=6, seed=31).fit_public_calibrators(
        pub_docs, pub_docs[:10], batch_size=8
    )
    # Store ONLY the declarative cloze form -> verifies dual-form declarative bridge triggers blind sidecar!
    sc.adapt(["Elena Rostova is a citizen of"], ["Norway"], batch_size=4)
    sc.calibrate_gate(pub_docs[:8], batch_size=8)

    calls = {"loop_n": 0}

    def verbose_and_loop_gen(prompts: list[str], max_new_tokens: int, stop_strings: tuple[str, ...]) -> list[str]:
        outs = []
        for p in prompts:
            if p.endswith("\nAnswer:"):
                # Verbose base model on unedited hop 2!
                if "capital of Norway" in p:
                    outs.append("The capital city of Norway is Oslo. Oslo is the largest city.")
                else:
                    outs.append("OldWrongCountry")
                continue
            active = "Question:" + p.rsplit("Question:", 1)[-1]
            sub_lines = [ln for ln in active.splitlines() if ln.startswith("Subanswer:")]
            if "loop test" in active.lower():
                calls["loop_n"] += 1
                # Keep asking the exact same subquestion repeatedly -> loop guard must break cleanly!
                outs.append("Subquestion: What is the country of citizenship of Elena Rostova?")
            elif not sub_lines:
                outs.append("Subquestion: What is the country of citizenship of Elena Rostova?")
            elif len(sub_lines) == 1:
                country = sub_lines[0].split("Subanswer:", 1)[1].strip()
                outs.append(f"Subquestion: What is the capital of {country}?")
            else:
                cap = sub_lines[-1].split("Subanswer:", 1)[1].strip()
                outs.append(f"Final answer: {cap}")
        return outs

    reasoner = MultiHopSidecarReasoner(be, sidecar=sc, max_hops=5, gen_fn=verbose_and_loop_gen)
    res = reasoner.answer_questions_batched(
        [
            "What is the capital of the country where Elena Rostova holds citizenship?",
            "Loop test question for Elena Rostova?",
        ],
        gated=True,
        batch_size=4,
    )
    assert res["zero_oracle_hops"] is True
    assert res["sidecar_hits"][0] >= 1, f"Declarative bridge should trigger sidecar: {res}"
    assert answer_matches(res["answers"][0], "Oslo"), f"Verbose base hop chaining failed: {res}"
    # Loop guard must break on hop 2 (after 1 hop executed, repeat detected!) instead of burning all 5 hops!
    assert res["hops_used"][1] == 1 and res["answers"][1] == "Norway", f"Loop guard failed: {res}"


def test_end_to_end_smoke_runner():
    with tempfile.TemporaryDirectory() as td:
        out_path = os.path.join(td, "public_ke_smoke_out.json")
        rc = run_public_ke_main(["--mode", "smoke", "--device", "cpu", "--seed", "0", "--out", out_path])
        assert rc == 0, f"Smoke runner returned non-zero exit code {rc}"
        data = json.loads(open(out_path, encoding="utf-8").read())
        assert data["verdict"]["overall"] == "PASS", f"Smoke verdict failed: {data['verdict']}"
        assert data["meta"]["blind_prompt_only"] is True
        assert data["meta"]["zero_oracle_hops"] is True
        cf = data["results"]["1_counterfact"]
        assert cf["counterfact_2k"]["zero_ulp_unlearning"]["max_ulp_diff"] == 0
        assert cf["counterfact_2k"]["zero_ulp_unlearning"]["max_abs_diff"] == 0.0
        assert cf["counterfact_10k_scale"]["zero_ulp_unlearning"]["max_ulp_diff"] == 0
        assert "sequential_lora" in cf["baselines"] and "bm25_dense_rag" in cf["baselines"]
        assert "memit_500" in cf["baselines"] and "alphaedit_500" in cf["baselines"]
        assert "sequential_unlearning" in cf["baselines"]["memit_500"]
        assert "sequential_unlearning" in cf["baselines"]["alphaedit_500"]
        assert "unified_operating_point" in data["meta"]
        zs = data["results"]["2_zsre"]
        assert zs["zero_ulp_unlearning"]["max_ulp_diff"] == 0
        mq = data["results"]["3_mquake_cf_3k"]
        assert set(mq["multi_hop"]["eb_cme_sidecar"]["by_hop"].keys()) == {"2_hop", "3_hop", "4_hop"}


if __name__ == "__main__":
    t0 = time.perf_counter()
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"{len(tests)} public KE smoke tests passed in {time.perf_counter() - t0:.2f}s")
