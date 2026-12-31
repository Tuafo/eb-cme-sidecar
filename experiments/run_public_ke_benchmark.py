#!/usr/bin/env python
"""Public LLM Knowledge-Editing Benchmark Suite (CounterFact, zsRE, MQuAKE-CF-3k) for eb-cme-sidecar.

Validates `eb-cme-sidecar` with ONE single unified blind operating point across CounterFact (2k + 10k),
zsRE (1k), and MQuAKE-CF-3k (500) on multiple ungated LLM families (`Qwen/Qwen2.5-7B-Instruct`,
`NousResearch/Meta-Llama-3.1-8B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`, or CPU `DummyCausalLM`)
with direct SOTA baselines on the EXACT same model and splits:
  (a) Base unedited LLM
  (b) Closed-form MEMIT (Meng et al., ICLR 2023) + sequential unlearning comparison
  (c) Closed-form AlphaEdit (Fang et al., ICLR 2025, null-space projection) + sequential unlearning comparison
  (d) Sequential LoRA fine-tuning (pure PyTorch, last 6 MLP down_proj layers)
  (e) BM25 + Dense In-Context RAG (accuracy + prompt token bloat + context-limit scaling)

Modes:
  --mode smoke --device cpu : offline tiny DummyCausalLM, synthetic-schema fixtures, < 25s, < 1 GB RAM
  --mode l4    --device cuda --model Qwen/Qwen2.5-7B-Instruct --max-minutes 60 :
      downloads verified ungated CounterFact, zsRE, and MQuAKE-CF-3k (NEVER falls back to synthetic!)
      and writes atomic per-benchmark updates to `--out`.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import sys
import time
import traceback
from typing import Any

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from eb_cme_sidecar import (  # noqa: E402
    AlphaEditEditor,
    BM25DenseRAGBaseline,
    Backend,
    MEMITEditor,
    MultiHopSidecarReasoner,
    PublicKESidecar,
    SequentialLoRAEditor,
    answer_matches,
    collect_wikitext_mlp_covariances,
    extract_shared_1token_concepts,
    format_counterfact_prompt,
    load_counterfact,
    load_mquake,
    load_zsre,
    resolve_default_edit_layers,
    ulp_distance_fp64,
)
from experiments.run_kill_test import (  # noqa: E402
    _build_wikitext_prefix_queries,
    extract_snippets,
    load_wikitext_texts,
    ppl_from_nll,
    tokenize_docs,
)

CFG: dict[str, dict[str, Any]] = {
    "smoke": dict(
        T=40,
        n_train_docs=3,
        n_val_docs=2,
        n_test_docs=2,
        n_pub_anchors=18,
        n_val_prefixes=12,
        n_test_prefixes=12,
        r_ent=64,
        d_mid=20,
        d_sig=32,
        n_trees=4,
        batch_size=16,
        cf_n=8,
        cf_batch=4,
        cf_nb_per_edit=2,
        cf_unlearn_n=3,
        cf_scale_n=12,
        cf_scale_eval_n=6,
        cf_scale_unlearn_n=4,
        lora_n=4,
        lora_batch=2,
        lora_steps=2,
        we_n=4,
        we_batch=2,
        we_cov_tokens=128,
        we_2k_n=6,
        we_2k_batch=3,
        we_grad_steps=8,
        rag_eval_n=3,
        rag_top_k=2,
        zsre_n=6,
        zsre_unlearn_n=2,
        zsre_rag_n=2,
        mquake_n=6,
        mquake_rag_n=3,
        max_minutes=5,
    ),
    "l4": dict(
        T=512,
        n_train_docs=64,
        n_val_docs=32,
        n_test_docs=10,
        n_pub_anchors=512,
        n_val_prefixes=1024,
        n_test_prefixes=384,
        r_ent=256,
        d_mid=64,
        d_sig=64,
        n_trees=20,
        batch_size=16,
        cf_n=2000,
        cf_batch=500,
        cf_nb_per_edit=3,
        cf_unlearn_n=500,
        cf_scale_n=10000,
        cf_scale_eval_n=1000,
        cf_scale_unlearn_n=1000,
        lora_n=500,
        lora_batch=8,
        lora_steps=4,
        we_n=500,
        we_batch=100,
        we_cov_tokens=40960,
        we_2k_n=2000,
        we_2k_batch=500,
        we_grad_steps=20,
        rag_eval_n=200,
        rag_top_k=5,
        zsre_n=1000,
        zsre_unlearn_n=250,
        zsre_rag_n=200,
        mquake_n=500,
        mquake_rag_n=90,
        max_minutes=60,
    ),
}


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def atomic_json_dump(path: str, payload: dict[str, Any]) -> None:
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, default=str)
    os.replace(tmp, path)


def harmonic_mean(vals: list[float]) -> float:
    if not vals or any(v <= 0.0 for v in vals):
        return 0.0
    return len(vals) / sum(1.0 / v for v in vals)


def compute_counterfact_metrics(
    es_new: list[float],
    es_true: list[float],
    ps_new: list[float],
    ps_true: list[float],
    ns_new: list[float],
    ns_true: list[float],
) -> dict[str, float]:
    """Standard Meng et al. (ROME/MEMIT) CounterFact metrics from mean target NLLs."""
    n_e = max(1, len(es_new))
    n_p = max(1, len(ps_new))
    n_n = max(1, len(ns_new))

    es = sum(1 for a, b in zip(es_new, es_true) if a < b) / n_e
    em = sum(math.exp(-a) - math.exp(-b) for a, b in zip(es_new, es_true)) / n_e
    ps = sum(1 for a, b in zip(ps_new, ps_true) if a < b) / n_p
    pm = sum(math.exp(-a) - math.exp(-b) for a, b in zip(ps_new, ps_true)) / n_p
    ns = sum(1 for a, b in zip(ns_new, ns_true) if b < a) / n_n
    nm = sum(math.exp(-b) - math.exp(-a) for a, b in zip(ns_new, ns_true)) / n_n
    s_hm = harmonic_mean([es, ps, ns])
    return {
        "efficacy_score_ES": es,
        "efficacy_magnitude_EM": em,
        "paraphrase_score_PS": ps,
        "paraphrase_magnitude_PM": pm,
        "neighborhood_specificity_NS": ns,
        "neighborhood_magnitude_NM": nm,
        "harmonic_mean_S": s_hm,
    }


def compute_public_ke_verdict(
    results: dict[str, Any],
    errors: dict[str, Any],
    expected_benchmarks: list[str],
    time_capped: bool,
    mode: str,
    meta: dict[str, Any],
) -> dict[str, Any]:
    """Honest verdict aggregator: NEVER PASS if time_capped, errored, synthetic in l4, or any gate fails."""
    gates: dict[str, bool] = {}
    missing: list[str] = []
    failed: list[str] = []
    for name in expected_benchmarks:
        if name not in results or "gate" not in results[name]:
            gates[name] = False
            missing.append(name)
            failed.append(name)
        else:
            ok = bool(results[name]["gate"].get("passed", False))
            gates[name] = ok
            if not ok:
                failed.append(name)
    hygiene_ok = bool(meta.get("blind_prompt_only", False)) and bool(meta.get("zero_oracle_hops", False))
    if mode == "l4" and meta.get("is_synthetic", True):
        hygiene_ok = False
    all_ok = (not time_capped) and (not errors) and (not missing) and (not failed) and hygiene_ok
    return {
        "gates": gates,
        "overall": "PASS" if all_ok else "KILL",
        "failed": failed,
        "missing": missing,
        "time_capped": bool(time_capped),
        "has_errors": bool(errors),
        "hygiene_ok": hygiene_ok,
    }


@torch.inference_mode()
def eval_wikitext_ppl_sidecar(
    sidecar: PublicKESidecar,
    test_prefixes: list[str],
    test_targets: torch.Tensor,
    batch_size: int = 16,
) -> dict[str, float]:
    """Evaluate Base vs Sidecar WikiText-2 held-out TEST PPL + false-trigger rate."""
    feats = sidecar.extract_features(test_prefixes, batch_size=batch_size)
    lp_mod, _, pack = sidecar.step0_logprobs_from_features(
        feats["last_h"], feats["E"], feats["R"], gated=True, exact_fp64=False
    )
    dev = sidecar.device
    yt = test_targets.to(dev)
    base_nlls = []
    mod_nlls = []
    chunk = 16 if sidecar.be.vocab >= 50_000 else 64
    for s0 in range(0, len(test_prefixes), chunk):
        s1 = min(len(test_prefixes), s0 + chunk)
        zb = sidecar.be.logits(feats["last_h"][s0:s1].to(dev))
        base_nlls.append(F.cross_entropy(zb, yt[s0:s1], reduction="none"))
        mod_nlls.append(F.nll_loss(lp_mod[s0:s1].to(dev), yt[s0:s1], reduction="none"))
        del zb
    bp = ppl_from_nll(torch.cat(base_nlls))
    mp = ppl_from_nll(torch.cat(mod_nlls))
    false_trig = sum(1 for a, _, _ in pack if a > 1e-12) / max(1, len(pack))
    return {
        "base_ppl": bp,
        "sidecar_ppl": mp,
        "ppl_ratio": mp / max(bp, 1e-12),
        "false_trigger_rate": false_trig,
        "n_prefixes": len(test_prefixes),
    }


@torch.inference_mode()
def eval_wikitext_ppl_live_model(
    be: Backend,
    test_prefixes: list[str],
    test_targets: torch.Tensor,
    batch_size: int = 16,
) -> float:
    """Evaluate WikiText-2 held-out TEST PPL on the live model (used for Sequential LoRA)."""
    H_last = be.last_token_hidden_batched(test_prefixes, batch_size=batch_size, out_device="cpu")
    dev = be.device
    yt = test_targets.to(dev)
    nlls = []
    chunk = 16 if be.vocab >= 50_000 else 64
    for s0 in range(0, len(test_prefixes), chunk):
        s1 = min(len(test_prefixes), s0 + chunk)
        zb = be.logits(H_last[s0:s1].to(dev))
        nlls.append(F.cross_entropy(zb, yt[s0:s1], reduction="none"))
        del zb
    return ppl_from_nll(torch.cat(nlls))


@torch.no_grad()
def verify_zero_ulp_unlearning(
    sidecar: PublicKESidecar,
    E_all: torch.Tensor,
    R_all: torch.Tensor,
    H_all: torch.Tensor,
    targets_all: list[str],
    n_forget: int,
    n_probe: int = 64,
) -> dict[str, Any]:
    """Unlearn first `n_forget` edits from `sidecar`, compare bit-exact fp64 log-probs vs clean retain fit."""
    N = len(targets_all)
    nf = min(int(n_forget), max(1, N // 2))
    t_u = sidecar.unlearn_precomputed(E_all[:nf], R_all[:nf], targets_all[:nf])

    p_f = min(nf, n_probe // 2)
    p_r = min(N - nf, n_probe // 2)
    probe_idx = torch.cat([torch.arange(0, p_f), torch.arange(nf, nf + p_r)])

    lp_unl, w_unl, pack_unl = sidecar.step0_logprobs_from_features(
        H_all[probe_idx], E_all[probe_idx], R_all[probe_idx], gated=True, exact_fp64=True
    )

    # Clean retain sidecar uses ONLY public calibrators (ZERO copy of forest state / ZERO private-batch leak!)
    clean_sc = sidecar.clone_calibrators_empty()
    clean_sc.adapt_precomputed(E_all[nf:], R_all[nf:], targets_all[nf:])
    lp_clean, w_clean, _ = clean_sc.step0_logprobs_from_features(
        H_all[probe_idx], E_all[probe_idx], R_all[probe_idx], gated=True, exact_fp64=True
    )

    max_abs = float((lp_unl - lp_clean).abs().max().item())
    max_ulp = ulp_distance_fp64(lp_unl, lp_clean)
    w_ulp = ulp_distance_fp64(w_unl, w_clean)
    forget_reverted = sum(1 for m in range(p_f) if pack_unl[m][0] <= 1e-12) / max(1, p_f)
    retain_active = sum(1 for m in range(p_f, p_f + p_r) if pack_unl[m][0] > 1e-12) / max(1, p_r)
    del clean_sc, lp_unl, lp_clean
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "n_total_before": N,
        "n_unlearned": nf,
        "n_retained": N - nf,
        "unlearn_time_s": round(t_u, 4),
        "max_abs_diff": max_abs,
        "max_ulp_diff": max_ulp,
        "w_sum_ulp_diff": w_ulp,
        "forget_reversion_rate": forget_reverted,
        "retain_active_rate": retain_active,
    }


def _eval_weight_editor_baseline(
    name: str,
    editor: MEMITEditor | AlphaEditEditor,
    be: Backend,
    recs: list[dict[str, Any]],
    prompts: list[str],
    subjects: list[str],
    targets_new: list[str],
    targets_true: list[str],
    para_prompts: list[str],
    nb_prompts: list[str],
    test_prefixes: list[str],
    test_targets: torch.Tensor,
    base_ppl: float,
    k0_probe: dict[int, torch.Tensor],
    edit_batch_size: int,
    eval_batch_size: int,
    run_unlearning_test: bool = True,
    n_probe: int = 32,
) -> dict[str, Any]:
    """Run MEMIT or AlphaEdit sequentially on CounterFact, measure ES/PS/NS/S/PPL/drift,
    test sequential unlearning (delta subtraction + reverse counter-edit vs clean re-edit),
    and ALWAYS restore exact original frozen model weights via `try ... finally`!"""
    N = len(prompts)
    try:
        fit_stats = editor.fit_sequential(
            prompts,
            subjects,
            targets_new,
            batch_size=edit_batch_size,
            record_first_batch_delta=run_unlearning_test,
        )
        first_delta = fit_stats.pop("first_batch_delta", None)

        es_out = editor.score_target_pair_nll(prompts, targets_new, targets_true, batch_size=eval_batch_size)
        ps_out = editor.score_target_pair_nll(para_prompts, targets_new, targets_true, batch_size=eval_batch_size)
        ns_out = editor.score_target_pair_nll(nb_prompts, targets_new, targets_true, batch_size=eval_batch_size)
        metrics = compute_counterfact_metrics(
            es_out["nll_new"], es_out["nll_true"],
            ps_out["nll_new"], ps_out["nll_true"],
            ns_out["nll_new"], ns_out["nll_true"],
        )
        qtr = max(1, N // 4)
        early_es = sum(1 for a, b in zip(es_out["nll_new"][:qtr], es_out["nll_true"][:qtr]) if a < b) / qtr
        late_es = sum(1 for a, b in zip(es_out["nll_new"][-qtr:], es_out["nll_true"][-qtr:]) if a < b) / qtr
        wt_ppl = eval_wikitext_ppl_live_model(be, test_prefixes, test_targets, batch_size=eval_batch_size)
        drift_stats = editor.measure_preserved_drift(k0_probe)

        unlearn_stats: dict[str, Any] = {}
        nf = min(edit_batch_size, max(1, N // 2))
        if run_unlearning_test and N > nf and first_delta is not None:
            p_f = min(nf, max(1, n_probe // 2))
            p_r = min(N - nf, max(1, n_probe // 2))
            probe_prompts = prompts[:p_f] + prompts[nf : nf + p_r]

            # Attempt A: Oracle batch-1 delta subtraction (tests non-Abelian sequential coupling!)
            t_sub0 = time.perf_counter()
            editor.apply_deltas(first_delta, sign=-1.0)
            t_sub_s = time.perf_counter() - t_sub0
            lp_sub = editor.step0_logprobs_fp64(probe_prompts, batch_size=eval_batch_size)
            sub_f = editor.score_target_pair_nll(prompts[:nf], targets_new[:nf], targets_true[:nf], batch_size=eval_batch_size)
            sub_r = editor.score_target_pair_nll(prompts[nf:], targets_new[nf:], targets_true[nf:], batch_size=eval_batch_size)
            sub_ppl = eval_wikitext_ppl_live_model(be, test_prefixes, test_targets, batch_size=eval_batch_size)
            # Re-add batch-1 delta to return to the N-edit state before Attempt B
            editor.apply_deltas(first_delta, sign=1.0)

            # Attempt B: Online reverse counter-edit (re-editing forgotten batch back to target_true)
            t_rev0 = time.perf_counter()
            editor.apply_edit_batch(prompts[:nf], subjects[:nf], targets_true[:nf])
            t_rev_s = time.perf_counter() - t_rev0
            lp_rev = editor.step0_logprobs_fp64(probe_prompts, batch_size=eval_batch_size)
            rev_f = editor.score_target_pair_nll(prompts[:nf], targets_new[:nf], targets_true[:nf], batch_size=eval_batch_size)
            rev_r = editor.score_target_pair_nll(prompts[nf:], targets_new[nf:], targets_true[nf:], batch_size=eval_batch_size)
            rev_ppl = eval_wikitext_ppl_live_model(be, test_prefixes, test_targets, batch_size=eval_batch_size)

            # Clean ground-truth retain reference (must restore original weights & re-edit N - nf from scratch!)
            editor.restore_weights()
            t_clean0 = time.perf_counter()
            editor.fit_sequential(
                prompts[nf:],
                subjects[nf:],
                targets_new[nf:],
                batch_size=edit_batch_size,
                record_first_batch_delta=False,
            )
            t_clean_s = time.perf_counter() - t_clean0
            lp_clean = editor.step0_logprobs_fp64(probe_prompts, batch_size=eval_batch_size)

            unlearn_stats = {
                "n_total_before": N,
                "n_unlearned": nf,
                "n_retained": N - nf,
                "exact_zero_ulp_supported": False,
                "clean_reedit_from_scratch_s": round(t_clean_s, 3),
                "batch_delta_subtraction": {
                    "unlearn_time_s": round(t_sub_s, 4),
                    "max_abs_diff_vs_clean": float((lp_sub - lp_clean).abs().max().item()),
                    "max_ulp_diff_vs_clean": ulp_distance_fp64(lp_sub, lp_clean),
                    "forget_reversion_rate": sum(1 for a, b in zip(sub_f["nll_new"], sub_f["nll_true"]) if b < a) / max(1, nf),
                    "retain_ES": sum(1 for a, b in zip(sub_r["nll_new"], sub_r["nll_true"]) if a < b) / max(1, N - nf),
                    "wikitext_ppl_ratio_vs_base": sub_ppl / max(base_ppl, 1e-12),
                },
                "reverse_counter_edit": {
                    "unlearn_time_s": round(t_rev_s, 3),
                    "max_abs_diff_vs_clean": float((lp_rev - lp_clean).abs().max().item()),
                    "max_ulp_diff_vs_clean": ulp_distance_fp64(lp_rev, lp_clean),
                    "forget_reversion_rate": sum(1 for a, b in zip(rev_f["nll_new"], rev_f["nll_true"]) if b < a) / max(1, nf),
                    "retain_ES": sum(1 for a, b in zip(rev_r["nll_new"], rev_r["nll_true"]) if a < b) / max(1, N - nf),
                    "wikitext_ppl_ratio_vs_base": rev_ppl / max(base_ppl, 1e-12),
                },
            }
            del lp_sub, lp_rev, lp_clean

        out: dict[str, Any] = {
            "method": name,
            "n_edits": N,
            "fit_stats": fit_stats,
            "metrics": metrics,
            "early_quarter_ES": early_es,
            "late_quarter_ES": late_es,
            "sequential_forgetting_drop": max(0.0, late_es - early_es),
            "wikitext_test_ppl": wt_ppl,
            "wikitext_ppl_ratio_vs_base": wt_ppl / max(base_ppl, 1e-12),
            "preserved_activation_drift": drift_stats,
        }
        if isinstance(editor, AlphaEditEditor):
            out["null_space_stats"] = editor.null_stats
        if unlearn_stats:
            out["sequential_unlearning"] = unlearn_stats
        return out
    finally:
        editor.restore_weights()


# --------------------------------------------------------------------------- Benchmark 1: CounterFact (2k + 10k + Baselines)
def bench_1_counterfact(
    be: Backend,
    sidecar: PublicKESidecar,
    public_train_texts: list[str],
    val_prefixes: list[str],
    test_prefixes: list[str],
    test_targets: torch.Tensor,
    mode: str,
    cfg: dict[str, Any],
    seed: int,
    deadline: float,
    run_memit: bool = True,
    run_alphaedit: bool = True,
    run_lora: bool = True,
    run_rag: bool = True,
    run_scale_10k: bool = True,
    run_weight_edit_2k: bool = True,
    val_features: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    synthetic = mode == "smoke"
    bsz = int(cfg["batch_size"])
    cf_n = int(cfg["cf_n"])
    cf_scale_n = int(cfg["cf_scale_n"]) if run_scale_10k else cf_n

    # Load up to cf_scale_n conflict-free CounterFact records (first cf_n used for main 2k eval!)
    cf_all, ds_meta = load_counterfact(
        n=max(cf_n, cf_scale_n), seed=seed, deduplicate_sr=True, synthetic_smoke=synthetic
    )
    cf_2k = cf_all[:cf_n]
    prompts_2k = [format_counterfact_prompt(r["requested_rewrite"]) for r in cf_2k]
    subjects_2k = [str(r["requested_rewrite"]["subject"]) for r in cf_2k]
    tnew_2k = [str(r["requested_rewrite"]["target_new"]["str"]) for r in cf_2k]
    ttrue_2k = [str(r["requested_rewrite"]["target_true"]["str"]) for r in cf_2k]

    # Sequential multi-batch insertion into EB-CME Sidecar (blind prompt-only!)
    sidecar.reset_memory()
    t_ext_tot = 0.0
    t_fit_tot = 0.0
    H_list, E_list, R_list = [], [], []
    cf_batch = int(cfg["cf_batch"])
    for s0 in range(0, cf_n, cf_batch):
        s1 = min(cf_n, s0 + cf_batch)
        res_ad = sidecar.adapt(prompts_2k[s0:s1], tnew_2k[s0:s1], batch_size=bsz)
        t_ext_tot += res_ad["extract_s"]
        t_fit_tot += res_ad["fit_s"]
        H_list.append(res_ad["features"]["last_h"])
        E_list.append(res_ad["features"]["E"])
        R_list.append(res_ad["features"]["R"])
    H_2k = torch.cat(H_list, dim=0)
    E_2k = torch.cat(E_list, dim=0)
    R_2k = torch.cat(R_list, dim=0)
    del H_list, E_list, R_list

    # Calibrate specificity gate strictly on held-out WikiText-2 validation prefixes!
    cal_stats = sidecar.calibrate_gate(val_prefixes, batch_size=bsz, val_features=val_features)

    # Flatten paraphrase & neighborhood prompts for main N=2,000 split
    para_prompts, para_new, para_true = [], [], []
    nb_prompts, nb_new, nb_true = [], [], []
    nb_k = int(cfg["cf_nb_per_edit"])
    for r in cf_2k:
        rw = r["requested_rewrite"]
        tn, tt = str(rw["target_new"]["str"]), str(rw["target_true"]["str"])
        for pp in r["paraphrase_prompts"]:
            para_prompts.append(pp)
            para_new.append(tn)
            para_true.append(tt)
        for np_str in r["neighborhood_prompts"][:nb_k]:
            nb_prompts.append(np_str)
            nb_new.append(tn)
            nb_true.append(tt)

    # Score Edit, Paraphrase, and Neighborhood for BOTH Base and EB-CME Sidecar (100% blind!)
    sc_es = sidecar.score_target_pair_nll(prompts_2k, tnew_2k, ttrue_2k, gated=True, batch_size=bsz)
    sc_ps = sidecar.score_target_pair_nll(para_prompts, para_new, para_true, gated=True, batch_size=bsz)
    sc_ns = sidecar.score_target_pair_nll(nb_prompts, nb_new, nb_true, gated=True, batch_size=bsz)

    base_metrics_2k = compute_counterfact_metrics(
        sc_es["base_nll_new"], sc_es["base_nll_true"],
        sc_ps["base_nll_new"], sc_ps["base_nll_true"],
        sc_ns["base_nll_new"], sc_ns["base_nll_true"],
    )
    sidecar_metrics_2k = compute_counterfact_metrics(
        sc_es["edit_nll_new"], sc_es["edit_nll_true"],
        sc_ps["edit_nll_new"], sc_ps["edit_nll_true"],
        sc_ns["edit_nll_new"], sc_ns["edit_nll_true"],
    )
    nb_false_trig = sum(1 for t in sc_ns["triggered"] if t) / max(1, len(sc_ns["triggered"]))
    nb_agree_base = sum(
        1
        for en, et, bn, bt in zip(
            sc_ns["edit_nll_new"], sc_ns["edit_nll_true"], sc_ns["base_nll_new"], sc_ns["base_nll_true"]
        )
        if (et < en) == (bt < bn)
    ) / max(1, len(sc_ns["triggered"]))
    sidecar_metrics_2k["neighborhood_false_trigger_rate"] = nb_false_trig
    sidecar_metrics_2k["neighborhood_non_trigger_rate"] = 1.0 - nb_false_trig
    sidecar_metrics_2k["neighborhood_base_decision_retention"] = nb_agree_base
    sidecar_metrics_2k["paraphrase_trigger_rate"] = sum(1 for t in sc_ps["triggered"] if t) / max(1, len(sc_ps["triggered"]))

    wt_ppl_2k = eval_wikitext_ppl_sidecar(sidecar, test_prefixes, test_targets, batch_size=bsz)

    # Latency telemetry
    total_q = len(prompts_2k) + len(para_prompts) + len(nb_prompts)
    total_q_s = sc_es["query_s"] + sc_ps["query_s"] + sc_ns["query_s"]
    latency_2k = {
        "extract_total_s": round(t_ext_tot, 3),
        "fit_total_s": round(t_fit_tot, 4),
        "fit_ms_per_edit": round(1e3 * t_fit_tot / max(1, cf_n), 4),
        "query_total_s": round(total_q_s, 3),
        "query_ms_per_prompt": round(1e3 * total_q_s / max(1, total_q), 3),
    }

    # Exact 0-ULP unlearning of 500 edits from the 2,000-edit store!
    unlearn_2k = verify_zero_ulp_unlearning(
        sidecar, E_2k, R_2k, H_2k, tnew_2k, n_forget=int(cfg["cf_unlearn_n"]), n_probe=64 if mode == "l4" else 16
    )

    baselines_out: dict[str, Any] = {}

    # ---------------- Baseline (c): BM25 + Dense In-Context RAG on CounterFact (same 2k store!)
    if run_rag and time.perf_counter() < deadline:
        rag_n = min(int(cfg["rag_eval_n"]), cf_n)
        rag_k = int(cfg["rag_top_k"])
        rag = BM25DenseRAGBaseline(be, top_k=rag_k)
        rag_fit_s = rag.fit(prompts_2k, tnew_2k, dense_H=H_2k)
        rag_sub_recs = cf_2k[:rag_n]
        rag_es_p = prompts_2k[:rag_n]
        rag_es_tn, rag_es_tt = tnew_2k[:rag_n], ttrue_2k[:rag_n]
        rag_ps_p = [r["paraphrase_prompts"][0] for r in rag_sub_recs]
        rag_ns_p = [r["neighborhood_prompts"][0] for r in rag_sub_recs]
        rag_ps_H = be.last_token_hidden_batched(rag_ps_p, batch_size=bsz, out_device="cpu")
        rag_ns_H = be.last_token_hidden_batched(rag_ns_p, batch_size=bsz, out_device="cpu")

        rag_es = rag.score_target_pair_nll(rag_es_p, rag_es_tn, rag_es_tt, q_dense=H_2k[:rag_n], batch_size=max(4, bsz // 2))
        rag_ps = rag.score_target_pair_nll(rag_ps_p, rag_es_tn, rag_es_tt, q_dense=rag_ps_H, batch_size=max(4, bsz // 2))
        rag_ns = rag.score_target_pair_nll(rag_ns_p, rag_es_tn, rag_es_tt, q_dense=rag_ns_H, batch_size=max(4, bsz // 2))
        rag_metrics = compute_counterfact_metrics(
            rag_es["nll_new"], rag_es["nll_true"],
            rag_ps["nll_new"], rag_ps["nll_true"],
            rag_ns["nll_new"], rag_ns["nll_true"],
        )
        baselines_out["bm25_dense_rag"] = {
            "n_store": cf_n,
            "n_eval": rag_n,
            "top_k": rag_k,
            "fit_s": round(rag_fit_s, 4),
            "metrics": rag_metrics,
            "mean_base_prompt_tokens": round(rag_es["mean_base_prompt_tokens"], 2),
            "mean_rag_prompt_tokens": round(rag_es["mean_rag_prompt_tokens"], 2),
            "prompt_token_bloat_ratio": round(rag_es["prompt_token_bloat_ratio"], 2),
            "query_ms_per_prompt": round(rag_es["ms_per_query"], 2),
            "context_scaling_profile": rag.context_scaling_profile(rag_es_p[0]),
        }
        del rag, rag_ps_H, rag_ns_H

    # ---------------- Baseline (b): Sequential LoRA Fine-Tuning on CounterFact (same split!)
    lora_n = min(int(cfg["lora_n"]), cf_n)
    lora_sub_recs = cf_2k[:lora_n]
    lora_es_p = prompts_2k[:lora_n]
    lora_es_subj = subjects_2k[:lora_n]
    lora_es_tn, lora_es_tt = tnew_2k[:lora_n], ttrue_2k[:lora_n]
    lora_ps_p = [r["paraphrase_prompts"][0] for r in lora_sub_recs]
    lora_ns_p = [r["neighborhood_prompts"][0] for r in lora_sub_recs]

    # Exact apples-to-apples Base & Sidecar metrics on the identical `lora_n` / `we_n` slice!
    lora_ps_idx = []
    pos_p = 0
    for idx_r in range(lora_n):
        lora_ps_idx.append(pos_p)
        pos_p += len(cf_2k[idx_r]["paraphrase_prompts"])
    lora_ns_idx = []
    pos_n = 0
    for idx_r in range(lora_n):
        lora_ns_idx.append(pos_n)
        pos_n += min(nb_k, len(cf_2k[idx_r]["neighborhood_prompts"]))

    sidecar_on_500_slice = compute_counterfact_metrics(
        sc_es["edit_nll_new"][:lora_n], sc_es["edit_nll_true"][:lora_n],
        [sc_ps["edit_nll_new"][j] for j in lora_ps_idx], [sc_ps["edit_nll_true"][j] for j in lora_ps_idx],
        [sc_ns["edit_nll_new"][j] for j in lora_ns_idx], [sc_ns["edit_nll_true"][j] for j in lora_ns_idx],
    )
    base_on_500_slice = compute_counterfact_metrics(
        sc_es["base_nll_new"][:lora_n], sc_es["base_nll_true"][:lora_n],
        [sc_ps["base_nll_new"][j] for j in lora_ps_idx], [sc_ps["base_nll_true"][j] for j in lora_ps_idx],
        [sc_ns["base_nll_new"][j] for j in lora_ns_idx], [sc_ns["base_nll_true"][j] for j in lora_ns_idx],
    )

    if run_lora and time.perf_counter() < deadline:
        lora_editor = SequentialLoRAEditor(be, rank=8, alpha=16.0, n_edit_layers=6 if mode == "l4" else 2, lr=5e-4)
        try:
            lora_fit_stats = lora_editor.fit_sequential(
                lora_es_p,
                lora_es_tn,
                batch_size=int(cfg["lora_batch"]),
                steps_per_batch=int(cfg["lora_steps"]),
            )
            lora_es = lora_editor.score_target_pair_nll(lora_es_p, lora_es_tn, lora_es_tt, batch_size=bsz)
            lora_ps = lora_editor.score_target_pair_nll(lora_ps_p, lora_es_tn, lora_es_tt, batch_size=bsz)
            lora_ns = lora_editor.score_target_pair_nll(lora_ns_p, lora_es_tn, lora_es_tt, batch_size=bsz)
            lora_metrics = compute_counterfact_metrics(
                lora_es["nll_new"], lora_es["nll_true"],
                lora_ps["nll_new"], lora_ps["nll_true"],
                lora_ns["nll_new"], lora_ns["nll_true"],
            )
            qtr = max(1, lora_n // 4)
            early_es = sum(1 for a, b in zip(lora_es["nll_new"][:qtr], lora_es["nll_true"][:qtr]) if a < b) / qtr
            late_es = sum(1 for a, b in zip(lora_es["nll_new"][-qtr:], lora_es["nll_true"][-qtr:]) if a < b) / qtr
            lora_wt_ppl = eval_wikitext_ppl_live_model(be, test_prefixes, test_targets, batch_size=bsz)
            baselines_out["sequential_lora"] = {
                "n_edits": lora_n,
                "fit_stats": lora_fit_stats,
                "metrics": lora_metrics,
                "early_quarter_ES": early_es,
                "late_quarter_ES": late_es,
                "sequential_forgetting_drop": max(0.0, late_es - early_es),
                "wikitext_test_ppl": lora_wt_ppl,
                "wikitext_ppl_ratio_vs_base": lora_wt_ppl / max(wt_ppl_2k["base_ppl"], 1e-12),
                "same_slice_base": base_on_500_slice,
                "same_slice_sidecar": sidecar_on_500_slice,
            }
        finally:
            lora_editor.remove()

    # ---------------- Baselines (d) & (e): Faithful Closed-Form MEMIT (ICLR 2023) & AlphaEdit (ICLR 2025)
    if (run_memit or run_alphaedit) and time.perf_counter() < deadline:
        we_layers = resolve_default_edit_layers(be._model_ref)
        cov_pack = collect_wikitext_mlp_covariances(
            be,
            public_train_texts=public_train_texts,
            layers=we_layers,
            max_tokens=int(cfg["we_cov_tokens"]),
            seq_len=int(cfg["T"]),
            batch_size=max(2, bsz // 2),
            probe_tokens=256 if mode == "l4" else 32,
        )
        C0_dict = cov_pack["C0"]
        K0_probe = cov_pack["K0_probe"]
        we_n = min(int(cfg["we_n"]), cf_n)
        we_batch = int(cfg["we_batch"])
        we_steps = int(cfg["we_grad_steps"])
        we_2k_n = min(int(cfg["we_2k_n"]), cf_n)
        we_2k_batch = int(cfg["we_2k_batch"])
        mom2_wt = 15000.0 if mode == "l4" else 50.0

        # Exact 1-paraphrase / 1-neighborhood lists for 500-edit and 2,000-edit weight-editor slices
        we_ps_p = [r["paraphrase_prompts"][0] for r in cf_2k[:we_n]]
        we_ns_p = [r["neighborhood_prompts"][0] for r in cf_2k[:we_n]]
        ps_2k_1 = [r["paraphrase_prompts"][0] for r in cf_2k[:we_2k_n]]
        ns_2k_1 = [r["neighborhood_prompts"][0] for r in cf_2k[:we_2k_n]]
        n_probe_we = 32 if mode == "l4" else 4

        if run_memit and time.perf_counter() < deadline:
            memit_ed = MEMITEditor(
                be,
                C0=C0_dict,
                layers=we_layers,
                mom2_update_weight=mom2_wt,
                v_num_grad_steps=we_steps,
                z_batch_size=16 if mode == "l4" else 4,
            )
            m500 = _eval_weight_editor_baseline(
                "MEMIT",
                memit_ed,
                be,
                cf_2k[:we_n],
                prompts_2k[:we_n],
                subjects_2k[:we_n],
                tnew_2k[:we_n],
                ttrue_2k[:we_n],
                we_ps_p,
                we_ns_p,
                test_prefixes,
                test_targets,
                wt_ppl_2k["base_ppl"],
                K0_probe,
                edit_batch_size=we_batch,
                eval_batch_size=bsz,
                run_unlearning_test=True,
                n_probe=n_probe_we,
            )
            m500["cov_setup_s"] = cov_pack["setup_s"]
            m500["cov_n_tokens"] = cov_pack["n_tokens"]
            m500["same_slice_base"] = base_on_500_slice
            m500["same_slice_sidecar"] = sidecar_on_500_slice
            baselines_out["memit_500"] = m500

            # Optional 2,000-edit stress slice if time budget has >= 8 min left (or smoke mode)
            rem_s = deadline - time.perf_counter()
            if run_weight_edit_2k and we_2k_n > we_n and (mode == "smoke" or rem_s > 480.0):
                m2k = _eval_weight_editor_baseline(
                    "MEMIT",
                    memit_ed,
                    be,
                    cf_2k[:we_2k_n],
                    prompts_2k[:we_2k_n],
                    subjects_2k[:we_2k_n],
                    tnew_2k[:we_2k_n],
                    ttrue_2k[:we_2k_n],
                    ps_2k_1,
                    ns_2k_1,
                    test_prefixes,
                    test_targets,
                    wt_ppl_2k["base_ppl"],
                    K0_probe,
                    edit_batch_size=we_2k_batch,
                    eval_batch_size=bsz,
                    run_unlearning_test=False,
                    n_probe=n_probe_we,
                )
                baselines_out["memit_2k"] = m2k
            del memit_ed
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        if run_alphaedit and time.perf_counter() < deadline:
            ae_ed = AlphaEditEditor(
                be,
                C0=C0_dict,
                layers=we_layers,
                null_tau_rel=0.05,
                min_null_frac=0.25,
                max_null_frac=0.65,
                l2_rel=0.05,
                v_num_grad_steps=we_steps,
                z_batch_size=16 if mode == "l4" else 4,
            )
            # Free raw C0 now that AlphaEdit null bases U_null are computed and cached!
            del C0_dict
            gc.collect()
            a500 = _eval_weight_editor_baseline(
                "AlphaEdit",
                ae_ed,
                be,
                cf_2k[:we_n],
                prompts_2k[:we_n],
                subjects_2k[:we_n],
                tnew_2k[:we_n],
                ttrue_2k[:we_n],
                we_ps_p,
                we_ns_p,
                test_prefixes,
                test_targets,
                wt_ppl_2k["base_ppl"],
                K0_probe,
                edit_batch_size=we_batch,
                eval_batch_size=bsz,
                run_unlearning_test=True,
                n_probe=n_probe_we,
            )
            a500["cov_setup_s"] = cov_pack["setup_s"]
            a500["cov_n_tokens"] = cov_pack["n_tokens"]
            a500["same_slice_base"] = base_on_500_slice
            a500["same_slice_sidecar"] = sidecar_on_500_slice
            baselines_out["alphaedit_500"] = a500

            rem_s = deadline - time.perf_counter()
            if run_weight_edit_2k and we_2k_n > we_n and (mode == "smoke" or rem_s > 480.0):
                a2k = _eval_weight_editor_baseline(
                    "AlphaEdit",
                    ae_ed,
                    be,
                    cf_2k[:we_2k_n],
                    prompts_2k[:we_2k_n],
                    subjects_2k[:we_2k_n],
                    tnew_2k[:we_2k_n],
                    ttrue_2k[:we_2k_n],
                    ps_2k_1,
                    ns_2k_1,
                    test_prefixes,
                    test_targets,
                    wt_ppl_2k["base_ppl"],
                    K0_probe,
                    edit_batch_size=we_2k_batch,
                    eval_batch_size=bsz,
                    run_unlearning_test=False,
                    n_probe=n_probe_we,
                )
                baselines_out["alphaedit_2k"] = a2k
            del ae_ed
        else:
            del C0_dict
        del K0_probe, cov_pack
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---------------- CounterFact Scale Test: N = 10,000 sequential edits (12 in smoke)
    scale_res: dict[str, Any] = {}
    if run_scale_10k and time.perf_counter() < deadline:
        sidecar.reset_memory()
        cf_10k = cf_all[:cf_scale_n]
        prompts_10k = [format_counterfact_prompt(r["requested_rewrite"]) for r in cf_10k]
        tnew_10k = [str(r["requested_rewrite"]["target_new"]["str"]) for r in cf_10k]
        ttrue_10k = [str(r["requested_rewrite"]["target_true"]["str"]) for r in cf_10k]

        # Reuse pre-extracted first cf_n features, extract remaining cf_scale_n - cf_n!
        t_s_ext0 = time.perf_counter()
        if cf_scale_n > cf_n:
            extra_f = sidecar.extract_features(prompts_10k[cf_n:], batch_size=min(32, bsz * 2))
            H_10k = torch.cat([H_2k, extra_f["last_h"]], dim=0)
            E_10k = torch.cat([E_2k, extra_f["E"]], dim=0)
            R_10k = torch.cat([R_2k, extra_f["R"]], dim=0)
            del extra_f
        else:
            H_10k, E_10k, R_10k = H_2k[:cf_scale_n], E_2k[:cf_scale_n], R_2k[:cf_scale_n]
        ext_10k_s = t_ext_tot + (time.perf_counter() - t_s_ext0)

        fit_10k_s = 0.0
        step_10k = max(cf_batch, cf_scale_n // 5)
        for s0 in range(0, cf_scale_n, step_10k):
            s1 = min(cf_scale_n, s0 + step_10k)
            fit_10k_s += sidecar.adapt_precomputed(E_10k[s0:s1], R_10k[s0:s1], tnew_10k[s0:s1])
        cal_10k = sidecar.calibrate_gate(val_prefixes, batch_size=bsz, val_features=val_features)

        # Deterministic stratified evaluation slice across all 10,000 sequential edits!
        ev_n = min(int(cfg["cf_scale_eval_n"]), cf_scale_n)
        ev_idx = torch.linspace(0, cf_scale_n - 1, ev_n).long().tolist()
        ev_p = [prompts_10k[i] for i in ev_idx]
        ev_tn = [tnew_10k[i] for i in ev_idx]
        ev_tt = [ttrue_10k[i] for i in ev_idx]
        ev_pp = [cf_10k[i]["paraphrase_prompts"][0] for i in ev_idx]
        ev_nb = [cf_10k[i]["neighborhood_prompts"][0] for i in ev_idx]

        s10_es = sidecar.score_target_pair_nll(ev_p, ev_tn, ev_tt, gated=True, batch_size=bsz)
        s10_ps = sidecar.score_target_pair_nll(ev_pp, ev_tn, ev_tt, gated=True, batch_size=bsz)
        s10_ns = sidecar.score_target_pair_nll(ev_nb, ev_tn, ev_tt, gated=True, batch_size=bsz)
        m10_sidecar = compute_counterfact_metrics(
            s10_es["edit_nll_new"], s10_es["edit_nll_true"],
            s10_ps["edit_nll_new"], s10_ps["edit_nll_true"],
            s10_ns["edit_nll_new"], s10_ns["edit_nll_true"],
        )
        m10_base = compute_counterfact_metrics(
            s10_es["base_nll_new"], s10_es["base_nll_true"],
            s10_ps["base_nll_new"], s10_ps["base_nll_true"],
            s10_ns["base_nll_new"], s10_ns["base_nll_true"],
        )
        nb10_ft = sum(1 for t in s10_ns["triggered"] if t) / max(1, len(s10_ns["triggered"]))
        m10_sidecar["neighborhood_non_trigger_rate"] = 1.0 - nb10_ft
        wt_10k = eval_wikitext_ppl_sidecar(sidecar, test_prefixes, test_targets, batch_size=bsz)
        unl_10k = verify_zero_ulp_unlearning(
            sidecar, E_10k, R_10k, H_10k, tnew_10k, n_forget=int(cfg["cf_scale_unlearn_n"]), n_probe=64 if mode == "l4" else 16
        )
        scale_res = {
            "n_edits": cf_scale_n,
            "n_eval_slice": ev_n,
            "extract_total_s": round(ext_10k_s, 2),
            "fit_total_s": round(fit_10k_s, 3),
            "fit_ms_per_edit": round(1e3 * fit_10k_s / max(1, cf_scale_n), 4),
            "gate_calibration_val": cal_10k,
            "base_metrics": m10_base,
            "sidecar_metrics": m10_sidecar,
            "wikitext_test_ppl": wt_10k,
            "zero_ulp_unlearning": unl_10k,
        }
        del H_10k, E_10k, R_10k

    del H_2k, E_2k, R_2k
    sidecar.reset_memory()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Honest gate evaluation (strict Stage-4 unified thresholds, zero weakened thresholds!)
    if mode == "l4":
        scale_ok = (
            (not run_scale_10k)
            or (
                bool(scale_res)
                and scale_res["sidecar_metrics"]["efficacy_score_ES"] >= 0.98
                and scale_res["sidecar_metrics"]["paraphrase_score_PS"] >= 0.88
                and scale_res["wikitext_test_ppl"]["ppl_ratio"] <= 1.005
                and scale_res["zero_ulp_unlearning"]["max_abs_diff"] == 0.0
                and scale_res["zero_ulp_unlearning"]["max_ulp_diff"] == 0
                and scale_res["zero_ulp_unlearning"]["forget_reversion_rate"] >= 0.99
            )
        )
        passed = bool(
            sidecar_metrics_2k["efficacy_score_ES"] >= 0.98
            and sidecar_metrics_2k["paraphrase_score_PS"] >= 0.88
            and sidecar_metrics_2k["harmonic_mean_S"] >= 0.88
            and sidecar_metrics_2k["neighborhood_non_trigger_rate"] >= 0.94
            and sidecar_metrics_2k["neighborhood_base_decision_retention"] >= 0.96
            and wt_ppl_2k["ppl_ratio"] <= 1.005
            and unlearn_2k["max_abs_diff"] == 0.0
            and unlearn_2k["max_ulp_diff"] == 0
            and unlearn_2k["forget_reversion_rate"] >= 0.99
            and scale_ok
        )
    else:
        scale_ok = (not run_scale_10k) or (
            bool(scale_res) and scale_res["zero_ulp_unlearning"]["max_ulp_diff"] == 0
        )
        passed = bool(
            sidecar_metrics_2k["efficacy_score_ES"] >= 0.90
            and sidecar_metrics_2k["neighborhood_non_trigger_rate"] >= 0.90
            and wt_ppl_2k["ppl_ratio"] <= 1.02
            and unlearn_2k["max_abs_diff"] == 0.0
            and unlearn_2k["max_ulp_diff"] == 0
            and scale_ok
        )

    return {
        "dataset": ds_meta,
        "blind_prompt_only": True,
        "metric_definition": "Meng et al. ROME/MEMIT mean-NLL multi-token scoring: ES=mean(nll(o*)<nll(o_c)), EM=mean(exp(-nll(o*))-exp(-nll(o_c))), PS on paraphrase_prompts, NS=mean(nll(o_c)<nll(o*)) on neighborhood_prompts, S=HM(ES,PS,NS)",
        "counterfact_2k": {
            "n_edits": cf_n,
            "n_paraphrase_prompts": len(para_prompts),
            "n_neighborhood_prompts": len(nb_prompts),
            "gate_calibration_val": cal_stats,
            "base": base_metrics_2k,
            "eb_cme_sidecar": sidecar_metrics_2k,
            "wikitext_test_ppl": wt_ppl_2k,
            "latency": latency_2k,
            "zero_ulp_unlearning": unlearn_2k,
        },
        "counterfact_10k_scale": scale_res,
        "baselines": baselines_out,
        "gate": {
            "rule": (
                "CounterFact 2k ES>=0.98, PS>=0.88, NS_ret>=0.96, S>=0.88, WikiText PPL<=1.005, "
                "0-ULP 500-edit unlearning (ulp==0, diff==0.0), and (when enabled) 10k scale ES>=0.98, PS>=0.88, PPL<=1.005 + 0-ULP"
            ),
            "passed": passed,
        },
    }


# --------------------------------------------------------------------------- Benchmark 2: zsRE (N = 1,000 sequential edits)
def bench_2_zsre(
    be: Backend,
    sidecar: PublicKESidecar,
    val_prefixes: list[str],
    test_prefixes: list[str],
    test_targets: torch.Tensor,
    mode: str,
    cfg: dict[str, Any],
    seed: int,
    run_rag: bool = True,
    val_features: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    synthetic = mode == "smoke"
    bsz = int(cfg["batch_size"])
    n_zs = int(cfg["zsre_n"])
    zs_recs, ds_meta = load_zsre(n=n_zs, seed=seed, deduplicate_subject=True, synthetic_smoke=synthetic)

    src_prompts = [f"Question: {r['src'].strip()}\nAnswer:" for r in zs_recs]
    rep_prompts = [f"Question: {r['rephrase'].strip()}\nAnswer:" for r in zs_recs]
    loc_prompts = [f"Question: {r['loc'].strip()}\nAnswer:" for r in zs_recs]
    alt_targets = [str(r["alt"]).strip() for r in zs_recs]
    loc_targets = [str(r["loc_ans"]).strip() for r in zs_recs]

    sidecar.reset_memory()
    res_ad = sidecar.adapt(src_prompts, alt_targets, batch_size=bsz)
    H_src, E_src, R_src = res_ad["features"]["last_h"], res_ad["features"]["E"], res_ad["features"]["R"]
    cal_stats = sidecar.calibrate_gate(val_prefixes, batch_size=bsz, val_features=val_features)

    gen_bsz = min(16, bsz)
    max_toks = 16 if mode == "l4" else 22

    # Base unedited predictions
    base_src_preds = sidecar.generate_base_greedy_batched(src_prompts, max_new_tokens=max_toks if mode == "l4" else 8, stop_strings=("\n",), batch_size=gen_bsz)
    base_rep_preds = sidecar.generate_base_greedy_batched(rep_prompts, max_new_tokens=max_toks if mode == "l4" else 8, stop_strings=("\n",), batch_size=gen_bsz)
    base_loc_preds = sidecar.generate_base_greedy_batched(loc_prompts, max_new_tokens=max_toks if mode == "l4" else 8, stop_strings=("\n",), batch_size=gen_bsz)

    # EB-CME Sidecar predictions (100% blind prompt-only! Untriggered rows reuse exact mathematically identical base output!)
    t_q0 = time.perf_counter()
    sc_src = sidecar.generate_greedy_batched(src_prompts, max_new_tokens=max_toks, stop_strings=("\n",), gated=True, batch_size=gen_bsz, precomputed_base_texts=base_src_preds)
    sc_rep = sidecar.generate_greedy_batched(rep_prompts, max_new_tokens=max_toks, stop_strings=("\n",), gated=True, batch_size=gen_bsz, precomputed_base_texts=base_rep_preds)
    sc_loc = sidecar.generate_greedy_batched(loc_prompts, max_new_tokens=max_toks, stop_strings=("\n",), gated=True, batch_size=gen_bsz, precomputed_base_texts=base_loc_preds)
    q_time = time.perf_counter() - t_q0

    def _acc(preds: list[str], golds: list[str]) -> float:
        return sum(1 for p, g in zip(preds, golds) if answer_matches(p, g)) / max(1, len(golds))

    base_metrics = {
        "edit_success_acc": _acc(base_src_preds, alt_targets),
        "paraphrase_generalization_acc": _acc(base_rep_preds, alt_targets),
        "locality_base_retention_acc": 1.0,
        "locality_gold_acc": _acc(base_loc_preds, loc_targets),
    }
    loc_ret = sum(1 for a, b in zip(sc_loc["texts"], base_loc_preds) if a == b) / max(1, n_zs)
    loc_ft = sum(1 for t in sc_loc["triggered"] if t) / max(1, n_zs)
    sidecar_metrics = {
        "edit_success_acc": _acc(sc_src["texts"], alt_targets),
        "paraphrase_generalization_acc": _acc(sc_rep["texts"], alt_targets),
        "locality_base_retention_acc": loc_ret,
        "locality_gold_acc": _acc(sc_loc["texts"], loc_targets),
        "locality_false_trigger_rate": loc_ft,
        "src_trigger_rate": sum(1 for t in sc_src["triggered"] if t) / max(1, n_zs),
        "rephrase_trigger_rate": sum(1 for t in sc_rep["triggered"] if t) / max(1, n_zs),
        "mcdst_max_norm_err": max(sc_src["mcdst_max_norm_err"], sc_rep["mcdst_max_norm_err"], sc_loc["mcdst_max_norm_err"]),
    }

    wt_ppl = eval_wikitext_ppl_sidecar(sidecar, test_prefixes, test_targets, batch_size=bsz)
    unlearn_zs = verify_zero_ulp_unlearning(
        sidecar, E_src, R_src, H_src, alt_targets, n_forget=int(cfg["zsre_unlearn_n"]), n_probe=64 if mode == "l4" else 12
    )

    # BM25 + Dense RAG baseline on zsRE subset (full hybrid BM25 + Dense across src, rephrase, loc!)
    rag_metrics: dict[str, Any] = {}
    if run_rag:
        rag_n = min(int(cfg["zsre_rag_n"]), n_zs)
        rag = BM25DenseRAGBaseline(be, top_k=int(cfg["rag_top_k"]))
        rag.fit([r["src"] for r in zs_recs], alt_targets, dense_H=H_src)
        H_rep_rag = be.last_token_hidden_batched(rep_prompts[:rag_n], batch_size=bsz, out_device="cpu")
        H_loc_rag = be.last_token_hidden_batched(loc_prompts[:rag_n], batch_size=bsz, out_device="cpu")
        rag_src_p = [rag.build_rag_prompt(src_prompts[i], rag.retrieve(zs_recs[i]["src"], q_dense=H_src[i])) for i in range(rag_n)]
        rag_rep_p = [rag.build_rag_prompt(rep_prompts[i], rag.retrieve(zs_recs[i]["rephrase"], q_dense=H_rep_rag[i])) for i in range(rag_n)]
        rag_loc_p = [rag.build_rag_prompt(loc_prompts[i], rag.retrieve(zs_recs[i]["loc"], q_dense=H_loc_rag[i])) for i in range(rag_n)]
        del H_rep_rag, H_loc_rag
        rag_src_pred = sidecar.generate_base_greedy_batched(rag_src_p, max_new_tokens=max_toks if mode == "l4" else 6, stop_strings=("\n",), batch_size=bsz)
        rag_rep_pred = sidecar.generate_base_greedy_batched(rag_rep_p, max_new_tokens=max_toks if mode == "l4" else 6, stop_strings=("\n",), batch_size=bsz)
        rag_loc_pred = sidecar.generate_base_greedy_batched(rag_loc_p, max_new_tokens=max_toks if mode == "l4" else 6, stop_strings=("\n",), batch_size=bsz)
        mean_b_tok = sum(len(be.encode(p)) for p in src_prompts[:rag_n]) / max(1, rag_n)
        mean_r_tok = sum(len(be.encode(p)) for p in rag_src_p) / max(1, rag_n)
        rag_metrics = {
            "n_eval": rag_n,
            "edit_success_acc": _acc(rag_src_pred, alt_targets[:rag_n]),
            "paraphrase_generalization_acc": _acc(rag_rep_pred, alt_targets[:rag_n]),
            "locality_base_retention_acc": sum(1 for a, b in zip(rag_loc_pred, base_loc_preds[:rag_n]) if a == b) / max(1, rag_n),
            "prompt_token_bloat_ratio": round(mean_r_tok / max(1.0, mean_b_tok), 2),
        }
        del rag

    sidecar.reset_memory()
    del H_src, E_src, R_src
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if mode == "l4":
        passed = bool(
            sidecar_metrics["edit_success_acc"] >= 0.98
            and sidecar_metrics["paraphrase_generalization_acc"] >= 0.94
            and sidecar_metrics["locality_base_retention_acc"] >= 0.98
            and wt_ppl["ppl_ratio"] <= 1.005
            and unlearn_zs["max_abs_diff"] == 0.0
            and unlearn_zs["max_ulp_diff"] == 0
        )
    else:
        passed = bool(
            sidecar_metrics["edit_success_acc"] >= 0.85
            and sidecar_metrics["locality_base_retention_acc"] >= 0.90
            and wt_ppl["ppl_ratio"] <= 1.02
            and unlearn_zs["max_abs_diff"] == 0.0
            and unlearn_zs["max_ulp_diff"] == 0
        )

    return {
        "dataset": ds_meta,
        "blind_prompt_only": True,
        "n_edits": n_zs,
        "gate_calibration_val": cal_stats,
        "fit_s": round(res_ad["fit_s"], 4),
        "extract_s": round(res_ad["extract_s"], 3),
        "query_s": round(q_time, 3),
        "base": base_metrics,
        "eb_cme_sidecar": sidecar_metrics,
        "bm25_dense_rag": rag_metrics,
        "wikitext_test_ppl": wt_ppl,
        "zero_ulp_unlearning": unlearn_zs,
        "gate": {
            "rule": (
                "zsRE 1k Edit Success>=0.98, Paraphrase Gen>=0.94, Locality Base Retention>=0.98, "
                "WikiText PPL<=1.005, and 0-ULP unlearning (ulp==0)"
            ),
            "passed": passed,
        },
    }


# --------------------------------------------------------------------------- Benchmark 3: MQuAKE-CF-3k (500 2/3/4-hop)
def bench_3_mquake(
    be: Backend,
    sidecar: PublicKESidecar,
    val_prefixes: list[str],
    mode: str,
    cfg: dict[str, Any],
    seed: int,
    run_rag: bool = True,
    val_features: dict[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    synthetic = mode == "smoke"
    bsz = int(cfg["batch_size"])
    n_mq = int(cfg["mquake_n"])
    mq_recs, ds_meta = load_mquake(
        n=n_mq, seed=seed, stratified_hops=True, conflict_free=True, synthetic_smoke=synthetic
    )

    # Deduplicate single-hop edits from requested_rewrite ONLY (never touch multi-hop questions or unedited hops!)
    edit_prompts: list[str] = []
    edit_targets: list[str] = []
    unique_eval_q: list[str] = []
    unique_eval_t: list[str] = []
    seen_sr: set[tuple[str, str]] = set()
    for rec in mq_recs:
        for rw in rec["requested_rewrite"]:
            key = (str(rw["subject"]).strip().lower(), str(rw["relation_id"]).strip())
            if key in seen_sr:
                continue
            seen_sr.add(key)
            tgt = str(rw["target_new"]["str"]).strip()
            cloze_p = format_counterfact_prompt(rw)
            q_str = str(rw.get("question") or cloze_p).strip()
            qa_p = f"Question: {q_str}\nAnswer:"
            # Insert both QA and cloze forms of each requested edit
            edit_prompts.append(qa_p)
            edit_targets.append(tgt)
            edit_prompts.append(cloze_p)
            edit_targets.append(tgt)
            unique_eval_q.append(qa_p)
            unique_eval_t.append(tgt)

    sidecar.reset_memory()
    res_ad = sidecar.adapt(edit_prompts, edit_targets, batch_size=bsz)
    cal_stats = sidecar.calibrate_gate(val_prefixes, batch_size=bsz, val_features=val_features)

    # 1. Single-hop efficacy on all unique edited hops (cap batch_size <= 16 for strict 24 GB L4 headroom!)
    sh_bsz = min(16, bsz)
    mh_bsz = min(16, bsz)
    max_toks = 16 if mode == "l4" else 22
    sh_base_preds = sidecar.generate_base_greedy_batched(unique_eval_q, max_new_tokens=max_toks if mode == "l4" else 8, stop_strings=("\n",), batch_size=sh_bsz)
    sh_sc = sidecar.generate_greedy_batched(
        unique_eval_q, max_new_tokens=max_toks, stop_strings=("\n",), gated=True, batch_size=sh_bsz, precomputed_base_texts=sh_base_preds
    )
    sh_base_eff = sum(1 for p, g in zip(sh_base_preds, unique_eval_t) if answer_matches(p, g)) / max(1, len(unique_eval_t))
    sh_sc_eff = sum(1 for p, g in zip(sh_sc["texts"], unique_eval_t) if answer_matches(p, g)) / max(1, len(unique_eval_t))
    sh_sc_trig = sum(1 for t in sh_sc["triggered"] if t) / max(1, len(unique_eval_t))

    # 2. Multi-hop evaluation (zero-oracle iterative chain-of-edits, batch_size <= 16!)
    mh_questions = [str(r["questions"][0]).strip() for r in mq_recs]
    hop_lens = [len(r["single_hops"]) for r in mq_recs]

    reasoner_base = MultiHopSidecarReasoner(be, sidecar=None, max_hops=5)
    reasoner_sc = MultiHopSidecarReasoner(be, sidecar=sidecar, max_hops=5)

    t_b0 = time.perf_counter()
    mh_base = reasoner_base.answer_questions_batched(mh_questions, gated=True, batch_size=mh_bsz)
    t_base_s = time.perf_counter() - t_b0

    t_s0 = time.perf_counter()
    mh_sc = reasoner_sc.answer_questions_batched(mh_questions, gated=True, batch_size=mh_bsz)
    t_sc_s = time.perf_counter() - t_s0

    def _eval_mh(preds: list[str], recs: list[dict[str, Any]]) -> dict[str, Any]:
        tot_ok = 0
        by_hop: dict[int, list[int]] = {2: [], 3: [], 4: []}
        for pred, rec in zip(preds, recs):
            ok = int(answer_matches(pred, rec["new_answer"], rec.get("new_answer_alias")))
            tot_ok += ok
            h = len(rec["single_hops"])
            if h in by_hop:
                by_hop[h].append(ok)
        return {
            "overall_acc": tot_ok / max(1, len(recs)),
            "by_hop": {
                f"{h}_hop": {
                    "acc": (sum(v) / len(v)) if v else 0.0,
                    "n": len(v),
                    "correct": sum(v),
                }
                for h, v in by_hop.items()
            },
        }

    base_mh_metrics = _eval_mh(mh_base["answers"], mq_recs)
    sc_mh_metrics = _eval_mh(mh_sc["answers"], mq_recs)

    # 3. BM25+Dense RAG baseline on stratified MQuAKE subset
    rag_mh_metrics: dict[str, Any] = {}
    if run_rag:
        rag_n = min(int(cfg["mquake_rag_n"]), n_mq)
        rag_indices: list[int] = []
        per_h = max(1, rag_n // 3)
        for h in (2, 3, 4):
            cands = [i for i, hl in enumerate(hop_lens) if hl == h][:per_h]
            rag_indices.extend(cands)
        rag_recs = [mq_recs[i] for i in rag_indices]
        rag = BM25DenseRAGBaseline(be, top_k=int(cfg["rag_top_k"]))
        H_mq_docs = be.last_token_hidden_batched(unique_eval_q, batch_size=sh_bsz, out_device="cpu")
        H_mq_qs = be.last_token_hidden_batched([r["questions"][0] for r in rag_recs], batch_size=sh_bsz, out_device="cpu")
        rag.fit(unique_eval_q, unique_eval_t, dense_H=H_mq_docs)
        rag_mh_prompts = [
            rag.build_rag_prompt(
                f"Question: {r['questions'][0]}\nAnswer concisely:",
                rag.retrieve(r["questions"][0], q_dense=H_mq_qs[idx_r]),
            )
            for idx_r, r in enumerate(rag_recs)
        ]
        del H_mq_docs, H_mq_qs
        rag_mh_preds = sidecar.generate_base_greedy_batched(
            rag_mh_prompts, max_new_tokens=16 if mode == "l4" else 6, stop_strings=("\n",), batch_size=bsz
        )
        rag_mh_metrics = _eval_mh(rag_mh_preds, rag_recs)
        mean_b_tok = sum(len(be.encode(r["questions"][0])) for r in rag_recs) / max(1, len(rag_recs))
        mean_r_tok = sum(len(be.encode(p)) for p in rag_mh_prompts) / max(1, len(rag_recs))
        rag_mh_metrics["n_eval"] = len(rag_recs)
        rag_mh_metrics["prompt_token_bloat_ratio"] = round(mean_r_tok / max(1.0, mean_b_tok), 2)

    sidecar.reset_memory()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    gain_over_base = sc_mh_metrics["overall_acc"] - base_mh_metrics["overall_acc"]
    if mode == "l4":
        passed = bool(sh_sc_eff >= 0.98 and sc_mh_metrics["overall_acc"] >= 0.42 and gain_over_base >= 0.35)
    else:
        passed = bool(sh_sc_eff >= 0.85)

    return {
        "dataset": ds_meta,
        "blind_prompt_only": True,
        "zero_oracle_hops": True,
        "n_cases": n_mq,
        "n_unique_single_hop_edits": len(unique_eval_q),
        "gate_calibration_val": cal_stats,
        "fit_s": round(res_ad["fit_s"], 4),
        "single_hop_efficacy": {
            "base": sh_base_eff,
            "eb_cme_sidecar": sh_sc_eff,
            "sidecar_trigger_rate": sh_sc_trig,
        },
        "multi_hop": {
            "base": base_mh_metrics,
            "eb_cme_sidecar": sc_mh_metrics,
            "bm25_dense_rag": rag_mh_metrics,
            "gain_over_base": gain_over_base,
            "mean_hops_used_sidecar": sum(mh_sc["hops_used"]) / max(1, n_mq),
            "mean_sidecar_triggers_per_case": sum(mh_sc["sidecar_hits"]) / max(1, n_mq),
            "base_time_s": round(t_base_s, 2),
            "sidecar_time_s": round(t_sc_s, 2),
            "traces_sample": mh_sc["traces_sample"][:5],
        },
        "gate": {
            "rule": (
                "MQuAKE-CF-3k (N=500 2/3/4-hop, zero-oracle iterative loop) Single-Hop Efficacy>=0.98 "
                "AND Multi-Hop Acc>=0.42 (+35 pp vs base, L4)"
            ),
            "passed": passed,
        },
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EB-CME Sidecar Public LLM KE Benchmark Suite (Stage 4)")
    ap.add_argument("--mode", choices=list(CFG), default="smoke")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "public_ke_benchmark_stage4_qwen_results.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-minutes", type=float, default=None)
    ap.add_argument("--memit", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--alphaedit", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--lora", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--rag", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--scale-10k", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--weight-edit-2k", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--benchmarks", default="1_counterfact,2_zsre,3_mquake_cf_3k")
    ap.add_argument("--only-cf-10k", action="store_true", default=False)
    ap.add_argument("--resume", action=argparse.BooleanOptionalAction, default=False)
    args = ap.parse_args(argv)

    all_benches = ["1_counterfact", "2_zsre", "3_mquake_cf_3k"]
    if args.only_cf_10k:
        expected_benches = ["1_counterfact"]
        args.memit = False
        args.alphaedit = False
        args.lora = False
        args.rag = False
        args.weight_edit_2k = False
        args.scale_10k = True
    else:
        req_benches = [b.strip() for b in str(args.benchmarks).split(",") if b.strip()]
        bad_b = [b for b in req_benches if b not in all_benches]
        if bad_b:
            raise ValueError(f"Unknown --benchmarks entries {bad_b}; valid: {all_benches}")
        expected_benches = req_benches or list(all_benches)

    cfg = dict(CFG[args.mode])
    max_minutes = float(args.max_minutes) if args.max_minutes is not None else float(cfg["max_minutes"])
    max_seconds = max(30.0, max_minutes * 60.0)
    t_start = time.perf_counter()
    deadline = t_start + max_seconds
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    R: dict[str, Any] = {
        "meta": {
            "suite": "public_ke_benchmark_stage4",
            "mode": args.mode,
            "device": args.device,
            "model_requested": args.model if args.mode == "l4" else "dummy-d64-s0",
            "seed": args.seed,
            "max_minutes": max_minutes,
            "blind_prompt_only": True,
            "zero_oracle_hops": True,
            "is_synthetic": args.mode == "smoke",
            "torch": torch.__version__,
            "time_capped": False,
            "flags": {
                "run_memit": bool(args.memit),
                "run_alphaedit": bool(args.alphaedit),
                "run_lora": bool(args.lora),
                "run_rag": bool(args.rag),
                "run_scale_10k": bool(args.scale_10k),
                "weight_edit_2k": bool(args.weight_edit_2k),
                "only_cf_10k": bool(args.only_cf_10k),
                "benchmarks": list(expected_benches),
                "resume": bool(args.resume),
            },
            "cfg": cfg,
        },
        "results": {},
        "errors": {},
        "tracebacks": {},
    }

    # Optional per-benchmark checkpoint resume from existing `--out` JSON (strictly verifies
    # matching mode, model_requested, and seed so stale/mismatched files can never pollute a run!)
    resumed_benches: list[str] = []
    if args.resume and os.path.isfile(args.out):
        try:
            prev = json.loads(open(args.out, encoding="utf-8").read())
            p_meta = prev.get("meta", {}) if isinstance(prev, dict) else {}
            if (
                p_meta.get("mode") == R["meta"]["mode"]
                and p_meta.get("model_requested") == R["meta"]["model_requested"]
                and int(p_meta.get("seed", -1)) == int(args.seed)
            ):
                p_res = prev.get("results", {})
                p_err = prev.get("errors", {})
                for bname in expected_benches:
                    if bname in p_res and isinstance(p_res[bname], dict) and "gate" in p_res[bname] and bname not in p_err:
                        R["results"][bname] = p_res[bname]
                        resumed_benches.append(bname)
                if resumed_benches:
                    R["meta"]["resumed_benchmarks"] = list(resumed_benches)
                    for mk in ("model_loaded", "vocab_size", "hidden_dim", "n_public_1token_concepts", "unified_operating_point"):
                        if mk in p_meta:
                            R["meta"][mk] = p_meta[mk]
                    print(f"[resume] reused completed benchmarks from {args.out}: {resumed_benches}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"[resume] ignoring unreadable checkpoint {args.out}: {exc!r}", flush=True)

    def flush() -> None:
        R["meta"]["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        if torch.cuda.is_available():
            R["meta"]["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        atomic_json_dump(args.out, R)

    def check_time(stage: str) -> bool:
        if time.perf_counter() >= deadline:
            R["meta"]["time_capped"] = True
            print(f"[TIME GUARD] {max_minutes:.1f}m budget reached before {stage}; stopping cleanly.", flush=True)
            return False
        return True

    def record_error(stage: str, exc: BaseException) -> None:
        R["errors"][stage] = repr(exc)
        R["tracebacks"][stage] = traceback.format_exc()
        print(f"[{stage}] ERROR {exc!r}\n{R['tracebacks'][stage]}", flush=True)
        flush()

    be: Backend | None = None
    try:
        pending_benches = [b for b in expected_benches if b not in R["results"]]
        if not pending_benches:
            print("[resume] all expected benchmarks already complete; skipping model load.", flush=True)
        else:
            t0 = time.perf_counter()
            if args.mode == "smoke":
                be = Backend.dummy(32, 128, seed=args.seed, device=args.device, tokenizer_mode="byte")
            else:
                # Keep W_out in bf16 on 7B-8B to save 2+ GB VRAM (peak VRAM <= 21 GB!)
                be = Backend.hf(args.model, device=args.device, dtype=torch.bfloat16, w_out_dtype=torch.bfloat16)
            R["meta"]["model_loaded"] = be.name
            R["meta"]["vocab_size"] = be.vocab
            R["meta"]["hidden_dim"] = be.d

            splits = load_wikitext_texts(
                args.mode, cfg["n_train_docs"], cfg["n_val_docs"], cfg["n_test_docs"], args.seed
            )
            concept_ids: list[int] | None = None
            if args.mode == "l4":
                concepts, per_m = extract_shared_1token_concepts(splits["train"], [be.encode], max_concepts=512)
                concept_ids = per_m[0]
                R["meta"]["n_public_1token_concepts"] = len(concepts)

            pub_anchors = extract_snippets(splits["train"], int(cfg["n_pub_anchors"]), args.seed + 77)
            val_ids = tokenize_docs(be, splits["validation"], int(cfg["T"]), int(cfg["n_val_docs"]))
            test_ids = tokenize_docs(be, splits["test"], int(cfg["T"]), int(cfg["n_test_docs"]))
            val_prefixes, _ = _build_wikitext_prefix_queries(
                be, val_ids, max_docs=int(cfg["n_val_docs"]), stride=16 if args.mode == "l4" else 4
            )
            test_prefixes, test_targets = _build_wikitext_prefix_queries(
                be, test_ids, max_docs=int(cfg["n_test_docs"]), stride=16 if args.mode == "l4" else 4
            )
            val_prefixes = val_prefixes[: int(cfg["n_val_prefixes"])]
            test_prefixes = test_prefixes[: int(cfg["n_test_prefixes"])]
            test_targets = test_targets[: len(test_prefixes)]

            # Single unified blind operating point across CounterFact (2k + 10k), zsRE (1k), and MQuAKE-CF-3k (500)!
            sidecar = PublicKESidecar(
                backend=be,
                r_ent=int(cfg["r_ent"]),
                d_mid=int(cfg["d_mid"]),
                d_sig=int(cfg["d_sig"]),
                n_trees=int(cfg["n_trees"]),
                cos_e_min=0.84,
                ent_margin=0.08,
                cos_r_min=0.16 if args.mode == "l4" else 0.0,
                cos_r_hi=0.34 if args.mode == "l4" else 0.0,
                cos_yon_min=0.020 if args.mode == "l4" else 0.0,
                cos_yon_hi=0.160 if args.mode == "l4" else 0.0,
                ev_n0=2000,
                ev_c_r=0.020 if args.mode == "l4" else 0.0,
                ev_c_y=0.050 if args.mode == "l4" else 0.0,
                gamma_e=18.0,
                gamma_a=7.0,
                w_yoneda=0.50,
                yoneda_tau=1.0,
                stream_trees=False,
                seed=args.seed,
            ).fit_public_calibrators(
                public_train_texts=splits["train"],
                public_anchors=pub_anchors,
                concept_ids=concept_ids,
                batch_size=int(cfg["batch_size"]),
            )
            # Pre-extract frozen WikiText-2 validation prefix features ONCE (zero test leakage; reused cleanly across benchmarks!)
            val_features = sidecar.extract_features(val_prefixes, batch_size=int(cfg["batch_size"]))
            R["meta"]["unified_operating_point"] = {
                "cos_e_min": sidecar.cos_e_min,
                "ent_margin": sidecar.ent_margin,
                "cos_r_min": sidecar.cos_r_min,
                "cos_r_hi": sidecar.cos_r_hi,
                "cos_yon_min": sidecar.cos_yon_min,
                "cos_yon_hi": sidecar.cos_yon_hi,
                "ev_n0": sidecar.ev_n0,
                "ev_c_r": sidecar.ev_c_r,
                "ev_c_y": sidecar.ev_c_y,
                "gamma_e": sidecar.gamma_e,
                "gamma_a": sidecar.gamma_a,
                "w_yoneda": sidecar.w_yoneda,
                "yoneda_tau": sidecar.yoneda_tau,
                "n_val_prefixes_used": len(val_prefixes),
                "active_clause_relation": True,
            }
            R["meta"]["setup_s"] = round(time.perf_counter() - t0, 2)
            print(f"[setup] {R['meta']['setup_s']}s model={be.name} val_pref={len(val_prefixes)} test_pref={len(test_prefixes)}", flush=True)
            flush()

            benches_map = {
                "1_counterfact": lambda: bench_1_counterfact(
                    be,
                    sidecar,
                    splits["train"],
                    val_prefixes,
                    test_prefixes,
                    test_targets,
                    args.mode,
                    cfg,
                    args.seed,
                    deadline,
                    run_memit=bool(args.memit),
                    run_alphaedit=bool(args.alphaedit),
                    run_lora=bool(args.lora),
                    run_rag=bool(args.rag),
                    run_scale_10k=bool(args.scale_10k),
                    run_weight_edit_2k=bool(args.weight_edit_2k),
                    val_features=val_features,
                ),
                "2_zsre": lambda: bench_2_zsre(
                    be,
                    sidecar,
                    val_prefixes,
                    test_prefixes,
                    test_targets,
                    args.mode,
                    cfg,
                    args.seed,
                    run_rag=bool(args.rag),
                    val_features=val_features,
                ),
                "3_mquake_cf_3k": lambda: bench_3_mquake(
                    be,
                    sidecar,
                    val_prefixes,
                    args.mode,
                    cfg,
                    args.seed,
                    run_rag=bool(args.rag),
                    val_features=val_features,
                ),
            }
            for bname in expected_benches:
                bfn = benches_map[bname]
                if bname in R["results"]:
                    print(f"[{bname}] skipped (resumed from checkpoint)", flush=True)
                    continue
                if not check_time(bname):
                    break
                tb0 = time.perf_counter()
                try:
                    R["results"][bname] = bfn()
                    R["results"][bname]["time_s"] = round(time.perf_counter() - tb0, 2)
                    g_str = "PASS" if R["results"][bname]["gate"]["passed"] else "KILL"
                    print(f"[{bname}] {R['results'][bname]['time_s']}s gate={g_str}", flush=True)
                except Exception as exc:  # noqa: BLE001
                    record_error(bname, exc)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                flush()
    except BaseException as exc:  # noqa: BLE001
        record_error("fatal", exc)
        if not isinstance(exc, Exception):
            raise
    finally:
        if be is not None:
            try:
                be.unload()
            except Exception:
                pass
        R["verdict"] = compute_public_ke_verdict(
            R["results"], R["errors"], expected_benches, R["meta"]["time_capped"], args.mode, R["meta"]
        )
        flush()

    print(json.dumps(R["verdict"], indent=2), flush=True)
    print(f"total {R['meta']['elapsed_s']}s -> {args.out}", flush=True)
    return 0 if R["verdict"]["overall"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
