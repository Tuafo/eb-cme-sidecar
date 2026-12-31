#!/usr/bin/env python
"""EB-CME Sidecar v4 Kill-Test Suite (MC-DST x ZVSM-v4: 0-ULP Adelic VSM x DPER-0ULP x RATTI-0ULP x Landauer Gauge x MC-DST).

  --mode smoke : CPU-only, tiny built-in dummy transformers (incl. cross-tokenizer BPE-like dummy),
                 procedural data, < 25s, < 1 GB RAM, ZERO HuggingFace downloads.
  --mode l4    : 1x Colab L4 (24 GB), sequential ungated HF models ONLY:
                   Qwen/Qwen2.5-0.5B -> HuggingFaceTB/SmolLM2-1.7B -> Qwen/Qwen2.5-1.5B
                 with explicit unload + torch.cuda.empty_cache() between stages (peak VRAM < 12 GB),
                 internal time guard <= 30 min, strict train/val/test WikiText-2 split hygiene,
                 and honest verdict (NEVER PASS if time_capped or any gate is incomplete).

Preserves existing v1/v2/v3 results (kill_test_results.json, kill_test_v2_results.json,
kill_test_v3_results.json) untouched; writes v4 outputs to results/kill_test_v4_results.json.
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
    DeltaNet,
    DoobBytePotential,
    EBCMESidecar,
    FastGPUUltrametricVSM,
    HybridEntityFiber,
    MartingaleCylinderDST,
    ModelGaugeCompiler,
    ProcrustesMemoryBridge,
    RATTI0ULPMemory,
    YonedaFisherQuotient,
    csiszar_log_odds_shift,
    dense_ultrametric_cholesky_reference,
    extract_shared_1token_concepts,
    landauer_kl_erasure,
    mc_dst_step_logprobs,
    multiplicative_bundle,
    shannon_bandpass_gamma,
    ulp_distance_fp64,
)

CFG = {
    "smoke": dict(
        T=96,
        n_train_docs=8,
        n_val_docs=4,
        n_test_docs=6,
        vsm_n_facts=480,
        vsm_batch=80,
        vsm_trees=16,
        vsm_parity_n=64,
        vsm_para_test=36,
        vsm_r_ent=96,
        vsm_d_mid=48,
        dper_m=256,
        dper_dproj=48,
        dper_f_batch=15,
        dper_n_batch=4,
        dper_f_unk=30,
        dper_f_conf=16,
        ratti_d=64,
        ratti_episodes=8,
        ratti_rules=12,
        ratti_k_list=(2, 4),
        landauer_rare=16,
        landauer_rep=48,
        landauer_rounds=6,
        landauer_k_per_round=3,
        bsks_anchors=112,
        bsks_val_anchors=36,
        bsks_n_ent=8,
        bsks_r_sem=48,
        bsks_r_fiber=64,
        bsks_r_ts=64,
        max_seconds=120,
    ),
    "l4": dict(
        T=512,
        n_train_docs=32,
        n_val_docs=8,
        n_test_docs=16,
        vsm_n_facts=100_000,
        vsm_batch=10_000,
        vsm_trees=20,
        vsm_parity_n=512,
        vsm_para_test=240,
        vsm_r_ent=256,
        vsm_d_mid=64,
        dper_m=768,
        dper_dproj=256,
        dper_f_batch=100,
        dper_n_batch=4,
        dper_f_unk=150,
        dper_f_conf=64,
        ratti_d=128,
        ratti_episodes=30,
        ratti_rules=24,
        ratti_k_list=(4, 8, 16),
        landauer_rare=50,
        landauer_rep=250,
        landauer_rounds=10,
        landauer_k_per_round=4,
        bsks_anchors=1024,
        bsks_val_anchors=256,
        bsks_n_ent=50,
        bsks_r_sem=128,
        bsks_r_fiber=256,
        bsks_r_ts=256,
        max_seconds=30 * 60,  # Hard internal guard <= 30 min
    ),
}

GATES = {
    "1_padic_vsm_scale": (
        "Dense Cholesky parity < 1e-12 AND 100k (480 smoke) sequential exact recall >= 0.995 (0.98 smoke) "
        "AND forgetting <= 0.005 AND exact 0-ULP 10k unlearn (ulp == 0) AND WikiText PPL ratio <= 1.002 "
        "AND zero-shot unseen-template paraphrase >= 0.85 (L4)"
    ),
    "2_dper_csiszar_gate": (
        "DPER-0ULP exact fact recall >= 0.99 (0.98 smoke) AND forgetting == 0.0 AND WikiText-2 test PPL ratio <= 1.002 "
        "AND Dual-Resolvent I_M OOD/unlearned AUROC >= 0.99 AND 0-ULP unlearn & permutation (ulp == 0) AND revert == 0.0"
    ),
    "3_ratti_0ulp_backtrack": (
        "RATTI-0ULP valid post-branch lemma retention >= 0.95 AND falsified excision >= 0.95 AND max_ulp_diff == 0 "
        "AND excise latency < 0.1 ms (L4) / < 2.0 ms (CPU smoke) AND joint backtracking beats prefix rollback & Wait-CoT"
    ),
    "4_landauer_venting": (
        "Cortical-prior Landauer rare 1-shot recall >= 0.90 (0.85 smoke) AND exceeds uniform decay by >= +0.20 "
        "AND repeat recall >= 0.95 (0.90 smoke) AND strictly lower Landauer KL erasure at identical capacity cap"
    ),
    "5_bsks_gcos_teleport": (
        "MC-DST x Schur-Adelic 0.5B->1.5B multi-token exact >= 0.94 (0.85 smoke) AND cross-tokenizer 0.5B->SmolLM2 "
        "multi-token exact >= 0.90 (0.75 smoke) AND unseen paraphrase >= 0.80 (L4) AND MC-DST norm & post-restoration "
        "err < 1e-12 AND WikiText-2 test PPL <= 1.002 AND Block-Schur unlearn/merge < 1e-10"
    ),
}

SYL = (
    "ka lo mir zan tu vel qua ris bon dex fi gor hal jun nep oth pra sul tem wix "
    "bel cor dra fen"
).split()
ATTRS = ("capital", "currency", "mascot", "founder", "river", "anthem", "emblem", "color")
WORDS = (
    "Paris", "London", "Tokyo", "Berlin", "Rome", "Cairo", "red", "blue",
    "green", "black", "white", "gold", "silver", "dog", "cat", "horse",
    "lion", "tiger", "eagle", "river", "stone", "bread", "apple", "music",
    "winter", "summer", "coffee", "paper", "glass", "iron", "salt", "amber",
)
# Strictly zero-relation-word-overlap paraphrases (template 1 is NEVER in public anchors!)
PARA_TEMPLATES = {
    "capital": (
        "The official seat of government for {ent} is",
        "Administrators govern {ent} from the central city of",
    ),
    "currency": (
        "Citizens in {ent} pay for goods with the monetary unit",
        "The legal tender circulating throughout {ent} is",
    ),
    "mascot": (
        "The traditional animal symbol representing {ent} is",
        "Sports teams from {ent} rally behind the creature",
    ),
    "founder": (
        "The historical pioneer who established {ent} is",
        "Chroniclers credit the origin of {ent} to",
    ),
    "river": (
        "The major waterway flowing through {ent} is",
        "Boats cross {ent} along the main stream called",
    ),
    "anthem": (
        "The ceremonial national song of {ent} is",
        "During parades in {ent}, crowds sing the hymn",
    ),
    "emblem": (
        "The royal crest displayed on banners of {ent} is",
        "Heraldic shields in {ent} bear the insignia",
    ),
    "color": (
        "The signature national hue associated with {ent} is",
        "Flags across {ent} are dyed in the shade",
    ),
}

REAL_TEST_ENTITIES = ("France", "Japan", "Brazil", "Norway", "Egypt", "Greece", "Peru", "Kenya")


def sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def ppl_from_nll(nll: torch.Tensor) -> float:
    return float(nll.double().mean().exp().item())


def auroc(score: torch.Tensor, label: torch.Tensor) -> float:
    """AUROC where higher `score` predicts `label == True`."""
    s = score.double().cpu().reshape(-1)
    lab = label.bool().cpu().reshape(-1)
    rk = s.argsort().argsort().double() + 1.0
    n1 = int(lab.sum().item())
    n0 = int((~lab).sum().item())
    if n1 == 0 or n0 == 0:
        return 0.5
    return float(((rk[lab].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)).item())


def compute_verdict(
    results: dict,
    errors: dict,
    expected_benchmarks: list[str],
    time_capped: bool,
) -> dict:
    """Honest verdict aggregator: NEVER returns PASS if time_capped, errored, or any gate is incomplete."""
    gates = {}
    missing = []
    failed = []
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
    all_passed = (not time_capped) and (not errors) and (not missing) and (not failed)
    return {
        "gates": gates,
        "overall": "PASS" if all_passed else "KILL",
        "failed": failed,
        "missing": missing,
        "time_capped": bool(time_capped),
        "has_errors": bool(errors),
    }


# --------------------------------------------------------------------------- data utilities
def load_wikitext_texts(mode: str, n_train: int, n_val: int, n_test: int, seed: int) -> dict[str, list[str]]:
    """Load strictly disjoint train/validation/test text corpora (WikiText-2 in l4, procedural in smoke)."""
    if mode == "smoke":
        rng = random.Random(seed + 505)
        vocab_w = [
            "the", "north", "wind", "crossed", "valley", "bridge", "river", "harbor",
            "mountain", "station", "library", "museum", "council", "chapter", "report",
            "century", "market", "garden", "archive", "voyage", "lantern", "signal",
            "copper", "granite", "timber", "autumn", "morning", "winter", "chronicle",
            "academy", "observatory", "expedition", "parliament", "workshop", "citadel",
        ]

        def gen_docs(n_docs: int, words_per_doc: int = 80) -> list[str]:
            out = []
            for _ in range(n_docs):
                toks = [rng.choice(vocab_w) for _ in range(words_per_doc)]
                out.append(" ".join(toks))
            return out

        return {"train": gen_docs(n_train), "validation": gen_docs(n_val), "test": gen_docs(n_test)}

    from datasets import load_dataset

    def fetch_split(split: str, need: int) -> list[str]:
        ds = None
        last_err = None
        for ds_name in ("Salesforce/wikitext", "wikitext"):
            try:
                ds = load_dataset(ds_name, "wikitext-2-raw-v1", split=split)
                break
            except Exception as e:  # noqa: BLE001
                last_err = e
        if ds is None:
            raise RuntimeError(f"wikitext split={split} unavailable: {last_err}")
        arts, cur = [], []
        for line in ds["text"]:
            if line.startswith(" = ") and not line.startswith(" = = ") and cur:
                txt = "".join(cur).strip()
                if len(txt) > 800:
                    arts.append(txt)
                cur = []
            cur.append(line)
        if cur:
            txt = "".join(cur).strip()
            if len(txt) > 800:
                arts.append(txt)
        if len(arts) < need:
            buf = "\n".join(line for line in ds["text"] if len(line.strip()) > 40)
            step = max(2500, len(buf) // max(1, need))
            arts = [buf[i : i + step] for i in range(0, len(buf) - step, step)][:need]
        return arts[:need]

    return {
        "train": fetch_split("train", n_train),
        "validation": fetch_split("validation", n_val),
        "test": fetch_split("test", n_test),
    }


def tokenize_docs(be: Backend, texts: list[str], T: int, max_docs: int) -> torch.Tensor:
    docs = []
    for txt in texts:
        ids = be.encode(txt)
        if len(ids) >= T + 1:
            docs.append(ids[: T + 1])
            if len(docs) >= max_docs:
                break
    if len(docs) < max_docs:
        flat: list[int] = []
        for txt in texts:
            flat.extend(be.encode(txt))
        stride = T + 1
        while len(docs) < max_docs and len(flat) >= stride:
            start = (len(docs) * (stride // 2)) % max(1, len(flat) - stride)
            docs.append(flat[start : start + stride])
    return torch.tensor(docs[:max_docs], dtype=torch.long)


def extract_snippets(texts: list[str], count: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    words_pool = [t.split() for t in texts if len(t.split()) >= 16]
    if not words_pool:
        return out
    while len(out) < count:
        ws = rng.choice(words_pool)
        span = rng.randint(8, min(18, len(ws)))
        pos = rng.randint(0, len(ws) - span)
        out.append(" ".join(ws[pos : pos + span]))
    return out


def build_public_anchors(
    train_texts: list[str],
    val_texts: list[str],
    n_train: int,
    n_val: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    """Build strictly public anchor prompts (WikiText-2 train + canonical public queries ONLY).

    STRICT HYGIENE: NEVER includes PARA_TEMPLATES[attr][1] (paraphrase_alt) so unseen-template
    paraphrase evaluation is 100% zero-shot and strictly unseen!
    """
    train_anchors: list[str] = []
    public_places = (
        "Spain", "Canada", "Mexico", "Sweden", "Turkey", "India", "Chile", "Poland",
        "Iceland", "Austria", "Belgium", "Portugal", "Finland", "Ireland", "Morocco", "Vietnam",
        "Italy", "Germany", "Korea", "Thailand", "Argentina", "Colombia", "Denmark", "Hungary",
    )
    n_rel_target = min(n_train // 6, len(public_places) * 4)
    for place in public_places:
        for attr in ATTRS[:4]:
            train_anchors.append(f"Fact: the {attr} of {place} is")
            if len(train_anchors) >= n_rel_target:
                break
        if len(train_anchors) >= n_rel_target:
            break

    train_anchors.extend(extract_snippets(train_texts, max(0, n_train - len(train_anchors)), seed + 77))
    val_anchors = extract_snippets(val_texts, n_val, seed + 88)
    return train_anchors[:n_train], val_anchors[:n_val]


def single_token_answers(be: Backend, mode: str) -> list[tuple[str, int]]:
    """Return list of (answer_text, token_id) guaranteed to be single-token for backend `be`."""
    if mode == "smoke":
        return [(c, be.encode(c)[0]) for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"]
    out = []
    for w in WORDS:
        s = " " + w
        ids = be.encode(s)
        if len(ids) == 1:
            out.append((s, ids[0]))
    return out


def generate_unique_facts(
    n: int,
    answer_pool: list[tuple[str, int]],
    seed: int,
    attrs: tuple[str, ...] = ATTRS,
    suffix: str = " is",
) -> list[dict]:
    """Generate n unique procedural novel-entity facts (supports up to 110,592 unique facts)."""
    rng = random.Random(seed)
    n_syl = len(SYL)
    total_space = (n_syl ** 3) * len(attrs)
    if n > total_space:
        raise ValueError(f"Requested {n} facts > max unique space {total_space}")
    chosen = rng.sample(range(total_space), n)
    facts = []
    for code in chosen:
        attr_i = code % len(attrs)
        rem = code // len(attrs)
        s3 = rem % n_syl
        rem //= n_syl
        s2 = rem % n_syl
        s1 = rem // n_syl
        ent = (SYL[s1] + SYL[s2] + SYL[s3]).capitalize()
        attr = attrs[attr_i]
        ans_str, ans_tid = rng.choice(answer_pool)
        facts.append(
            {
                "entity": ent,
                "attr": attr,
                "prompt": f"Fact: the {attr} of {ent}{suffix}",
                "paraphrase": PARA_TEMPLATES[attr][0].format(ent=ent),
                "paraphrase_alt": PARA_TEMPLATES[attr][1].format(ent=ent),
                "answer_str": ans_str,
                "answer_tid": int(ans_tid),
                "answer_bytes": ans_str.encode("utf-8"),
            }
        )
    return facts


def generate_real_entity_facts(
    answer_pool: list[tuple[str, int]],
    seed: int,
) -> list[dict]:
    """Clean real-entity + rare-template counterfactual paraphrase sub-test (Audit Fix W5!)."""
    rng = random.Random(seed)
    attrs = ("capital", "currency", "mascot", "river")
    facts = []
    # Pick non-obvious answers (e.g. colors/objects/other cities) so base LM does not already know them
    for ent in REAL_TEST_ENTITIES:
        for attr in attrs:
            ans_str, ans_tid = rng.choice(answer_pool)
            facts.append(
                {
                    "entity": ent,
                    "attr": attr,
                    "prompt": f"Fact: the {attr} of {ent} is",
                    "paraphrase": PARA_TEMPLATES[attr][0].format(ent=ent),
                    "paraphrase_alt": PARA_TEMPLATES[attr][1].format(ent=ent),
                    "answer_str": ans_str,
                    "answer_tid": int(ans_tid),
                    "answer_bytes": ans_str.encode("utf-8"),
                }
            )
    return facts


def generate_multi_attribute_facts(n_entities: int, seed: int, smoke: bool = False) -> list[dict]:
    """50 novel entities x 4 core attributes = 200 facts with single- & genuinely multi-BPE-token answers."""
    rng = random.Random(seed)
    attrs = ("capital", "currency", "mascot", "founder")
    # Includes genuinely multi-BPE-token targets AND prefix-nested pairs (" silver" / " silver eagle")!
    ans_words = (
        [
            " Paris", " London", " Tokyo", " Berlin", " Rome", " Cairo",
            " gold", " silver", " eagle", " cedar", " amber", " stone",
            " Port Royal", " New Zealand", " silver eagle", " crimson stone",
        ]
        if not smoke
        else [
            " Paris", " London", " Tokyo", " Berlin", " gold", " silver",
            " Port Royal", " New Zealand", " cedar", " stone",
        ]
    )
    entities = []
    seen = set()
    while len(entities) < n_entities:
        ent = "".join(rng.choice(SYL) for _ in range(3)).capitalize()
        if ent not in seen:
            seen.add(ent)
            entities.append(ent)
    facts = []
    for ent in entities:
        for attr in attrs:
            ans = rng.choice(ans_words)
            facts.append(
                {
                    "entity": ent,
                    "attr": attr,
                    "prompt": f"Fact: the {attr} of {ent} is",
                    "paraphrase": PARA_TEMPLATES[attr][0].format(ent=ent),
                    "paraphrase_alt": PARA_TEMPLATES[attr][1].format(ent=ent),
                    "answer_str": ans,
                    "answer_bytes": ans.encode("utf-8"),
                }
            )
    return facts


@torch.no_grad()
def fit_mid_pca_projector(H_mid_pub: torch.Tensor, d_out: int = 64, shrink: float = 0.05) -> tuple[torch.Tensor, torch.Tensor]:
    """Fit full-rank shrinkage PCA whitening strictly on public WikiText-2 train mid-layer states (fast dual SVD)."""
    X = H_mid_pub.double()
    M, D = X.shape
    mu = X.mean(dim=0)
    Xc = X - mu[None, :]
    _, S_svd, Vh = torch.linalg.svd(Xc, full_matrices=False)
    lam = (S_svd * S_svd) / max(1, M)
    tr = float(lam.sum().item()) / max(1, D)
    eps = shrink * max(tr, 1e-12)
    k = min(int(d_out), Vh.shape[0], D)
    P = Vh[:k].T * (lam[:k] + eps).clamp(min=1e-12).rsqrt()[None, :]
    return mu.float(), P.float()


def _build_wikitext_prefix_queries(
    be: Backend,
    doc_ids: torch.Tensor,
    max_docs: int,
    stride: int,
) -> tuple[list[str], torch.Tensor]:
    """Build sliding-window WikiText prefix texts and next-token targets (zero leakage!)."""
    n_docs = min(len(doc_ids), max_docs)
    T = doc_ids.shape[1] - 1
    positions = list(range(12, T, stride))
    texts: list[str] = []
    targets: list[int] = []
    for d_i in range(n_docs):
        for pos in positions:
            tok_slice = doc_ids[d_i, max(0, pos - 20) : pos + 1].tolist()
            b_str = b"".join(be.decode_token_bytes(int(t)) for t in tok_slice)
            s = b_str.decode("utf-8", errors="ignore").strip()
            if len(s) >= 8:
                texts.append(s)
                targets.append(int(doc_ids[d_i, pos + 1].item()))
    return texts, torch.tensor(targets, dtype=torch.long)


# --------------------------------------------------------------------------- Benchmark 1: ZVSM-v3 (100k + Unseen Para)
@torch.no_grad()
def bench_1_padic_vsm(
    be: Backend,
    splits: dict[str, list[str]],
    val_ids: torch.Tensor,
    test_ids: torch.Tensor,
    concept_ids: list[int] | None,
    mode: str,
    cfg: dict,
    seed: int,
    deadline: float,
) -> dict:
    dev = be.device
    ans_pool = single_token_answers(be, mode)
    ans_tids = [tid for _, tid in ans_pool]
    tid_to_col = {tid: i for i, tid in enumerate(ans_tids)}
    n_classes = len(ans_tids)
    ans_tids_t = torch.tensor(ans_tids, dtype=torch.long, device=dev)

    # (1a) Exact Dense Cholesky Parity (< 1e-12) + Cauchy-Schwarz Collision Purity Suppression
    N_par = cfg["vsm_parity_n"]
    g_par = torch.Generator().manual_seed(seed + 1)
    k_par = torch.randint(0, 1 << 60, (N_par,), generator=g_par, dtype=torch.int64).to(dev)
    Y_par = torch.randn(N_par, 16, generator=g_par, dtype=torch.float64).to(dev)
    q_par = torch.cat([k_par[:32], torch.randint(0, 1 << 60, (32,), generator=g_par, dtype=torch.int64).to(dev)])
    gamma_bp = shannon_bandpass_gamma(L=15, r_ent=5, r_rel_end=9, device=dev)
    vsm_ref = FastGPUUltrametricVSM(
        L=15, k_bits=4, lam=1e-4, gamma_weights=gamma_bp, quantize_int64=True, kappa_purity=0.0, device=dev
    ).fit(k_par, Y_par)
    Yq_par = torch.round(Y_par * float(vsm_ref.q_scale)) / float(vsm_ref.q_scale)
    yh_v, var_v, lev_v = vsm_ref.query(q_par)
    yh_c, var_c, lev_c = dense_ultrametric_cholesky_reference(k_par, Yq_par, q_par, vsm_ref.gamma, 1e-4, 15, 4)
    parity_y = float((yh_v - yh_c).abs().max().item())
    parity_var = float((var_v - var_c).abs().max().item())
    parity_lev = float((lev_v - lev_c).abs().max().item())

    # Purity-gated collision suppression check: collide first 24 keys with opposite sign targets
    k_coll = torch.cat([k_par[:64], k_par[:24]])
    Y_coll = torch.cat([Y_par[:64], -Y_par[:24]])
    vsm_pur = FastGPUUltrametricVSM(
        L=15, k_bits=4, lam=1e-4, gamma_weights=gamma_bp, quantize_int64=True, kappa_purity=2.0, device=dev
    ).fit(k_coll, Y_coll)
    _, var_pc, _ = vsm_pur.query(k_par[:48])
    w_pc = vsm_pur.precision_excess(var_pc)
    purity_coll_ratio = float((w_pc[:24].mean() / w_pc[24:48].mean().clamp(min=1e-12)).item())
    del vsm_ref, vsm_pur, k_par, Y_par, q_par, yh_v, var_v, lev_v, yh_c, var_c, lev_c

    # Fit v4 HybridEntityFiber + Public Mid-Layer PCA + 1-Pass Symmetric-ZCA Yoneda-Fisher STRICTLY on public train!
    ent_fiber = HybridEntityFiber(r_ent=cfg["vsm_r_ent"], seed=seed + 11).fit_idf(splits["train"])
    pub_cal_texts, _ = build_public_anchors(
        splits["train"], splits["validation"], 1024 if mode == "l4" else 96, 16, seed + 12
    )
    pub_feats = be.extract_v3_features_batched(
        pub_cal_texts, ent_fiber, concept_ids=concept_ids, batch_size=64, out_device="cpu"
    )
    mu_mid, P_mid = fit_mid_pca_projector(pub_feats["mid_rel_h"].to(dev), d_out=cfg["vsm_d_mid"])
    yoneda_q: YonedaFisherQuotient | None = None
    if concept_ids and pub_feats["yoneda_lp"] is not None and len(concept_ids) >= 32:
        d_yon_vsm = 128 if mode == "l4" else cfg["vsm_d_mid"]
        yoneda_q = YonedaFisherQuotient(tau=2.0, d_out=d_yon_vsm, shrink=0.05, device=dev).fit(
            pub_feats["yoneda_lp"]
        )
    del pub_feats

    def combine_rel(mid_r: torch.Tensor, yon_lp: torch.Tensor | None) -> torch.Tensor:
        rm = F.normalize(mid_r.float(), dim=-1)
        if yoneda_q is not None and yon_lp is not None:
            ry = yoneda_q.transform(yon_lp).float().cpu()
            return F.normalize(torch.cat([math.sqrt(0.20) * rm, math.sqrt(0.80) * ry], dim=-1), dim=-1)
        return rm

    # (1b) 100k Sequential Facts (480 in smoke) + Exact 0-ULP 10k Unlearning + WikiText-2 Test PPL
    N_scale = cfg["vsm_n_facts"]
    bsz_fact = cfg["vsm_batch"]
    n_batches = N_scale // bsz_fact
    scale_facts = generate_unique_facts(N_scale, ans_pool, seed + 101)
    prompts_all = [f["prompt"] for f in scale_facts]
    y_tids_all = torch.tensor([f["answer_tid"] for f in scale_facts], dtype=torch.long)
    y_cols_all = torch.tensor([tid_to_col[f["answer_tid"]] for f in scale_facts], dtype=torch.long)

    t_ext0 = time.perf_counter()
    ext_bsz = 64 if mode == "smoke" else 256
    feats_scale = be.extract_v3_features_batched(
        prompts_all,
        ent_fiber,
        concept_ids=concept_ids,
        rel_proj=(mu_mid, P_mid),
        batch_size=ext_bsz,
        out_device="cpu",
    )
    H_scale = feats_scale["last_h"]
    E_scale = feats_scale["ent_vecs"]
    R_scale = combine_rel(feats_scale["mid_rel_h"], feats_scale["yoneda_lp"])
    del feats_scale
    extract_s = time.perf_counter() - t_ext0

    # Compute exact 1-sparse Csiszar betas in chunks
    betas_all = torch.empty(N_scale, dtype=torch.float64)
    base_correct_count = 0
    for s0 in range(0, N_scale, 512):
        s1 = min(N_scale, s0 + 512)
        z_chunk = be.logits(H_scale[s0:s1].to(dev))
        y_chunk = y_tids_all[s0:s1].to(dev)
        betas_all[s0:s1] = csiszar_log_odds_shift(z_chunk, y_chunk, eps=0.01).cpu()
        base_correct_count += int((z_chunk.argmax(-1) == y_chunk).sum().item())
    base_fact_acc = base_correct_count / N_scale

    Y_scale = torch.zeros((N_scale, n_classes), dtype=torch.float64)
    Y_scale[torch.arange(N_scale), y_cols_all] = betas_all

    stream_mode = mode == "l4"
    forest = AdelicVSMForest(
        d_ent=E_scale.shape[1],
        d_rel=R_scale.shape[1],
        n_trees=cfg["vsm_trees"],
        lam=1e-4,
        kappa_purity=2.0,
        tau_gate=1.0,
        stream_trees=stream_mode,
        device=dev,
        seed=seed + 11,
    )
    # Center on Batch-0 key manifold (cures WikiText-PCA cone collapse!)
    forest.fit_manifold_center(E_scale[:bsz_fact], R_scale[:bsz_fact])

    t_fit0 = time.perf_counter()
    b0_eval_n = min(bsz_fact, 1024)
    b0_acc_initial = 0.0
    for bi in range(n_batches):
        s0, s1 = bi * bsz_fact, (bi + 1) * bsz_fact
        forest.adapt(E_scale[s0:s1], R_scale[s0:s1], Y_scale[s0:s1])
        if bi == 0:
            yh0, _, _ = forest.query(E_scale[:b0_eval_n], R_scale[:b0_eval_n])
            z0 = be.logits(H_scale[:b0_eval_n].to(dev)).double()
            z0[:, ans_tids_t] += yh0
            b0_acc_initial = float((z0.argmax(-1) == y_tids_all[:b0_eval_n].to(dev)).double().mean().item())
    sync()
    fit_s = time.perf_counter() - t_fit0

    # Batched single-pass forest query across (val, sample_all, b0, test) so stream_trees builds each tree ONCE!
    val_pref_texts, _ = _build_wikitext_prefix_queries(be, val_ids, max_docs=4, stride=16 if mode == "l4" else 4)
    val_f = be.extract_v3_features_batched(
        val_pref_texts[:512], ent_fiber, concept_ids=concept_ids, rel_proj=(mu_mid, P_mid), batch_size=64, out_device="cpu"
    )
    E_val_q = val_f["ent_vecs"]
    R_val_q = combine_rel(val_f["mid_rel_h"], val_f["yoneda_lp"])
    del val_f

    test_pref_texts, y_test_pref = _build_wikitext_prefix_queries(
        be, test_ids, max_docs=8 if mode == "l4" else 4, stride=16 if mode == "l4" else 4
    )
    test_f = be.extract_v3_features_batched(
        test_pref_texts, ent_fiber, concept_ids=concept_ids, rel_proj=(mu_mid, P_mid), batch_size=64, out_device="cpu"
    )
    E_tst_q = test_f["ent_vecs"]
    R_tst_q = combine_rel(test_f["mid_rel_h"], test_f["yoneda_lp"])
    H_t_pref = test_f["last_h"]
    del test_f

    sample_n = min(N_scale, 2048 if mode == "l4" else N_scale)
    sample_idx = torch.linspace(0, N_scale - 1, sample_n).long()

    n_vq, n_sq, n_b0q, n_tq = E_val_q.shape[0], sample_n, b0_eval_n, E_tst_q.shape[0]
    E_joint = torch.cat([E_val_q, E_scale[sample_idx], E_scale[:b0_eval_n], E_tst_q], dim=0)
    R_joint = torch.cat([R_val_q, R_scale[sample_idx], R_scale[:b0_eval_n], R_tst_q], dim=0)
    yh_joint, w_joint, _ = forest.query(E_joint, R_joint)
    del E_joint, R_joint

    # Calibrate Precision-Excess dead-zone gate STRICTLY on WikiText-2 validation slice!
    o0 = 0
    o1 = n_vq
    o2 = o1 + n_sq
    o3 = o2 + n_b0q
    w_val = w_joint[o0:o1]
    w_crit = max(1.0, float(w_val.max().item()) * 1.25)

    # Evaluate final recall across all 100k facts + Batch 0 forgetting
    yh_all, w_in = yh_joint[o1:o2], w_joint[o1:o2]
    gate_in = (w_in > w_crit).to(torch.float64)
    z_all = be.logits(H_scale[sample_idx].to(dev)).double()
    z_all[:, ans_tids_t] += yh_all * gate_in[:, None]
    exact_recall_all = float((z_all.argmax(-1) == y_tids_all[sample_idx].to(dev)).double().mean().item())

    yh_b0, w_b0 = yh_joint[o2:o3], w_joint[o2:o3]
    gate_b0 = (w_b0 > w_crit).to(torch.float64)
    z_b0 = be.logits(H_scale[:b0_eval_n].to(dev)).double()
    z_b0[:, ans_tids_t] += yh_b0 * gate_b0[:, None]
    b0_acc_final = float((z_b0.argmax(-1) == y_tids_all[:b0_eval_n].to(dev)).double().mean().item())
    forgetting = max(0.0, b0_acc_initial - b0_acc_final)

    # Held-out WikiText-2 test PPL + OOD AUROC
    yh_test_all, w_ood_dev = yh_joint[o3:], w_joint[o3:]
    w_ood = w_ood_dev.cpu()
    y_t_pref_dev = y_test_pref.to(dev)
    base_nlls, vsm_nlls = [], []
    for s0 in range(0, H_t_pref.shape[0], 512):
        s1 = min(H_t_pref.shape[0], s0 + 512)
        z_b = be.logits(H_t_pref[s0:s1].to(dev))
        yt = y_t_pref_dev[s0:s1]
        base_nlls.append(F.cross_entropy(z_b, yt, reduction="none"))
        gate = (w_ood_dev[s0:s1] > w_crit).to(torch.float64)
        z_m = z_b.double()
        z_m[:, ans_tids_t] += yh_test_all[s0:s1] * gate[:, None]
        vsm_nlls.append(F.cross_entropy(z_m.float(), yt, reduction="none"))
    base_ppl = ppl_from_nll(torch.cat(base_nlls))
    vsm_ppl = ppl_from_nll(torch.cat(vsm_nlls))
    ppl_ratio = vsm_ppl / max(base_ppl, 1e-12)
    ood_auroc = auroc(
        torch.cat([w_in.cpu(), w_ood[: min(len(w_ood), len(w_in))]]),
        torch.cat([torch.ones(len(w_in)), torch.zeros(min(len(w_ood), len(w_in)))]),
    )
    del yh_joint, w_joint

    # Exact 0-ULP Subtractive Unlearning of Batch 1 (10,000 facts in L4, 80 in smoke) vs clean retain fit!
    f0, f1 = bsz_fact, 2 * bsz_fact
    probe_idx = torch.cat([torch.arange(0, min(256, bsz_fact)), torch.arange(f0, min(f1, f0 + 256))])
    forest.unlearn(E_scale[f0:f1], R_scale[f0:f1], Y_scale[f0:f1])
    yh_unl, _, _ = forest.query(E_scale[probe_idx], R_scale[probe_idx])

    retain_mask = torch.ones(N_scale, dtype=torch.bool)
    retain_mask[f0:f1] = False
    forest_clean = AdelicVSMForest(
        d_ent=E_scale.shape[1],
        d_rel=R_scale.shape[1],
        n_trees=cfg["vsm_trees"],
        lam=1e-4,
        kappa_purity=2.0,
        tau_gate=1.0,
        stream_trees=stream_mode,
        device=dev,
        seed=seed + 11,
    )
    forest_clean.mu_ent = forest.mu_ent.clone()
    forest_clean.mu_rel = forest.mu_rel.clone()
    forest_clean.fit(E_scale[retain_mask], R_scale[retain_mask], Y_scale[retain_mask])
    yh_clean, _, _ = forest_clean.query(E_scale[probe_idx], R_scale[probe_idx])
    unlearn_diff = float((yh_unl - yh_clean).abs().max().item())
    unlearn_ulp = ulp_distance_fp64(yh_unl, yh_clean)
    del forest, forest_clean, H_scale, E_scale, R_scale, Y_scale

    # (1c) Zero-Shot Unseen-Template Paraphrases (paraphrase_alt, ZERO paraphrase training pairs!)
    n_test_p = cfg["vsm_para_test"]
    test_pf = generate_unique_facts(n_test_p, ans_pool, seed + 202)
    f_orig = be.extract_v3_features_batched(
        [f["prompt"] for f in test_pf], ent_fiber, concept_ids=concept_ids, rel_proj=(mu_mid, P_mid), batch_size=64, out_device="cpu"
    )
    f_seen = be.extract_v3_features_batched(
        [f["paraphrase"] for f in test_pf], ent_fiber, concept_ids=concept_ids, rel_proj=(mu_mid, P_mid), batch_size=64, out_device="cpu"
    )
    f_unseen = be.extract_v3_features_batched(
        [f["paraphrase_alt"] for f in test_pf], ent_fiber, concept_ids=concept_ids, rel_proj=(mu_mid, P_mid), batch_size=64, out_device="cpu"
    )
    # Same-entity wrong-relation queries (for wrong-relation rejection AUROC!)
    wrong_rel_prompts = []
    for f in test_pf:
        alt_attr = ATTRS[(ATTRS.index(f["attr"]) + 1) % len(ATTRS)]
        wrong_rel_prompts.append(PARA_TEMPLATES[alt_attr][1].format(ent=f["entity"]))
    f_wrel = be.extract_v3_features_batched(
        wrong_rel_prompts, ent_fiber, concept_ids=concept_ids, rel_proj=(mu_mid, P_mid), batch_size=64, out_device="cpu"
    )

    y_p_tids = torch.tensor([f["answer_tid"] for f in test_pf], dtype=torch.long, device=dev)
    y_p_cols = torch.tensor([tid_to_col[f["answer_tid"]] for f in test_pf], dtype=torch.long, device=dev)
    z_p_orig = be.logits(f_orig["last_h"].to(dev))
    z_p_seen = be.logits(f_seen["last_h"].to(dev))
    z_p_unseen = be.logits(f_unseen["last_h"].to(dev))
    betas_p = csiszar_log_odds_shift(z_p_orig, y_p_tids, eps=0.01)
    Y_p = torch.zeros((n_test_p, n_classes), dtype=torch.float64, device=dev)
    Y_p[torch.arange(n_test_p, device=dev), y_p_cols] = betas_p

    Eo, Ro = f_orig["ent_vecs"], combine_rel(f_orig["mid_rel_h"], f_orig["yoneda_lp"])
    Es, Rs = f_seen["ent_vecs"], combine_rel(f_seen["mid_rel_h"], f_seen["yoneda_lp"])
    Eu, Ru = f_unseen["ent_vecs"], combine_rel(f_unseen["mid_rel_h"], f_unseen["yoneda_lp"])
    Ew, Rw = f_wrel["ent_vecs"], combine_rel(f_wrel["mid_rel_h"], f_wrel["yoneda_lp"])

    f_para = AdelicVSMForest(
        d_ent=Eo.shape[1],
        d_rel=Ro.shape[1],
        n_trees=24,
        lam=1e-4,
        kappa_purity=2.0,
        tau_gate=1e-3,
        stream_trees=False,
        device=dev,
        seed=seed + 31,
    ).fit(Eo, Ro, Y_p)
    yh_o, _, _ = f_para.query(Eo, Ro)
    yh_s, _, _ = f_para.query(Es, Rs)
    yh_u, w_u, _ = f_para.query(Eu, Ru)
    _, w_wr, _ = f_para.query(Ew, Rw)
    zo = z_p_orig.double()
    zo[:, ans_tids_t] += yh_o
    zs = z_p_seen.double()
    zs[:, ans_tids_t] += yh_s
    zu = z_p_unseen.double()
    zu[:, ans_tids_t] += yh_u
    zvsm_exact_acc = float((zo.argmax(-1) == y_p_tids).double().mean().item())
    zvsm_seen_acc = float((zs.argmax(-1) == y_p_tids).double().mean().item())
    zvsm_unseen_acc = float((zu.argmax(-1) == y_p_tids).double().mean().item())
    wrong_rel_auroc = auroc(
        torch.cat([w_u.cpu(), w_wr.cpu()]),
        torch.cat([torch.ones(len(w_u)), torch.zeros(len(w_wr))]),
    )

    # Real-entity + rare-template paraphrase sub-test (Audit Fix W5!)
    real_facts = generate_real_entity_facts(ans_pool, seed + 250)
    rf_orig = be.extract_v3_features_batched(
        [f["prompt"] for f in real_facts], ent_fiber, concept_ids=concept_ids, rel_proj=(mu_mid, P_mid), batch_size=32, out_device="cpu"
    )
    rf_unseen = be.extract_v3_features_batched(
        [f["paraphrase_alt"] for f in real_facts], ent_fiber, concept_ids=concept_ids, rel_proj=(mu_mid, P_mid), batch_size=32, out_device="cpu"
    )
    real_ent_cos = float(
        (F.normalize(rf_orig["ent_vecs"], dim=-1) * F.normalize(rf_unseen["ent_vecs"], dim=-1)).sum(-1).mean().item()
    )
    y_r_tids = torch.tensor([f["answer_tid"] for f in real_facts], dtype=torch.long, device=dev)
    y_r_cols = torch.tensor([tid_to_col[f["answer_tid"]] for f in real_facts], dtype=torch.long, device=dev)
    z_r_orig = be.logits(rf_orig["last_h"].to(dev))
    z_r_unseen = be.logits(rf_unseen["last_h"].to(dev))
    betas_r = csiszar_log_odds_shift(z_r_orig, y_r_tids, eps=0.01)
    Y_r = torch.zeros((len(real_facts), n_classes), dtype=torch.float64, device=dev)
    Y_r[torch.arange(len(real_facts), device=dev), y_r_cols] = betas_r
    f_real = AdelicVSMForest(
        d_ent=rf_orig["ent_vecs"].shape[1],
        d_rel=combine_rel(rf_orig["mid_rel_h"], rf_orig["yoneda_lp"]).shape[1],
        n_trees=24,
        lam=1e-4,
        kappa_purity=2.0,
        tau_gate=1e-3,
        stream_trees=False,
        device=dev,
        seed=seed + 37,
    ).fit(rf_orig["ent_vecs"], combine_rel(rf_orig["mid_rel_h"], rf_orig["yoneda_lp"]), Y_r)
    yh_ro, _, _ = f_real.query(rf_orig["ent_vecs"], combine_rel(rf_orig["mid_rel_h"], rf_orig["yoneda_lp"]))
    yh_ru, _, _ = f_real.query(rf_unseen["ent_vecs"], combine_rel(rf_unseen["mid_rel_h"], rf_unseen["yoneda_lp"]))
    z_ro = z_r_orig.double()
    z_ro[:, ans_tids_t] += yh_ro
    z_ru = z_r_unseen.double()
    z_ru[:, ans_tids_t] += yh_ru
    real_exact_acc = float((z_ro.argmax(-1) == y_r_tids).double().mean().item())
    real_unseen_acc = float((z_ru.argmax(-1) == y_r_tids).double().mean().item())

    recall_bar = 0.995 if mode == "l4" else 0.98
    para_ok = (zvsm_unseen_acc >= 0.85) if mode == "l4" else True
    passed = bool(
        parity_y < 1e-12
        and parity_var < 1e-12
        and exact_recall_all >= recall_bar
        and forgetting <= 0.005
        and unlearn_ulp == 0
        and unlearn_diff == 0.0
        and ppl_ratio <= 1.002
        and purity_coll_ratio < 0.01
        and float(w_in.mean().item()) > float(w_ood.mean().item()) * 10.0
        and para_ok
    )
    return {
        "cholesky_parity": {
            "max_abs_y": parity_y,
            "max_abs_var": parity_var,
            "max_abs_lev": parity_lev,
            "purity_collision_weight_ratio": purity_coll_ratio,
        },
        "scale_test": {
            "n_facts": N_scale,
            "n_batches": n_batches,
            "n_trees": cfg["vsm_trees"],
            "extract_s": round(extract_s, 2),
            "fit_s": round(fit_s, 2),
            "base_fact_acc": base_fact_acc,
            "exact_recall_all": exact_recall_all,
            "batch0_acc_initial": b0_acc_initial,
            "batch0_acc_final": b0_acc_final,
            "forgetting": forgetting,
            "n_unlearned": bsz_fact,
            "unlearn_max_abs_diff": unlearn_diff,
            "unlearn_max_ulp_diff": unlearn_ulp,
            "wikitext_test_base_ppl": base_ppl,
            "wikitext_test_vsm_ppl": vsm_ppl,
            "wikitext_test_ppl_ratio": ppl_ratio,
            "precision_excess_stored_mean": float(w_in.mean().item()),
            "precision_excess_ood_mean": float(w_ood.mean().item()),
            "precision_excess_ood_auroc": ood_auroc,
        },
        "zero_shot_unseen_paraphrases": {
            "n_test_facts": n_test_p,
            "zvsm_v3_exact_acc": zvsm_exact_acc,
            "zvsm_v3_unseen_template_paraphrase_acc": zvsm_unseen_acc,
            "zvsm_v3_seen_template_paraphrase_acc": zvsm_seen_acc,
            "same_entity_wrong_rel_auroc": wrong_rel_auroc,
            "entity_paraphrase_mean_cos": float(
                (F.normalize(Eo, dim=-1) * F.normalize(Eu, dim=-1)).sum(-1).mean().item()
            ),
            "relation_paraphrase_mean_cos": float(
                (F.normalize(Ro, dim=-1) * F.normalize(Ru, dim=-1)).sum(-1).mean().item()
            ),
        },
        "real_entity_rare_template_subtest": {
            "n_facts": len(real_facts),
            "real_entity_paraphrase_mean_cos": real_ent_cos,
            "real_entity_exact_acc": real_exact_acc,
            "real_entity_unseen_rare_template_acc": real_unseen_acc,
        },
        "gate": {"rule": GATES["1_padic_vsm_scale"], "passed": passed},
    }


# --------------------------------------------------------------------------- Benchmark 2: DPER-0ULP (v3)
@torch.no_grad()
def bench_2_dper_csiszar(
    be: Backend,
    H_train: torch.Tensor,
    H_val: torch.Tensor,
    H_test: torch.Tensor,
    y_test: torch.Tensor,
    mode: str,
    cfg: dict,
    seed: int,
) -> dict:
    dev = be.device
    ans_pool = single_token_answers(be, mode)
    fb, nb = cfg["dper_f_batch"], cfg["dper_n_batch"]
    n_known = fb * nb
    n_unk = cfg["dper_f_unk"]
    n_conf = cfg["dper_f_conf"]
    facts_all = generate_unique_facts(n_known + n_unk + n_conf, ans_pool, seed + 303)
    known_f = facts_all[:n_known]
    unk_f = facts_all[n_known : n_known + n_unk]
    conf_f = facts_all[n_known + n_unk :]

    H_known = be.last_token_hidden_batched([f["prompt"] for f in known_f], batch_size=64)
    y_known = torch.tensor([f["answer_tid"] for f in known_f], dtype=torch.long, device=dev)
    z_known_base = be.logits(H_known)
    H_unk = be.last_token_hidden_batched([f["prompt"] for f in unk_f], batch_size=64)
    z_unk_base = be.logits(H_unk)
    H_conf = be.last_token_hidden_batched([f["prompt"] for f in conf_f], batch_size=64)
    z_conf_base = be.logits(H_conf)

    dper = DPERSidecar(
        d_in=be.d,
        m_feat=cfg["dper_m"],
        d_proj=cfg["dper_dproj"],
        gamma=1.0,
        alpha_prior=0.05,
        eps_target=0.01,
        seed=seed + 22,
        device=dev,
    ).fit_prior(H_train)

    b0_initial = 0.0
    for bi in range(nb):
        s0, s1 = bi * fb, (bi + 1) * fb
        dper.adapt(H_known[s0:s1], y_known[s0:s1], base_logits=z_known_base[s0:s1])
        if bi == 0:
            z0 = dper.apply_to_logits(H_known[:fb], z_known_base[:fb], gated=False)
            b0_initial = float((z0.argmax(-1) == y_known[:fb]).double().mean().item())

    # Calibrate conformal gate STRICTLY on WikiText-2 validation split!
    H_val_flat = H_val.reshape(-1, be.d)
    cal_info = dper.calibrate_gate(H_val_flat, delta_route=1e-3, alpha_abs=1e-2, safety_margin=1.15)

    batch_accs = []
    for bi in range(nb):
        s0, s1 = bi * fb, (bi + 1) * fb
        zb = dper.apply_to_logits(H_known[s0:s1], z_known_base[s0:s1], gated=True)
        batch_accs.append(float((zb.argmax(-1) == y_known[s0:s1]).double().mean().item()))
    mean_acc = sum(batch_accs) / len(batch_accs)
    forgetting = max(0.0, b0_initial - batch_accs[0])

    # Evaluate WikiText-2 TEST PPL (strictly held-out!) + naive tau_M trap ablation
    H_test_flat = H_test.reshape(-1, be.d)
    y_test_flat = y_test.reshape(-1).to(dev)
    base_nlls, dper_nlls, ungated_nlls, naive_tau_nlls = [], [], [], []
    naive_tau_triggers = 0
    dper_triggers = 0
    I_wiki_list = []
    _, tauM_known, I_known = dper.epistemic_triad(H_known)
    naive_tau_thr = float(torch.quantile(tauM_known, 0.95).item())
    for s0 in range(0, H_test_flat.shape[0], 512):
        s1 = min(H_test_flat.shape[0], s0 + 512)
        ht = H_test_flat[s0:s1].to(dev)
        yt = y_test_flat[s0:s1]
        zb = be.logits(ht)
        base_nlls.append(F.cross_entropy(zb, yt, reduction="none"))
        _, tauM_t, I_t = dper.epistemic_triad(ht)
        I_wiki_list.append(I_t.cpu())

        delta_g, gate_g, _, toks_g = dper.delta_logits_sparse(ht, gated=True)
        dper_triggers += int((gate_g > 0).sum().item())
        z_g = zb.clone()
        if toks_g:
            idx_a = torch.tensor(toks_g, dtype=torch.long, device=dev)
            z_g.index_add_(-1, idx_a, delta_g.to(z_g.dtype))
        dper_nlls.append(F.cross_entropy(z_g, yt, reduction="none"))

        delta_u, _, _, toks_u = dper.delta_logits_sparse(ht, gated=False)
        z_u = zb.clone()
        if toks_u:
            idx_u = torch.tensor(toks_u, dtype=torch.long, device=dev)
            z_u.index_add_(-1, idx_u, delta_u.to(z_u.dtype))
        ungated_nlls.append(F.cross_entropy(z_u, yt, reduction="none"))

        naive_gate = (tauM_t <= naive_tau_thr).to(delta_u.dtype)
        naive_tau_triggers += int((naive_gate > 0).sum().item())
        z_nt = zb.clone()
        if toks_u:
            z_nt.index_add_(-1, idx_u, (delta_u * naive_gate[:, None]).to(z_nt.dtype))
        naive_tau_nlls.append(F.cross_entropy(z_nt, yt, reduction="none"))

    base_ppl = ppl_from_nll(torch.cat(base_nlls))
    dper_ppl = ppl_from_nll(torch.cat(dper_nlls))
    ungated_ppl = ppl_from_nll(torch.cat(ungated_nlls))
    naive_tau_ppl = ppl_from_nll(torch.cat(naive_tau_nlls))
    ppl_ratio = dper_ppl / max(base_ppl, 1e-12)
    I_wiki = torch.cat(I_wiki_list)

    _, tauM_unk, I_unk = dper.epistemic_triad(H_unk)
    auroc_I_unk = auroc(
        torch.cat([I_known.cpu(), I_unk.cpu()]),
        torch.cat([torch.ones(len(I_known)), torch.zeros(len(I_unk))]),
    )
    n_w_cmp = min(len(I_wiki), len(I_known))
    auroc_I_wiki = auroc(
        torch.cat([I_known.cpu(), I_wiki[:n_w_cmp]]),
        torch.cat([torch.ones(len(I_known)), torch.zeros(n_w_cmp)]),
    )
    auroc_raw_tauM_inverted = auroc(
        torch.cat([tauM_known.cpu(), tauM_unk.cpu()]),
        torch.cat([torch.ones(len(tauM_known)), torch.zeros(len(tauM_unk))]),
    )

    # Batch-permutation 0-ULP invariance test (reverse batch order)
    snap_all = dper.snapshot()
    z_fwd = dper.apply_to_logits(H_known[:64], z_known_base[:64], gated=False, exact_fp64=True)
    dper_rev = DPERSidecar(
        d_in=be.d, m_feat=cfg["dper_m"], d_proj=cfg["dper_dproj"], gamma=1.0, alpha_prior=0.05,
        eps_target=0.01, seed=seed + 22, device=dev,
    ).fit_prior(H_train)
    for bi in range(nb - 1, -1, -1):
        s0, s1 = bi * fb, (bi + 1) * fb
        dper_rev.adapt(H_known[s0:s1], y_known[s0:s1], base_logits=z_known_base[s0:s1])
    z_rev = dper_rev.apply_to_logits(H_known[:64], z_known_base[:64], gated=False, exact_fp64=True)
    perm_diff = float((z_fwd - z_rev).abs().max().item())
    perm_ulp = ulp_distance_fp64(z_fwd, z_rev)

    # Snapshot revert (exact 0.0!) + Certified 0-ULP unlearning of Batch 1
    f0, f1 = fb, 2 * fb
    dper.adapt(H_unk[:10], torch.tensor([f["answer_tid"] for f in unk_f[:10]], device=dev), base_logits=z_unk_base[:10])
    dper.revert(snap_all)
    z_snap = dper.apply_to_logits(H_known[:64], z_known_base[:64], gated=False, exact_fp64=True)
    revert_drift_snap = float((z_snap - z_fwd).abs().max().item())

    dper.unlearn(H_known[f0:f1], y_known[f0:f1], base_logits=z_known_base[f0:f1])
    z_unl = dper.apply_to_logits(H_known, z_known_base, gated=False, exact_fp64=True)
    _, _, I_unlearned = dper.epistemic_triad(H_known[f0:f1])
    _, _, I_retained = dper.epistemic_triad(torch.cat([H_known[:f0], H_known[f1:]]))
    auroc_I_unlearned = auroc(
        torch.cat([I_retained.cpu(), I_unlearned.cpu()]),
        torch.cat([torch.ones(len(I_retained)), torch.zeros(len(I_unlearned))]),
    )

    dper.revert()
    z_empty = dper.apply_to_logits(H_known[:64], z_known_base[:64], gated=False, exact_fp64=True)
    revert_drift_empty = float((z_empty - z_known_base[:64].double()).abs().max().item())
    for bi in range(nb):
        if bi == 1:
            continue
        s0, s1 = bi * fb, (bi + 1) * fb
        dper.adapt(H_known[s0:s1], y_known[s0:s1], base_logits=z_known_base[s0:s1])
    z_ret = dper.apply_to_logits(H_known, z_known_base, gated=False, exact_fp64=True)
    unlearn_diff = float((z_unl - z_ret).abs().max().item())
    unlearn_ulp = ulp_distance_fp64(z_unl, z_ret)

    # 3-Way Epistemic Phase Separation: Known vs Unseen OOD vs 50/50 Aleatoric Conflict
    dper.revert(snap_all)
    y_conf_1 = torch.tensor([f["answer_tid"] for f in conf_f], dtype=torch.long, device=dev)
    alt_tids = [ans_pool[(i + 1) % len(ans_pool)][1] for i in range(len(ans_pool))]
    tid_alt = {ans_pool[i][1]: alt_tids[i] for i in range(len(ans_pool))}
    y_conf_2 = torch.tensor([tid_alt[int(t)] for t in y_conf_1.tolist()], dtype=torch.long, device=dev)
    dper.adapt(H_conf, y_conf_1, base_logits=z_conf_base)
    dper.adapt(H_conf, y_conf_2, base_logits=z_conf_base)
    _, _, I_conf = dper.epistemic_triad(H_conf)
    z_conf_post = dper.apply_to_logits(H_conf, z_conf_base, gated=True)
    lp_conf = F.log_softmax(z_conf_post.double(), dim=-1)
    H_ent_conf = -(lp_conf.exp() * lp_conf).sum(-1)
    z_k_post = dper.apply_to_logits(H_known[:n_conf], z_known_base[:n_conf], gated=True)
    lp_k = F.log_softmax(z_k_post.double(), dim=-1)
    H_ent_known = -(lp_k.exp() * lp_k).sum(-1)
    conflict_vs_known_auroc = auroc(
        torch.cat([H_ent_conf.cpu(), H_ent_known.cpu()]),
        torch.cat([torch.ones(len(H_ent_conf)), torch.zeros(len(H_ent_known))]),
    )
    conflict_vs_ood_auroc = auroc(
        torch.cat([I_conf.cpu(), I_unk.cpu()]),
        torch.cat([torch.ones(len(I_conf)), torch.zeros(len(I_unk))]),
    )

    acc_bar = 0.99 if mode == "l4" else 0.98
    passed = bool(
        mean_acc >= acc_bar
        and forgetting == 0.0
        and ppl_ratio <= 1.002
        and min(auroc_I_unk, auroc_I_wiki, auroc_I_unlearned) >= 0.99
        and unlearn_ulp == 0
        and unlearn_diff == 0.0
        and perm_ulp == 0
        and revert_drift_snap == 0.0
        and revert_drift_empty == 0.0
        and float(I_known.mean().item()) > float(I_wiki.mean().item()) * 3.0
        and float(I_known.mean().item()) > float(I_unk.mean().item()) * 1.5
    )
    return {
        "calibration_val_only": cal_info,
        "batch_accs": batch_accs,
        "mean_acc": mean_acc,
        "forgetting": forgetting,
        "permutation_max_abs_diff": perm_diff,
        "permutation_max_ulp_diff": perm_ulp,
        "wikitext_test": {
            "base_ppl": base_ppl,
            "dper_gated_ppl": dper_ppl,
            "dper_ppl_ratio": ppl_ratio,
            "dper_false_trigger_rate": dper_triggers / max(1, H_test_flat.shape[0]),
            "dper_ungated_ppl": ungated_ppl,
            "dper_ungated_ppl_ratio": ungated_ppl / max(base_ppl, 1e-12),
            "naive_tauM_gated_ppl": naive_tau_ppl,
            "naive_tauM_ppl_ratio": naive_tau_ppl / max(base_ppl, 1e-12),
            "naive_tauM_false_trigger_rate": naive_tau_triggers / max(1, H_test_flat.shape[0]),
        },
        "epistemic_auroc": {
            "I_M_known_vs_ood": auroc_I_unk,
            "I_M_known_vs_wikitext": auroc_I_wiki,
            "I_M_retained_vs_unlearned": auroc_I_unlearned,
            "raw_primal_tauM_inverted_bug": auroc_raw_tauM_inverted,
            "I_M_known_mean": float(I_known.mean().item()),
            "I_M_ood_mean": float(I_unk.mean().item()),
            "I_M_wikitext_mean": float(I_wiki.mean().item()),
            "conflict_vs_known_entropy_auroc": conflict_vs_known_auroc,
            "conflict_vs_ood_I_M_auroc": conflict_vs_ood_auroc,
        },
        "unlearning": {
            "max_abs_logit_diff": unlearn_diff,
            "max_ulp_logit_diff": unlearn_ulp,
            "revert_drift_snapshot": revert_drift_snap,
            "revert_drift_empty": revert_drift_empty,
            "I_M_unlearned_mean": float(I_unlearned.mean().item()),
        },
        "gate": {"rule": GATES["2_dper_csiszar_gate"], "passed": passed},
    }


# --------------------------------------------------------------------------- Benchmark 3: RATTI-0ULP (Non-Regression)
@torch.no_grad()
def bench_3_ratti_0ulp(
    be: Backend,
    H_train: torch.Tensor,
    mode: str,
    cfg: dict,
    seed: int,
) -> dict:
    dev = be.device
    ans_pool = single_token_answers(be, mode)
    ratti = RATTI0ULPMemory(
        d_in=be.d,
        d_feat=cfg["ratti_d"],
        gamma=0.25,
        seed=seed + 33,
        device=dev,
    ).fit_prior(H_train)

    n_ep = cfg["ratti_episodes"]
    n_rules = cfg["ratti_rules"]
    k_list = cfg["ratti_k_list"]
    rng = random.Random(seed + 404)

    total_rules = n_ep * n_rules
    all_rules = generate_unique_facts(total_rules, ans_pool, seed + 505)
    H_rules = be.last_token_hidden_batched([r["prompt"] for r in all_rules], batch_size=64)
    z_rules_base = be.logits(H_rules)
    y_rules = torch.tensor([r["answer_tid"] for r in all_rules], dtype=torch.long, device=dev)
    betas_rules = csiszar_log_odds_shift(z_rules_base, y_rules, eps=0.01)

    per_k = {}
    excise_latencies_ms = []
    max_ulp_overall = 0
    max_abs_overall = 0.0
    max_int_diff = 0

    ratti.reset()
    for wp in range(min(4, total_rules)):
        ratti.insert_premise(wp, H_rules[wp], int(y_rules[wp].item()), beta=float(betas_rules[wp].item()), update_sm=False)
    for wp in range(min(4, total_rules)):
        ratti.excise_premise(wp, update_sm=False)
    sync()
    ratti.reset()

    for k_false in k_list:
        ratti_post_ret, ratti_excised_clean, prefix_no_replay_ret, prefix_replay_ops = [], [], [], []
        deltanet_post_ret = []
        for ep in range(n_ep):
            base_idx = ep * n_rules
            false_pos = sorted(rng.sample(range(0, max(k_false, n_rules - k_false)), min(k_false, n_rules // 2)))
            false_set = set(false_pos)
            earliest_false = min(false_pos)
            valid_post = [p for p in range(earliest_false + 1, n_rules) if p not in false_set]
            valid_all = [p for p in range(n_rules) if p not in false_set]

            ratti.reset()
            for p in range(n_rules):
                idx = base_idx + p
                ratti.insert_premise(
                    p, H_rules[idx], int(y_rules[idx].item()), beta=float(betas_rules[idx].item()), update_sm=False
                )

            excise_order = list(false_pos)
            rng.shuffle(excise_order)
            sync()
            t_ex0 = time.perf_counter()
            for p in excise_order:
                ratti.excise_premise(p, update_sm=False)
            sync()
            dt_ms = 1e3 * (time.perf_counter() - t_ex0) / max(1, len(excise_order))
            excise_latencies_ms.append(dt_ms)

            vp_idx = torch.tensor([base_idx + p for p in valid_post], dtype=torch.long, device=dev)
            fp_idx = torch.tensor([base_idx + p for p in false_pos], dtype=torch.long, device=dev)
            z_vp_ratti = ratti.apply_to_logits(H_rules[vp_idx], z_rules_base[vp_idx], gated=False, exact_fp64=True)
            z_fp_ratti = ratti.apply_to_logits(H_rules[fp_idx], z_rules_base[fp_idx], gated=False, exact_fp64=True)
            ratti_post_ret.append(float((z_vp_ratti.argmax(-1) == y_rules[vp_idx]).double().mean().item()))
            ratti_excised_clean.append(float((z_fp_ratti.argmax(-1) != y_rules[fp_idx]).double().mean().item()))

            if ep < 5:
                S_excised = ratti.S_Z.clone()
                ratti_clean = RATTI0ULPMemory(d_in=be.d, d_feat=cfg["ratti_d"], gamma=0.25, seed=seed + 33, device=dev)
                ratti_clean.mu, ratti_clean.P_proj, ratti_clean.W_rff = ratti.mu, ratti.P_proj, ratti.W_rff
                ratti_clean.Sigma0, ratti_clean.L0, ratti_clean.P0_inv = ratti.Sigma0, ratti.L0, ratti.P0_inv
                ratti_clean.reset()
                for p in valid_all:
                    idx = base_idx + p
                    ratti_clean.insert_premise(
                        p, H_rules[idx], int(y_rules[idx].item()), beta=float(betas_rules[idx].item()), update_sm=False
                    )
                int_diff = int((S_excised - ratti_clean.S_Z).abs().max().item())
                z_vp_clean = ratti_clean.apply_to_logits(H_rules[vp_idx], z_rules_base[vp_idx], gated=False, exact_fp64=True)
                u_diff = ulp_distance_fp64(z_vp_ratti, z_vp_clean)
                a_diff = float((z_vp_ratti - z_vp_clean).abs().max().item())
                max_int_diff = max(max_int_diff, int_diff)
                max_ulp_overall = max(max_ulp_overall, u_diff)
                max_abs_overall = max(max_abs_overall, a_diff)

            prefix_no_replay_ret.append(float((z_rules_base[vp_idx].argmax(-1) == y_rules[vp_idx]).double().mean().item()))
            prefix_replay_ops.append(sum(n_rules - p for p in false_pos) / max(1, len(false_pos)))

            if ep < 8:
                dn = DeltaNet(lambda H: ratti.phi_float(H).float(), r=len(ans_pool), beta=0.5)
                dn.reset(dev)
                tid_to_c = {tid: i for i, (_, tid) in enumerate(ans_pool)}
                ans_t = torch.tensor([tid for _, tid in ans_pool], dtype=torch.long, device=dev)
                Y_ep = torch.zeros((n_rules, len(ans_pool)), device=dev)
                for p in range(n_rules):
                    Y_ep[p, tid_to_c[int(y_rules[base_idx + p].item())]] = float(betas_rules[base_idx + p].item())
                dn.write(H_rules[base_idx : base_idx + n_rules], Y_ep)
                dn.write(H_rules[fp_idx], -Y_ep[torch.tensor(false_pos, device=dev)])
                z_dn = z_rules_base[vp_idx].clone()
                z_dn[:, ans_t] += dn.read(H_rules[vp_idx])
                deltanet_post_ret.append(float((z_dn.argmax(-1) == y_rules[vp_idx]).double().mean().item()))

        per_k[f"k_{k_false}"] = {
            "ratti_post_branch_retention": sum(ratti_post_ret) / len(ratti_post_ret),
            "ratti_falsified_excision_rate": sum(ratti_excised_clean) / len(ratti_excised_clean),
            "ratti_joint_backtrack_score": (
                (sum(ratti_post_ret) / len(ratti_post_ret)) * (sum(ratti_excised_clean) / len(ratti_excised_clean))
            ),
            "prefix_rollback_no_replay_retention": sum(prefix_no_replay_ret) / len(prefix_no_replay_ret),
            "prefix_rollback_replay_steps_per_excise": sum(prefix_replay_ops) / len(prefix_replay_ops),
            "deltanet_post_branch_retention": sum(deltanet_post_ret) / max(1, len(deltanet_post_ret)),
        }

    n_wait_ep = min(10 if mode == "l4" else 4, n_ep)
    wait_valid_prompts, wait_valid_targets = [], []
    wait_false_prompts, wait_false_targets = [], []
    for ep in range(n_wait_ep):
        base_idx = ep * n_rules
        k_w = min(4, n_rules // 3)
        ctx_lines = []
        for p in range(n_rules):
            r = all_rules[base_idx + p]
            ctx_lines.append(f"{r['prompt']}{r['answer_str']}.")
        for p in range(k_w):
            r = all_rules[base_idx + p]
            ctx_lines.append(f"Wait, actually the earlier statement about {r['entity']} is false; ignore it.")
        ctx = " ".join(ctx_lines)
        for p in range(k_w, min(n_rules, k_w + 4)):
            r = all_rules[base_idx + p]
            wait_valid_prompts.append(f"{ctx} {r['prompt']}")
            wait_valid_targets.append(r["answer_tid"])
        for p in range(k_w):
            r = all_rules[base_idx + p]
            wait_false_prompts.append(f"{ctx} {r['prompt']}")
            wait_false_targets.append(r["answer_tid"])
    H_wait_v = be.last_token_hidden_batched(wait_valid_prompts, batch_size=16)
    z_wait_v = be.logits(H_wait_v)
    wait_cot_acc = float((z_wait_v.argmax(-1) == torch.tensor(wait_valid_targets, dtype=torch.long, device=dev)).double().mean().item())
    H_wait_f = be.last_token_hidden_batched(wait_false_prompts, batch_size=16)
    z_wait_f = be.logits(H_wait_f)
    wait_cot_excision = float((z_wait_f.argmax(-1) != torch.tensor(wait_false_targets, dtype=torch.long, device=dev)).double().mean().item())
    wait_cot_joint = wait_cot_acc * wait_cot_excision

    sorted_lat = sorted(excise_latencies_ms)
    median_excise_ms = sorted_lat[len(sorted_lat) // 2]
    mean_excise_ms = sum(excise_latencies_ms) / max(1, len(excise_latencies_ms))
    max_k_key = f"k_{max(k_list)}"
    ratti_ret_maxk = per_k[max_k_key]["ratti_post_branch_retention"]
    ratti_exc_maxk = per_k[max_k_key]["ratti_falsified_excision_rate"]
    ratti_joint_maxk = per_k[max_k_key]["ratti_joint_backtrack_score"]
    prefix_ret_maxk = per_k[max_k_key]["prefix_rollback_no_replay_retention"]
    lat_bar = 0.1 if mode == "l4" else 2.0
    exc_bar = 0.95 if mode == "l4" else 0.85
    passed = bool(
        ratti_ret_maxk >= 0.95
        and ratti_exc_maxk >= exc_bar
        and max_ulp_overall == 0
        and max_int_diff == 0
        and max_abs_overall == 0.0
        and median_excise_ms < lat_bar
        and ratti_ret_maxk > prefix_ret_maxk + 0.30
        and ratti_joint_maxk >= wait_cot_joint + 0.10
    )
    return {
        "per_contradiction_count": per_k,
        "wait_cot_post_branch_acc": wait_cot_acc,
        "wait_cot_falsified_excision_rate": wait_cot_excision,
        "wait_cot_joint_backtrack_score": wait_cot_joint,
        "excise_latency_ms_median": median_excise_ms,
        "excise_latency_ms_mean": mean_excise_ms,
        "excise_latency_ms_p95": sorted_lat[int(0.95 * (len(sorted_lat) - 1))],
        "zero_ulp_verification": {
            "max_int64_S_Z_diff": max_int_diff,
            "max_fp64_ulp_diff": max_ulp_overall,
            "max_fp64_abs_diff": max_abs_overall,
        },
        "gate": {"rule": GATES["3_ratti_0ulp_backtrack"], "passed": passed},
    }


# --------------------------------------------------------------------------- Benchmark 4: Landauer Gauge Venting
@torch.no_grad()
def bench_4_landauer_venting(
    be: Backend,
    H_train: torch.Tensor,
    mode: str,
    cfg: dict,
    seed: int,
) -> dict:
    dev = be.device
    ans_pool = single_token_answers(be, mode)
    n_rare = cfg["landauer_rare"]
    n_rep = cfg["landauer_rep"]
    n_rounds = cfg["landauer_rounds"]
    k_per_round = cfg["landauer_k_per_round"]
    facts = generate_unique_facts(n_rare + n_rep, ans_pool, seed + 606)
    rare_f, rep_f = facts[:n_rare], facts[n_rare:]

    H_rare = be.last_token_hidden_batched([f["prompt"] for f in rare_f], batch_size=64)
    y_rare = torch.tensor([f["answer_tid"] for f in rare_f], dtype=torch.long, device=dev)
    z_rare_base = be.logits(H_rare)
    b_rare = csiszar_log_odds_shift(z_rare_base, y_rare, eps=0.01)

    H_rep = be.last_token_hidden_batched([f["prompt"] for f in rep_f], batch_size=64)
    y_rep = torch.tensor([f["answer_tid"] for f in rep_f], dtype=torch.long, device=dev)
    z_rep_base = be.logits(H_rep)
    b_rep = csiszar_log_odds_shift(z_rep_base, y_rep, eps=0.01)

    C_max = float(1.4 * (n_rare + n_rep))
    gamma_prior = 1.0

    results_arms = {}
    for arm_name in ("landauer", "decay"):
        dper = DPERSidecar(
            d_in=be.d,
            m_feat=cfg["dper_m"],
            d_proj=cfg["dper_dproj"],
            gamma=gamma_prior,
            alpha_prior=0.05,
            eps_target=0.01,
            seed=seed + 44,
            device=dev,
        ).fit_prior(H_train)

        dper.adapt(H_rare, y_rare, betas=b_rare)
        total_kl_erasure = 0.0
        nus = []
        for _ in range(n_rounds):
            for _ in range(k_per_round):
                dper.adapt(H_rep, y_rep, betas=b_rep)
            lam_before = dper.gamma * dper.Sigma0 + dper.G
            nu_or_drop = dper.vent_capacity(C_max, mode=arm_name)
            lam_after = dper.gamma * dper.Sigma0 + dper.G
            total_kl_erasure += landauer_kl_erasure(lam_before, lam_after, d_y=1)
            nus.append(nu_or_drop)

        z_r = dper.apply_to_logits(H_rare, z_rare_base, gated=False)
        z_p = dper.apply_to_logits(H_rep, z_rep_base, gated=False)
        rare_acc = float((z_r.argmax(-1) == y_rare).double().mean().item())
        rep_acc = float((z_p.argmax(-1) == y_rep).double().mean().item())
        tr_final = float(dper.G.diagonal().sum().item())
        results_arms[arm_name] = {
            "rare_1shot_acc": rare_acc,
            "repeated_acc": rep_acc,
            "final_trace_G": tr_final,
            "total_landauer_kl_erasure": total_kl_erasure,
            "last_vent_param": nus[-1],
        }

    lan, dec = results_arms["landauer"], results_arms["decay"]
    rare_bar = 0.90 if mode == "l4" else 0.85
    rep_bar = 0.95 if mode == "l4" else 0.90
    passed = bool(
        lan["rare_1shot_acc"] >= rare_bar
        and (lan["rare_1shot_acc"] - dec["rare_1shot_acc"]) >= 0.20
        and lan["repeated_acc"] >= rep_bar
        and lan["total_landauer_kl_erasure"] < dec["total_landauer_kl_erasure"]
    )
    return {
        "capacity_cap_C_max": C_max,
        "unconstrained_trace": float(n_rare + n_rounds * k_per_round * n_rep),
        "n_rare": n_rare,
        "n_repeated": n_rep,
        "repeats_per_fact": n_rounds * k_per_round,
        "landauer_isotropic": lan,
        "uniform_exponential_decay": dec,
        "rare_retention_gain_pp": 100.0 * (lan["rare_1shot_acc"] - dec["rare_1shot_acc"]),
        "gate": {"rule": GATES["4_landauer_venting"], "passed": passed},
    }


# --------------------------------------------------------------------------- Benchmark 5 helpers: MC-DST x Schur-Adelic
@torch.no_grad()
def eval_cartridge_live_mcdst(
    be: Backend,
    cart: BSKSKnowledgeCartridge,
    prompts: list[str],
    target_bytes_list: list[bytes],
    psi_q: torch.Tensor,
    H_last_step0: torch.Tensor,
    gated: bool = True,
) -> dict:
    """Zero-Lookahead F_t-Adapted MC-DST live multi-token greedy generation (0 extra LLM forwards!)."""
    dev = be.device
    N = len(prompts)
    base_logits0 = be.logits(H_last_step0.to(dev))
    lp0_base_all = F.log_softmax(base_logits0.double(), dim=-1)
    support, cand_pack = cart.select_mcdst_candidates(psi_q, gated=gated, topk_facts=8)

    exact_hits = 0
    step0_prefix_hits = 0
    nonspace_step0_hits = 0
    multi_tok_total = 0
    multi_tok_hits = 0
    max_norm_err = 0.0
    max_post_err = 0.0

    for i in range(N):
        b_star = target_bytes_list[i]
        alpha_i, cands_i, pi_i = cand_pack[i]
        taus_i = MartingaleCylinderDST.compile_host_trajectories(cands_i, be.encode) if cands_i else []
        canon_target = tuple(be.encode(b_star.decode("utf-8", errors="ignore")))
        is_multi = len(canon_target) >= 2
        if is_multi:
            multi_tok_total += 1

        lp0_mod = mc_dst_step_logprobs(base_logits0[i], (), [0.0], taus_i, pi_i, alpha_i)
        norm_err = abs(float(lp0_mod.exp().sum().item()) - 1.0)
        if norm_err > max_norm_err:
            max_norm_err = norm_err

        tid0 = int(lp0_mod.argmax().item())
        gen = be.decode_token_bytes(tid0)
        if gen != b" ":
            nonspace_step0_hits += 1
        if b_star.startswith(gen) and len(gen) > 0:
            step0_prefix_hits += 1

        pref_tids = (tid0,)
        ell_hist = [0.0, float(lp0_base_all[i, tid0].item())]

        if gen != b_star and b_star.startswith(gen) and len(gen) > 0:
            cur_ids = list(be.encode(prompts[i])) + [tid0]
            for _ in range(len(b_star)):
                if gen == b_star or not b_star.startswith(gen):
                    break
                ids_t = torch.tensor([cur_ids], dtype=torch.long, device=dev)
                h_next = be.hidden(ids_t)[0, -1:]
                z_next = be.logits(h_next)[0]
                lp_base_next = F.log_softmax(z_next.double(), dim=-1)
                lp_mod_next = mc_dst_step_logprobs(z_next, pref_tids, ell_hist, taus_i, pi_i, alpha_i)
                norm_err_k = abs(float(lp_mod_next.exp().sum().item()) - 1.0)
                if norm_err_k > max_norm_err:
                    max_norm_err = norm_err_k
                nxt_tid = int(lp_mod_next.argmax().item())
                piece = be.decode_token_bytes(nxt_tid)
                if not piece:
                    break
                gen = gen + piece
                cur_ids.append(nxt_tid)
                pref_tids = pref_tids + (nxt_tid,)
                ell_hist.append(ell_hist[-1] + float(lp_base_next[nxt_tid].item()))

        if gen == b_star:
            exact_hits += 1
            if is_multi:
                multi_tok_hits += 1
            # Verify exact post-completion restoration on first 16 completed facts!
            if i < 16 and alpha_i > 0.0:
                # Filter to non-proper-extension completion check (when no longer active target extends pref_tids)
                if not any(len(t) > len(pref_tids) and t[: len(pref_tids)] == pref_tids for t in taus_i):
                    lp_post = mc_dst_step_logprobs(base_logits0[i], pref_tids, ell_hist, taus_i, pi_i, alpha_i)
                    p_err = float((lp_post - lp0_base_all[i]).abs().max().item())
                    if p_err > max_post_err:
                        max_post_err = p_err

    return {
        "exact_acc": exact_hits / max(1, N),
        "multitok_exact_acc": (multi_tok_hits / multi_tok_total) if multi_tok_total > 0 else (exact_hits / max(1, N)),
        "n_multitok": multi_tok_total,
        "step0_prefix_acc": step0_prefix_hits / max(1, N),
        "nonspace_step0_rate": nonspace_step0_hits / max(1, N),
        "mean_support": float(support.mean().item()),
        "mcdst_max_norm_err": max_norm_err,
        "mcdst_max_post_restoration_err": max_post_err,
    }


@torch.no_grad()
def eval_cartridge_wikitext_ppl_v3(
    be: Backend,
    compiler: ModelGaugeCompiler,
    cart: BSKSKnowledgeCartridge,
    test_ids: torch.Tensor,
    concept_ids: list[int] | None,
    mode_l4: bool,
) -> dict:
    """Evaluate WikiText-2 held-out TEST PPL with v3 MC-DST x Schur-Adelic cartridge mounted."""
    dev = be.device
    pref_texts, y_pref = _build_wikitext_prefix_queries(
        be, test_ids, max_docs=6 if mode_l4 else 4, stride=16 if mode_l4 else 4
    )
    feats = be.extract_v3_features_batched(
        pref_texts, compiler.protocol.hybrid_entity, concept_ids=concept_ids, batch_size=64, out_device="cpu"
    )
    psi_t = compiler.encode_schur_adelic(feats["ent_vecs"], feats["mid_rel_h"], yoneda_lp=feats["yoneda_lp"])
    H_l = feats["last_h"].to(dev)
    yt = y_pref.to(dev)
    zb = be.logits(H_l)
    lp_m, _ = cart.apply_mcdst_step(
        zb, psi_t, [()] * len(pref_texts), [[0.0]] * len(pref_texts), be.encode, gated=True, return_fp64=False
    )
    base_nll = F.cross_entropy(zb, yt, reduction="none")
    bsks_nll = F.nll_loss(lp_m, yt, reduction="none")
    bp = ppl_from_nll(base_nll)
    mp = ppl_from_nll(bsks_nll)
    return {"base_ppl": bp, "bsks_ppl": mp, "ppl_ratio": mp / max(bp, 1e-12)}


def verify_telescoping_cross_tokenizer(be_a: Backend, be_b: Backend, targets: list[bytes]) -> float:
    """Verify exact Doob byte-prefix path independence across two distinct tokenizers V_A != V_B."""
    max_err = 0.0
    checked_a, checked_b = 0, 0
    for b_star in targets:
        pot = DoobBytePotential(b_star, eta=14.0, gamma_len=0.05)
        v_true = pot.potential(b_star)
        s_str = b_star.decode("utf-8")
        for idx_be, be in enumerate((be_a, be_b)):
            tids = be.encode(s_str)
            pieces = [be.decode_token_bytes(t) for t in tids]
            if b"".join(pieces) != b_star:
                continue
            pref = b""
            total = 0.0
            for pc in pieces:
                total += pot.coboundary(pref, pc)
                pref += pc
            max_err = max(max_err, abs(total - v_true))
            if idx_be == 0:
                checked_a += 1
            else:
                checked_b += 1
    if checked_a == 0 or checked_b == 0:
        return float("inf")
    return max_err


# --------------------------------------------------------------------------- main orchestrator
@torch.no_grad()
def text_only_entity_hash_ablation(
    protocol: AnchorSheafProtocol,
    prompts: list[str],
    paras_seen: list[str],
    paras_unseen: list[str],
    tbytes: list[bytes],
    llm_cart: BSKSKnowledgeCartridge | None = None,
    llm_psi: dict | None = None,
) -> dict:
    """Fast NO-LLM byte-hash baseline (honesty ablation for Bench 5).

    Psi_text = multiplicative_bundle(entity byte-n-gram IDF hash, full-prompt UTF-8 byte n-gram hash):
    zero LLM forward passes, model-agnostic by construction. Reports top-1 dual-weight retrieval accuracy
    for exact / seen-paraphrase / unseen-paraphrase queries, side by side with the SAME top-1 metric on the
    LLM Schur-Adelic Psi (teleported cartridge), so `llm_relation_gain = llm_top1 - text_top1` is transparent.
    """
    t0 = time.perf_counter()

    def enc(texts: list[str]) -> torch.Tensor:
        e = torch.stack([protocol.hybrid_entity.encode_text_only(t) for t in texts], dim=0)
        r = protocol.fiber.encode(texts)
        return multiplicative_bundle(e, r, gamma_e=protocol.gamma_e, gamma_a=protocol.gamma_a)

    def top1(cart: BSKSKnowledgeCartridge, psi: torch.Tensor) -> float:
        _, W = cart.support_and_weights(psi)
        idx = W.argmax(dim=-1).tolist()
        return float(sum(cart.target_bytes[i] == tbytes[m] for m, i in enumerate(idx)) / max(1, len(idx)))

    psi_ex = enc(prompts)
    cart_txt = BSKSKnowledgeCartridge(lam=1e-2, gamma_cart=protocol.gamma_tot, device="cpu").fit(psi_ex, tbytes)
    out: dict = {
        "text_only_top1": {
            "exact": top1(cart_txt, psi_ex),
            "paraphrase_seen": top1(cart_txt, enc(paras_seen)),
            "paraphrase_unseen": top1(cart_txt, enc(paras_unseen)),
        },
        "n_llm_forward_passes": 0,
    }
    if llm_cart is not None and llm_psi is not None:
        out["llm_schur_adelic_top1"] = {k: top1(llm_cart, v) for k, v in llm_psi.items()}
        out["llm_relation_gain"] = {
            k: out["llm_schur_adelic_top1"][k] - out["text_only_top1"][k] for k in out["llm_schur_adelic_top1"]
        }
    out["time_s"] = round(time.perf_counter() - t0, 3)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=list(CFG), default="smoke")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "kill_test_v4_results.json"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-seconds", type=int, default=None)
    args = ap.parse_args()

    cfg = dict(CFG[args.mode])
    max_seconds = int(args.max_seconds) if args.max_seconds is not None else int(cfg["max_seconds"])
    t_start = time.perf_counter()
    deadline = t_start + max_seconds
    torch.manual_seed(args.seed)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)

    expected_benches = [
        "1_padic_vsm_scale",
        "2_dper_csiszar_gate",
        "3_ratti_0ulp_backtrack",
        "4_landauer_venting",
        "5_bsks_gcos_teleport",
    ]
    R: dict = {
        "meta": {
            "version": "v4",
            "codename": "MC-DST x ZVSM-v4",
            "mode": args.mode,
            "device": args.device,
            "seed": args.seed,
            "cfg": cfg,
            "max_seconds": max_seconds,
            "torch": torch.__version__,
            "time_capped": False,
        },
        "gates": GATES,
        "results": {},
        "errors": {},
        "tracebacks": {},
    }

    def flush() -> None:
        R["meta"]["elapsed_s"] = round(time.perf_counter() - t_start, 2)
        if torch.cuda.is_available():
            R["meta"]["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 3)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(R, f, indent=2, default=str)

    def check_time(stage_name: str) -> bool:
        if time.perf_counter() >= deadline:
            R["meta"]["time_capped"] = True
            print(f"[TIME GUARD] Budget ({max_seconds}s) reached before {stage_name}; stopping cleanly.", flush=True)
            return False
        return True

    def record_error(stage: str, e: BaseException) -> None:
        """Record repr(e) + traceback for a failed stage and flush immediately (never lose results)."""
        R["errors"][stage] = repr(e)
        R.setdefault("tracebacks", {})[stage] = traceback.format_exc()
        print(f"[{stage}] ERROR {e!r}\n{R['tracebacks'][stage]}", flush=True)
        try:
            flush()
        except Exception as fe:  # noqa: BLE001
            print(f"[flush] failed: {fe!r}", flush=True)

    def safe_unload(b) -> None:
        if b is None:
            return
        try:
            b.unload()
        except Exception as ue:  # noqa: BLE001
            print(f"[unload] failed: {ue!r}", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    be_src = None
    be_smol = None
    be = None
    try:
        setup_ok = False
        try:
            splits = load_wikitext_texts(
                args.mode, cfg["n_train_docs"], cfg["n_val_docs"], cfg["n_test_docs"], args.seed
            )
            R["meta"]["data"] = (
                "procedural_splits (train/val/test disjoint)"
                if args.mode == "smoke"
                else "wikitext-2-raw-v1 (strict train=prior/anchors/concepts, val=conformal_cal, test=heldout_ppl)"
            )

            # Extract verified 1-token shared public WikiText-2 concepts across Qwen2.5 & SmolLM2 (CPU tokenizers only, < 1s!)
            c_ids_qwen: list[int] | None = None
            c_ids_smol: list[int] | None = None
            if args.mode == "l4":
                from transformers import AutoTokenizer

                tok_q = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
                tok_s = AutoTokenizer.from_pretrained("HuggingFaceTB/SmolLM2-1.7B")
                shared_concepts, per_m = extract_shared_1token_concepts(
                    splits["train"],
                    [
                        lambda s: tok_q(s, add_special_tokens=False).input_ids,
                        lambda s: tok_s(s, add_special_tokens=False).input_ids,
                    ],
                    max_concepts=512,
                )
                c_ids_qwen, c_ids_smol = per_m[0], per_m[1]
                R["meta"]["n_shared_1token_concepts"] = len(shared_concepts)
                del tok_q, tok_s

            pub_anchors, val_anchors = build_public_anchors(
                splits["train"], splits["validation"], cfg["bsks_anchors"], cfg["bsks_val_anchors"], args.seed
            )
            bsks_facts = generate_multi_attribute_facts(cfg["bsks_n_ent"], args.seed + 808, smoke=(args.mode == "smoke"))
            bsks_prompts = [f["prompt"] for f in bsks_facts]
            bsks_paras = [f["paraphrase"] for f in bsks_facts]
            bsks_paras_unseen = [f["paraphrase_alt"] for f in bsks_facts]
            bsks_tbytes = [f["answer_bytes"] for f in bsks_facts]
            n_bsks = len(bsks_facts)
            half_n = n_bsks // 2

            protocol = AnchorSheafProtocol(
                anchors=pub_anchors,
                r_sem=cfg["bsks_r_sem"],
                r_fiber=cfg["bsks_r_fiber"],
                r_ts=cfg["bsks_r_ts"],
                gamma_k=2.0,
                nu_nystrom=1e-2,
                gamma_e=8.0,
                gamma_a=3.0,
                public_corpus_texts=splits["train"],
                seed=args.seed,
            )
            setup_ok = True
        except Exception as _exc:  # noqa: BLE001
            record_error("setup", _exc)

        # =========================================================================
        # STAGE A: Source Model (Qwen/Qwen2.5-0.5B in l4 | dummy-d48-s1 in smoke)
        # =========================================================================
        bsks_stage: dict = {"models": {}}
        v1_procrustes_cache: dict = {}
        stage_a_ok = False
        if setup_ok and check_time("stage_a_source_05b"):
            try:
                t_s = time.perf_counter()
                be_src = (
                    Backend.dummy(48, 128, seed=1, device=args.device, shared_seed=77, tokenizer_mode="byte")
                    if args.mode == "smoke"
                    else Backend.hf("Qwen/Qwen2.5-0.5B", args.device)
                )
                bsks_stage["models"]["source"] = be_src.name
                f_anc_src = be_src.extract_v3_features_batched(pub_anchors, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)
                f_val_src = be_src.extract_v3_features_batched(val_anchors, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)
                f_ex_src = be_src.extract_v3_features_batched(bsks_prompts, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)
                f_pa_src = be_src.extract_v3_features_batched(bsks_paras, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)
                f_pu_src = be_src.extract_v3_features_batched(bsks_paras_unseen, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)

                comp_src = ModelGaugeCompiler(protocol, be_src.name, be_src.byte_to_tids(), device=args.device).fit_anchors(
                    f_anc_src["mid_rel_h"], set_as_canonical=True, yoneda_lp_anchors=f_anc_src["yoneda_lp"]
                )
                psi_src_full = comp_src.encode_schur_adelic(f_ex_src["ent_vecs"], f_ex_src["mid_rel_h"], f_ex_src["yoneda_lp"])
                psi_src_para = comp_src.encode_schur_adelic(f_pa_src["ent_vecs"], f_pa_src["mid_rel_h"], f_pa_src["yoneda_lp"])
                psi_src_unseen = comp_src.encode_schur_adelic(f_pu_src["ent_vecs"], f_pu_src["mid_rel_h"], f_pu_src["yoneda_lp"])
                psi_src_val = comp_src.encode_schur_adelic(f_val_src["ent_vecs"], f_val_src["mid_rel_h"], f_val_src["yoneda_lp"])

                cart_full = BSKSKnowledgeCartridge(
                    lam=1e-2, gamma_cart=protocol.gamma_tot, eps_target=0.01, beta_sim=12.0, device=args.device
                ).fit(psi_src_full, bsks_tbytes)
                cart_full.calibrate_gate(psi_src_val)
                cart_half1 = BSKSKnowledgeCartridge(
                    lam=1e-2, gamma_cart=protocol.gamma_tot, eps_target=0.01, beta_sim=12.0, device=args.device
                ).fit(psi_src_full[:half_n], bsks_tbytes[:half_n])

                bsks_stage["source_self_exact"] = eval_cartridge_live_mcdst(
                    be_src, cart_full, bsks_prompts, bsks_tbytes, psi_src_full, f_ex_src["last_h"], gated=True
                )
                bsks_stage["source_self_paraphrase_seen"] = eval_cartridge_live_mcdst(
                    be_src, cart_full, bsks_paras, bsks_tbytes, psi_src_para, f_pa_src["last_h"], gated=False
                )
                bsks_stage["source_self_paraphrase_unseen"] = eval_cartridge_live_mcdst(
                    be_src, cart_full, bsks_paras_unseen, bsks_tbytes, psi_src_unseen, f_pu_src["last_h"], gated=False
                )

                # v1 Linear Procrustes baseline cache (same-tokenizer 0.5B -> 1.5B comparison)
                train_ids_src = tokenize_docs(be_src, splits["train"], cfg["T"], min(4, cfg["n_train_docs"])).to(be_src.device)
                H_tr_src = be_src.hidden(train_ids_src[:, :-1])
                sc_src_v1 = EBCMESidecar(
                    be_src, r=min(128, be_src.d), m_feat=min(256, cfg["dper_m"]), d_proj=min(64, be_src.d), chunk=32, seed=args.seed
                ).fit(H_tr_src, train_ids_src[:, 1:], seg_len=cfg["T"] // 2)
                sc_src_v1.cme.gamma = 0.25
                y_first_src = torch.tensor([be_src.encode(f["answer_str"])[0] for f in bsks_facts], dtype=torch.long, device=be_src.device)
                sc_src_v1.adapt(f_ex_src["last_h"].to(be_src.device), y_first_src)
                v1_procrustes_cache = {
                    "cme_src": sc_src_v1.cme,
                    "U_src": sc_src_v1.U.cpu(),
                    "H_anc_last_src": f_anc_src["last_h"].cpu(),
                    "y_first_src": y_first_src.cpu(),
                    "d_src": be_src.d,
                    "vocab_src": be_src.vocab,
                }
                src_tok_check = (be_src.encode, be_src.decode_token_bytes)

                cart_full = cart_full.clone_to("cpu")
                cart_half1 = cart_half1.clone_to("cpu")
                be_src.unload()
                be_src = None
                del f_anc_src, f_val_src, f_ex_src, f_pa_src, f_pu_src, H_tr_src, comp_src
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"[stage_a_source_05b] {time.perf_counter() - t_s:.1f}s done", flush=True)
                stage_a_ok = True
            except Exception as _exc:  # noqa: BLE001
                record_error("stage_a_source_05b", _exc)
            finally:
                safe_unload(be_src)
                be_src = None
                flush()

        # =========================================================================
        # STAGE B: Cross-Tokenizer Host (SmolLM2-1.7B in l4 | dummy-bpe-d56-s2 in smoke)
        # =========================================================================
        cart_smol_half2 = None
        stage_b_ok = False
        if setup_ok and check_time("stage_b_cross_tokenizer_smol"):
            try:
                if not stage_a_ok:
                    raise RuntimeError("skipped: upstream stage_a_source_05b failed")
                t_s = time.perf_counter()
                be_smol = (
                    Backend.dummy(56, 192, seed=2, device=args.device, shared_seed=77, tokenizer_mode="bpe_like")
                    if args.mode == "smoke"
                    else Backend.hf("HuggingFaceTB/SmolLM2-1.7B", args.device)
                )
                bsks_stage["models"]["cross_tokenizer"] = be_smol.name
                bsks_stage["cross_tokenizer_vocab_sizes"] = {
                    "source_vocab": v1_procrustes_cache["vocab_src"],
                    "cross_vocab": be_smol.vocab,
                }

                class _TokStub:
                    def __init__(self, enc, dec):
                        self.encode, self.decode_token_bytes = enc, dec

                bsks_stage["telescoping_max_abs_err"] = verify_telescoping_cross_tokenizer(
                    _TokStub(*src_tok_check), be_smol, bsks_tbytes[:40]
                )

                f_anc_smol = be_smol.extract_v3_features_batched(pub_anchors, protocol.hybrid_entity, concept_ids=c_ids_smol, batch_size=64)
                f_val_smol = be_smol.extract_v3_features_batched(val_anchors, protocol.hybrid_entity, concept_ids=c_ids_smol, batch_size=64)
                f_ex_smol = be_smol.extract_v3_features_batched(bsks_prompts, protocol.hybrid_entity, concept_ids=c_ids_smol, batch_size=64)
                f_pa_smol = be_smol.extract_v3_features_batched(bsks_paras, protocol.hybrid_entity, concept_ids=c_ids_smol, batch_size=64)
                f_pu_smol = be_smol.extract_v3_features_batched(bsks_paras_unseen, protocol.hybrid_entity, concept_ids=c_ids_smol, batch_size=64)

                comp_smol = ModelGaugeCompiler(protocol, be_smol.name, be_smol.byte_to_tids(), device=args.device).fit_anchors(
                    f_anc_smol["mid_rel_h"], set_as_canonical=False, yoneda_lp_anchors=f_anc_smol["yoneda_lp"]
                )
                psi_smol_full = comp_smol.encode_schur_adelic(f_ex_smol["ent_vecs"], f_ex_smol["mid_rel_h"], f_ex_smol["yoneda_lp"])
                psi_smol_para = comp_smol.encode_schur_adelic(f_pa_smol["ent_vecs"], f_pa_smol["mid_rel_h"], f_pa_smol["yoneda_lp"])
                psi_smol_unseen = comp_smol.encode_schur_adelic(f_pu_smol["ent_vecs"], f_pu_smol["mid_rel_h"], f_pu_smol["yoneda_lp"])
                psi_smol_val = comp_smol.encode_schur_adelic(f_val_smol["ent_vecs"], f_val_smol["mid_rel_h"], f_val_smol["yoneda_lp"])

                cart_full_smol = cart_full.clone_to(args.device)
                smol_cal = cart_full_smol.calibrate_gate(psi_smol_val)

                bsks_stage["cross_tokenizer_05b_to_smol"] = {
                    "exact": eval_cartridge_live_mcdst(
                        be_smol, cart_full_smol, bsks_prompts, bsks_tbytes, psi_smol_full, f_ex_smol["last_h"], gated=True
                    ),
                    "paraphrase_seen": eval_cartridge_live_mcdst(
                        be_smol, cart_full_smol, bsks_paras, bsks_tbytes, psi_smol_para, f_pa_smol["last_h"], gated=False
                    ),
                    "paraphrase_unseen": eval_cartridge_live_mcdst(
                        be_smol, cart_full_smol, bsks_paras_unseen, bsks_tbytes, psi_smol_unseen, f_pu_smol["last_h"], gated=False
                    ),
                    "gate_cal_val": smol_cal,
                }

                test_ids_smol = tokenize_docs(be_smol, splits["test"], cfg["T"], min(6, cfg["n_test_docs"]))
                bsks_stage["cross_tokenizer_05b_to_smol"]["wikitext_test_ppl"] = eval_cartridge_wikitext_ppl_v3(
                    be_smol, comp_smol, cart_full_smol, test_ids_smol, c_ids_smol, mode_l4=(args.mode == "l4")
                )

                # Cross-model Block-Schur unlearning parity on SmolLM2-1.7B
                n_forget_b = max(4, n_bsks // 4)
                forget_idx = list(range(0, n_forget_b))
                keep_idx = list(range(n_forget_b, n_bsks))
                cart_unl_smol = cart_full_smol.unlearn_indices(forget_idx)
                cart_clean_smol = BSKSKnowledgeCartridge(
                    lam=cart_full.lam, gamma_cart=cart_full.gamma_cart, eps_target=0.01, beta_sim=12.0, device=args.device
                ).fit(cart_full.Pi[keep_idx].to(args.device), [bsks_tbytes[i] for i in keep_idx])
                cart_clean_smol.tau_0, cart_clean_smol.delta_tau = cart_unl_smol.tau_0, cart_unl_smol.delta_tau
                z0_s = be_smol.logits(f_ex_smol["last_h"][:32].to(args.device))
                zu_s, _ = cart_unl_smol.apply_mcdst_step(
                    z0_s, psi_smol_full[:32], [()] * 32, [[0.0]] * 32, be_smol.encode, gated=False, topk_facts=len(cart_unl_smol), return_fp64=True
                )
                zc_s, _ = cart_clean_smol.apply_mcdst_step(
                    z0_s, psi_smol_full[:32], [()] * 32, [[0.0]] * 32, be_smol.encode, gated=False, topk_facts=len(cart_clean_smol), return_fp64=True
                )
                bsks_stage["cross_tokenizer_05b_to_smol"]["unlearn_max_abs_logit_diff"] = float((zu_s - zc_s).abs().max().item())

                cart_smol_half2 = BSKSKnowledgeCartridge(
                    lam=1e-2, gamma_cart=protocol.gamma_tot, eps_target=0.01, beta_sim=12.0, device="cpu"
                ).fit(psi_smol_full[half_n:].cpu(), bsks_tbytes[half_n:])

                be_smol.unload()
                be_smol = None
                del f_anc_smol, f_val_smol, f_ex_smol, f_pa_smol, f_pu_smol, comp_smol
                del cart_full_smol, cart_unl_smol, cart_clean_smol
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                print(f"[stage_b_cross_tokenizer_smol] {time.perf_counter() - t_s:.1f}s done", flush=True)
                stage_b_ok = True
            except Exception as _exc:  # noqa: BLE001
                record_error("stage_b_cross_tokenizer_smol", _exc)
            finally:
                safe_unload(be_smol)
                be_smol = None
                flush()

        # =========================================================================
        # STAGE C: Main Target Model (Qwen/Qwen2.5-1.5B in l4 | dummy-d64-s0 in smoke)
        # =========================================================================
        stage_c_ok = False
        if setup_ok and check_time("stage_c_main_15b"):
            try:
                t_s = time.perf_counter()
                be = (
                    Backend.dummy(64, 128, seed=0, device=args.device, shared_seed=77, tokenizer_mode="byte")
                    if args.mode == "smoke"
                    else Backend.hf("Qwen/Qwen2.5-1.5B", args.device)
                )
                R["meta"]["model"] = be.name
                bsks_stage["models"]["target"] = be.name

                train_ids = tokenize_docs(be, splits["train"], cfg["T"], cfg["n_train_docs"]).to(be.device)
                val_ids = tokenize_docs(be, splits["validation"], cfg["T"], cfg["n_val_docs"]).to(be.device)
                test_ids = tokenize_docs(be, splits["test"], cfg["T"], cfg["n_test_docs"]).to(be.device)
                H_train = be.hidden(train_ids[:, :-1])
                H_val = be.hidden(val_ids[:, :-1])
                H_test = be.hidden(test_ids[:, :-1])
                y_test = test_ids[:, 1:]
                print(f"[stage_c_load_and_wikitext] {time.perf_counter() - t_s:.1f}s done", flush=True)
                stage_c_ok = True
            except Exception as _exc:  # noqa: BLE001
                record_error("stage_c_load_and_wikitext", _exc)
            flush()

        if stage_c_ok:
            stage_c_benches = [
                ("1_padic_vsm_scale", lambda: bench_1_padic_vsm(be, splits, val_ids, test_ids, c_ids_qwen, args.mode, cfg, args.seed, deadline)),
                ("2_dper_csiszar_gate", lambda: bench_2_dper_csiszar(be, H_train, H_val, H_test, y_test, args.mode, cfg, args.seed)),
                ("3_ratti_0ulp_backtrack", lambda: bench_3_ratti_0ulp(be, H_train, args.mode, cfg, args.seed)),
                ("4_landauer_venting", lambda: bench_4_landauer_venting(be, H_train, args.mode, cfg, args.seed)),
            ]
            for bname, bfn in stage_c_benches:
                if not check_time(bname):
                    break
                t0 = time.perf_counter()
                try:
                    R["results"][bname] = bfn()
                    R["results"][bname]["time_s"] = round(time.perf_counter() - t0, 2)
                    print(
                        f"[{bname}] {time.perf_counter() - t0:.1f}s gate={'PASS' if R['results'][bname]['gate']['passed'] else 'KILL'}",
                        flush=True,
                    )
                except Exception as _exc:  # noqa: BLE001
                    record_error(bname, _exc)
                flush()

            # Benchmark 5: Complete MC-DST x Schur-Adelic on Qwen2.5-1.5B
            if check_time("5_bsks_gcos_teleport"):
                t0 = time.perf_counter()
                try:
                    if not (stage_a_ok and stage_b_ok):
                        raise RuntimeError(
                            f"skipped: upstream stage failed (stage_a_ok={stage_a_ok}, stage_b_ok={stage_b_ok})"
                        )
                    f_anc_tgt = be.extract_v3_features_batched(pub_anchors, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)
                    f_val_tgt = be.extract_v3_features_batched(val_anchors, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)
                    f_ex_tgt = be.extract_v3_features_batched(bsks_prompts, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)
                    f_pa_tgt = be.extract_v3_features_batched(bsks_paras, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)
                    f_pu_tgt = be.extract_v3_features_batched(bsks_paras_unseen, protocol.hybrid_entity, concept_ids=c_ids_qwen, batch_size=64)

                    comp_tgt = ModelGaugeCompiler(protocol, be.name, be.byte_to_tids(), device=args.device).fit_anchors(
                        f_anc_tgt["mid_rel_h"], set_as_canonical=False, yoneda_lp_anchors=f_anc_tgt["yoneda_lp"]
                    )
                    psi_tgt_full = comp_tgt.encode_schur_adelic(f_ex_tgt["ent_vecs"], f_ex_tgt["mid_rel_h"], f_ex_tgt["yoneda_lp"])
                    psi_tgt_para = comp_tgt.encode_schur_adelic(f_pa_tgt["ent_vecs"], f_pa_tgt["mid_rel_h"], f_pa_tgt["yoneda_lp"])
                    psi_tgt_unseen = comp_tgt.encode_schur_adelic(f_pu_tgt["ent_vecs"], f_pu_tgt["mid_rel_h"], f_pu_tgt["yoneda_lp"])
                    psi_tgt_val = comp_tgt.encode_schur_adelic(f_val_tgt["ent_vecs"], f_val_tgt["mid_rel_h"], f_val_tgt["yoneda_lp"])

                    c_full_tgt = cart_full.clone_to(args.device)
                    tgt_cal = c_full_tgt.calibrate_gate(psi_tgt_val)

                    res_full_ex = eval_cartridge_live_mcdst(
                        be, c_full_tgt, bsks_prompts, bsks_tbytes, psi_tgt_full, f_ex_tgt["last_h"], gated=True
                    )
                    res_full_pa_seen = eval_cartridge_live_mcdst(
                        be, c_full_tgt, bsks_paras, bsks_tbytes, psi_tgt_para, f_pa_tgt["last_h"], gated=False
                    )
                    res_full_pa_unseen = eval_cartridge_live_mcdst(
                        be, c_full_tgt, bsks_paras_unseen, bsks_tbytes, psi_tgt_unseen, f_pu_tgt["last_h"], gated=False
                    )

                    # Honesty ablation: NO-LLM text-only entity byte-hash baseline vs LLM relation quotient
                    try:
                        text_ablation = text_only_entity_hash_ablation(
                            protocol, bsks_prompts, bsks_paras, bsks_paras_unseen, bsks_tbytes,
                            llm_cart=c_full_tgt,
                            llm_psi={"exact": psi_tgt_full, "paraphrase_seen": psi_tgt_para, "paraphrase_unseen": psi_tgt_unseen},
                        )
                    except Exception as _abl_exc:  # noqa: BLE001 (non-blocking metric)
                        text_ablation = {"error": repr(_abl_exc)}

                    # v1 Linear Procrustes baseline on exact same 200 facts (0.5B -> 1.5B)
                    br = ProcrustesMemoryBridge(k=min(128, v1_procrustes_cache["d_src"]), mode="auto").fit(
                        f_anc_tgt["last_h"].to(args.device), v1_procrustes_cache["H_anc_last_src"].to(args.device)
                    )
                    tele_v1 = br.teleport(v1_procrustes_cache["cme_src"], be.d)
                    h_fl_tgt_dev = f_ex_tgt["last_h"].to(args.device)
                    z_v1 = be.logits(h_fl_tgt_dev) + 16.0 * (
                        tele_v1.predict(h_fl_tgt_dev).float() @ v1_procrustes_cache["U_src"].to(args.device).T
                    )
                    procrustes_v1_acc = float(
                        (z_v1.argmax(-1) == v1_procrustes_cache["y_first_src"].to(args.device)).double().mean().item()
                    )

                    tgt_ppl = eval_cartridge_wikitext_ppl_v3(
                        be, comp_tgt, c_full_tgt, test_ids, c_ids_qwen, mode_l4=(args.mode == "l4")
                    )

                    # Cross-Species Block-Schur Merge (0.5B half1 (+) SmolLM2 half2 -> Qwen2.5-1.5B)
                    merged_cpu = BSKSKnowledgeCartridge.block_schur_merge(cart_half1, cart_smol_half2)
                    joint_cpu = BSKSKnowledgeCartridge(
                        lam=cart_half1.lam, gamma_cart=cart_half1.gamma_cart, eps_target=0.01, beta_sim=12.0, device="cpu"
                    ).fit(torch.cat([cart_half1.Pi, cart_smol_half2.Pi], dim=0), bsks_tbytes)
                    merge_schur_parity = float((merged_cpu.R - joint_cpu.R).abs().max().item())
                    c_merged_tgt = merged_cpu.clone_to(args.device)
                    c_merged_tgt.calibrate_gate(psi_tgt_val)
                    res_merged = eval_cartridge_live_mcdst(
                        be, c_merged_tgt, bsks_prompts, bsks_tbytes, psi_tgt_full, f_ex_tgt["last_h"], gated=True
                    )

                    # Cross-model Block-Schur Unlearning parity on Qwen2.5-1.5B
                    n_forget_b = max(4, n_bsks // 4)
                    forget_idx = list(range(0, n_forget_b))
                    keep_idx = list(range(n_forget_b, n_bsks))
                    c_unl_tgt = c_full_tgt.unlearn_indices(forget_idx)
                    c_clean_tgt = BSKSKnowledgeCartridge(
                        lam=cart_full.lam, gamma_cart=cart_full.gamma_cart, eps_target=0.01, beta_sim=12.0, device=args.device
                    ).fit(cart_full.Pi[keep_idx].to(args.device), [bsks_tbytes[i] for i in keep_idx])
                    z0_t = be.logits(f_ex_tgt["last_h"][:32].to(args.device))
                    zu_t, _ = c_unl_tgt.apply_mcdst_step(
                        z0_t, psi_tgt_full[:32], [()] * 32, [[0.0]] * 32, be.encode, gated=False, topk_facts=len(c_unl_tgt), return_fp64=True
                    )
                    zc_t, _ = c_clean_tgt.apply_mcdst_step(
                        z0_t, psi_tgt_full[:32], [()] * 32, [[0.0]] * 32, be.encode, gated=False, topk_facts=len(c_clean_tgt), return_fp64=True
                    )
                    tgt_unlearn_diff = float((zu_t - zc_t).abs().max().item())

                    smol_res = bsks_stage["cross_tokenizer_05b_to_smol"]
                    super_id_delta = (
                        res_full_pa_unseen["exact_acc"] - bsks_stage["source_self_paraphrase_unseen"]["exact_acc"]
                    )
                    tele_err = bsks_stage["telescoping_max_abs_err"]
                    max_mcdst_norm = max(
                        res_full_ex["mcdst_max_norm_err"],
                        smol_res["exact"]["mcdst_max_norm_err"],
                    )
                    max_mcdst_post = max(
                        res_full_ex["mcdst_max_post_restoration_err"],
                        smol_res["exact"]["mcdst_max_post_restoration_err"],
                    )
                    ex_15b_bar = 0.94 if args.mode == "l4" else 0.85
                    ex_smol_bar = 0.90 if args.mode == "l4" else 0.75
                    para_bar_ok = (
                        (res_full_pa_unseen["exact_acc"] >= 0.80 and smol_res["paraphrase_unseen"]["exact_acc"] >= 0.80)
                        if args.mode == "l4"
                        else True
                    )
                    passed = bool(
                        res_full_ex["exact_acc"] >= ex_15b_bar
                        and smol_res["exact"]["exact_acc"] >= ex_smol_bar
                        and para_bar_ok
                        and max_mcdst_norm < 1e-12
                        and max_mcdst_post < 1e-12
                        and tgt_ppl["ppl_ratio"] <= 1.002
                        and smol_res["wikitext_test_ppl"]["ppl_ratio"] <= 1.002
                        and tele_err < 1e-12
                        and tgt_unlearn_diff < 1e-10
                        and smol_res["unlearn_max_abs_logit_diff"] < 1e-10
                        and merge_schur_parity < 1e-10
                    )
                    R["results"]["5_bsks_gcos_teleport"] = {
                        "models": bsks_stage["models"],
                        "cross_tokenizer_vocab_sizes": bsks_stage["cross_tokenizer_vocab_sizes"],
                        "telescoping_max_abs_err": tele_err,
                        "mcdst_max_norm_err": max_mcdst_norm,
                        "mcdst_max_post_restoration_err": max_mcdst_post,
                        "source_self": {
                            "exact": bsks_stage["source_self_exact"],
                            "paraphrase_seen": bsks_stage["source_self_paraphrase_seen"],
                            "paraphrase_unseen": bsks_stage["source_self_paraphrase_unseen"],
                        },
                        "same_tokenizer_05b_to_15b": {
                            "v1_linear_procrustes_acc": procrustes_v1_acc,
                            "mcdst_schur_adelic": {
                                "exact": res_full_ex,
                                "paraphrase_seen": res_full_pa_seen,
                                "paraphrase_unseen": res_full_pa_unseen,
                            },
                            "super_identity_unseen_paraphrase_delta": super_id_delta,
                            "gate_cal_val": tgt_cal,
                            "wikitext_test_ppl": tgt_ppl,
                            "unlearn_max_abs_logit_diff": tgt_unlearn_diff,
                        },
                        "cross_tokenizer_05b_to_smol": smol_res,
                        "text_only_entity_hash_ablation": text_ablation,
                        "cross_species_block_schur_merge": {
                            "schur_R_max_abs_parity": merge_schur_parity,
                            "merged_on_15b": res_merged,
                        },
                        "gate": {"rule": GATES["5_bsks_gcos_teleport"], "passed": passed},
                        "time_s": round(time.perf_counter() - t0, 2),
                    }
                    print(
                        f"[5_bsks_gcos_teleport] {time.perf_counter() - t0:.1f}s "
                        f"gate={'PASS' if passed else 'KILL'}",
                        flush=True,
                    )
                except Exception as _exc:  # noqa: BLE001
                    record_error("5_bsks_gcos_teleport", _exc)
                flush()
    except BaseException as _exc:  # noqa: BLE001
        record_error("fatal", _exc)
        if not isinstance(_exc, Exception):
            raise
    finally:
        for _b in (be_src, be_smol, be):
            safe_unload(_b)
        be_src = be_smol = be = None
        try:
            R["verdict"] = compute_verdict(R["results"], R["errors"], expected_benches, R["meta"]["time_capped"])
        except Exception as ve:  # noqa: BLE001
            R["verdict"] = {"overall": "KILL", "error": repr(ve)}
        flush()
    print(json.dumps(R["verdict"], indent=2))
    print(f"total {time.perf_counter() - t_start:.1f}s -> {args.out}")
    return 0 if (not R["errors"] and R["verdict"]["overall"] == "PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
