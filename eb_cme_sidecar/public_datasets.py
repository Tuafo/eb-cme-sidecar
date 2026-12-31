"""Verified ungated public LLM knowledge-editing dataset loaders (CounterFact, zsRE, MQuAKE-CF-3k).

Official ungated URLs (verified HTTP 200 without any HuggingFace token):
  - CounterFact (Meng et al., NeurIPS 2022):
      https://rome.baulab.info/data/dsets/counterfact.json
  - zsRE (Levy et al. / Mitchell et al. MEND eval split):
      https://rome.baulab.info/data/dsets/zsre_mend_eval.json
  - MQuAKE-CF-3k (Zhong et al., EMNLP 2023, Princeton-NLP):
      https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k.json

SCIENTIFIC HYGIENE CONTRACT:
  - `synthetic_smoke=False` (default / L4 mode) ALWAYS downloads/loads the real public dataset
    and fails loudly if unreachable or schema-invalid. It NEVER silently falls back to synthetic data.
  - `synthetic_smoke=True` (CPU `--mode smoke` ONLY) generates small offline records conforming
    to the exact schemas of CounterFact, zsRE, and MQuAKE-CF-3k with zero network access.
"""
from __future__ import annotations

import json
import os
import random
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_CACHE_DIR = Path(
    os.environ.get("EB_CME_PUBLIC_KE_CACHE", str(Path.home() / ".cache" / "eb_cme_public_ke"))
)

PUBLIC_KE_SOURCES: dict[str, dict[str, Any]] = {
    "counterfact": {
        "filename": "counterfact.json",
        "urls": (
            "https://rome.baulab.info/data/dsets/counterfact.json",
        ),
        "citation": "Meng et al., Locating and Editing Factual Associations in GPT (NeurIPS 2022)",
        "min_records": 20_000,
    },
    "zsre": {
        "filename": "zsre_mend_eval.json",
        "urls": (
            "https://rome.baulab.info/data/dsets/zsre_mend_eval.json",
        ),
        "citation": "Levy et al. (2017) / Mitchell et al. MEND (ICLR 2022) zsRE eval split",
        "min_records": 15_000,
    },
    "mquake": {
        "filename": "MQuAKE-CF-3k.json",
        "urls": (
            "https://raw.githubusercontent.com/princeton-nlp/MQuAKE/main/datasets/MQuAKE-CF-3k.json",
        ),
        "citation": "Zhong et al., MQuAKE: Assessing Knowledge Editing in Language Models via Multi-Hop Questions (EMNLP 2023)",
        "min_records": 2_500,
    },
}


def _download_json_cached(
    dataset_key: str,
    cache_dir: str | Path | None = None,
    timeout_s: int = 90,
    retries: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Download and locally cache a verified ungated JSON dataset atomically; fail loudly on error."""
    spec = PUBLIC_KE_SOURCES[dataset_key]
    cdir = Path(cache_dir) if cache_dir is not None else DEFAULT_CACHE_DIR
    cdir.mkdir(parents=True, exist_ok=True)
    fpath = cdir / spec["filename"]

    used_url = spec["urls"][0]
    from_cache = False
    if fpath.exists() and fpath.stat().st_size > 1024:
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
            if isinstance(data, list) and len(data) >= int(spec["min_records"]):
                from_cache = True
                return data, {
                    "dataset": dataset_key,
                    "url": used_url,
                    "cache_path": str(fpath),
                    "from_cache": True,
                    "is_synthetic": False,
                    "n_raw": len(data),
                    "citation": spec["citation"],
                }
        except Exception:
            # Corrupted partial cache -> re-download cleanly
            pass

    errors: list[str] = []
    for url in spec["urls"]:
        for attempt in range(1, retries + 1):
            tmp_path = cdir / f"{spec['filename']}.{os.getpid()}.{attempt}.tmp"
            try:
                req = urllib.request.Request(
                    url,
                    headers={"User-Agent": "eb-cme-sidecar/0.4 (public-ke-benchmark)"},
                )
                with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                    if getattr(resp, "status", 200) != 200:
                        raise RuntimeError(f"HTTP {resp.status} for {url}")
                    payload = resp.read()
                data = json.loads(payload.decode("utf-8"))
                if not isinstance(data, list) or len(data) < int(spec["min_records"]):
                    raise ValueError(
                        f"Unexpected schema/size for {dataset_key}: got type={type(data).__name__}, "
                        f"len={len(data) if isinstance(data, list) else 'N/A'}"
                    )
                tmp_path.write_bytes(payload)
                os.replace(tmp_path, fpath)
                return data, {
                    "dataset": dataset_key,
                    "url": url,
                    "cache_path": str(fpath),
                    "from_cache": from_cache,
                    "is_synthetic": False,
                    "n_raw": len(data),
                    "citation": spec["citation"],
                }
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{url} (attempt {attempt}): {exc!r}")
                if tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
                if attempt < retries:
                    time.sleep(min(4.0, 1.5 * attempt))

    raise RuntimeError(
        f"FAILED to download verified real public dataset '{dataset_key}' "
        f"(NEVER silently falling back to synthetic!). Errors: {'; '.join(errors)}"
    )


def format_counterfact_prompt(requested_rewrite: dict[str, Any]) -> str:
    """Safely render CounterFact `requested_rewrite['prompt'].format(subject)`."""
    tpl = str(requested_rewrite["prompt"])
    subj = str(requested_rewrite["subject"])
    if "{}" in tpl:
        return tpl.format(subj)
    return f"{tpl.strip()} {subj}".strip()


def validate_counterfact_record(rec: dict[str, Any]) -> bool:
    rw = rec.get("requested_rewrite")
    if not isinstance(rw, dict):
        return False
    if not rw.get("prompt") or not rw.get("subject") or not rw.get("relation_id"):
        return False
    tn = rw.get("target_new")
    tt = rw.get("target_true")
    if not (isinstance(tn, dict) and tn.get("str") and isinstance(tt, dict) and tt.get("str")):
        return False
    if not rec.get("paraphrase_prompts") or not rec.get("neighborhood_prompts"):
        return False
    return True


def validate_zsre_record(rec: dict[str, Any]) -> bool:
    for k in ("subject", "src", "rephrase", "alt", "loc", "loc_ans"):
        val = rec.get(k)
        if not isinstance(val, str) or not val.strip():
            return False
    return True


def validate_mquake_record(rec: dict[str, Any]) -> bool:
    rws = rec.get("requested_rewrite")
    qs = rec.get("questions")
    hops = rec.get("single_hops")
    if not (isinstance(rws, list) and rws and isinstance(qs, list) and qs and isinstance(hops, list) and hops):
        return False
    if not isinstance(rec.get("new_answer"), str) or not rec["new_answer"].strip():
        return False
    for rw in rws:
        if not (isinstance(rw, dict) and rw.get("prompt") and rw.get("subject") and isinstance(rw.get("target_new"), dict) and rw["target_new"].get("str")):
            return False
    return True


# --------------------------------------------------------------------------- Offline synthetic schema generators (smoke ONLY)
_SMOKE_PEOPLE = (
    "Elena Rostova", "Marcus Vance", "Kenji Takahashi", "Nadia Okafor", "Soren Lindqvist",
    "Camille Laurent", "Tariq Mansour", "Freya Lindholm", "Diego Castellanos", "Amina Diallo",
    "Viktor Kovalenko", "Mei-Ling Zhou", "Rohan Deshmukh", "Chiara Conti", "Liam Gallagher",
    "Yuki Watanabe", "Anika Lindner", "Mateo Alvarez", "Zara Haddad", "Henrik Solberg",
    "Clara Beaumont", "Kofi Mensah", "Anya Petrova", "Tomasz Nowak", "Leila Benali",
    "Owen Pritchard", "Sanaa Darwish", "Benoit Marchand", "Ingrid Halvorsen", "Arjun Nair",
    "Beatrice Moretti", "Darius Sterling", "Mina Park", "Gideon Mercer", "Salma Farah",
    "Lucas Vermeer", "Priya Subramanian", "Elias Lindberg", "Nora Gallagher", "Rami Haddad",
    "Tessa Holloway", "Julian Mercer", "Lina Bergstrom", "Omar Farooq", "Sonia Delacroix",
    "Caleb Thornton", "Hana Novakova", "Rafael Mendoza", "Kira Sokolova", "Devon Brooks",
    "Maren Solheim", "Idris Balogun", "Fiona MacLeod", "Yusuf Demir", "Greta Lindstrom",
    "Aidan Byrne", "Layla Khoury", "Stefan Popescu", "Maya Krishnan", "Jonas Lind",
)
_SMOKE_NB_PEOPLE = (
    "Paul Delacroix", "Henri Moreau", "Andre Lefevre", "Claire Dubois", "Lucie Bernard",
    "Jean-Luc Martin", "Sophie Girard", "Marc Fontaine", "Alice Mercier", "Hugo Chevalier",
    "Victor Hugo", "Emile Zola", "Albert Camus", "Simone Weil", "Marcel Proust",
    "Claude Monet", "Edgar Degas", "Auguste Rodin", "Maurice Ravel", "Hector Berlioz",
)
_SMOKE_DISTRACTORS = (
    "An album was recorded for Capitol Nashville but never released.",
    "The school chiefly served coastal towns during winter storms.",
    "Overall, however, critics praised the orchestral arrangement.",
    "Initially the committee reviewed regional archives from autumn.",
)
_SMOKE_LANGS = ("French", "English", "German", "Spanish", "Italian", "Japanese", "Arabic", "Russian")
_SMOKE_COUNTRIES = ("France", "Japan", "Brazil", "Norway", "Egypt", "Spain", "Greece", "Canada", "Italy", "Sweden")
_SMOKE_CAPITALS = {
    "France": "Paris", "Japan": "Tokyo", "Brazil": "Brasilia", "Norway": "Oslo", "Egypt": "Cairo",
    "Spain": "Madrid", "Greece": "Athens", "Canada": "Ottawa", "Italy": "Rome", "Sweden": "Stockholm",
}
_SMOKE_CONTINENTS = {
    "France": "Europe", "Japan": "Asia", "Brazil": "South America", "Norway": "Europe", "Egypt": "Africa",
    "Spain": "Europe", "Greece": "Europe", "Canada": "North America", "Italy": "Europe", "Sweden": "Europe",
}
_SMOKE_LEADERS = {
    "France": "Emmanuel Macron", "Japan": "Fumio Kishida", "Brazil": "Luiz da Silva", "Norway": "Jonas Store",
    "Egypt": "Abdel el-Sisi", "Spain": "Pedro Sanchez", "Greece": "Kyriakos Mitsotakis",
    "Canada": "Justin Trudeau", "Italy": "Giorgia Meloni", "Sweden": "Ulf Kristersson",
}
_SMOKE_SPORTS = ("tennis", "baseball", "basketball", "hockey", "cricket", "rugby")
_SMOKE_UNIS = (
    "University of Michigan", "Oxford University", "Stanford University", "Kyoto University",
    "Sorbonne University", "Uppsala University", "Toronto University", "Heidelberg University",
)


def _generate_synthetic_counterfact(n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + 1001)
    rel_specs = [
        ("P103", "The mother tongue of {} is", "{}, a native speaker of", "{} spoke the language", _SMOKE_LANGS),
        ("P27", "{} is a citizen of", "{} holds citizenship in", "The nationality of {} is", _SMOKE_COUNTRIES),
        ("P413", "{} plays the sport of", "{}, known for playing", "The sport associated with {} is", _SMOKE_SPORTS),
        ("P19", "{} was born in the country of", "The birthplace of {} is located in", "{} hails from", _SMOKE_COUNTRIES),
    ]
    records: list[dict[str, Any]] = []
    idx = 0
    for person_i in range(max(n, len(_SMOKE_PEOPLE))):
        if len(records) >= n:
            break
        subj = (
            _SMOKE_PEOPLE[person_i]
            if person_i < len(_SMOKE_PEOPLE)
            else f"Alexandros Valen{person_i}"
        )
        rel_id, tpl, para1_t, para2_t, pool = rel_specs[person_i % len(rel_specs)]
        t_true = pool[person_i % len(pool)]
        t_new = pool[(person_i + 1 + rng.randrange(len(pool) - 1)) % len(pool)]
        d1 = _SMOKE_DISTRACTORS[person_i % len(_SMOKE_DISTRACTORS)]
        d2 = _SMOKE_DISTRACTORS[(person_i + 1) % len(_SMOKE_DISTRACTORS)]
        nbs = [tpl.format(_SMOKE_NB_PEOPLE[(person_i + k) % len(_SMOKE_NB_PEOPLE)]) for k in range(4)]
        records.append(
            {
                "case_id": idx,
                "pararel_idx": idx,
                "requested_rewrite": {
                    "prompt": tpl,
                    "relation_id": rel_id,
                    "target_new": {"str": t_new, "id": f"QNEW{idx}"},
                    "target_true": {"str": t_true, "id": f"QTRUE{idx}"},
                    "subject": subj,
                },
                "paraphrase_prompts": [
                    f"{d1} {para1_t.format(subj)}",
                    f"{d2} {para2_t.format(subj)}",
                ],
                "neighborhood_prompts": nbs,
                "attribute_prompts": nbs[:2],
                "generation_prompts": [f"{subj} is widely known for"],
            }
        )
        idx += 1
    return records[:n]


def _generate_synthetic_zsre(n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + 2002)
    q_specs = [
        ("What university did {} attend?", "Which university did {} study at?", _SMOKE_UNIS),
        ("What language is spoken by {}?", "Which language does {} speak?", _SMOKE_LANGS),
        ("What country is {} a citizen of?", "Which nation does {} belong to?", _SMOKE_COUNTRIES),
        ("What sport does {} play?", "Which sport is {} known for?", _SMOKE_SPORTS),
    ]
    loc_qs = [
        ("nq question: who composed the four seasons violin concertos", "Antonio Vivaldi"),
        ("nq question: what planet is closest to the sun", "Mercury"),
        ("nq question: what chemical element has symbol au", "Gold"),
        ("nq question: which ocean borders western peru", "Pacific Ocean"),
        ("nq question: who painted starry night in 1889", "Vincent van Gogh"),
        ("nq question: what mountain range separates europe and asia", "Ural Mountains"),
    ]
    records: list[dict[str, Any]] = []
    for i in range(n):
        subj = _SMOKE_PEOPLE[i] if i < len(_SMOKE_PEOPLE) else f"Mirella Kestrel{i}"
        q_src, q_rep, pool = q_specs[i % len(q_specs)]
        orig_ans = pool[i % len(pool)]
        alt_ans = pool[(i + 1 + rng.randrange(len(pool) - 1)) % len(pool)]
        lq, la = loc_qs[i % len(loc_qs)]
        records.append(
            {
                "subject": subj,
                "src": q_src.format(subj),
                "pred": orig_ans,
                "rephrase": q_rep.format(subj),
                "alt": alt_ans,
                "answers": [orig_ans],
                "loc": lq,
                "loc_ans": la,
                "cond": f"{orig_ans} >> {alt_ans} || {q_src.format(subj)}",
            }
        )
    return records


def _generate_synthetic_mquake(n: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed + 3003)
    records: list[dict[str, Any]] = []
    hops_cycle = (2, 3, 4)
    for i in range(n):
        n_hops = hops_cycle[i % 3]
        subj = _SMOKE_PEOPLE[i % len(_SMOKE_PEOPLE)] if i < len(_SMOKE_PEOPLE) else f"Caspian Vance{i}"
        if i >= len(_SMOKE_PEOPLE):
            subj = f"Caspian Vance{i}"
        c_old = _SMOKE_COUNTRIES[i % len(_SMOKE_COUNTRIES)]
        c_new = _SMOKE_COUNTRIES[(i + 1 + rng.randrange(len(_SMOKE_COUNTRIES) - 1)) % len(_SMOKE_COUNTRIES)]
        if n_hops == 2:
            # Person -> Country -> Capital
            old_ans = _SMOKE_CAPITALS[c_old]
            new_ans = _SMOKE_CAPITALS[c_new]
            rws = [
                {
                    "prompt": "{} is a citizen of",
                    "relation_id": "P27",
                    "target_new": {"str": c_new, "id": f"QC{i}"},
                    "target_true": {"str": c_old, "id": f"QO{i}"},
                    "subject": subj,
                    "question": f"What is the country of citizenship of {subj}?",
                }
            ]
            qs = [
                f"What is the capital of the country where {subj} holds citizenship?",
                f"What city serves as the capital of {subj}'s country of citizenship?",
            ]
            single_hops = [
                {"question": f"What is the country of citizenship of {subj}?", "cloze": f"{subj} is a citizen of", "answer": c_old},
                {"question": f"What is the capital of {c_old}?", "cloze": f"The capital of {c_old} is", "answer": old_ans},
            ]
            new_hops = [
                {"question": f"What is the country of citizenship of {subj}?", "cloze": f"{subj} is a citizen of", "answer": c_new},
                {"question": f"What is the capital of {c_new}?", "cloze": f"The capital of {c_new} is", "answer": new_ans},
            ]
        elif n_hops == 3:
            # Person -> Country (edit 1) -> Leader (edit 2) -> Continent (or Country -> Capital -> Continent)
            cap_new = _SMOKE_CAPITALS[c_new]
            cont_old = _SMOKE_CONTINENTS[c_old]
            cont_new = _SMOKE_CONTINENTS[c_new]
            if cont_new == cont_old:
                cont_new = "Oceania"
            rws = [
                {
                    "prompt": "{} is a citizen of",
                    "relation_id": "P27",
                    "target_new": {"str": c_new, "id": f"QC3_{i}"},
                    "target_true": {"str": c_old, "id": f"QO3_{i}"},
                    "subject": subj,
                    "question": f"What is the country of citizenship of {subj}?",
                },
                {
                    "prompt": "The capital of {} is",
                    "relation_id": "P36",
                    "target_new": {"str": cap_new, "id": f"QCAP_{i}"},
                    "target_true": {"str": _SMOKE_CAPITALS[c_old], "id": f"QCAPO_{i}"},
                    "subject": c_new,
                    "question": f"What is the capital of {c_new}?",
                },
                {
                    "prompt": "{} is located in the continent of",
                    "relation_id": "P30",
                    "target_new": {"str": cont_new, "id": f"QCN_{i}"},
                    "target_true": {"str": cont_old, "id": f"QCO_{i}"},
                    "subject": cap_new,
                    "question": f"Which continent is {cap_new} located in?",
                },
            ]
            qs = [
                f"What continent is the capital of {subj}'s country of citizenship located in?",
            ]
            single_hops = [
                {"question": f"What is the country of citizenship of {subj}?", "cloze": f"{subj} is a citizen of", "answer": c_old},
                {"question": f"What is the capital of {c_old}?", "cloze": f"The capital of {c_old} is", "answer": _SMOKE_CAPITALS[c_old]},
                {"question": f"Which continent is {_SMOKE_CAPITALS[c_old]} located in?", "cloze": f"{_SMOKE_CAPITALS[c_old]} is located in the continent of", "answer": cont_old},
            ]
            new_hops = [
                {"question": f"What is the country of citizenship of {subj}?", "cloze": f"{subj} is a citizen of", "answer": c_new},
                {"question": f"What is the capital of {c_new}?", "cloze": f"The capital of {c_new} is", "answer": cap_new},
                {"question": f"Which continent is {cap_new} located in?", "cloze": f"{cap_new} is located in the continent of", "answer": cont_new},
            ]
            old_ans, new_ans = cont_old, cont_new
        else:
            # 4-hop: Person -> Sport -> Country -> Leader -> Language
            sp = _SMOKE_SPORTS[i % len(_SMOKE_SPORTS)]
            leader = _SMOKE_LEADERS[c_new]
            lang_new = _SMOKE_LANGS[(i + 2) % len(_SMOKE_LANGS)]
            lang_old = _SMOKE_LANGS[i % len(_SMOKE_LANGS)]
            rws = [
                {
                    "prompt": "{} is associated with the sport of",
                    "relation_id": "P641",
                    "target_new": {"str": sp, "id": f"QSP_{i}"},
                    "target_true": {"str": "cricket", "id": f"QSPO_{i}"},
                    "subject": subj,
                    "question": f"Which sport is {subj} associated with?",
                },
                {
                    "prompt": "{} was created in the country of",
                    "relation_id": "P495",
                    "target_new": {"str": c_new, "id": f"QCR_{i}"},
                    "target_true": {"str": c_old, "id": f"QCRO_{i}"},
                    "subject": sp,
                    "question": f"Which country was {sp} created in?",
                },
                {
                    "prompt": "The head of government of {} is",
                    "relation_id": "P6",
                    "target_new": {"str": leader, "id": f"QLD_{i}"},
                    "target_true": {"str": _SMOKE_LEADERS[c_old], "id": f"QLDO_{i}"},
                    "subject": c_new,
                    "question": f"Who is the head of government of {c_new}?",
                },
                {
                    "prompt": "The native language of {} is",
                    "relation_id": "P103",
                    "target_new": {"str": lang_new, "id": f"QLG_{i}"},
                    "target_true": {"str": lang_old, "id": f"QLGO_{i}"},
                    "subject": leader,
                    "question": f"What is the native language of {leader}?",
                },
            ]
            qs = [
                f"What is the native language of the head of government of the country where {subj}'s sport was created?",
            ]
            single_hops = [
                {"question": f"Which sport is {subj} associated with?", "cloze": f"{subj} is associated with the sport of", "answer": "cricket"},
                {"question": "Which country was cricket created in?", "cloze": "cricket was created in the country of", "answer": c_old},
                {"question": f"Who is the head of government of {c_old}?", "cloze": f"The head of government of {c_old} is", "answer": _SMOKE_LEADERS[c_old]},
                {"question": f"What is the native language of {_SMOKE_LEADERS[c_old]}?", "cloze": f"The native language of {_SMOKE_LEADERS[c_old]} is", "answer": lang_old},
            ]
            new_hops = [
                {"question": f"Which sport is {subj} associated with?", "cloze": f"{subj} is associated with the sport of", "answer": sp},
                {"question": f"Which country was {sp} created in?", "cloze": f"{sp} was created in the country of", "answer": c_new},
                {"question": f"Who is the head of government of {c_new}?", "cloze": f"The head of government of {c_new} is", "answer": leader},
                {"question": f"What is the native language of {leader}?", "cloze": f"The native language of {leader} is", "answer": lang_new},
            ]
            old_ans, new_ans = lang_old, lang_new

        records.append(
            {
                "case_id": i + 1,
                "requested_rewrite": rws,
                "questions": qs,
                "answer": old_ans,
                "answer_alias": [old_ans.split()[-1]],
                "new_answer": new_ans,
                "new_answer_alias": [new_ans.split()[-1]],
                "single_hops": single_hops,
                "new_single_hops": new_hops,
                "orig": {"triples": [], "triples_labeled": [], "new_triples": [], "new_triples_labeled": []},
            }
        )
    return records


# --------------------------------------------------------------------------- Public Dataset Loaders
def load_counterfact(
    n: int = 2000,
    seed: int = 0,
    deduplicate_sr: bool = True,
    synthetic_smoke: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load CounterFact records with deterministic seed subsampling & optional (subject, relation_id) deduplication."""
    if synthetic_smoke:
        recs = _generate_synthetic_counterfact(n, seed)
        return recs, {
            "dataset": "counterfact",
            "url": "offline://synthetic_smoke",
            "is_synthetic": True,
            "n_raw": len(recs),
            "n_selected": len(recs),
        }

    raw, meta = _download_json_cached("counterfact", cache_dir=cache_dir)
    valid = [r for r in raw if validate_counterfact_record(r)]
    rng = random.Random(seed)
    order = list(range(len(valid)))
    rng.shuffle(order)

    selected: list[dict[str, Any]] = []
    seen_sr: set[tuple[str, str]] = set()
    for idx in order:
        rec = valid[idx]
        rw = rec["requested_rewrite"]
        key = (str(rw["subject"]).strip().lower(), str(rw["relation_id"]).strip())
        if deduplicate_sr and key in seen_sr:
            continue
        seen_sr.add(key)
        selected.append(rec)
        if len(selected) >= n:
            break

    if len(selected) < n:
        raise RuntimeError(f"CounterFact requested n={n}, only {len(selected)} valid unique records found")
    meta["n_valid"] = len(valid)
    meta["n_selected"] = len(selected)
    meta["deduplicate_sr"] = bool(deduplicate_sr)
    return selected, meta


def load_zsre(
    n: int = 1000,
    seed: int = 0,
    deduplicate_subject: bool = True,
    synthetic_smoke: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load zsRE MEND-eval records with deterministic seed subsampling & subject deduplication."""
    if synthetic_smoke:
        recs = _generate_synthetic_zsre(n, seed)
        return recs, {
            "dataset": "zsre",
            "url": "offline://synthetic_smoke",
            "is_synthetic": True,
            "n_raw": len(recs),
            "n_selected": len(recs),
        }

    raw, meta = _download_json_cached("zsre", cache_dir=cache_dir)
    valid = [r for r in raw if validate_zsre_record(r)]
    rng = random.Random(seed + 17)
    order = list(range(len(valid)))
    rng.shuffle(order)

    selected: list[dict[str, Any]] = []
    seen_subj: set[str] = set()
    for idx in order:
        rec = valid[idx]
        sk = str(rec["subject"]).strip().lower()
        if deduplicate_subject and sk in seen_subj:
            continue
        seen_subj.add(sk)
        selected.append(rec)
        if len(selected) >= n:
            break

    if len(selected) < n:
        raise RuntimeError(f"zsRE requested n={n}, only {len(selected)} valid unique records found")
    meta["n_valid"] = len(valid)
    meta["n_selected"] = len(selected)
    meta["deduplicate_subject"] = bool(deduplicate_subject)
    return selected, meta


def load_mquake(
    n: int = 500,
    seed: int = 0,
    stratified_hops: bool = True,
    conflict_free: bool = True,
    synthetic_smoke: bool = False,
    cache_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load MQuAKE-CF-3k records stratified across 2-hop, 3-hop, and 4-hop questions."""
    if synthetic_smoke:
        recs = _generate_synthetic_mquake(n, seed)
        hop_counts = {h: sum(1 for r in recs if len(r["single_hops"]) == h) for h in (2, 3, 4)}
        return recs, {
            "dataset": "mquake",
            "url": "offline://synthetic_smoke",
            "is_synthetic": True,
            "n_raw": len(recs),
            "n_selected": len(recs),
            "hop_counts": hop_counts,
        }

    raw, meta = _download_json_cached("mquake", cache_dir=cache_dir)
    valid = [r for r in raw if validate_mquake_record(r)]
    rng = random.Random(seed + 31)

    selected: list[dict[str, Any]] = []
    seen_sr: dict[tuple[str, str], str] = {}

    def _can_add(rec: dict[str, Any]) -> bool:
        if not conflict_free:
            return True
        for rw in rec["requested_rewrite"]:
            k = (str(rw["subject"]).strip().lower(), str(rw["relation_id"]).strip())
            v = str(rw["target_new"]["str"]).strip().lower()
            if k in seen_sr and seen_sr[k] != v:
                return False
        return True

    def _register(rec: dict[str, Any]) -> None:
        for rw in rec["requested_rewrite"]:
            k = (str(rw["subject"]).strip().lower(), str(rw["relation_id"]).strip())
            seen_sr[k] = str(rw["target_new"]["str"]).strip().lower()

    if stratified_hops:
        buckets = {h: [r for r in valid if len(r["single_hops"]) == h] for h in (2, 3, 4)}
        for h in (2, 3, 4):
            rng.shuffle(buckets[h])
        base = n // 3
        rem = n - 3 * base
        quotas = {2: base + (1 if rem > 0 else 0), 3: base + (1 if rem > 1 else 0), 4: base}
        for h in (2, 3, 4):
            picked = 0
            for rec in buckets[h]:
                if _can_add(rec):
                    _register(rec)
                    selected.append(rec)
                    picked += 1
                    if picked >= quotas[h]:
                        break
    else:
        order = list(range(len(valid)))
        rng.shuffle(order)
        for idx in order:
            rec = valid[idx]
            if _can_add(rec):
                _register(rec)
                selected.append(rec)
                if len(selected) >= n:
                    break

    if len(selected) < n:
        raise RuntimeError(f"MQuAKE requested n={n}, only {len(selected)} valid conflict-free records found")

    hop_counts = {h: sum(1 for r in selected if len(r["single_hops"]) == h) for h in (2, 3, 4)}
    meta["n_valid"] = len(valid)
    meta["n_selected"] = len(selected)
    meta["hop_counts"] = hop_counts
    meta["conflict_free"] = bool(conflict_free)
    return selected, meta


# --------------------------------------------------------------------------- Standard KE Answer Normalization & Matching
_ARTICLES_RE = re.compile(r"\b(a|an|the)\b", re.IGNORECASE)
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_answer(text: str) -> str:
    """Standard SQuAD/MQuAKE/zsRE answer normalization (lowercase, strip punctuation & articles)."""
    s = str(text or "").strip().lower()
    s = _PUNCT_RE.sub(" ", s)
    s = _ARTICLES_RE.sub(" ", s)
    return " ".join(s.split())


def answer_matches(pred: str, gold: str, aliases: list[str] | None = None) -> bool:
    """Check whether generated prediction matches `gold` or any alias after normalization."""
    p_norm = normalize_answer(pred)
    if not p_norm:
        return False
    cands = [gold] + list(aliases or [])
    for c in cands:
        c_norm = normalize_answer(c)
        if not c_norm:
            continue
        if p_norm == c_norm:
            return True
        # Whole-word containment check for natural-language generated answers (e.g. "The answer is Croatia.")
        if re.search(rf"(?:^|\s){re.escape(c_norm)}(?:$|\s)", p_norm):
            return True
    return False
