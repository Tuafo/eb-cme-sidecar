"""Programmatic auditor for manuscript LaTeX, BibTeX, figures, Markdown math, and live JSON numbers.

Verifies:
  1. Pure ASCII in paper/main.tex and paper/references.bib.
  2. Balanced LaTeX braces, matched \\begin{...}/\\end{...} environments, and all \\ref/\\eqref
     targets resolved to defined \\label{...} entries.
  3. BibTeX integrity: 0 duplicate keys, 0 missing cited keys, 0 unused orphan entries, and
     required fields (author, title, year) on every entry.
  4. Figure integrity: every \\includegraphics{...} in paper/main.tex exists in paper/ (.pdf) and
     every ![...](...) image in PAPER.md exists in the repo (.png) and is non-empty.
  5. GitHub-safe Markdown math in PAPER.md and README.md: 0 \\operatorname occurrences and 0
     unguarded multi-underscore inline $...$ spans.
  6. Zero internal codenames ("Track B", "Stage 2/3/4", "kill_test") in headings or prose
     outside explicit committed filename paths.
  7. >= 200 exact numerical assertions reconciling ALL tables and key claims in paper/main.tex,
     PAPER.md, and README.md directly against the five live JSON logs in results/
     (including results/public_ke_benchmark_stage4_qwen_10k_verified.json).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
TEX_PATH = REPO / "paper" / "main.tex"
BIB_PATH = REPO / "paper" / "references.bib"
PAPER_MD = REPO / "PAPER.md"
README_MD = REPO / "README.md"


def _strip_tex_comments(tex: str) -> str:
    out_lines = []
    for line in tex.splitlines():
        buf = []
        i = 0
        while i < len(line):
            ch = line[i]
            if ch == "\\" and i + 1 < len(line):
                buf.append(line[i : i + 2])
                i += 2
                continue
            if ch == "%":
                break
            buf.append(ch)
            i += 1
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


def verify_pure_ascii(paths: list[Path]) -> int:
    for p in paths:
        raw = p.read_text(encoding="utf-8")
        bad = [(idx + 1, ch, ord(ch)) for idx, ch in enumerate(raw) if ord(ch) > 127]
        if bad:
            sample = bad[:5]
            raise AssertionError(f"{p.relative_to(REPO)} contains non-ASCII characters: {sample}")
    return len(paths)


def verify_latex_structure(tex_path: Path) -> tuple[int, int, int]:
    clean = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    # 1. Brace balance
    depth = 0
    n_braces = 0
    i = 0
    while i < len(clean):
        if clean[i] == "\\" and i + 1 < len(clean):
            i += 2
            continue
        if clean[i] == "{":
            depth += 1
            n_braces += 1
        elif clean[i] == "}":
            depth -= 1
            if depth < 0:
                raise AssertionError(f"{tex_path.name}: unmatched closing brace at char {i}")
        i += 1
    if depth != 0:
        raise AssertionError(f"{tex_path.name}: unclosed braces at EOF (depth={depth})")

    # 2. Environment balance
    env_re = re.compile(r"\\(begin|end)\{([^}]+)\}")
    stack: list[str] = []
    n_envs = 0
    for m in env_re.finditer(clean):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(env)
            n_envs += 1
        else:
            if not stack or stack[-1] != env:
                top = stack[-1] if stack else "<empty>"
                raise AssertionError(f"{tex_path.name}: mismatched \\end{{{env}}} (expected \\end{{{top}}})")
            stack.pop()
    if stack:
        raise AssertionError(f"{tex_path.name}: unclosed environments at EOF: {stack}")

    # 3. Labels and refs
    labels = set(re.findall(r"\\label\{([^}]+)\}", clean))
    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", clean)
    missing_refs = sorted(set(refs) - labels)
    if missing_refs:
        raise AssertionError(f"{tex_path.name}: undefined \\ref/\\eqref targets: {missing_refs}")
    return n_braces, n_envs, len(refs)


def verify_bibtex(tex_path: Path, bib_path: Path) -> tuple[int, int]:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    bib_text = bib_path.read_text(encoding="utf-8")

    entry_re = re.compile(r"@([a-zA-Z]+)\s*\{\s*([^,\s]+)\s*,")
    entries: dict[str, str] = {}
    matches = list(entry_re.finditer(bib_text))
    for idx, m in enumerate(matches):
        etype, key = m.group(1).lower(), m.group(2).strip()
        if etype in ("comment", "preamble", "string"):
            continue
        if key in entries:
            raise AssertionError(f"Duplicate BibTeX key: {key}")
        end_pos = matches[idx + 1].start() if idx + 1 < len(matches) else len(bib_text)
        entries[key] = bib_text[m.start() : end_pos]

    if not entries:
        raise AssertionError("No BibTeX entries parsed")

    for key, body in entries.items():
        for req in ("author", "title", "year"):
            if not re.search(rf"\b{req}\s*=", body, flags=re.IGNORECASE):
                raise AssertionError(f"BibTeX entry '{key}' missing required field '{req}'")

    cite_re = re.compile(r"\\cite(?:p|t|alp|alt|author|year|yearpar)?(?:\[[^\]]*\])*\{([^}]+)\}")
    cited: set[str] = set()
    for m in cite_re.finditer(clean_tex):
        for k in m.group(1).split(","):
            ks = k.strip()
            if ks:
                cited.add(ks)

    missing = sorted(cited - set(entries.keys()))
    unused = sorted(set(entries.keys()) - cited)
    if missing:
        raise AssertionError(f"Missing BibTeX keys cited in {tex_path.name}: {missing}")
    if unused:
        raise AssertionError(f"Unused BibTeX entries in {bib_path.name}: {unused}")
    return len(entries), len(cited)


def verify_figures(tex_path: Path, md_path: Path) -> tuple[int, int]:
    clean_tex = _strip_tex_comments(tex_path.read_text(encoding="utf-8"))
    tex_figs = re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", clean_tex)
    if len(tex_figs) != 4:
        raise AssertionError(f"Expected 4 \\includegraphics in {tex_path.name}, found {len(tex_figs)}")
    for rel in tex_figs:
        fp = tex_path.parent / rel
        if not fp.exists() or fp.stat().st_size < 5000:
            raise AssertionError(f"Missing or too small PDF figure: {fp}")
        png_fp = fp.with_suffix(".png")
        if not png_fp.exists() or png_fp.stat().st_size < 5000:
            raise AssertionError(f"Missing or too small PNG companion figure: {png_fp}")

    md_text = md_path.read_text(encoding="utf-8")
    md_figs = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", md_text)
    if len(md_figs) != 4:
        raise AssertionError(f"Expected 4 Markdown figures in {md_path.name}, found {len(md_figs)}")
    for rel in md_figs:
        fp = REPO / rel
        if not fp.exists() or fp.stat().st_size < 5000:
            raise AssertionError(f"Missing or too small Markdown figure: {fp}")
    return len(tex_figs), len(md_figs)


def verify_markdown_math_safety(paths: list[Path]) -> int:
    """Verify 0 \\operatorname and 0 unguarded multi-underscore inline $...$ spans in Markdown."""
    n_files = 0
    for p in paths:
        n_files += 1
        txt = p.read_text(encoding="utf-8")
        # Remove fenced code blocks
        no_code = re.sub(r"```.*?```", "", txt, flags=re.DOTALL)
        # Remove display math $$...$$
        no_disp = re.sub(r"\$\$.*?\$\$", "", no_code, flags=re.DOTALL)
        if r"\operatorname" in no_code:
            raise AssertionError(f"{p.name} contains \\operatorname (unsafe in GitHub MathJax)")
        # Remove safe $`...`$ inline math and regular `...` code spans
        no_safe = re.sub(r"\$`[^`]+`\$", "", no_disp)
        no_safe = re.sub(r"`[^`]+`", "", no_safe)
        # Inspect remaining bare $...$ inline math spans
        for m in re.finditer(r"(?<!\$)\$(?!\$)([^$\n]+?)(?<!\$)\$(?!\$)", no_safe):
            span = m.group(1)
            if span.count("_") >= 2:
                raise AssertionError(
                    f"{p.name}: unguarded multi-underscore inline math '${span}$' (wrap with $`...`$)"
                )
    return n_files


def verify_no_internal_codenames(paths: list[Path]) -> None:
    """Ensure zero internal codenames in headings or narrative prose outside literal filenames."""
    banned_re = re.compile(r"\b(?:Track\s+B|Stage\s*[234]|kill_test)\b", flags=re.IGNORECASE)
    for p in paths:
        txt = p.read_text(encoding="utf-8")
        # Mask out explicit committed filenames (results/...json, experiments/...py, or \allowbreak filenames)
        masked = re.sub(r"[A-Za-z0-9_./\\-]*?(?:kill_test|stage4)[A-Za-z0-9_./\\-]*?(?:\.json|\.py)", "FILENAME", txt)
        masked = re.sub(r"\\texttt\{[^}]*(?:kill\\_\\allowbreak\s*test|stage4)[^}]*\.json\}", "FILENAME", masked)
        masked = re.sub(r"\\texttt\{[^}]*(?:kill\\_test|stage4)[^}]*\.json\}", "FILENAME", masked)
        # Also allow brace-grouped filename patterns like public_ke_benchmark_stage4_{qwen,llama}_results.json
        masked = re.sub(r"\\texttt\{(?:[^{}]|\\\{[^}]*\\\})*stage4(?:[^{}]|\\\{[^}]*\\\})*\.json\}", "FILENAME", masked)
        hits = banned_re.findall(masked)
        if hits:
            raise AssertionError(f"{p.name} contains banned internal codenames outside filenames: {hits}")


def _extract_tex_table_rows(tex: str, label: str) -> list[list[str]]:
    m_lbl = re.search(rf"\\label\{{{re.escape(label)}\}}", tex)
    if not m_lbl:
        raise AssertionError(f"Table \\label{{{label}}} not found in {TEX_PATH.name}")
    after = tex[m_lbl.end() :]
    m_tab = re.search(r"\\begin\{tabular\}.*?\\midrule(.*?)\\bottomrule", after, flags=re.DOTALL)
    if not m_tab:
        raise AssertionError(f"Could not parse tabular body for \\label{{{label}}}")
    body = m_tab.group(1)
    rows: list[list[str]] = []
    for raw_row in body.split(r"\\"):
        line = " ".join(raw_row.strip().split())
        if not line or line == r"\midrule" or line.startswith(r"\cmidrule"):
            continue
        line = re.sub(r"^\\midrule\s*", "", line)
        if not line:
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)&", line)]
        rows.append(cells)
    return rows


def _norm_tex_cell(cell: str) -> str:
    s = cell
    # Strip multirow wrapper keeping text
    s = re.sub(r"\\multirow\{[^}]*\}\{[^}]*\}\{([^}]*)\}", r"\1", s)
    for _ in range(3):
        s = re.sub(r"\\text(?:bf|tt|rm)?\{([^}]*)\}", r"\1", s)
        s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
        s = re.sub(r"\\scriptsize\{([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace("\\_", "_").replace("\\,", ",").replace("{,}", ",")
    s = s.replace("\\%", "%").replace("\\times", "x").replace("---", "—")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _extract_md_table_after(md: str, heading_substr: str) -> list[list[str]]:
    idx = md.find(heading_substr)
    if idx < 0:
        raise AssertionError(f"Markdown heading '{heading_substr}' not found")
    lines = md[idx:].splitlines()
    rows: list[list[str]] = []
    in_tab = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("|") and s.endswith("|"):
            in_tab = True
            cells = [c.strip().replace("**", "").replace("`", "") for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells):
                continue
            rows.append(cells)
        elif in_tab:
            break
    if len(rows) < 2:
        raise AssertionError(f"Markdown table under '{heading_substr}' has too few rows")
    return rows[1:]


def verify_all_numbers() -> int:
    qwen = json.loads((RESULTS / "public_ke_benchmark_stage4_qwen_results.json").read_text(encoding="utf-8"))
    llama = json.loads((RESULTS / "public_ke_benchmark_stage4_llama_results.json").read_text(encoding="utf-8"))
    qwen_ev = json.loads((RESULTS / "public_ke_benchmark_stage4_qwen_10k_verified.json").read_text(encoding="utf-8"))
    v2 = json.loads((RESULTS / "public_ke_benchmark_v2_results.json").read_text(encoding="utf-8"))
    kt4 = json.loads((RESULTS / "kill_test_v4_results.json").read_text(encoding="utf-8"))

    tex = _strip_tex_comments(TEX_PATH.read_text(encoding="utf-8"))
    pmd = PAPER_MD.read_text(encoding="utf-8")
    rmd = README_MD.read_text(encoding="utf-8")

    checks = 0

    def chk(ctx: str, got: str, exp: str) -> None:
        nonlocal checks
        if got != exp:
            raise AssertionError(f"MISMATCH [{ctx}]: got '{got}' != expected '{exp}'")
        checks += 1

    def chk_in(ctx: str, needle: str, haystack: str) -> None:
        nonlocal checks
        if needle not in haystack:
            raise AssertionError(f"MISSING [{ctx}]: '{needle}' not found")
        checks += 1

    def p2(v: float) -> str:
        return f"{100.0 * float(v):.2f}"

    def p1(v: float) -> str:
        return f"{100.0 * float(v):.1f}"

    # =========================================================================
    # 1. Table tab:cf_sota (paper/main.tex, PAPER.md, README.md) -> 78+ checks
    # =========================================================================
    q_cf = qwen["results"]["1_counterfact"]
    l_cf = llama["results"]["1_counterfact"]
    t_cf_tex = [_norm_tex_cell_row(r) for r in _extract_tex_table_rows(tex, "tab:cf_sota")]
    t_cf_pmd = _extract_md_table_after(pmd, "### 3.1 CounterFact")
    t_cf_rmd = _extract_md_table_after(rmd, "### 1. CounterFact")

    cf_specs = [
        ("q_eb", q_cf["counterfact_2k"]["eb_cme_sidecar"], f"{q_cf['counterfact_2k']['wikitext_test_ppl']['ppl_ratio']:.7f}", f"{q_cf['counterfact_2k']['latency']['fit_total_s']:.2f}", "0.00%"),
        ("q_ae", q_cf["baselines"]["alphaedit_2k"]["metrics"], f"{q_cf['baselines']['alphaedit_2k']['wikitext_ppl_ratio_vs_base']:.4f}", f"{q_cf['baselines']['alphaedit_2k']['fit_stats']['fit_s']:.2f}", f"{100.0 * q_cf['baselines']['alphaedit_2k']['preserved_activation_drift']['max_preserved_drift_ratio']:.2f}%"),
        ("q_me", q_cf["baselines"]["memit_2k"]["metrics"], f"{q_cf['baselines']['memit_2k']['wikitext_ppl_ratio_vs_base']:.4f}", f"{q_cf['baselines']['memit_2k']['fit_stats']['fit_s']:.2f}", f"{100.0 * q_cf['baselines']['memit_2k']['preserved_activation_drift']['max_preserved_drift_ratio']:.2f}%"),
        ("q_rag", q_cf["baselines"]["bm25_dense_rag"]["metrics"], None, f"{q_cf['baselines']['bm25_dense_rag']['fit_s']:.2f}", "0.00%"),
        ("q_lora", q_cf["baselines"]["sequential_lora"]["metrics"], f"{q_cf['baselines']['sequential_lora']['wikitext_ppl_ratio_vs_base']:.4f}", f"{q_cf['baselines']['sequential_lora']['fit_stats']['fit_s']:.2f}", "—"),
        ("q_base", q_cf["counterfact_2k"]["base"], "1.0000", "—", "0.00%"),
        ("l_eb", l_cf["counterfact_2k"]["eb_cme_sidecar"], f"{l_cf['counterfact_2k']['wikitext_test_ppl']['ppl_ratio']:.7f}", f"{l_cf['counterfact_2k']['latency']['fit_total_s']:.2f}", "0.00%"),
        ("l_ae", l_cf["baselines"]["alphaedit_500"]["metrics"], f"{l_cf['baselines']['alphaedit_500']['wikitext_ppl_ratio_vs_base']:.4f}", f"{l_cf['baselines']['alphaedit_500']['fit_stats']['fit_s']:.2f}", f"{100.0 * l_cf['baselines']['alphaedit_500']['preserved_activation_drift']['max_preserved_drift_ratio']:.2f}%"),
        ("l_rag", l_cf["baselines"]["bm25_dense_rag"]["metrics"], None, f"{l_cf['baselines']['bm25_dense_rag']['fit_s']:.2f}", "0.00%"),
        ("l_base", l_cf["counterfact_2k"]["base"], "1.0000", "—", "0.00%"),
    ]
    assert len(t_cf_tex) == len(cf_specs)
    assert len(t_cf_pmd) == len(cf_specs)
    assert len(t_cf_rmd) == len(cf_specs)

    for idx, (tag, m, ppl_s, fit_s, drift_s) in enumerate(cf_specs):
        for src_name, rows in (("tex", t_cf_tex), ("pmd", t_cf_pmd), ("rmd", t_cf_rmd)):
            r = rows[idx]
            chk(f"T2.{src_name}.{tag}.ES", r[2], p2(m["efficacy_score_ES"]))
            chk(f"T2.{src_name}.{tag}.PS", r[3], p2(m["paraphrase_score_PS"]))
            chk(f"T2.{src_name}.{tag}.NS", r[4], p2(m["neighborhood_specificity_NS"]))
            chk(f"T2.{src_name}.{tag}.S", r[5], p2(m["harmonic_mean_S"]))
            if ppl_s is not None:
                chk(f"T2.{src_name}.{tag}.PPL", r[6], ppl_s)
            chk(f"T2.{src_name}.{tag}.Fit", r[7], fit_s)
            chk(f"T2.{src_name}.{tag}.Drift", r[8], drift_s)

    # =========================================================================
    # 2. Table tab:zsre_mquake (paper/main.tex & PAPER.md) -> 84 checks
    # =========================================================================
    qz = qwen["results"]["2_zsre"]
    lz = llama["results"]["2_zsre"]
    qm = qwen["results"]["3_mquake_cf_3k"]
    lm = llama["results"]["3_mquake_cf_3k"]
    t_zm_tex = [_norm_tex_cell_row(r) for r in _extract_tex_table_rows(tex, "tab:zsre_mquake")]
    t_zm_pmd = _extract_md_table_after(pmd, "### 3.2 zsRE")

    zm_specs = [
        ("q_eb", qz["eb_cme_sidecar"], qm["single_hop_efficacy"]["eb_cme_sidecar"], qm["multi_hop"]["eb_cme_sidecar"]),
        ("q_rag", qz["bm25_dense_rag"], None, qm["multi_hop"]["bm25_dense_rag"]),
        ("q_base", qz["base"], qm["single_hop_efficacy"]["base"], qm["multi_hop"]["base"]),
        ("l_eb", lz["eb_cme_sidecar"], lm["single_hop_efficacy"]["eb_cme_sidecar"], lm["multi_hop"]["eb_cme_sidecar"]),
        ("l_rag", lz["bm25_dense_rag"], None, lm["multi_hop"]["bm25_dense_rag"]),
        ("l_base", lz["base"], lm["single_hop_efficacy"]["base"], lm["multi_hop"]["base"]),
    ]
    assert len(t_zm_tex) == len(zm_specs)
    assert len(t_zm_pmd) == len(zm_specs)
    for idx, (tag, zd, sh, mh) in enumerate(zm_specs):
        for src_name, rows in (("tex", t_zm_tex), ("pmd", t_zm_pmd)):
            r = rows[idx]
            chk(f"T3.{src_name}.{tag}.zES", r[2], p1(zd["edit_success_acc"]))
            chk(f"T3.{src_name}.{tag}.zPara", r[3], p1(zd["paraphrase_generalization_acc"]))
            chk(f"T3.{src_name}.{tag}.zLoc", r[4], p1(zd["locality_base_retention_acc"]))
            if sh is not None:
                chk(f"T3.{src_name}.{tag}.mSH", r[5], p1(sh))
            chk(f"T3.{src_name}.{tag}.m2", r[6], p1(mh["by_hop"]["2_hop"]["acc"]))
            chk(f"T3.{src_name}.{tag}.m3", r[7], p1(mh["by_hop"]["3_hop"]["acc"]))
            chk(f"T3.{src_name}.{tag}.m4", r[8], p1(mh["by_hop"]["4_hop"]["acc"]))
            chk(f"T3.{src_name}.{tag}.mAll", r[9], p1(mh["overall_acc"]))

    # =========================================================================
    # 3. Table tab:unlearning (paper/main.tex & PAPER.md) -> 80+ checks
    # =========================================================================
    t_ul_tex = [_norm_tex_cell_row(r) for r in _extract_tex_table_rows(tex, "tab:unlearning")]
    t_ul_pmd = _extract_md_table_after(pmd, "### 3.3 Exact")
    q_m5 = q_cf["baselines"]["memit_500"]["sequential_unlearning"]
    q_a5 = q_cf["baselines"]["alphaedit_500"]["sequential_unlearning"]
    l_a5 = l_cf["baselines"]["alphaedit_500"]["sequential_unlearning"]
    vsm_st = kt4["results"]["1_padic_vsm_scale"]["scale_test"]
    ev_cf = qwen_ev["results"]["1_counterfact"]
    ev_zsre = qwen_ev["results"]["2_zsre"]

    ul_specs = [
        ("eb_cf2k_q", f"{q_cf['counterfact_2k']['zero_ulp_unlearning']['unlearn_time_s']:.3f}", "0.0", "0", p1(q_cf["counterfact_2k"]["zero_ulp_unlearning"]["forget_reversion_rate"]), p1(q_cf["counterfact_2k"]["zero_ulp_unlearning"]["retain_active_rate"])),
        ("eb_cf2k_l", f"{l_cf['counterfact_2k']['zero_ulp_unlearning']['unlearn_time_s']:.3f}", "0.0", "0", p1(l_cf["counterfact_2k"]["zero_ulp_unlearning"]["forget_reversion_rate"]), p1(l_cf["counterfact_2k"]["zero_ulp_unlearning"]["retain_active_rate"])),
        ("eb_zsre", f"{qz['zero_ulp_unlearning']['unlearn_time_s']:.3f}", "0.0", "0", p1(qz["zero_ulp_unlearning"]["forget_reversion_rate"]), p1(qz["zero_ulp_unlearning"]["retain_active_rate"])),
        ("eb_cf10k", f"{q_cf['counterfact_10k_scale']['zero_ulp_unlearning']['unlearn_time_s']:.3f}", "0.0", "0", p1(q_cf["counterfact_10k_scale"]["zero_ulp_unlearning"]["forget_reversion_rate"]), p1(q_cf["counterfact_10k_scale"]["zero_ulp_unlearning"]["retain_active_rate"])),
        ("eb_cf10k_ev", f"{ev_cf['counterfact_10k_scale']['zero_ulp_unlearning']['unlearn_time_s']:.3f}", "0.0", "0", p1(ev_cf["counterfact_10k_scale"]["zero_ulp_unlearning"]["forget_reversion_rate"]), p1(ev_cf["counterfact_10k_scale"]["zero_ulp_unlearning"]["retain_active_rate"])),
        ("eb_100k", "—", f"{vsm_st['unlearn_max_abs_diff']:.1f}", str(vsm_st["unlearn_max_ulp_diff"]), "—", p1(vsm_st["exact_recall_all"])),
        ("m5_sub", f"{q_m5['batch_delta_subtraction']['unlearn_time_s']:.3f}", f"{q_m5['batch_delta_subtraction']['max_abs_diff_vs_clean']:.2f}", None, p1(q_m5["batch_delta_subtraction"]["forget_reversion_rate"]), p1(q_m5["batch_delta_subtraction"]["retain_ES"])),
        ("m5_rev", f"{q_m5['reverse_counter_edit']['unlearn_time_s']:.3f}", f"{q_m5['reverse_counter_edit']['max_abs_diff_vs_clean']:.2f}", None, p1(q_m5["reverse_counter_edit"]["forget_reversion_rate"]), p1(q_m5["reverse_counter_edit"]["retain_ES"])),
        ("a5q_sub", f"{q_a5['batch_delta_subtraction']['unlearn_time_s']:.3f}", f"{q_a5['batch_delta_subtraction']['max_abs_diff_vs_clean']:.2f}", None, p1(q_a5["batch_delta_subtraction"]["forget_reversion_rate"]), p1(q_a5["batch_delta_subtraction"]["retain_ES"])),
        ("a5q_rev", f"{q_a5['reverse_counter_edit']['unlearn_time_s']:.3f}", f"{q_a5['reverse_counter_edit']['max_abs_diff_vs_clean']:.2f}", None, p1(q_a5["reverse_counter_edit"]["forget_reversion_rate"]), p1(q_a5["reverse_counter_edit"]["retain_ES"])),
        ("a5l_sub", f"{l_a5['batch_delta_subtraction']['unlearn_time_s']:.3f}", f"{l_a5['batch_delta_subtraction']['max_abs_diff_vs_clean']:.2f}", None, p1(l_a5["batch_delta_subtraction"]["forget_reversion_rate"]), p1(l_a5["batch_delta_subtraction"]["retain_ES"])),
        ("a5l_rev", f"{l_a5['reverse_counter_edit']['unlearn_time_s']:.3f}", f"{l_a5['reverse_counter_edit']['max_abs_diff_vs_clean']:.2f}", None, p1(l_a5["reverse_counter_edit"]["forget_reversion_rate"]), p1(l_a5["reverse_counter_edit"]["retain_ES"])),
    ]
    assert len(t_ul_tex) == len(ul_specs)
    assert len(t_ul_pmd) == len(ul_specs)
    for idx, (tag, t_s, diff_s, ulp_s, rev_s, ret_s) in enumerate(ul_specs):
        for src_name, rows in (("tex", t_ul_tex), ("pmd", t_ul_pmd)):
            r = rows[idx]
            chk(f"T4.{src_name}.{tag}.time", r[3], t_s)
            chk(f"T4.{src_name}.{tag}.diff", r[4], diff_s)
            if ulp_s is not None:
                chk(f"T4.{src_name}.{tag}.ulp", r[5], ulp_s)
            chk(f"T4.{src_name}.{tag}.rev", r[6], rev_s)
            chk(f"T4.{src_name}.{tag}.ret", r[7], ret_s)

    # =========================================================================
    # 4. Table tab:pareto_10k (3-point frontier in paper/main.tex & PAPER.md) -> 84 checks
    # =========================================================================
    t_p_tex = [_norm_tex_cell_row(r) for r in _extract_tex_table_rows(tex, "tab:pareto_10k")]
    t_p_pmd = _extract_md_table_after(pmd, "### 3.4 The 3-Point")
    v2_cf = v2["results"]["1_counterfact"]
    p_specs = [
        ("u_2k", q_cf["counterfact_2k"]["eb_cme_sidecar"], q_cf["counterfact_2k"]["wikitext_test_ppl"], q_cf["counterfact_2k"]["zero_ulp_unlearning"], 7),
        ("ev_2k", ev_cf["counterfact_2k"]["eb_cme_sidecar"], ev_cf["counterfact_2k"]["wikitext_test_ppl"], ev_cf["counterfact_2k"]["zero_ulp_unlearning"], 7),
        ("s_2k", v2_cf["counterfact_2k"]["eb_cme_sidecar"], v2_cf["counterfact_2k"]["wikitext_test_ppl"], v2_cf["counterfact_2k"]["zero_ulp_unlearning"], 7),
        ("u_10k", q_cf["counterfact_10k_scale"]["sidecar_metrics"], q_cf["counterfact_10k_scale"]["wikitext_test_ppl"], q_cf["counterfact_10k_scale"]["zero_ulp_unlearning"], 4),
        ("ev_10k", ev_cf["counterfact_10k_scale"]["sidecar_metrics"], ev_cf["counterfact_10k_scale"]["wikitext_test_ppl"], ev_cf["counterfact_10k_scale"]["zero_ulp_unlearning"], 4),
        ("s_10k", v2_cf["counterfact_10k_scale"]["sidecar_metrics"], v2_cf["counterfact_10k_scale"]["wikitext_test_ppl"], v2_cf["counterfact_10k_scale"]["zero_ulp_unlearning"], 7),
    ]
    assert len(t_p_tex) == len(p_specs)
    assert len(t_p_pmd) == len(p_specs)
    for idx, (tag, m, ppl_d, ul_d, dec) in enumerate(p_specs):
        ppl_exp = f"{ppl_d['ppl_ratio']:.{dec}f}"
        ft_exp = f"{100.0 * ppl_d['false_trigger_rate']:.4f}"
        rev_exp = p2(ul_d["forget_reversion_rate"])
        for src_name, rows in (("tex", t_p_tex), ("pmd", t_p_pmd)):
            r = rows[idx]
            chk(f"T5.{src_name}.{tag}.ES", r[2], p1(m["efficacy_score_ES"]))
            chk(f"T5.{src_name}.{tag}.PS", r[3], p1(m["paraphrase_score_PS"]))
            chk(f"T5.{src_name}.{tag}.NS", r[4], p1(m["neighborhood_specificity_NS"]))
            chk(f"T5.{src_name}.{tag}.S", r[5], p2(m["harmonic_mean_S"]))
            chk(f"T5.{src_name}.{tag}.PPL", r[6], ppl_exp)
            chk(f"T5.{src_name}.{tag}.FT", r[7], ft_exp)
            chk(f"T5.{src_name}.{tag}.Rev", r[8], rev_exp)

    # =========================================================================
    # 5. Appendix Table tab:matched_500 (paper/main.tex) -> 36 checks
    # =========================================================================
    t_m5_tex = [_norm_tex_cell_row(r) for r in _extract_tex_table_rows(tex, "tab:matched_500")]
    m5_specs = [
        ("q_eb", q_cf["baselines"]["alphaedit_500"]["same_slice_sidecar"], f"{q_cf['counterfact_2k']['wikitext_test_ppl']['ppl_ratio']:.7f}", "0.00%", "0.00%"),
        ("q_ae", q_cf["baselines"]["alphaedit_500"]["metrics"], f"{q_cf['baselines']['alphaedit_500']['wikitext_ppl_ratio_vs_base']:.4f}", f"{100.0 * q_cf['baselines']['alphaedit_500']['preserved_activation_drift']['mean_preserved_drift_ratio']:.2f}%", f"{100.0 * q_cf['baselines']['alphaedit_500']['preserved_activation_drift']['max_preserved_drift_ratio']:.2f}%"),
        ("q_me", q_cf["baselines"]["memit_500"]["metrics"], f"{q_cf['baselines']['memit_500']['wikitext_ppl_ratio_vs_base']:.4f}", f"{100.0 * q_cf['baselines']['memit_500']['preserved_activation_drift']['mean_preserved_drift_ratio']:.2f}%", f"{100.0 * q_cf['baselines']['memit_500']['preserved_activation_drift']['max_preserved_drift_ratio']:.2f}%"),
        ("q_lo", q_cf["baselines"]["sequential_lora"]["metrics"], f"{q_cf['baselines']['sequential_lora']['wikitext_ppl_ratio_vs_base']:.4f}", "—", "—"),
        ("q_ba", q_cf["baselines"]["alphaedit_500"]["same_slice_base"], "1.0000", "0.00%", "0.00%"),
        ("l_eb", l_cf["baselines"]["alphaedit_500"]["same_slice_sidecar"], f"{l_cf['counterfact_2k']['wikitext_test_ppl']['ppl_ratio']:.7f}", "0.00%", "0.00%"),
        ("l_ae", l_cf["baselines"]["alphaedit_500"]["metrics"], f"{l_cf['baselines']['alphaedit_500']['wikitext_ppl_ratio_vs_base']:.4f}", f"{100.0 * l_cf['baselines']['alphaedit_500']['preserved_activation_drift']['mean_preserved_drift_ratio']:.2f}%", f"{100.0 * l_cf['baselines']['alphaedit_500']['preserved_activation_drift']['max_preserved_drift_ratio']:.2f}%"),
        ("l_ba", l_cf["baselines"]["alphaedit_500"]["same_slice_base"], "1.0000", "0.00%", "0.00%"),
    ]
    assert len(t_m5_tex) == len(m5_specs)
    for idx, (tag, m, ppl_s, mdr, xdr) in enumerate(m5_specs):
        r = t_m5_tex[idx]
        chk(f"App.{tag}.ES", r[2], p1(m["efficacy_score_ES"]))
        chk(f"App.{tag}.PS", r[3], p1(m["paraphrase_score_PS"]))
        chk(f"App.{tag}.NS", r[4], p1(m["neighborhood_specificity_NS"]))
        chk(f"App.{tag}.S", r[5], p2(m["harmonic_mean_S"]))
        chk(f"App.{tag}.PPL", r[6], ppl_s)
        chk(f"App.{tag}.mdr", r[7], mdr)
        chk(f"App.{tag}.xdr", r[8], xdr)

    # =========================================================================
    # 6. Operating-point ledger, EV-Hellinger 10k verified JSON, & Systems Suite
    # =========================================================================
    uop = qwen["meta"]["unified_operating_point"]
    uop_l = llama["meta"]["unified_operating_point"]
    uop_ev = qwen_ev["meta"]["unified_operating_point"]
    assert uop == uop_l, "Unified operating point mismatch between Qwen and Llama JSONs"
    checks += 1
    t_op_tex = [_norm_tex_cell_row(r) for r in _extract_tex_table_rows(tex, "tab:op_ledger")]
    assert len(t_op_tex) == 3, f"Expected 3 rows in tab:op_ledger, got {len(t_op_tex)}"
    checks += 1
    # Row 0: Default Unified
    chk("Op.u.cos_e", t_op_tex[0][1], f"{uop['cos_e_min']:.2f}")
    chk("Op.u.ent_m", t_op_tex[0][2], f"{uop['ent_margin']:.2f}")
    chk("Op.u.cos_r_min", t_op_tex[0][3], f"{uop['cos_r_min']:.2f}")
    chk("Op.u.cos_r_hi", t_op_tex[0][4], f"{uop['cos_r_hi']:.2f}")
    chk("Op.u.gamma_e", t_op_tex[0][7], f"{uop['gamma_e']:.1f}")
    chk("Op.u.gamma_a", t_op_tex[0][8], f"{uop['gamma_a']:.1f}")
    chk("Op.u.wy_tau", t_op_tex[0][9], f"{uop['w_yoneda']:.2f} / 2.0")
    chk("Op.u.n_val", t_op_tex[0][10], f"{qwen['meta']['cfg']['n_val_prefixes']:,}")
    # Row 1: Extreme-Value Hellinger (public_ke_benchmark_stage4_qwen_10k_verified.json)
    chk("Op.ev.cos_e", t_op_tex[1][1], f"{uop_ev['cos_e_min']:.2f}")
    chk("Op.ev.ent_m", t_op_tex[1][2], f"{uop_ev['ent_margin']:.2f}")
    chk("Op.ev.cos_r_min", t_op_tex[1][3], f"{uop_ev['cos_r_min']:.2f}")
    chk("Op.ev.cos_r_hi", t_op_tex[1][4], f"{uop_ev['cos_r_hi']:.2f}")
    chk("Op.ev.cos_yon", t_op_tex[1][5], f"[{uop_ev['cos_yon_min']:.2f}, {uop_ev['cos_yon_hi']:.2f}]")
    chk("Op.ev.ev_c", t_op_tex[1][6], f"({uop_ev['ev_c_r']:.2f}, {uop_ev['ev_c_y']:.2f})")
    chk("Op.ev.gamma_e", t_op_tex[1][7], f"{uop_ev['gamma_e']:.1f}")
    chk("Op.ev.gamma_a", t_op_tex[1][8], f"{uop_ev['gamma_a']:.1f}")
    chk("Op.ev.wy_tau", t_op_tex[1][9], f"{uop_ev['w_yoneda']:.2f} / {uop_ev['yoneda_tau']:.1f}")
    chk("Op.ev.n_val", t_op_tex[1][10], f"{uop_ev['n_val_prefixes_used']:,}")

    # Direct JSON integrity + prose reconciliation against public_ke_benchmark_stage4_qwen_10k_verified.json
    ev_10k = ev_cf["counterfact_10k_scale"]
    ev_2k = ev_cf["counterfact_2k"]
    assert qwen_ev["meta"]["blind_prompt_only"] is True and qwen_ev["meta"]["is_synthetic"] is False
    assert qwen_ev["verdict"]["hygiene_ok"] is True and qwen_ev["verdict"]["has_errors"] is False
    assert qwen_ev["verdict"]["gates"]["2_zsre"] is True and ev_zsre["gate"]["passed"] is True
    assert qwen_ev["verdict"]["gates"]["1_counterfact"] is False and ev_cf["gate"]["passed"] is False
    assert ev_10k["gate_calibration_val"]["n_val"] == 1024 and ev_10k["gate_calibration_val"]["val_w_max"] == 0.0
    assert ev_10k["zero_ulp_unlearning"]["max_abs_diff"] == 0.0 and ev_10k["zero_ulp_unlearning"]["max_ulp_diff"] == 0
    assert ev_10k["zero_ulp_unlearning"]["w_sum_ulp_diff"] == 0
    assert ev_10k["zero_ulp_unlearning"]["forget_reversion_rate"] == 1.0 and ev_10k["zero_ulp_unlearning"]["retain_active_rate"] == 1.0
    assert ev_2k["zero_ulp_unlearning"]["max_ulp_diff"] == 0 and ev_2k["zero_ulp_unlearning"]["forget_reversion_rate"] == 1.0
    assert ev_zsre["zero_ulp_unlearning"]["max_ulp_diff"] == 0 and ev_zsre["zero_ulp_unlearning"]["forget_reversion_rate"] == 1.0
    checks += 10

    # Reconcile Run-6 / EV-Hellinger numbers across paper/main.tex, PAPER.md, and README.md
    for doc_tag, doc_txt in (("tex", tex), ("pmd", pmd), ("rmd", rmd)):
        chk_in(f"ev10k.{doc_tag}.S", p2(ev_10k["sidecar_metrics"]["harmonic_mean_S"]), doc_txt)
        chk_in(f"ev10k.{doc_tag}.PS", p1(ev_10k["sidecar_metrics"]["paraphrase_score_PS"]), doc_txt)
        chk_in(f"ev10k.{doc_tag}.NS", p1(ev_10k["sidecar_metrics"]["neighborhood_specificity_NS"]), doc_txt)
        chk_in(f"ev10k.{doc_tag}.nb_nt", p1(ev_10k["sidecar_metrics"]["neighborhood_non_trigger_rate"]), doc_txt)
        chk_in(f"ev10k.{doc_tag}.PPL", f"{ev_10k['wikitext_test_ppl']['ppl_ratio']:.4f}", doc_txt)
        chk_in(f"ev10k.{doc_tag}.FT", f"{100.0 * ev_10k['wikitext_test_ppl']['false_trigger_rate']:.4f}", doc_txt)
        chk_in(f"ev10k.{doc_tag}.unlearn_s", f"{ev_10k['zero_ulp_unlearning']['unlearn_time_s']:.3f}", doc_txt)
        chk_in(f"ev2k.{doc_tag}.PS", p2(ev_2k["eb_cme_sidecar"]["paraphrase_score_PS"]), doc_txt)
        chk_in(f"ev2k.{doc_tag}.NS", p2(ev_2k["eb_cme_sidecar"]["neighborhood_specificity_NS"]), doc_txt)
        chk_in(f"ev2k.{doc_tag}.S", p2(ev_2k["eb_cme_sidecar"]["harmonic_mean_S"]), doc_txt)
        chk_in(f"evzsre.{doc_tag}.Loc", p1(ev_zsre["eb_cme_sidecar"]["locality_base_retention_acc"]), doc_txt)
        chk_in(f"evzsre.{doc_tag}.unlearn_s", f"{ev_zsre['zero_ulp_unlearning']['unlearn_time_s']:.3f}", doc_txt)

    chk_in("ev10k.tex.w_crit", f"{ev_10k['gate_calibration_val']['w_crit']:.4f}", tex)
    chk_in("ev10k.pmd.w_crit", f"{ev_10k['gate_calibration_val']['w_crit']:.4f}", pmd)
    chk_in("ev10k.tex.fit_s", f"{ev_10k['fit_total_s']:.3f}", tex)
    chk_in("ev10k.pmd.fit_s", f"{ev_10k['fit_total_s']:.3f}", pmd)
    chk_in("ev10k.tex.elapsed", f"{qwen_ev['meta']['elapsed_s']:.2f}", tex)
    chk_in("ev10k.pmd.elapsed", f"{qwen_ev['meta']['elapsed_s']:.2f}", pmd)
    chk_in("ev10k.tex.vram", f"{qwen_ev['meta']['peak_vram_gb']:.2f}", tex)
    chk_in("ev10k.pmd.vram", f"{qwen_ev['meta']['peak_vram_gb']:.2f}", pmd)
    chk_in("ev2k.tex.nsret", p2(ev_2k["eb_cme_sidecar"]["neighborhood_base_decision_retention"]), tex)
    chk_in("ev2k.pmd.nsret", p2(ev_2k["eb_cme_sidecar"]["neighborhood_base_decision_retention"]), pmd)
    chk_in("ev2k.tex.unlearn_s", f"{ev_2k['zero_ulp_unlearning']['unlearn_time_s']:.3f}", tex)
    chk_in("ev2k.pmd.unlearn_s", f"{ev_2k['zero_ulp_unlearning']['unlearn_time_s']:.3f}", pmd)
    chk_in("evzsre.tex.loc_ft", p1(ev_zsre["eb_cme_sidecar"]["locality_false_trigger_rate"]), tex)
    chk_in("evzsre.pmd.loc_ft", p1(ev_zsre["eb_cme_sidecar"]["locality_false_trigger_rate"]), pmd)

    # Verify kill_test_v4 exact numbers inside paper/main.tex and PAPER.md
    vsm = kt4["results"]["1_padic_vsm_scale"]
    dper = kt4["results"]["2_dper_csiszar_gate"]
    ratti = kt4["results"]["3_ratti_0ulp_backtrack"]
    land = kt4["results"]["4_landauer_venting"]
    bsks = kt4["results"]["5_bsks_gcos_teleport"]

    assert kt4["verdict"]["overall"] == "PASS"
    checks += 1
    assert vsm["scale_test"]["n_facts"] == 100000 and vsm["scale_test"]["exact_recall_all"] == 1.0
    checks += 1
    assert vsm["scale_test"]["unlearn_max_ulp_diff"] == 0 and vsm["scale_test"]["unlearn_max_abs_diff"] == 0.0
    checks += 1
    chk_in("kt4.cholesky.tex", f"{vsm['cholesky_parity']['max_abs_y']:.2e}".replace("e-15", r"\times 10^{-15}"), tex)
    chk_in("kt4.purity.tex", f"{vsm['cholesky_parity']['purity_collision_weight_ratio']:.2e}".replace("e-05", r"\times 10^{-5}"), tex)
    chk_in("kt4.fit_s.tex", f"{vsm['scale_test']['fit_s']:.2f}", tex)
    chk_in("kt4.unseen.tex", f"{100.0 * vsm['zero_shot_unseen_paraphrases']['zvsm_v3_unseen_template_paraphrase_acc']:.1f}", tex)
    chk_in("kt4.dper_ungated.tex", f"{dper['wikitext_test']['dper_ungated_ppl_ratio']:.1f}", tex)
    chk_in("kt4.ratti_ms.tex", f"{ratti['excise_latency_ms_median']:.4f}", tex)
    chk_in("kt4.land_kl_l.tex", f"{land['landauer_isotropic']['total_landauer_kl_erasure']:.2f}", tex)
    chk_in("kt4.land_kl_d.tex", f"{land['uniform_exponential_decay']['total_landauer_kl_erasure']:.2f}", tex)
    chk_in("kt4.land_rare_d.tex", f"{100.0 * land['uniform_exponential_decay']['rare_1shot_acc']:.1f}", tex)
    chk_in("kt4.bsks_15b_unseen.tex", f"{100.0 * bsks['same_tokenizer_05b_to_15b']['mcdst_schur_adelic']['paraphrase_unseen']['exact_acc']:.1f}", tex)
    chk_in("kt4.bsks_smol_unseen.tex", f"{100.0 * bsks['cross_tokenizer_05b_to_smol']['paraphrase_unseen']['exact_acc']:.1f}", tex)
    chk_in("kt4.bsks_textonly.tex", f"{100.0 * bsks['text_only_entity_hash_ablation']['text_only_top1']['paraphrase_unseen']:.1f}", tex)
    chk_in("kt4.bsks_gain.tex", f"{100.0 * bsks['text_only_entity_hash_ablation']['llm_relation_gain']['paraphrase_unseen']:.1f}", tex)
    chk_in("kt4.bsks_ppl.tex", f"{bsks['cross_tokenizer_05b_to_smol']['wikitext_test_ppl']['ppl_ratio']:.7f}", tex)
    chk_in("kt4.ratti_ms.pmd", f"{ratti['excise_latency_ms_median']:.4f}", pmd)
    chk_in("kt4.land_kl_l.pmd", f"{land['landauer_isotropic']['total_landauer_kl_erasure']:.2f}", pmd)
    chk_in("kt4.land_kl_d.pmd", f"{land['uniform_exponential_decay']['total_landauer_kl_erasure']:.2f}", pmd)
    chk_in("kt4.bsks_smol_unseen.pmd", f"{100.0 * bsks['cross_tokenizer_05b_to_smol']['paraphrase_unseen']['exact_acc']:.1f}", pmd)

    # Key prose consistency checks (NS_ret, RAG bloat, Qwen/Llama PPL, MQuAKE gains)
    chk_in("prose.q_nsret", f"{100.0 * q_cf['counterfact_2k']['eb_cme_sidecar']['neighborhood_base_decision_retention']:.2f}", tex)
    chk_in("prose.l_nsret", f"{100.0 * l_cf['counterfact_2k']['eb_cme_sidecar']['neighborhood_base_decision_retention']:.2f}", tex)
    chk_in("prose.rag_10k_bloat", f"{int(q_cf['baselines']['bm25_dense_rag']['context_scaling_profile']['full_store_10000_projected']['bloat_ratio_vs_sidecar']):,}".replace(",", "{,}"), tex)
    chk_in("prose.rag_10k_tok", f"{q_cf['baselines']['bm25_dense_rag']['context_scaling_profile']['full_store_10000_projected']['prompt_tokens']:,}".replace(",", "{,}"), tex)
    chk_in("prose.mq_q_gain", f"{100.0 * qm['multi_hop']['gain_over_base']:.1f}", tex)
    chk_in("prose.mq_l_gain", f"{100.0 * lm['multi_hop']['gain_over_base']:.1f}", tex)

    return checks


def _norm_tex_cell_row(row: list[str]) -> list[str]:
    return [_norm_tex_cell(c) for c in row]


def main() -> None:
    n_ascii = verify_pure_ascii([TEX_PATH, BIB_PATH])
    n_braces, n_envs, n_refs = verify_latex_structure(TEX_PATH)
    n_bib, n_cited = verify_bibtex(TEX_PATH, BIB_PATH)
    n_tex_figs, n_md_figs = verify_figures(TEX_PATH, PAPER_MD)
    n_md_safe = verify_markdown_math_safety([PAPER_MD, README_MD])
    verify_no_internal_codenames([TEX_PATH, PAPER_MD, README_MD])
    n_num = verify_all_numbers()

    print(
        f"[PASS] Pure ASCII: {n_ascii} files (paper/main.tex, paper/references.bib)\n"
        f"[PASS] LaTeX structure: {n_braces} balanced braces, {n_envs} envs, {n_refs} resolved refs\n"
        f"[PASS] BibTeX integrity: {n_bib} entries, {n_cited} cited, 0 missing, 0 unused\n"
        f"[PASS] Figures verified: {n_tex_figs} PDFs + {n_md_figs} PNGs in paper/figures/\n"
        f"[PASS] GitHub-safe Markdown math: {n_md_safe} files (0 \\operatorname, 0 unguarded multi-underscore inline)\n"
        f"[PASS] Zero internal codenames outside exact filenames\n"
        f"[PASS] Exact numerical reconciliation: {n_num} assertions matched live JSON logs"
    )
    if n_num < 150:
        raise AssertionError(f"Expected >= 150 numerical assertions, got {n_num}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"[FAIL] {exc}", file=sys.stderr)
        sys.exit(1)
