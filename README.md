# eb-cme-sidecar

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25834655.svg)](https://doi.org/10.5281/zenodo.25834655) [![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

Zero-ULP algebraic continual memory sidecars for frozen Large Language Models: blind active-clause entity/relation factorization (`ClauseFocusedEntityFiber`, `YonedaFisherQuotient`), 60-bit `int64` purity-gated ultrametric Gaussian-process forests (`AdelicVSMForest`), adaptive entity-modulated relation gating (`PublicKESidecar`), zero-lookahead Martingale Cylinder Doob–Schrödinger Transport (**MC-DST**), `DPER-0ULP` epistemic gating, `RATTI-0ULP` backtracking, cortical-prior Landauer capacity venting, and cross-tokenizer `BSKS` knowledge teleportation.

> **Why a read-only algebraic memory sidecar?** Parameter-modifying editors (LoRA, MEMIT, AlphaEdit) accumulate preserved-activation drift across sequential edits and cannot perform bit-exact deletion because nonlinear weight solves do not commute (`12.4`–`22.4` max logit distortion, `~10^16 ULP` on unlearning). In-context RAG inflates prompts by `9.0x` at $k=5$ (`11,725x` projected at `10k`) and collapses zsRE locality retention to `11.5%`–`13.5%`. `eb-cme-sidecar` keeps base LLM weights strictly frozen, accepts **only raw prompts at test time** (zero subject, relation, or hop oracles), beats AlphaEdit, MEMIT, LoRA, and RAG on both `Qwen2.5-7B-Instruct` (`S = 93.14%`) and `Meta-Llama-3.1-8B-Instruct` (`S = 94.11%`) with zero retuning, scales to `100,000` facts, and executes verifiable **`0-ULP` unlearning** in `< 80 ms`.

See the [Zenodo Preprint (v1.0.0)](https://doi.org/10.5281/zenodo.25834655) (Concept DOI: [`10.5281/zenodo.25834654`](https://doi.org/10.5281/zenodo.25834654)), [`PAPER.md`](PAPER.md) (readable Markdown mirror), and [`paper/main.tex`](paper/main.tex) (full LaTeX preprint with proofs and vector figures) for the complete mathematical derivation, baselines, and honest trade-off analysis.

---

## Scope, Guarantees, and Honest Caveats

* **Strictly read-only & 100% blind prompt-only:** Base LLM parameters $\Theta_0$ are never mutated (`0.00%` weight drift). At test time, `PublicKESidecar` and `MultiHopSidecarReasoner` accept *only* raw natural-language prompt strings—never ground-truth subjects, relation IDs, or oracle hop decompositions—and all public calibrators (byte-IDF, 3-mid-layer PCA, 1-pass `YonedaFisherQuotient`, and conformal gate $`w_{\mathrm{crit}}`$) are fitted exclusively on WikiText-2 train/validation splits.
* **Verifiable `0-ULP` Abelian unlearning:** Quantized `int64` leaf triples $`(n_v, S_{\mathbb{Z}}, E_{\mathbb{Z}})`$, batch-invariant integer hashing ($< 2^{46} \ll 2^{53}$ in FP64), and deterministic child-digit reduction deliver literal `0.0` max logit diff (`0 ULP`) in `0.065`–`0.077 s` across `1k`, `2k`, `10k`, and `100k` facts—versus `12.42`–`22.43` max logit distortion (`1.65e+16`–`6.36e+16 ULP`) for MEMIT and AlphaEdit.
* **Verified 3-point 10k fluency–recall Pareto frontier:** At `2,000` CounterFact edits, the default unified adaptive point achieves `S = 93.14%` (Qwen) / `94.11%` (Llama) at `1.0000003x` / `1.0000004x` WikiText-2 PPL (`0.0%` false triggers). At `10,000` edits on Qwen2.5-7B, three verified operating points trace the exact fluency–recall frontier: (1) **Default Unified** (`S = 91.65%`, `ES = 99.9%`, `PS = 95.0%`, `PPL = 1.0337x`, `2/320 = 0.6250%` FT, `96.88%` forget reversion); (2) **Extreme-Value Hellinger** ($\tau=1.0$, dual-channel Yoneda, deterministic $`N_{\mathrm{active}}`$ extreme-value safeguard, `1,024`-prefix val calibration with `0/1,024` val FT: `S = 89.89%`, `ES = 99.9%`, `PS = 89.4%`, `NS = 82.1%`, `nb_nt = 90.6%`, `PPL = 1.0167x` at `1/320 = 0.3125%` FT, and `100.0%` `0-ULP` forget reversion in `0.077 s`; also `S = 92.12%` at 2k and `99.8%` zsRE locality retention); and (3) **Ultra-Strict Static** (`S = 80.68%`, `PS = 67.3%`, `PPL = 1.0000003x`, `0.0000%` FT, `100.0%` forget reversion).
* **MQuAKE multi-hop ceiling:** Despite `100.0%` single-hop efficacy across all `639` edits on both 7B/8B families, zero-oracle multi-hop exact match reaches `46.6%` (Qwen2.5-7B) and `41.6%` (Llama-3.1-8B, `0.4 pp` shy of the `42.0%` Qwen gate under zero retuning)—bounded by the frozen base LLM's own subquestion decomposition and unedited parametric hop accuracy.
* **Programmatic number provenance:** Every manuscript table is reconciled programmatically against NVIDIA L4 JSON logs [`results/public_ke_benchmark_stage4_qwen_results.json`](results/public_ke_benchmark_stage4_qwen_results.json), [`results/public_ke_benchmark_stage4_llama_results.json`](results/public_ke_benchmark_stage4_llama_results.json), [`results/public_ke_benchmark_stage4_qwen_10k_verified.json`](results/public_ke_benchmark_stage4_qwen_10k_verified.json), [`results/public_ke_benchmark_v2_results.json`](results/public_ke_benchmark_v2_results.json), and [`results/kill_test_v4_results.json`](results/kill_test_v4_results.json) via [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py).

---

## Architecture Pipeline

```text
Raw Natural-Language Prompt x (100% Blind Prompt-Only; Zero Subject/Relation/Hop Oracles)
   │
   ▼
[Step 1] Blind Active-Clause Entity & Relation Factorization (eb_cme_sidecar/public_ke_adapter.py, padic_vsm.py)
   ├─ ClauseFocusedEntityFiber: recency clause focusing + proper-span / WikiText-IDF + LLM surprisal -> e(x)
   └─ Entity-amputated 3-mid-layer PCA + 1-pass symmetric K=512 YonedaFisherQuotient -> r(x)
   │
   ▼
[Step 2] 60-Bit 0-ULP int64 Purity-Gated Ultrametric Forest (eb_cme_sidecar/padic_vsm.py)
   ├─ Entity-MSB (20b) | Relation-Mid (16b) | Toroidal-Solenoid Fine (24b), exact integer dots < 2^46
   └─ Exact int64 leaves (n_v, S_Z, E_Z) + Cauchy-Schwarz purity ridge (20,000x collision suppression)
   │
   ▼
[Step 3] Adaptive Entity-Modulated Relation Gate & Val-Only Conformal Specificity (public_ke_adapter.py)
   ├─ Coarsest-bounded Entity-MSB backoff (<= 64 leaves) with cos_{r,eff} in [0.16, 0.34]
   └─ Verified false-collision zeroing + WikiText-2 val-only conformal threshold w_crit
   │
   ▼
[Step 4] Zero-Lookahead Martingale Cylinder Transport MC-DST (eb_cme_sidecar/bsks.py)
   └─ Tokenizer-free byte targets -> canonical host BPE trajectories -> F_t-adapted O(K) log-prob coboundary
   │
   ▼
[Step 5] Companion Algebraic Primitives (eb_cme_sidecar/dper.py, ratti.py, bsks.py)
   ├─ DPERSidecar (1-sparse Csiszar log-odds + Dual-Resolvent I_M) & Cortical-Prior Landauer Venting
   ├─ RATTI0ULPMemory (0.068 ms 0-ULP CoT premise excision)
   └─ BSKSKnowledgeCartridge (cross-tokenizer Qwen2.5-0.5B -> SmolLM2-1.7B teleportation)
```

---

## Installation

Requires Python `>= 3.10`, NumPy, and PyTorch `>= 2.1`. Optional extras install Hugging Face Transformers (`[hf]`), Matplotlib (`[plots]`), and pytest (`[dev]`).

```bash
git clone https://github.com/Tuafo/eb-cme-sidecar.git
cd eb-cme-sidecar
pip install -e .
```

Run the CPU-only smoke tests (zero Hugging Face downloads) and programmatic paper verifier:

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -m pytest -q
python scripts/verify_paper_numbers.py
```

---

## Quickstart

### 1. Blind Prompt-Only Knowledge Editing & `0-ULP` Unlearning (`PublicKESidecar`)

```python
from eb_cme_sidecar import Backend, PublicKESidecar, ulp_distance_fp64

# Works seamlessly with any HF causal LM (Qwen2.5, Llama-3.1, Mistral) or CPU dummy backend
be = Backend.dummy(d=64, vocab=256, device="cpu")
sidecar = PublicKESidecar(be, r_ent=64, d_mid=20, d_sig=32, n_trees=4)

# Calibrate strictly on public text (zero private edits)
public_texts = ["Paris is the capital of France.", "Tokyo is a major city in Japan."]
sidecar.fit_public_calibrators(public_texts, public_texts)

# Insert edits & calibrate specificity gate on public validation prefixes
prompts = ["The mother tongue of Danielle Darrieux is", "The capital of Wonderland is"]
targets = ["English", "Narnia"]
clean = sidecar.clone_calibrators_empty()
clean.adapt([prompts[1]], [targets[1]])
clean.calibrate_gate(public_texts)
sidecar.adapt(prompts, targets)
sidecar.calibrate_gate(public_texts)

# 100% blind prompt-only multi-token generation with MC-DST
out = sidecar.generate_greedy_batched([prompts[0]])
print(out["texts"], out["triggered"])

# Exact 0-ULP subtractive unlearning (bit-identical to a clean store that never saw prompt 0)
sidecar.unlearn([prompts[0]], [targets[0]])
f_q = sidecar.extract_features(prompts)
lp_unlearned, _, _ = sidecar.step0_logprobs_from_features(f_q["last_h"], f_q["E"], f_q["R"], exact_fp64=True)
lp_clean, _, _ = clean.step0_logprobs_from_features(f_q["last_h"], f_q["E"], f_q["R"], exact_fp64=True)
assert ulp_distance_fp64(lp_unlearned, lp_clean) == 0
```

### 2. Zero-Lookahead Multi-Token **MC-DST** (`mc_dst_step_logprobs`)

```python
import torch
from eb_cme_sidecar import mc_dst_step_logprobs

base_logits = torch.randn(1000)
taus = [(42, 137), (42,)]  # prefix-nested multi-token trajectories
lp = mc_dst_step_logprobs(base_logits, prefix_tids=(), ell_hist=[0.0], taus=taus, pi_probs=[0.8, 0.2], alpha=0.995)
assert abs(float(lp.exp().sum().item()) - 1.0) < 1e-13
```

---

## Verified Benchmark Summary

All tables below are programmatically audited against committed GPU JSON logs in [`results/`](results/) by [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py).

### 1. CounterFact (2,000 Edits) Across `Qwen2.5-7B-Instruct` & `Meta-Llama-3.1-8B-Instruct`

Sources: [`results/public_ke_benchmark_stage4_qwen_results.json`](results/public_ke_benchmark_stage4_qwen_results.json), [`results/public_ke_benchmark_stage4_llama_results.json`](results/public_ke_benchmark_stage4_llama_results.json).

| Model Family | Method ($N$ Edits) | ES (%) | PS (%) | NS (%) | Score $S$ (%) | PPL Ratio | Fit (s) | Max Drift | 0-ULP? |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen2.5-7B` | **EB-CME Sidecar (2,000)** | **100.00** | **95.00** | **85.60** | **93.14** | **1.0000003** | **0.35** | **0.00%** | **Yes** |
| `Qwen2.5-7B` | AlphaEdit (2,000) | 99.80 | 87.00 | 79.25 | 87.89 | 1.0144 | 268.04 | 20.15% | No |
| `Qwen2.5-7B` | MEMIT (2,000) | 98.90 | 87.95 | 73.35 | 85.43 | 1.0457 | 287.78 | 12.23% | No |
| `Qwen2.5-7B` | BM25+Dense RAG (2,000; $n=200$) | 98.50 | 87.00 | 80.00 | 87.86 | — (9.0x tok) | 0.01 | 0.00% | N/A |
| `Qwen2.5-7B` | Sequential LoRA (500) | 49.60 | 45.00 | 52.80 | 48.92 | 7.8656 | 25.73 | — | No |
| `Qwen2.5-7B` | Base LLM (Unedited) | 12.65 | 16.00 | 85.90 | 19.58 | 1.0000 | — | 0.00% | — |
| `Llama-3.1-8B` | **EB-CME Sidecar (2,000)** | **100.00** | **94.80** | **88.27** | **94.11** | **1.0000004** | **0.32** | **0.00%** | **Yes** |
| `Llama-3.1-8B` | AlphaEdit (500) | 99.80 | 87.40 | 84.60 | 90.14 | 1.0194 | 79.41 | 14.08% | No |
| `Llama-3.1-8B` | BM25+Dense RAG (2,000; $n=200$) | 84.00 | 73.00 | 84.00 | 79.98 | — (9.0x tok) | 0.01 | 0.00% | N/A |
| `Llama-3.1-8B` | Base LLM (Unedited) | 7.95 | 9.72 | 88.50 | 12.50 | 1.0000 | — | 0.00% | — |

### 2. zsRE (1,000 Edits), Zero-Oracle MQuAKE-CF-3k, `0-ULP` Unlearning, & 100k Scale

* **zsRE 1k:** `ES = 100.0%` (Qwen & Llama), `Para = 98.8%` / `98.7%`, `Locality Retention = 99.5%` / `100.0%` (vs. BM25+Dense RAG `13.5%` / `11.5%`), WikiText-2 PPL `1.0000003x` / `1.0000004x`, `0-ULP` unlearning in `0.065 s`; under Extreme-Value Hellinger ([`results/public_ke_benchmark_stage4_qwen_10k_verified.json`](results/public_ke_benchmark_stage4_qwen_10k_verified.json)), Qwen zsRE 1k passes all gates with `Locality Retention = 99.8%` (`ES = 100.0%`, `Para = 98.8%`, `PPL = 1.0000003x`, `0-ULP` in `0.067 s`).
* **MQuAKE-CF-3k (500 cases, zero oracle hops):** `100.0%` single-hop efficacy across `639` edits on both models; multi-hop exact match `46.6%` on Qwen2.5-7B (`2-hop 65.3%`, `3-hop 39.5%`, `4-hop 34.9%`; vs. base `2.4%`, RAG `5.6%`) and `41.6%` on Llama-3.1-8B (`2-hop 61.1%`, `3-hop 32.9%`, `4-hop 30.7%`; vs. base `1.0%`, RAG `6.7%`).
* **Exact `0-ULP` Unlearning vs. Weight Editors:** `0.0` max logit diff (`0 ULP`) in `0.065`–`0.077 s` across `1k` / `2k` / `10k` / `100k` stores; MEMIT & AlphaEdit leave `12.42`–`22.43` max logit distortion (`1.65e+16`–`6.36e+16 ULP`), with batch-delta subtraction reverting only `84%`–`88%` of forgotten facts.
* **Verified 3-Point 10k Pareto Frontier (`Qwen2.5-7B`):** Default Unified `ES = 99.9%`, `PS = 95.0%`, `S = 91.65%`, `PPL = 1.0337x` (`0.6250%` FT, `96.88%` rev) $\to$ Extreme-Value Hellinger ([`results/public_ke_benchmark_stage4_qwen_10k_verified.json`](results/public_ke_benchmark_stage4_qwen_10k_verified.json)) `ES = 99.9%`, `PS = 89.4%`, `NS = 82.1%` (`nb_nt = 90.6%`), `S = 89.89%`, `PPL = 1.0167x` (`0.3125%` FT, `100.0%` `0-ULP` rev in `0.077 s`; 2k `ES = 100.0%`, `PS = 91.83%`, `NS = 85.63%`, `S = 92.12%`, `1.0000003x` PPL) $\to$ Ultra-Strict Static ([`results/public_ke_benchmark_v2_results.json`](results/public_ke_benchmark_v2_results.json)) `ES = 99.9%`, `PS = 67.3%`, `S = 80.68%`, `PPL = 1.0000003x` (`0.0000%` FT, `100.0%` rev).
* **100k Scaling, Audits, & Cross-Tokenizer Teleportation ([`results/kill_test_v4_results.json`](results/kill_test_v4_results.json), `5/5` gates passing):** `100,000` sequential facts at `100.0%` recall (`2.85 s` fit, `0.0%` forgetting, `1.78e-15` Cholesky parity, `0-ULP` 10k unlearning); `DPER-0ULP` `1.000` OOD AUROC; `RATTI-0ULP` `0.0678 ms` median excise; Landauer venting `100.0%` vs. `2.0%` rare 1-shot retention (`2.79x` lower KL erasure); `BSKS × MC-DST` `100.0%` exact multi-token teleportation from `Qwen2.5-0.5B` (`152k` vocab) to `SmolLM2-1.7B` (`49k` vocab) with `92.0%` unseen-paraphrase accuracy (`+71.5 pp` over text-only hashing).

---

## Reproducing Benchmarks

```bash
# 1. CPU-only offline smoke verification (< 25 s, < 1 GB RAM, zero HF downloads)
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u tests/test_smoke.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u tests/test_public_ke_smoke.py
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 python -u experiments/run_public_ke_benchmark.py --mode smoke --device cpu

# 2. Full NVIDIA L4 public knowledge-editing benchmarks (CounterFact, zsRE, MQuAKE-CF-3k)
python experiments/run_public_ke_benchmark.py --mode l4 --device cuda --model Qwen/Qwen2.5-7B-Instruct
python experiments/run_public_ke_benchmark.py --mode l4 --device cuda --model NousResearch/Meta-Llama-3.1-8B-Instruct

# 3. 100k scaling, DPER/RATTI/Landauer audits, and cross-tokenizer BSKS teleportation
python experiments/run_kill_test.py --mode l4 --device cuda --out results/kill_test_v4_results.json

# 4. Regenerate publication figures and programmatically verify all manuscript numbers
python scripts/generate_paper_figures.py
python scripts/verify_paper_numbers.py
```

---

## Repository Layout

```text
eb-cme-sidecar/
├── eb_cme_sidecar/
│   ├── public_ke_adapter.py  # ClauseFocusedEntityFiber, PublicKESidecar, MultiHopSidecarReasoner, LoRA & RAG baselines
│   ├── padic_vsm.py          # AdelicVSMForest, FastGPUUltrametricVSM, YonedaFisherQuotient, HybridEntityFiber
│   ├── bsks.py               # Zero-lookahead MC-DST, AnchorSheafProtocol, ModelGaugeCompiler, BSKSKnowledgeCartridge
│   ├── dper.py               # DPERSidecar (1-sparse Csiszar + Dual-Resolvent I_M) & Cortical-Prior Landauer Venting
│   ├── ratti.py              # RATTI0ULPMemory (0-ULP Sherman-Morrison CoT backtracking) & ulp_distance_fp64
│   ├── weight_editors.py     # Faithful MEMIT & AlphaEdit null-space weight-editing baselines + unlearning audits
│   ├── public_datasets.py    # Verified ungated CounterFact, zsRE, and MQuAKE-CF-3k loaders
│   ├── sidecar.py            # Backend wrapper, DummyCausalLM, and core read-only sidecar utilities
│   ├── cme.py                # Empirical-Bayes CME solver & safe_cholesky
│   ├── procrustes_bridge.py  # Procrustes linear cross-model baseline
│   ├── sparse_router.py      # Sparse routed memory utilities
│   └── baselines.py          # DeltaNet, HeadSGD, and kNN-LM reference baselines
├── experiments/              # Reproducible public KE and 100k-scaling / audit runners
├── scripts/                  # Publication figure generator & programmatic manuscript verifier
├── tests/                    # Offline CPU smoke & unit test suites
├── paper/                    # Full LaTeX manuscript (main.tex, references.bib, vector figures/)
├── results/                  # Committed NVIDIA L4 benchmark JSON logs
├── PAPER.md                  # Readable Markdown mirror of the manuscript
└── LICENSE                   # Apache License 2.0
```

---

## Citation

If you build on this work, please cite the Zenodo preprint:

> Goulart, T. M. R. (2026). Zero-ULP Algebraic Continual Memory: Read-Only Ultrametric Sidecars and Martingale Transport for Knowledge Editing in Frozen LLMs (Version 1.0.0). Zenodo. https://doi.org/10.5281/zenodo.25834655

* **Version DOI (v1.0.0):** [`10.5281/zenodo.25834655`](https://doi.org/10.5281/zenodo.25834655)
* **Concept DOI (all versions):** [`10.5281/zenodo.25834654`](https://doi.org/10.5281/zenodo.25834654)

```bibtex
@misc{goulart2026ebcme,
  title     = {Zero-ULP Algebraic Continual Memory: Read-Only Ultrametric Sidecars and Martingale Transport for Knowledge Editing in Frozen LLMs},
  author    = {Goulart, Thiago Maceno Rocha},
  year      = {2026},
  month     = dec,
  publisher = {Zenodo},
  version   = {1.0.0},
  doi       = {10.5281/zenodo.25834655},
  url       = {https://doi.org/10.5281/zenodo.25834655}
}
```

---

## License

Apache License 2.0 — see [LICENSE](LICENSE). Copyright 2026 Thiago Maceno Rocha Goulart.
