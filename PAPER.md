# Zero-ULP Algebraic Continual Memory: Read-Only Ultrametric Sidecars and Martingale Transport for Knowledge Editing in Frozen LLMs

**Thiago Maceno Rocha Goulart** · [GitHub](https://github.com/Tuafo/eb-cme-sidecar) · ORCID [0009-0003-1050-2012](https://orcid.org/0009-0003-1050-2012) · December 2026  
**Zenodo Preprint (v1.0.0):** [https://doi.org/10.5281/zenodo.25834655](https://doi.org/10.5281/zenodo.25834655) · **Concept DOI (all versions):** [`10.5281/zenodo.25834654`](https://doi.org/10.5281/zenodo.25834654)

> **Readable Markdown Mirror of [`paper/main.tex`](paper/main.tex)** (Bibliography: [`paper/references.bib`](paper/references.bib)). Every reported number is programmatically reconciled against [`results/public_ke_benchmark_stage4_qwen_results.json`](results/public_ke_benchmark_stage4_qwen_results.json), [`results/public_ke_benchmark_stage4_llama_results.json`](results/public_ke_benchmark_stage4_llama_results.json), [`results/public_ke_benchmark_stage4_qwen_10k_verified.json`](results/public_ke_benchmark_stage4_qwen_10k_verified.json), [`results/public_ke_benchmark_v2_results.json`](results/public_ke_benchmark_v2_results.json), and [`results/kill_test_v4_results.json`](results/kill_test_v4_results.json) by [`scripts/verify_paper_numbers.py`](scripts/verify_paper_numbers.py).

---

## Abstract

Updating factual knowledge in deployed Large Language Models (LLMs) faces a persistent trilemma across efficacy, locality, and reversibility. Parameter-modifying editors—from sequential LoRA to closed-form MEMIT and null-space-projected AlphaEdit—accumulate preserved-activation drift across sequential edits and cannot perform bit-exact deletion because nonlinear weight solves do not commute. In-context Retrieval-Augmented Generation (RAG) avoids weight mutation, yet inflates prompt length linearly with store coverage and severely erodes locality on unrelated queries.

We build **EB-CME** (*Empirical-Bayes Continual Memory Engine*), a strictly read-only, blind prompt-only memory sidecar that never mutates frozen LLM weights and never receives test-time subject, relation, or hop-decomposition oracles. Resolving each failure mode step by step, **EB-CME** unites: (i) a recency-focused active-clause entity fiber paired with an entity-amputated 3-mid-layer and 1-pass Yoneda–Fisher relation quotient; (ii) a 60-bit `int64` purity-gated ultrametric forest (`AdelicVSMForest`) with exact $O(L)$ Gaussian-process equivalence and deterministic `0-ULP` Abelian unlearning; (iii) an adaptive entity-modulated relation gate with validation-only conformal specificity calibration; and (iv) zero-lookahead Martingale Cylinder Doob–Schrödinger Transport (**MC-DST**), steering arbitrary multi-token byte targets in probability space with exact normalization and post-completion restoration.

With one unified operating point and zero retuning across model families, **EB-CME** beats AlphaEdit, MEMIT, Sequential LoRA, and BM25+Dense RAG on CounterFact 2k for both `Qwen2.5-7B-Instruct` ($`S = 93.14\%`$, $`\mathrm{ES} = 100.0\%`$, $`\mathrm{PS} = 95.0\%`$, $`\mathrm{NS} = 85.6\%`$, $`\mathrm{NS}_{\mathrm{ret}} = 99.7\%`$, WikiText-2 PPL $1.0000003\times$; vs. AlphaEdit $87.89\%$, MEMIT $85.43\%$, RAG $87.86\%$, LoRA $48.92\%$) and `Meta-Llama-3.1-8B-Instruct` ($`S = 94.11\%`$, $`\mathrm{ES} = 100.0\%`$, $`\mathrm{PS} = 94.8\%`$, $`\mathrm{NS} = 88.3\%`$, $`\mathrm{NS}_{\mathrm{ret}} = 99.77\%`$, PPL $1.0000004\times$; vs. AlphaEdit 500 $90.14\%$, RAG $79.98\%$). On zsRE 1k, **EB-CME** achieves $100.0\%$ edit success, $98.8\%$ / $98.7\%$ paraphrase generalization, and $99.5\%$ / $100.0\%$ locality retention (vs. RAG $13.5\%$ / $11.5\%$), while on MQuAKE-CF-3k (zero oracle hops) it attains $100.0\%$ single-hop efficacy and $46.6\%$ / $41.6\%$ multi-hop accuracy (vs. base $2.4\%$ / $1.0\%$, RAG $5.6\%$ / $6.7\%$). Deletion of $250$–$10{,}000$ edits executes in $0.065$–$0.077\text{ s}$ with exact `0-ULP` logit identity ($\max|\Delta| = 0.0$, vs. $12.4$–$22.4$ distortion in MEMIT/AlphaEdit). Companion suites verify $100{,}000$-fact scaling ($100.0\%$ recall, $0.0\%$ forgetting) and $100.0\%$ cross-tokenizer teleportation (`Qwen2.5-0.5B` $\to$ `SmolLM2-1.7B`); we also chart a verified 3-point 10k-edit fluency–recall Pareto frontier ($S = 91.65\%$ / $1.0337\times$ PPL $\to$ Extreme-Value Hellinger $S = 89.89\%$ / $1.0167\times$ PPL / $100.0\%$ forget reversion $\to$ ultra-strict $S = 80.68\%$ / $1.0000003\times$ PPL) and base-LLM multi-hop ceilings.

---

## 1. Introduction: Why Do Weight Editing and RAG Fail to Scale as Continual Memory?

Imagine deploying a 7B- or 8B-parameter language model that must absorb $2{,}000$–$100{,}000$ changing world facts and later revoke $500$ obsolete or privacy-sensitive entries on demand (Bourtoule et al., 2021). Both dominant editing paradigms break key pillars of this contract:

1. **Direct weight editing is dissipative and non-Abelian.** Sequential LoRA (Hu et al., 2022) suffers catastrophic forgetting and $7.87\times$ WikiText-2 PPL blowup after only $500$ edits. Closed-form locate-and-edit editors—ROME (Meng et al., 2022), MEMIT (Meng et al., 2023), and null-space-projected AlphaEdit (Fang et al., 2025)—still accumulate preserved-activation drift ($12.23\%$ MEMIT, $20.15\%$ AlphaEdit at layer 8 across $2{,}000$ edits) and cannot perform exact deletion: subtracting a batch delta or writing a reverse counter-edit leaves $12.42$–$22.43$ max logit distortion ($\sim 10^{16}$ ULP) relative to a clean build.
2. **In-context RAG bloats context and destroys locality.** Prepending $k=5$ retrieved facts (Lewis et al., 2020; Robertson & Zaragoza, 2009) inflates prompt tokens by $9.0\times$ ($583\times$ at $k=500$, $11{,}725\times$ projected at $10\text{k}$) and collapses zsRE locality retention to $13.5\%$ (Qwen) and $11.5\%$ (Llama).
3. **Naive memory sidecars stumble on prefixes, LSH collisions, and BPE tokenization.** Unrelated prefix sentences contaminate causal hidden states, LSH trie collisions cause *Collision-Precision Inversion*, FP64 GPU scatters break exact unlearning, and single-token logit boosts fail on multi-token, prefix-nested, or cross-tokenizer targets.

---

## 2. Building Zero-ULP Algebraic Continual Memory Step by Step

```text
Raw Prompt x (100% Blind Prompt-Only; Zero Subject, Relation, or Hop Oracles)
   │
   ▼
Step 1: Blind Active-Clause Entity Fiber & De-Entitized Relation Quotient
   │    Active clause -> proper-span / IDF-surprisal e(x) + entity-amputated 3-mid PCA & 1-pass Yoneda-Fisher r(x)
   ▼
Step 2: 60-Bit 0-ULP int64 Purity-Gated Ultrametric VSM Forest (AdelicVSMForest)
   │    Entity-MSB (20b) | Relation-Mid (16b) | Toroidal-Solenoid (24b); exact int64 leaves (n_v, S_Z, E_Z)
   ▼
Step 3: Adaptive Entity-Modulated Relation Gate & Val-Only Conformal Specificity
   │    Coarsest-bounded Entity-MSB backoff; cos_{r,eff}(cos_e) in [0.16, 0.34]; verified collision zeroing
   ▼
Step 4: Zero-Lookahead Martingale Cylinder Transport (MC-DST)
   │    Tokenizer-free byte targets -> canonical host BPE trajectories tau_k -> F_t-adapted sparse O(K) coboundary
   ▼
Step 5: Companion Algebraic Primitives (DPER-0ULP, RATTI-0ULP, Landauer Gauge, BSKS)
        1-sparse Csiszar log-odds + Dual-Resolvent I_M, 0.068 ms CoT excision, min-KL venting, cross-vocab teleport
```

### Step 1: Blind Active-Clause Entity Fibers and De-Entitized Relation Quotients
*Failure mode:* Distractor prefixes pollute causal attention, and entity embeddings dominate relation pooling.  
*Fix:* `ClauseFocusedEntityFiber` blindly segments the active query clause, extracts contiguous proper-noun spans (with WikiText-2 byte-IDF + in-context LLM surprisal fallback for lowercase entities), and maps them into $`e(x) \in \mathbb{S}^{255}`$. Across three mid-layers, entity directions $`v_e^{(l)}`$ are orthogonally amputated from active-clause relation states before shrinkage PCA (fitted strictly on WikiText-2 train) and fused with a 1-pass symmetric concept-indexed `YonedaFisherQuotient` on $K=512$ shared 1-token public words ($w_y = 0.50$). Whenever a distractor prefix is blindly detected ($`c_{\mathrm{off}} > 0`$), relation features are extracted cleanly on $`x[c_{\mathrm{off}}:]`$ while full-prompt $`h_T`$ (base logits/NLLs) stays untouched.

### Step 2: 60-Bit `0-ULP` `int64` Purity-Gated Ultrametric VSM Forest (Theorem 1)
*Failure mode:* Floating-point GPU scatters break exact unlearning, and LSH leaf collisions invert precision ($`n_v=2`$ conflicting facts double $`n_v/\lambda`$).  
*Fix & guarantee:* `AdelicVSMForest` ($B=20$ trees) quantizes public-centered entity/relation keys and Haar/solenoid projections by $`Q_h = 2^{16}`$ (all integer dots $< 2^{46} \ll 2^{53}$, bitwise batch- and device-invariant), storing exact `int64` leaf triples $`(n_v, S_{\mathbb{Z},v}, E_{\mathbb{Z},v})`$ ($Q=2^{24}$). Cauchy–Schwarz leaf purity $`\mathcal{P}_v = \|S_v\|_2^2 / (n_v E_v) \in [0, 1]`$ gates effective ridge $`\lambda_{\mathrm{eff}}(v) = \lambda + \kappa_c n_v (1 - \mathcal{P}_v)`$ ($`\lambda=10^{-4}, \kappa_c=2.0`$), suppressing collided leaves by $20{,}000\times$ ($5.00\times 10^{-5}$ weight ratio). Deterministic child-digit ($d=0\dots 15$) bottom-up recursion matches exact $O(N^3)$ dense Cholesky to $1.78\times 10^{-15}$ and guarantees bit-exact `0-ULP` subtractive unlearning on CPU and CUDA.

### Step 3: Adaptive Entity-Modulated Relation Gating and Conformal Specificity
*Failure mode:* A static tight relation floor drops valid paraphrases (`PS = 66.6%`), whereas a static loose floor triggers on neutral prose.  
*Fix:* Non-exact queries scan the coarsest Entity-MSB ultrametric ball $B_r(q)$ with $`0 < |B_r(q)| \le 64`$ and apply the linear adaptive threshold:

$$
\delta_e = \mathrm{clip}_{[0,1]}\!\left(\frac{\cos_e - \cos_{e,\min}}{1 - \cos_{e,\min}}\right), \qquad
\cos_{r,\mathrm{eff}}(\cos_e) = \cos_{r,\mathrm{hi}} - \delta_e\,(\cos_{r,\mathrm{hi}} - \cos_{r,\min}),
$$

with unified parameters $`\cos_{e,\min}=0.84`$, margin $`m_e=0.08`$, $`\cos_{r,\min}=0.16`$, and $`\cos_{r,\mathrm{hi}}=0.34`$, plus verified false-collision bucket zeroing and validation-only conformal threshold $`w_{\mathrm{crit}} = \max(2.0,\, 1.35 q_{0.995}^{\mathrm{val}},\, 3.0 w_{\max}^{\mathrm{val}})`$ (Shafer & Vovk, 2008).

*Deterministic $`N_{\mathrm{active}}`$ extreme-value safeguard and dual-channel exact-Bayes Hellinger gate:* To tighten 10k false-trigger control automatically while preserving exact `0-ULP` unlearning, our intermediate **Extreme-Value Hellinger** operating point pairs exact Bayes Hellinger temperature $\tau = 1.0$ with a dual-channel Yoneda cosine gate $`\cos_{\mathrm{yon}} \ge \cos_{\mathrm{yon},\mathrm{eff}}(\cos_e)`$ ($`[\cos_{\mathrm{yon},\min}, \cos_{\mathrm{yon},\mathrm{hi}}] = [0.02, 0.16]`$, $`\gamma_e = 18.0`$, $`\gamma_a = 7.0`$) directly on existing `int64` leaf slices `leaf_RelZ[..., d_mid:]`, adds a store-size extreme-value margin $`\Delta r_{\mathrm{ev}} = c_r\sqrt{\ln\max(1, N_{\mathrm{active}}/N_0)}`$ and $`\Delta y_{\mathrm{ev}} = c_y\sqrt{\ln\max(1, N_{\mathrm{active}}/N_0)}`$ ($`N_0 = 2{,}000`$, $`c_r = 0.02`$, $`c_y = 0.05`$; zero shift for $`N_{\mathrm{active}} \le 2{,}000`$), and calibrates $`w_{\mathrm{crit}}`$ on $1{,}024$ disjoint WikiText-2 validation prefixes ($0/1{,}024$ validation false triggers, extreme-value floor $`w_{\min,\mathrm{eff}} = 2.3806`$ at $10\text{k}$).

### Step 4: Zero-Lookahead Martingale Cylinder Transport (**MC-DST**, Theorem 2)
*Failure mode:* Single-token logit boosts fail on multi-token, prefix-nested, or cross-tokenizer targets.  
*Fix & guarantee:* Target strings are stored tokenizer-free as UTF-8 bytes indexed by deterministic 64-dim Rademacher signatures and compiled on the fly to host trajectories $`\tau_k = \mathcal{E}_B(b_k^*)`$. Stepping via the exact probability-space sequence mixture $`P_B^*(V \mid x)`$ and its $`\mathcal{F}_t`$-adapted log-cylinder marginal $`\Lambda_B(p \mid x)`$ requires zero extra LLM forward passes, modifies at most $K \le 4$ active tokens individually per step, preserves exact stepwise probability normalization ($\le 6.88\times 10^{-15}$ error), and restores base log-probabilities identically ($0.00$ error) upon completion.

### Step 5: Companion Algebraic Continual Primitives
- **`DPERSidecar` (`dper.py`):** 1-sparse Csiszár minimal-KL log-odds shift (Csiszár, 1975) + exact `int64` statistics + Dual-Resolvent Hippocampal Information Gain $`I_{\mathcal{M}}(h) = \frac{1}{2}\log(\tau_0(h)/\tau_{\mathcal{M}}(h))`$ ($1.000$ OOD AUROC).
- **`RATTI0ULPMemory` (`ratti.py`):** Commutative `int64` Sherman–Morrison CoT backtracking ($0.0678\text{ ms}$ median excise, `0-ULP` exact).
- **Cortical-Prior Gauge Landauer Capacity Venting (`dper.py`, Proposition 1):** Whitened resolvent venting $`\tilde{G}' = \tilde{G}(I + \nu \tilde{G})^{-1}`$ minimizes Gaussian KL erasure at fixed trace cap $`C_{\max}`$ (Landauer, 1961), preserving $100.0\%$ of rare 1-shot facts vs. $2.0\%$ for uniform exponential decay at $2.79\times$ lower KL erasure.
- **Cross-Tokenizer Teleportation (`bsks.py`):** Public anchor sheaf (`AnchorSheafProtocol`, `ModelGaugeCompiler`) + exact multiplicative unit direct-sum RKHS ($`\exp(\gamma_{\mathrm{tot}}(\langle\Psi,\Psi'\rangle - 1)) \equiv K_{\mathrm{ent}} \cdot K_{\mathrm{rel}}`$) teleports cartridges across `152k` `Qwen2.5-0.5B` $\to$ `49k` `SmolLM2-1.7B` at $100.0\%$ multi-token exact recall.

### Component-to-Code Mapping

| Conceptual Component | Primary Symbol (Module) | Exact Guarantee / Invariant | Cost |
|---|---|---|---|
| Active-clause entity fiber | `ClauseFocusedEntityFiber` (`public_ke_adapter.py`) | 100% blind prompt-only; distractor isolation | $O(\vert x\vert)$ |
| De-entitized relation + YF | `extract_public_ke_features_batched`, `YonedaFisherQuotient` | Entity-amputated 3-mid + 1-pass $K=512$ ZCA | 1 fwd |
| 60-bit `0-ULP` VSM forest | `AdelicVSMForest`, `FastGPUUltrametricVSM` (`padic_vsm.py`) | `1.78e-15` Cholesky parity; `0-ULP` unlearn | $O(BL\log N)$ |
| Adaptive relation gate | `_PublicAdelicVSMForest`, `PublicKESidecar` | $`\cos_{r,\mathrm{eff}} \in [0.16, 0.34]`$; val-only $`w_{\mathrm{crit}}`$ | $O(B \cdot 64)$ |
| Zero-lookahead **MC-DST** | `mc_dst_step_logprobs`, `MartingaleCylinderDST` (`bsks.py`) | $\le 6.9\times 10^{-15}$ norm err; `0.00` restore | $O(K)$ / step |
| Multi-hop reasoner | `MultiHopSidecarReasoner` (`public_ke_adapter.py`) | Zero oracle hops; syntactic cloze bridge | $\le 5$ hops |
| `DPER-0ULP` & Landauer | `DPERSidecar`, `landauer_vent_whitened_precision` (`dper.py`) | `1.00` $`I_{\mathcal{M}}`$ AUROC; min-KL venting | $O(m^2)$ |
| `RATTI-0ULP` & `BSKS` | `RATTI0ULPMemory` (`ratti.py`), `BSKSKnowledgeCartridge` (`bsks.py`) | `0.068 ms` `0-ULP` excise; cross-vocab teleport | $O(d^2)$ |

---

## 3. Experimental Results

All GPU runs execute on NVIDIA L4 (`24 GB` VRAM, PyTorch `2.14.1+cu130`, Seed 0). Exact provenance logs:
- `results/public_ke_benchmark_stage4_qwen_results.json` (`Qwen/Qwen2.5-7B-Instruct`, default unified operating point, `19.32 GB` VRAM, `2,552.17 s`).
- `results/public_ke_benchmark_stage4_llama_results.json` (`NousResearch/Meta-Llama-3.1-8B-Instruct`, zero-retuning transfer, `17.75 GB` VRAM, `2,715.23 s`).
- `results/public_ke_benchmark_stage4_qwen_10k_verified.json` (`Qwen/Qwen2.5-7B-Instruct`, Extreme-Value Hellinger operating point: $\tau=1.0$, dual-channel $`\cos_{\mathrm{yon}} \in [0.02, 0.16]`$, $`N_{\mathrm{active}}`$ EV safeguard, $1{,}024$ val prefixes, `19.31 GB` VRAM, `801.99 s`).
- `results/public_ke_benchmark_v2_results.json` (`Qwen/Qwen2.5-7B-Instruct`, preserved ultra-strict static operating point, `814.65 s`).
- `results/kill_test_v4_results.json` (`Qwen/Qwen2.5-1.5B` / `0.5B` + `SmolLM2-1.7B`, `11.26 GB` VRAM, `495.30 s`, `5/5` gates passing).

### 3.1 CounterFact (2,000 Edits) and Zero-Retuning Cross-Architecture Transfer

![CounterFact SOTA comparison on Qwen2.5-7B and Llama-3.1-8B](paper/figures/fig1_ke_sota_comparison.png)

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

Neighborhood base-decision retention reaches `99.70%` on Qwen and `99.77%` on Llama, with `0.0%` WikiText-2 false triggers (`320` prefixes). On the exact matched 500-edit slices, **EB-CME** scores $S = 92.13\%$ on Qwen (vs. AlphaEdit 500 `88.33%`, MEMIT 500 `88.10%`, LoRA `48.92%`) and $S = 94.20\%$ on Llama (vs. AlphaEdit 500 `90.14%`).

### 3.2 zsRE (1,000 Edits) and Zero-Oracle MQuAKE-CF-3k Multi-Hop Reasoning

![zsRE and MQuAKE-CF-3k results across Qwen2.5-7B and Llama-3.1-8B](paper/figures/fig2_zsre_mquake_multihop.png)

| Model Family | Method | zsRE ES (%) | zsRE Para (%) | zsRE Loc Retention (%) | MQuAKE SH (%) | 2-hop (%) | 3-hop (%) | 4-hop (%) | Overall (%) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen2.5-7B` | **EB-CME Sidecar** | **100.0** | **98.8** | **99.5** | **100.0** | **65.3** | **39.5** | **34.9** | **46.6** |
| `Qwen2.5-7B` | BM25+Dense RAG | 95.0 | 89.0 | 13.5 | — | 13.3 | 0.0 | 3.3 | 5.6 |
| `Qwen2.5-7B` | Base LLM | 3.9 | 3.4 | 100.0 | 0.8 | 1.8 | 1.2 | 4.2 | 2.4 |
| `Llama-3.1-8B` | **EB-CME Sidecar** | **100.0** | **98.7** | **100.0** | **100.0** | **61.1** | **32.9** | **30.7** | **41.6** |
| `Llama-3.1-8B` | BM25+Dense RAG | 93.5 | 88.5 | 11.5 | — | 13.3 | 3.3 | 3.3 | 6.7 |
| `Llama-3.1-8B` | Base LLM | 3.0 | 3.0 | 100.0 | 0.8 | 1.2 | 0.6 | 1.2 | 1.0 |

Under the Extreme-Value Hellinger operating point (`results/public_ke_benchmark_stage4_qwen_10k_verified.json`), Qwen2.5-7B zsRE 1k passes all gates while improving locality retention further to `99.8%` (`ES = 100.0%`, `Para = 98.8%`, `0.4%` locality FT, `1.0000003x` PPL, `0-ULP` in `0.067 s`).

### 3.3 Exact `0-ULP` Unlearning vs. Non-Abelian Weight Distortion and RAG Scaling

![0-ULP unlearning vs MEMIT/AlphaEdit distortion and 100k scaling vs RAG bloat](paper/figures/fig3_unlearning_and_scale.png)

| Method / Setting | Unlearn Strategy | Unlearned / Total | Time (s) | Max Logit Diff | Max ULP Diff | Rev. (%) | Retain (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **EB-CME CF 2k (Qwen)** | `int64` Abelian subtract | 500 / 2,000 | **0.073** | **0.0** | **0** | **100.0** | **100.0** |
| **EB-CME CF 2k (Llama)** | `int64` Abelian subtract | 500 / 2,000 | **0.066** | **0.0** | **0** | **100.0** | **100.0** |
| **EB-CME zsRE 1k (Q / L)** | `int64` Abelian subtract | 250 / 1,000 | **0.065** | **0.0** | **0** | **100.0** | **100.0** |
| **EB-CME CF 10k (Qwen, Unified)** | `int64` Abelian subtract | 1,000 / 10,000 | **0.076** | **0.0** | **0** | 96.9 | **100.0** |
| **EB-CME CF 10k (Qwen, EV-Hell.)** | `int64` Abelian subtract | 1,000 / 10,000 | **0.077** | **0.0** | **0** | **100.0** | **100.0** |
| **EB-CME VSM 100k (1.5B)** | `int64` Abelian subtract | 10,000 / 100,000 | — | **0.0** | **0** | — | **100.0** |
| MEMIT 500 (Qwen) | Batch-delta subtraction | 100 / 500 | 0.275 | 12.42 | `1.65e+16` | 84.0 | 100.0 |
| MEMIT 500 (Qwen) | Reverse counter-edit | 100 / 500 | 23.240 | 22.43 | `6.36e+16` | 100.0 | 100.0 |
| AlphaEdit 500 (Qwen) | Batch-delta subtraction | 100 / 500 | 0.287 | 17.27 | `2.62e+16` | 85.0 | 100.0 |
| AlphaEdit 500 (Qwen) | Reverse counter-edit | 100 / 500 | 22.614 | 20.84 | `5.26e+16` | 100.0 | 100.0 |
| AlphaEdit 500 (Llama) | Batch-delta subtraction | 100 / 500 | 0.244 | 14.38 | `2.38e+16` | 88.0 | 99.8 |
| AlphaEdit 500 (Llama) | Reverse counter-edit | 100 / 500 | 18.390 | 16.73 | `4.92e+16` | 100.0 | 99.8 |

### 3.4 The 3-Point Verified 10,000-Edit Fluency–Recall Pareto Frontier

![Adaptive entity-relation gate and 3-point verified 10k fluency-recall Pareto frontier](paper/figures/fig4_precision_recall_frontier.png)

| Operating Point | Scale | ES (%) | PS (%) | NS (%) | Score $S$ (%) | WikiText PPL | False Trig. (%) | Rev. (%) | 0-ULP? |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Default Unified ($`\cos_{r,\mathrm{eff}} \in [0.16, 0.34]`$) | 2,000 | 100.0 | **95.0** | 85.6 | **93.14** | **1.0000003** | **0.0000** | 100.00 | Yes |
| EV-Hellinger ($\tau=1.0$, dual-Yon., EV) | 2,000 | 100.0 | 91.8 | 85.6 | 92.12 | **1.0000003** | **0.0000** | 100.00 | Yes |
| Ultra-Strict Static ($`\cos_{r,\min}=0.25`$) | 2,000 | 100.0 | 66.6 | 85.0 | 81.59 | **1.0000003** | **0.0000** | 100.00 | Yes |
| Default Unified ($`\cos_{r,\mathrm{eff}} \in [0.16, 0.34]`$) | 10,000 | 99.9 | **95.0** | 82.0 | **91.65** | 1.0337 | 0.6250 | 96.88 | Yes |
| EV-Hellinger ($\tau=1.0$, dual-Yon., EV) | 10,000 | 99.9 | 89.4 | **82.1** | 89.89 | 1.0167 | 0.3125 | **100.00** | Yes |
| Ultra-Strict Static ($`\cos_{r,\min}=0.25`$) | 10,000 | 99.9 | 67.3 | 81.2 | 80.68 | **1.0000003** | **0.0000** | **100.00** | Yes |

At `2,000` edits, **EV-Hellinger** achieves `ES = 100.0%`, `PS = 91.83%`, `NS = 85.63%` (`NS_ret = 99.73%`), `S = 92.12%`, `1.0000003x` PPL (`0.0%` FT), and `0-ULP` unlearning (`0.066 s`). At `10,000` edits (`0.407 s` fit, $`w_{\mathrm{crit}} = 2.3806`$ calibrated on `1,024` WikiText-2 val prefixes with `0/1,024` val FT), **EV-Hellinger** halves held-out false triggers (`2/320 -> 1/320 = 0.3125%`) and halves excess perplexity (`1.0337x -> 1.0167x`), raises neighborhood non-trigger rate (`89.0% -> 90.6%`, `NS = 82.1%`), and completely eliminates the unlearning cross-trigger (`100.0%` forget reversion, `100.0%` retain active, `0-ULP` in `0.077 s`) while sustaining `S = 89.89%` (`+9.21 pp` over Ultra-Strict).

### 3.5 100,000-Fact Scaling, Mathematical Audits, and Cross-Tokenizer Teleportation

Source: [`results/kill_test_v4_results.json`](results/kill_test_v4_results.json) (NVIDIA L4, `5/5` gates passing).

| Verification Suite | Condition / Subsystem | Primary Result | Audit / Control |
|---|---|---|---|
| 1. Ultrametric VSM 100k Scale | 100,000 sequential facts (`Qwen2.5-1.5B`) | **100.0%** recall (`2.85 s` fit) | `0.0%` forgetting, `1.0000x` PPL |
| 1. Ultrametric VSM 100k Scale | Dense Cholesky parity & purity suppression | `1.78e-15` max diff | `5.00e-05` collision wt |
| 1. Ultrametric VSM 100k Scale | 10k unlearn & unseen paraphrases ($n=240$) | **0 ULP** (`0.0` diff) | `95.0%` unseen / `98.3%` seen |
| 2. `DPER-0ULP` Epistemic Gate | Recall, permutation, unlearning, revert | **100.0%** recall, **0 ULP** | `0.0` forgetting, `0.0` revert |
| 2. `DPER-0ULP` Epistemic Gate | WikiText-2 PPL & Dual-Resolvent $`I_{\mathcal{M}}`$ AUROC | **1.0000x** gated (`0.0%` FT) | `1.000` AUROC (ungated `190.3x`) |
| 3. `RATTI-0ULP` Backtracking | Valid post-branch retention ($`k \in \{4,8,16\}`$) | **100.0%** retention | `97.1%`–`98.3%` excision |
| 3. `RATTI-0ULP` Backtracking | Excise latency & bit-exactness | **0.0678 ms** median, **0 ULP** | Rollback $\le 0.56\%$, Wait-CoT `0.0%` |
| 4. Landauer Capacity Venting | Cortical-prior isotropic ($`C_{\max}=420`$) | **100.0%** rare 1-shot | `100.0%` repeat, KL **231.24** |
| 4. Landauer Capacity Venting | Uniform exponential decay ($`C_{\max}=420`$) | 2.0% rare 1-shot (-98 pp) | `100.0%` repeat, KL `645.53` |
| 5. `BSKS` × **MC-DST** Teleport | `Qwen2.5-0.5B` $\to$ `Qwen2.5-1.5B` | **100.0%** exact ($n=44$ multi-tok) | `94.5%` unseen (Procrustes `5.0%`) |
| 5. `BSKS` × **MC-DST** Teleport | `Qwen2.5-0.5B` $\to$ `SmolLM2-1.7B` | **100.0%** exact ($n=44$ multi-tok) | `92.0%` unseen, `1.0000001x` PPL |
| 5. `BSKS` × **MC-DST** Teleport | Text-only hash vs. LLM Schur-Adelic | `26.5%` vs. **98.0%** unseen | `+71.5 pp` from LLM geometry |
| 5. `BSKS` × **MC-DST** Teleport | Cross-species merge & **MC-DST** error | **100.0%** merged exact | `3.11e-15` norm, `0.0` restore |

---

## 4. Limitations and Honest Trade-Offs

1. **3-point 10k fluency–recall Pareto frontier:** At $10{,}000$ CounterFact edits, the default unified point holds $`S = 91.65\%`$ ($`\mathrm{PS} = 95.0\%`$) with $0.6250\%$ WikiText-2 false triggers ($1.0337\times$ PPL) and $96.88\%$ sampled forget reversion ($1/32$ neighbor cross-trigger despite `0-ULP` exact state erasure). Enabling the Extreme-Value Hellinger safeguards ($\tau=1.0$, dual-channel Yoneda, deterministic $`N_{\mathrm{active}}`$ extreme-value margin, `1,024`-prefix validation calibration) eliminates the cross-trigger completely ($100.0\%$ forget reversion) and halves both false triggers ($1/320 = 0.3125\%$) and excess perplexity ($1.0167\times$) at $`S = 89.89\%`$ ($`\mathrm{PS} = 89.4\%`$), though that single held-out prefix still exceeds a strict $1.005\times$ gate, whereas the preserved ultra-strict static gate retains $0.0000\%$ false triggers ($1.0000003\times$ PPL) at $`\mathrm{PS} = 67.3\%`$ ($`S = 80.68\%`$).
2. **MQuAKE multi-hop ceiling:** Despite $100.0\%$ single-hop efficacy across all $639$ edits on both 7B/8B models, multi-hop accuracy caps at $46.6\%$ (Qwen) and $41.6\%$ (Llama, $0.4\text{ pp}$ below Qwen's $42.0\%$ threshold under zero retuning) due to frozen base-LLM subquestion decomposition and unedited parametric hop errors.
3. **Blind prompt-only boundaries:** Ambiguous pronoun coreference without a named entity in the active clause and real-entity rare-template paraphrases (`65.6%` on $n=32$) remain harder than explicit proper-noun queries.
4. **Single-seed GPU benchmarks and baseline slices:** 7B/8B GPU sweeps run with Seed 0 on 1× L4; LoRA/unlearning controls use 500-edit matched slices and RAG uses $200$/$90$ slices due to $7\times$–$9\times$ prompt bloat.
5. **Read-only output steering vs. latent parametric rewriting:** Leaving base weights $\Theta_0$ untouched guarantees zero weight drift and `0-ULP` unlearning, while requiring multi-hop reasoning to pass through explicit subquestion chaining rather than implicit latent composition.
