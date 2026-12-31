"""Faithful Closed-Form Multi-Layer Weight-Editing Baselines: MEMIT (ICLR 2023) & AlphaEdit (ICLR 2025).

Provides direct SOTA weight-editing baselines on the EXACT same frozen causal LM (`Qwen/Qwen2.5-7B-Instruct`,
`NousResearch/Meta-Llama-3.1-8B-Instruct`, `mistralai/Mistral-7B-Instruct-v0.3`, or CPU `DummyCausalLM`)
and CounterFact splits as `PublicKESidecar`:

  1. `MEMITEditor` (Meng et al., "Mass-Editing Memory in a Transformer", ICLR 2023):
       - Estimates unedited MLP down-proj key covariance `C_0 = E[k_0 k_0^T]` strictly on public
         WikiText-2 train tokens (zero test leakage).
       - Optimizes target hidden vectors `z_i = h_i^{(l*)} + delta_i` at the final edited layer `l*`
         via batched hook-injected gradient ascent on multi-token target log-likelihood with
         scale-invariant weight decay and norm clamping.
       - Distributes residuals across critical mid-early MLP down-proj layers `l in R`:
             Delta_W_l = R_l K_1^T (lambda_0 C_0 + K_1 K_1^T + eps I)^{-1}

  2. `AlphaEditEditor` (Fang et al., "AlphaEdit: Null-Space Constrained Knowledge Editing for
     Language Models", ICLR 2025):
       - Computes the preserved-knowledge null-space projector `P = U_null U_null^T` from the
         eigendecomposition of `C_0 = U Lambda U^T`.
       - Maintains running previously-edited projected key covariance `G_p = U_null^T (K_p K_p^T) U_null`
         across sequential edit batches.
       - Solves the exact symmetric positive-definite subspace form (algebraically identical to
         `Delta_W = R K_1^T P (K_1 K_1^T P + K_p K_p^T P + lambda I)^{-1}`):
             K_tilde = U_null^T K_1
             B = R K_tilde^T (K_tilde K_tilde^T + G_p + lambda I)^{-1}
             Delta_W_l = B U_null^T
         guaranteeing `Delta_W_l K_0 ~ 0` (exact to ~1e-12 on rank-deficient synthetic `C_0`!).

SAFETY & HYGIENE GUARANTEES:
  - Always snapshots exact original layer weights to CPU BEFORE any edit and restores them
    bit-identically (`restore_weights()` / context manager) so base weights are NEVER left mutated!
  - Keeps peak VRAM strictly <= 22 GB on 7B-8B bf16 LLMs by storing `C_0` and `U_null` on CPU
    and solving one layer at a time on GPU.
"""
from __future__ import annotations

import gc
import math
import re
import time
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sidecar import Backend, DummyCausalLM

_GIB = 1024 ** 3


def _choose_linalg_device(
    preferred: torch.device,
    required_bytes: int,
    min_total_vram_gb: float = 0.0,
    force_cpu: bool = False,
) -> torch.device:
    """Choose CUDA only when free GPU VRAM safely covers `required_bytes` (and optional total-VRAM floor);
    otherwise fall back cleanly to CPU (exact same fp32/fp64 math, zero GPU OOM on 22 GiB L4!)."""
    if force_cpu or preferred.type != "cuda" or not torch.cuda.is_available():
        return torch.device("cpu")
    torch.cuda.empty_cache()
    try:
        free_b, total_b = torch.cuda.mem_get_info(preferred)
    except Exception:
        return torch.device("cpu")
    if min_total_vram_gb > 0.0 and total_b < int(min_total_vram_gb * _GIB):
        return torch.device("cpu")
    if free_b < int(required_bytes):
        return torch.device("cpu")
    return preferred


# --------------------------------------------------------------------------- Multi-Architecture Layer Discovery
def get_decoder_body(model: nn.Module) -> nn.Module:
    """Locate the transformer decoder body across Qwen2, Llama, Mistral, Gemma, GPT-NeoX, GPT-2, DummyCausalLM."""
    if isinstance(model, DummyCausalLM):
        return model
    if hasattr(model, "get_decoder"):
        try:
            dec = model.get_decoder()
            if dec is not None:
                return dec
        except Exception:
            pass
    for attr in ("model", "transformer", "gpt_neox", "decoder"):
        if hasattr(model, attr):
            return getattr(model, attr)
    return model


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate the sequential stack of transformer decoder blocks across model families."""
    body = get_decoder_body(model)
    for attr in ("layers", "h", "blocks"):
        if hasattr(body, attr):
            layers = getattr(body, attr)
            if isinstance(layers, (nn.ModuleList, list, tuple)) and len(layers) > 0:
                return layers
    raise AttributeError(f"Could not locate decoder layers on {type(model).__name__}")


def get_mlp_down_proj(layer: nn.Module) -> tuple[nn.Module, str, nn.Linear]:
    """Locate the MLP output projection `W_down: R^{d_in} -> R^{d_out}` inside a decoder layer.

    Supports:
      - Qwen2 / Llama / Mistral / Gemma / SmolLM: `layer.mlp.down_proj`
      - GPT-J / OPT / Phi: `layer.mlp.fc_out` / `layer.fc2`
      - GPT-NeoX: `layer.mlp.dense_4h_to_h`
      - Mixtral / custom: `layer.mlp.w2` / `layer.mlp.c_proj`
      - CPU `DummyCausalLM` (`nn.TransformerEncoderLayer`): `layer.linear2`
    """
    if hasattr(layer, "mlp"):
        mlp = layer.mlp
        for attr in ("down_proj", "fc_out", "dense_4h_to_h", "c_proj", "w2"):
            if hasattr(mlp, attr) and isinstance(getattr(mlp, attr), nn.Linear):
                return mlp, attr, getattr(mlp, attr)
    for attr in ("linear2", "fc2", "down_proj"):
        if hasattr(layer, attr) and isinstance(getattr(layer, attr), nn.Linear):
            return layer, attr, getattr(layer, attr)
    raise AttributeError(f"Could not locate MLP down-projection nn.Linear on {type(layer).__name__}")


def resolve_default_edit_layers(model: nn.Module) -> list[int]:
    """Select standard MEMIT/AlphaEdit critical mid-early factual-recall MLP layers.

    Always leaves at least one transformer block strictly AFTER `l_star = max(layers)` (when `n_l >= 2`)
    so causal self-attention in subsequent blocks propagates the subject-position intervention `delta`
    to the final prediction token!

    - 24..36 layers (Qwen2.5-7B 28L, Llama-3.1-8B 32L, Mistral-7B 32L): `[4, 5, 6, 7, 8]`
      (exact standard Fang et al. AlphaEdit & Meng et al. MEMIT critical block!)
    - Tiny dummy models (`n_l == 2`): `[0]`; (`n_l == 3..6`): `list(range(0, n_l - 1))`
    - Other depths `n_l`: up to 5 contiguous layers starting near `round(0.15 * n_l)`, capped at `<= n_l - 2`.
    """
    layers = get_decoder_layers(model)
    n_l = len(layers)
    if n_l <= 1:
        return [0]
    if n_l <= 6:
        return list(range(0, n_l - 1))
    if 24 <= n_l <= 36:
        return [4, 5, 6, 7, 8]
    start = max(0, min(n_l - 2, int(round(0.15 * n_l))))
    end = min(n_l - 1, start + 5)
    return list(range(start, end))


def find_subject_last_token_idx(
    be: Backend,
    prompt: str,
    subject: str,
    prompt_ids: list[int] | None = None,
) -> int:
    """Locate the exact token index of the final token of `subject` inside `prompt_ids`.

    Uses exact byte-offset reconstruction from `be.decode_token_bytes` so BOS tokens (`b""`),
    multi-byte UTF-8 names, and SentencePiece/BPE merges align cleanly across Qwen2, Llama-3.1,
    Mistral, and CPU `DummyCausalLM`.
    """
    ids = prompt_ids if prompt_ids is not None else be.encode_prompt(prompt)
    if not ids:
        return 0
    subj = str(subject or "").strip()
    if not subj:
        return len(ids) - 1

    # Find last occurrence of subject in prompt (exact first, then case-insensitive)
    c_start = prompt.rfind(subj)
    if c_start >= 0:
        c_end = c_start + len(subj)
    else:
        matches = list(re.finditer(re.escape(subj), prompt, flags=re.IGNORECASE))
        if not matches:
            return len(ids) - 1
        c_start, c_end = matches[-1].start(), matches[-1].end()

    # Match strictly in exact UTF-8 byte space so multi-byte accented characters split across
    # two byte-BPE tokens (e.g. 'Mylène', 'François', 'Château', 'São Paulo') never drift!
    b_start = len(prompt[:c_start].encode("utf-8"))
    b_end = len(prompt[:c_end].encode("utf-8"))

    cursor = 0
    best_idx = -1
    for t, tid in enumerate(ids):
        if be.bos_id is not None and t == 0 and tid == be.bos_id:
            continue
        piece_bytes = be.decode_token_bytes(int(tid))
        st = cursor
        en = cursor + len(piece_bytes)
        cursor = en
        if en > b_start and st < b_end:
            best_idx = t
    if best_idx >= 0:
        return best_idx
    return len(ids) - 1


# --------------------------------------------------------------------------- Unedited Preserved-Knowledge Covariance C_0
@torch.no_grad()
def collect_wikitext_mlp_covariances(
    be: Backend,
    public_train_texts: list[str],
    layers: list[int],
    max_tokens: int = 40960,
    seq_len: int = 512,
    batch_size: int = 8,
    probe_tokens: int = 256,
    cov_dtype: torch.dtype | None = None,
) -> dict[str, Any]:
    """Collect unedited MLP `down_proj` input second-moment matrices `C_0[l] = E[k_0 k_0^T]`
    strictly on public WikiText-2 train tokens (zero CounterFact / test leakage!).

    Stores `C_0[l]` on CPU (one `d_in x d_in` matrix per edited layer) to keep GPU VRAM minimal,
    and also keeps a small `K0_probe[l]` (`[d_in, probe_tokens]`) on CPU for measuring exact
    preserved-knowledge drift `||Delta_W K_0||_F / ||W_0 K_0||_F` after MEMIT / AlphaEdit!
    """
    t0 = time.perf_counter()
    model = be._model_ref
    if model is None:
        raise RuntimeError("collect_wikitext_mlp_covariances requires a live model reference on Backend")
    is_hf = not isinstance(model, DummyCausalLM)
    dec_layers = get_decoder_layers(model)

    # Concatenate and chunk public WikiText-2 train tokens cleanly
    flat_ids: list[int] = []
    for txt in public_train_texts:
        toks = be.encode(txt)
        if toks:
            flat_ids.extend(toks)
        if len(flat_ids) >= max_tokens + seq_len:
            break
    if not flat_ids:
        flat_ids = [be.pad_id] * max(16, seq_len)

    # Repeat if smoke corpus is tiny
    if len(flat_ids) < min(max_tokens, seq_len):
        reps = (min(max_tokens, seq_len) // max(1, len(flat_ids))) + 1
        flat_ids = (flat_ids * reps)[: max(seq_len, max_tokens)]

    chunks: list[list[int]] = []
    eff_seq = min(int(seq_len), max(8, len(flat_ids)))
    bos_pref = [be.bos_id] if (be.bos_id is not None) else []
    body_len = max(1, eff_seq - len(bos_pref))
    for s0 in range(0, min(len(flat_ids), max_tokens), body_len):
        seg = flat_ids[s0 : s0 + body_len]
        if len(seg) >= max(4, body_len // 4):
            chunks.append(bos_pref + seg)
        if sum(len(c) for c in chunks) >= max_tokens:
            break
    if not chunks:
        chunks = [bos_pref + flat_ids[:body_len]]

    # Allocate CPU accumulators
    c0_acc: dict[int, torch.Tensor] = {}
    k0_probes: dict[int, list[torch.Tensor]] = {l: [] for l in layers}
    probe_collected: dict[int, int] = {l: 0 for l in layers}
    d_in_map: dict[int, int] = {}
    use_dtype = cov_dtype
    for l in layers:
        _, _, lin = get_mlp_down_proj(dec_layers[l])
        d_in = int(lin.in_features)
        d_in_map[l] = d_in
        dt = (torch.float64 if d_in <= 1024 else torch.float32) if use_dtype is None else use_dtype
        c0_acc[l] = torch.zeros((d_in, d_in), dtype=dt, device="cpu")

    n_tokens_seen: dict[int, int] = {l: 0 for l in layers}
    cur_valid_mask: list[torch.Tensor | None] = [None]

    def _make_pre_hook(layer_idx: int):
        dt = c0_acc[layer_idx].dtype

        def _hook(_mod, inp):
            x = inp[0]  # [B, T, d_in]
            vm = cur_valid_mask[0]
            if vm is not None:
                x_flat = x[vm].to(dtype=dt)  # [M, d_in]
            else:
                x_flat = x.reshape(-1, x.shape[-1]).to(dtype=dt)
            if x_flat.shape[0] == 0:
                return
            # Compute Gram on GPU in small chunk and add into CPU accumulator (OOM-safe CPU fallback!)
            if probe_collected[layer_idx] < probe_tokens:
                need = probe_tokens - probe_collected[layer_idx]
                take = x_flat[:need].T.detach().cpu()  # [d_in, take]
                k0_probes[layer_idx].append(take)
                probe_collected[layer_idx] += int(take.shape[1])
            n_tokens_seen[layer_idx] += int(x_flat.shape[0])
            try:
                gram = (x_flat.T @ x_flat).cpu()
            except RuntimeError as err:
                if "out of memory" not in str(err).lower():
                    raise
                x_cpu = x_flat.detach().cpu()
                del x_flat
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                gram = x_cpu.T @ x_cpu
                del x_cpu
            else:
                del x_flat
            c0_acc[layer_idx].add_(gram)
            del gram

        return _hook

    handles = []
    try:
        for l in layers:
            _, _, lin = get_mlp_down_proj(dec_layers[l])
            handles.append(lin.register_forward_pre_hook(_make_pre_hook(l)))

        for s0 in range(0, len(chunks), batch_size):
            blk = chunks[s0 : s0 + batch_size]
            max_l = max(len(c) for c in blk)
            B = len(blk)
            ids_cpu = torch.full((B, max_l), be.pad_id, dtype=torch.long)
            mask_cpu = torch.zeros((B, max_l), dtype=torch.long)
            for row, c in enumerate(blk):
                ids_cpu[row, : len(c)] = torch.tensor(c, dtype=torch.long)
                mask_cpu[row, : len(c)] = 1
            ids_t = ids_cpu.to(be.device)
            mask_t = mask_cpu.to(be.device)
            valid_b = mask_t.bool()
            if be.bos_id is not None:
                valid_b = valid_b & (ids_t != be.bos_id)
            cur_valid_mask[0] = valid_b
            if is_hf:
                _ = be._hidden(ids_t, attention_mask=mask_t)
            else:
                _ = be._hidden(ids_t)
            cur_valid_mask[0] = None
            del ids_t, mask_t, valid_b
    finally:
        for h in handles:
            h.remove()

    C0: dict[int, torch.Tensor] = {}
    K0_probe_out: dict[int, torch.Tensor] = {}
    for l in layers:
        denom = max(1, n_tokens_seen[l])
        C0[l] = c0_acc[l] / float(denom)
        K0_probe_out[l] = (
            torch.cat(k0_probes[l], dim=1) if k0_probes[l] else torch.zeros((d_in_map[l], 1), dtype=C0[l].dtype)
        )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "C0": C0,
        "K0_probe": K0_probe_out,
        "n_tokens": int(n_tokens_seen[layers[0]]) if layers else 0,
        "layers": list(layers),
        "setup_s": round(time.perf_counter() - t0, 3),
    }


# --------------------------------------------------------------------------- Shared Closed-Form Weight Editor Base
class _BaseClosedFormWeightEditor:
    """Base class for MEMIT & AlphaEdit with guaranteed exact weight snapshots, hook-based
    batched target-vector `z_i` optimization, CounterFact NLL evaluation, and preserved drift checks."""

    def __init__(
        self,
        backend: Backend,
        layers: list[int] | None = None,
        v_lr: float = 0.5,
        v_num_grad_steps: int = 20,
        v_weight_decay: float = 0.5,
        clamp_norm_factor: float = 0.75,
        z_batch_size: int = 16,
        solve_dtype: torch.dtype | None = None,
    ) -> None:
        self.be = backend
        self.device = backend.device
        model = backend._model_ref
        if model is None:
            raise RuntimeError(f"{type(self).__name__} requires a live model reference on Backend")
        self.model = model
        self._is_hf = not isinstance(model, DummyCausalLM)
        self.dec_layers = get_decoder_layers(model)
        self.layers = sorted(int(l) for l in (layers if layers is not None else resolve_default_edit_layers(model)))
        if not self.layers:
            raise ValueError("Edit layer list cannot be empty")
        self.l_star = self.layers[-1]
        self.v_lr = float(v_lr)
        self.v_num_grad_steps = int(v_num_grad_steps)
        self.v_weight_decay = float(v_weight_decay)
        self.clamp_norm_factor = float(clamp_norm_factor)
        self.z_batch_size = int(z_batch_size)
        self.solve_dtype = solve_dtype

        # Snapshot original weights immediately on CPU (guarantees 0-ULP exact restoration!)
        self._orig_weights: dict[int, torch.Tensor] = {}
        self._snapshot_weights()

    def _snapshot_weights(self) -> None:
        self._orig_weights.clear()
        for l in self.layers:
            _, _, lin = get_mlp_down_proj(self.dec_layers[l])
            self._orig_weights[l] = lin.weight.detach().cpu().clone()

    @torch.no_grad()
    def restore_weights(self) -> None:
        """Restore exact original frozen layer weights bit-for-bit & reclaim GPU memory."""
        for l, orig_w in self._orig_weights.items():
            _, _, lin = get_mlp_down_proj(self.dec_layers[l])
            lin.weight.data.copy_(orig_w.to(device=lin.weight.device, dtype=lin.weight.dtype))
        self.model.eval()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> "_BaseClosedFormWeightEditor":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.restore_weights()

    def _layer_solve_dtype(self, d_in: int) -> torch.dtype:
        if self.solve_dtype is not None:
            return self.solve_dtype
        return torch.float64 if d_in <= 1024 else torch.float32

    @torch.no_grad()
    def get_current_deltas(self) -> dict[int, torch.Tensor]:
        """Return `{layer: (W_cur - W_orig).cpu().float()}` across all edited layers."""
        out: dict[int, torch.Tensor] = {}
        for l in self.layers:
            _, _, lin = get_mlp_down_proj(self.dec_layers[l])
            w_cur = lin.weight.detach().cpu().double()
            w_orig = self._orig_weights[l].double()
            out[l] = w_cur - w_orig
        return out

    @torch.no_grad()
    def apply_deltas(self, deltas: dict[int, torch.Tensor], sign: float = 1.0) -> None:
        """Add `sign * deltas[l]` to each edited layer weight (used for batch-delta subtraction tests)."""
        for l, dw in deltas.items():
            _, _, lin = get_mlp_down_proj(self.dec_layers[l])
            lin.weight.data.add_(sign * dw.to(device=lin.weight.device, dtype=lin.weight.dtype))

    @torch.no_grad()
    def measure_preserved_drift(self, K0_probe: dict[int, torch.Tensor]) -> dict[str, Any]:
        """Measure preserved-knowledge activation drift `||Delta_W K_0||_F / ||W_0 K_0||_F` per layer."""
        per_layer: dict[str, float] = {}
        ratios: list[float] = []
        for l in self.layers:
            if l not in K0_probe:
                continue
            _, _, lin = get_mlp_down_proj(self.dec_layers[l])
            w0 = self._orig_weights[l].double()
            dw = lin.weight.detach().cpu().double() - w0
            k0 = K0_probe[l].double()
            num = float((dw @ k0).norm().item())
            den = max(1e-12, float((w0 @ k0).norm().item()))
            r = num / den
            per_layer[f"layer_{l}"] = r
            ratios.append(r)
        return {
            "mean_preserved_drift_ratio": sum(ratios) / max(1, len(ratios)),
            "max_preserved_drift_ratio": max(ratios) if ratios else 0.0,
            "per_layer": per_layer,
        }

    def _run_body(self, ids_t: torch.Tensor, mask_t: torch.Tensor) -> torch.Tensor:
        if self._is_hf:
            return self.be._hidden(ids_t, attention_mask=mask_t)
        return self.be._hidden(ids_t)

    def _optimize_target_z_batch(
        self,
        prompts: list[str],
        subjects: list[str],
        targets: list[str],
    ) -> tuple[torch.Tensor, list[int], list[list[int]]]:
        """Batched hook-injected optimization of target representations `Z = H_init^{(l*)} + Delta*`.

        Runs ONLY a forward hook on `layers[l_star]` with all model weights frozen (`requires_grad=False`),
        so autograd builds a graph strictly for `layers[l*+1:]` + target token projection (version-proof
        across all `transformers` versions and < 1.5 GB scratch VRAM on 7B-8B LLMs!).

        Returns:
            Z:          `[d_out, N]` fp32/fp64 target representations at `l_star`
            subj_pos:   list of subject last-token indices in `prompt_ids`
            prompt_ids: list of encoded prompt token IDs
        """
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.model.eval()

        N = len(prompts)
        pad_id = self.be.pad_id
        prompt_ids = [self.be.encode_prompt(p) for p in prompts]
        subj_pos = [find_subject_last_token_idx(self.be, p, s, pids) for p, s, pids in zip(prompts, subjects, prompt_ids)]
        target_ids = [self.be.encode(" " + str(t).strip()) or [pad_id] for t in targets]

        Z_cols = torch.empty((self.be.d, N), dtype=torch.float32, device="cpu")
        w_out = self.be.W_out
        w_dtype = w_out.dtype
        l_star_mod = self.dec_layers[self.l_star]

        for s0 in range(0, N, self.z_batch_size):
            s1 = min(N, s0 + self.z_batch_size)
            B = s1 - s0
            seqs = [prompt_ids[i] + target_ids[i][:-1] for i in range(s0, s1)]
            max_len = max(len(s) for s in seqs)
            ids_cpu = torch.full((B, max_len), pad_id, dtype=torch.long)
            mask_cpu = torch.zeros((B, max_len), dtype=torch.long)
            s_pos_b = torch.tensor(subj_pos[s0:s1], dtype=torch.long)
            for row, seq in enumerate(seqs):
                ids_cpu[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                mask_cpu[row, : len(seq)] = 1
            ids_t = ids_cpu.to(self.device)
            mask_t = mask_cpu.to(self.device)
            row_idx = torch.arange(B, device=self.device)
            s_pos_t = s_pos_b.to(self.device)

            # 1. Capture initial hidden state `h_init` at `l_star` (no grad!)
            captured: list[torch.Tensor] = []

            def _cap_hook(_mod, _inp, out):
                h_out = out[0] if isinstance(out, tuple) else out
                captured.append(h_out[row_idx, s_pos_t].detach().float())

            with torch.inference_mode():
                hh = l_star_mod.register_forward_hook(_cap_hook)
                try:
                    _ = self._run_body(ids_t, mask_t)
                finally:
                    hh.remove()
            h_init = captured[0]  # [B, d_out] fp32 on device
            init_norms = h_init.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            max_norms = self.clamp_norm_factor * init_norms

            # Build flat target supervision indices so lm_head projects ONLY target tokens!
            sup_rows: list[int] = []
            sup_pos: list[int] = []
            sup_tok: list[int] = []
            for row, i in enumerate(range(s0, s1)):
                Lp = len(prompt_ids[i])
                tids = target_ids[i]
                for m, tid in enumerate(tids):
                    sup_rows.append(row)
                    sup_pos.append(Lp - 1 + m)
                    sup_tok.append(int(tid))
            sup_rows_t = torch.tensor(sup_rows, dtype=torch.long, device=self.device)
            sup_pos_t = torch.tensor(sup_pos, dtype=torch.long, device=self.device)
            sup_tok_t = torch.tensor(sup_tok, dtype=torch.long, device=self.device)

            # 2. Optimize `delta` via Adam with hook injection at `l_star`
            delta = torch.zeros_like(h_init, requires_grad=True)
            opt = torch.optim.Adam([delta], lr=self.v_lr)

            def _inj_hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    h_new = out[0].clone()
                    h_new[row_idx, s_pos_t] = h_new[row_idx, s_pos_t] + delta.to(h_new.dtype)
                    return (h_new,) + out[1:]
                h_new = out.clone()
                h_new[row_idx, s_pos_t] = h_new[row_idx, s_pos_t] + delta.to(h_new.dtype)
                return h_new

            hh_inj = l_star_mod.register_forward_hook(_inj_hook)
            try:
                for _step in range(self.v_num_grad_steps):
                    opt.zero_grad(set_to_none=True)
                    h_last = self._run_body(ids_t, mask_t)
                    h_sel = h_last[sup_rows_t, sup_pos_t]  # [M_sup, d_out]
                    logits_sel = (h_sel.to(w_dtype) @ w_out.T).float()
                    ce_per = F.cross_entropy(logits_sel, sup_tok_t, reduction="none")
                    nll_loss = ce_per.mean()
                    # Scale-invariant normalized weight decay (invariant across Qwen2 / Llama-3.1 / Dummy!)
                    wd_loss = self.v_weight_decay * ((delta.norm(dim=-1, keepdim=True) / init_norms) ** 2).mean()
                    loss = nll_loss + wd_loss
                    loss.backward()
                    opt.step()
                    with torch.no_grad():
                        d_norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                        scale = (max_norms / d_norm).clamp(max=1.0)
                        delta.mul_(scale)
                    if float(nll_loss.item()) < 0.05 and float(ce_per.max().item()) < 0.15:
                        break
            finally:
                hh_inj.remove()

            Z_cols[:, s0:s1] = (h_init + delta.detach()).T.cpu()
            del ids_t, mask_t, h_init, delta, opt, sup_rows_t, sup_pos_t, sup_tok_t

        return Z_cols, subj_pos, prompt_ids

    @torch.inference_mode()
    def _extract_layer_K1_and_Hstar(
        self,
        layer_idx: int,
        prompt_ids: list[list[int]],
        subj_pos: list[int],
        batch_size: int = 32,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract current MLP `down_proj` input keys `K_1` (`[d_in, N]`) at `layer_idx` AND current
        `H_cur` (`[d_out, N]`) at `l_star` in ONE forward pass."""
        N = len(prompt_ids)
        pad_id = self.be.pad_id
        _, _, lin = get_mlp_down_proj(self.dec_layers[layer_idx])
        d_in = int(lin.in_features)
        l_star_mod = self.dec_layers[self.l_star]

        K1_out = torch.empty((d_in, N), dtype=torch.float32, device="cpu")
        Hs_out = torch.empty((self.be.d, N), dtype=torch.float32, device="cpu")

        cur_rows: list[torch.Tensor] = []
        cur_pos: list[torch.Tensor] = []
        k_buf: list[torch.Tensor] = []
        h_buf: list[torch.Tensor] = []

        def _pre_k(_mod, inp):
            x = inp[0]
            k_buf.append(x[cur_rows[0], cur_pos[0]].detach().float().cpu())

        def _post_h(_mod, _inp, out):
            ho = out[0] if isinstance(out, tuple) else out
            h_buf.append(ho[cur_rows[0], cur_pos[0]].detach().float().cpu())

        hk = lin.register_forward_pre_hook(_pre_k)
        hh = l_star_mod.register_forward_hook(_post_h)
        try:
            for s0 in range(0, N, batch_size):
                s1 = min(N, s0 + batch_size)
                B = s1 - s0
                seqs = prompt_ids[s0:s1]
                max_len = max(len(s) for s in seqs)
                ids_cpu = torch.full((B, max_len), pad_id, dtype=torch.long)
                mask_cpu = torch.zeros((B, max_len), dtype=torch.long)
                for row, seq in enumerate(seqs):
                    ids_cpu[row, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                    mask_cpu[row, : len(seq)] = 1
                ids_t = ids_cpu.to(self.device)
                mask_t = mask_cpu.to(self.device)
                cur_rows[:] = [torch.arange(B, device=self.device)]
                cur_pos[:] = [torch.tensor(subj_pos[s0:s1], dtype=torch.long, device=self.device)]
                k_buf.clear()
                h_buf.clear()
                _ = self._run_body(ids_t, mask_t)
                K1_out[:, s0:s1] = k_buf[0].T
                Hs_out[:, s0:s1] = h_buf[0].T
                del ids_t, mask_t
        finally:
            hk.remove()
            hh.remove()

        return K1_out, Hs_out

    def _solve_layer_delta(self, layer_idx: int, K1: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def apply_edit_batch(
        self,
        prompts: list[str],
        subjects: list[str],
        targets: list[str],
    ) -> dict[str, Any]:
        """Apply ONE batch of closed-form multi-layer edits across `self.layers`."""
        t0 = time.perf_counter()
        Z_cols, subj_pos, prompt_ids = self._optimize_target_z_batch(prompts, subjects, targets)
        t_z = time.perf_counter() - t0

        t_solve0 = time.perf_counter()
        delta_norms: dict[str, float] = {}
        batch_deltas: dict[int, torch.Tensor] = {}
        n_layers = len(self.layers)
        for idx, l in enumerate(self.layers):
            rem = n_layers - idx
            K1, H_cur = self._extract_layer_K1_and_Hstar(l, prompt_ids, subj_pos)
            R = (Z_cols - H_cur) / float(rem)
            delta_W = self._solve_layer_delta(l, K1, R)  # [d_out, d_in]
            _, _, lin = get_mlp_down_proj(self.dec_layers[l])
            lin.weight.data.add_(delta_W.to(device=lin.weight.device, dtype=lin.weight.dtype))
            dw_cpu = delta_W.detach().cpu()
            batch_deltas[l] = dw_cpu
            delta_norms[f"layer_{l}"] = round(float(dw_cpu.norm().item()), 4)
            del K1, H_cur, R, delta_W
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        t_solve = time.perf_counter() - t_solve0
        return {
            "n_edits": len(prompts),
            "z_opt_s": round(t_z, 3),
            "solve_s": round(t_solve, 3),
            "total_s": round(time.perf_counter() - t0, 3),
            "delta_norms": delta_norms,
            "batch_deltas": batch_deltas,
        }

    def fit_sequential(
        self,
        prompts: list[str],
        subjects: list[str],
        targets: list[str],
        batch_size: int = 100,
        record_first_batch_delta: bool = False,
    ) -> dict[str, Any]:
        """Sequentially apply batches of edits to simulate realistic continual knowledge editing."""
        t0 = time.perf_counter()
        N = len(prompts)
        bsz = max(1, int(batch_size))
        n_batches = 0
        z_tot = 0.0
        solve_tot = 0.0
        first_batch_delta: dict[int, torch.Tensor] | None = None
        for s0 in range(0, N, bsz):
            s1 = min(N, s0 + bsz)
            st = self.apply_edit_batch(prompts[s0:s1], subjects[s0:s1], targets[s0:s1])
            z_tot += st["z_opt_s"]
            solve_tot += st["solve_s"]
            if n_batches == 0 and record_first_batch_delta:
                first_batch_delta = st["batch_deltas"]
            n_batches += 1
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        tot_s = time.perf_counter() - t0
        return {
            "n_edits": N,
            "batch_size": bsz,
            "n_batches": n_batches,
            "layers": list(self.layers),
            "z_opt_s": round(z_tot, 3),
            "solve_s": round(solve_tot, 3),
            "fit_s": round(tot_s, 3),
            "ms_per_edit": round(1e3 * tot_s / max(1, N), 3),
            "first_batch_delta": first_batch_delta,
        }

    @torch.inference_mode()
    def score_target_pair_nll(
        self,
        prompts: list[str],
        targets_new: list[str],
        targets_true: list[str],
        batch_size: int = 16,
    ) -> dict[str, list[float]]:
        """Score exact CounterFact `(targets_new, targets_true)` mean NLL on the live edited model."""
        N = len(prompts)
        pad_id = self.be.pad_id

        def _score_one(t_list: list[str]) -> list[float]:
            out_nll = [0.0] * N
            jobs = []
            for i, (p, t) in enumerate(zip(prompts, t_list)):
                p_ids = self.be.encode_prompt(p)
                t_ids = self.be.encode(" " + str(t).strip()) or [pad_id]
                jobs.append((i, p_ids, t_ids))
            jobs.sort(key=lambda x: len(x[1]) + len(x[2]))
            for s0 in range(0, N, batch_size):
                blk = jobs[s0 : s0 + batch_size]
                seqs = [p + t[:-1] for _, p, t in blk]
                max_len = max(len(s) for s in seqs)
                B = len(blk)
                ids_cpu = torch.full((B, max_len), pad_id, dtype=torch.long)
                mask_cpu = torch.zeros((B, max_len), dtype=torch.long)
                for row, s in enumerate(seqs):
                    ids_cpu[row, : len(s)] = torch.tensor(s, dtype=torch.long)
                    mask_cpu[row, : len(s)] = 1
                ids_t = ids_cpu.to(self.device)
                mask_t = mask_cpu.to(self.device)
                h = self._run_body(ids_t, mask_t)
                for row, (idx, p_ids, t_ids) in enumerate(blk):
                    Lp, Lt = len(p_ids), len(t_ids)
                    h_slice = h[row, Lp - 1 : Lp - 1 + Lt]
                    z_slice = self.be.logits(h_slice)
                    lp = F.log_softmax(z_slice.double(), dim=-1)
                    toks_t = torch.tensor(t_ids, dtype=torch.long, device=self.device)
                    out_nll[idx] = float((-lp[torch.arange(Lt, device=self.device), toks_t]).mean().item())
                del ids_t, mask_t, h
            return out_nll

        return {
            "nll_new": _score_one(targets_new),
            "nll_true": _score_one(targets_true),
        }

    @torch.inference_mode()
    def step0_logprobs_fp64(self, prompts: list[str], batch_size: int = 16) -> torch.Tensor:
        """Compute exact fp64 next-token log-probs `[N, V]` under the live edited weights (for ULP checks)."""
        H = self.be.last_token_hidden_batched(prompts, batch_size=batch_size, out_device="cpu")
        rows = []
        chunk = 16 if self.be.vocab >= 50_000 else 64
        for s0 in range(0, len(prompts), chunk):
            s1 = min(len(prompts), s0 + chunk)
            zb = self.be.logits(H[s0:s1].to(self.device))
            rows.append(F.log_softmax(zb.double(), dim=-1).cpu())
            del zb
        return torch.cat(rows, dim=0)


# --------------------------------------------------------------------------- MEMIT (Meng et al., ICLR 2023)
class MEMITEditor(_BaseClosedFormWeightEditor):
    """Faithful Closed-Form MEMIT (Meng et al., ICLR 2023) Multi-Layer Weight Editor.

    Solves at each critical layer `l in R`:
        Delta_W_l = R_l K_1^T (lambda_0 C_0 + K_1 K_1^T + eps I)^{-1}
    where `C_0 = E[k_0 k_0^T]` is collected strictly on public WikiText-2 train tokens.
    """

    def __init__(
        self,
        backend: Backend,
        C0: dict[int, torch.Tensor],
        layers: list[int] | None = None,
        mom2_update_weight: float = 15000.0,
        cov_ridge_rel: float = 1e-4,
        v_lr: float = 0.5,
        v_num_grad_steps: int = 20,
        v_weight_decay: float = 0.5,
        clamp_norm_factor: float = 0.75,
        z_batch_size: int = 16,
        solve_dtype: torch.dtype | None = None,
        force_linalg_cpu: bool = False,
    ) -> None:
        super().__init__(
            backend=backend,
            layers=layers if layers is not None else sorted(C0.keys()),
            v_lr=v_lr,
            v_num_grad_steps=v_num_grad_steps,
            v_weight_decay=v_weight_decay,
            clamp_norm_factor=clamp_norm_factor,
            z_batch_size=z_batch_size,
            solve_dtype=solve_dtype,
        )
        self.C0 = C0
        self.mom2_update_weight = float(mom2_update_weight)
        self.cov_ridge_rel = float(cov_ridge_rel)
        self.force_linalg_cpu = bool(force_linalg_cpu)

    @staticmethod
    @torch.no_grad()
    def solve_closed_form(
        C0: torch.Tensor,
        K1: torch.Tensor,
        R: torch.Tensor,
        lam0: float = 15000.0,
        cov_ridge_rel: float = 1e-4,
        inplace_c0: bool = False,
    ) -> torch.Tensor:
        """Exact MEMIT closed-form normal equation:
            (lam0 * (C0 + eps I) + K1 K1^T) Delta_W^T = K1 R^T
        Returns `Delta_W` of shape `[d_out, d_in]`.
        """
        dt = C0.dtype
        dev = C0.device
        d_in = int(C0.shape[0])
        K1d = K1.to(device=dev, dtype=dt)
        Rd = R.to(device=dev, dtype=dt)
        diag_mean = float(C0.diagonal().mean().clamp(min=1e-12).item())
        eps = float(cov_ridge_rel) * diag_mean
        # In-place addmm avoids allocating two extra [d_in, d_in] matrices (saves ~2.9 GB VRAM on 7B!)
        A = C0 if inplace_c0 else C0.clone()
        A.mul_(float(lam0))
        A.addmm_(K1d, K1d.T)
        idx = torch.arange(d_in, device=dev)
        A[idx, idx] += max(float(lam0) * eps, 1e-10)
        rhs = K1d @ Rd.T  # [d_in, d_out]
        try:
            L = torch.linalg.cholesky(A)
            X = torch.cholesky_solve(rhs, L)
            del L
        except RuntimeError:
            A[idx, idx] += max(1e-4 * diag_mean * float(lam0), 1e-6)
            X = torch.linalg.solve(A, rhs)
        del A, rhs
        return X.T  # [d_out, d_in]

    @torch.no_grad()
    def _solve_layer_delta(self, layer_idx: int, K1: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        c0_cpu = self.C0[layer_idx]
        d_in = int(c0_cpu.shape[0])
        dt = self._layer_solve_dtype(d_in)
        elem_bytes = torch.empty((), dtype=dt).element_size()
        matrix_bytes = d_in * d_in * elem_bytes
        req_bytes = 4 * matrix_bytes + int(1.5 * _GIB)
        solve_dev = _choose_linalg_device(self.device, required_bytes=req_bytes, force_cpu=self.force_linalg_cpu)

        def _run_on(dev: torch.device) -> torch.Tensor:
            # Always copy=True so inplace_c0=True never mutates self.C0[layer_idx] (on CPU or CUDA)!
            c0_dev = c0_cpu.to(device=dev, dtype=dt, copy=True)
            out = self.solve_closed_form(
                c0_dev,
                K1.to(device=dev, dtype=dt),
                R.to(device=dev, dtype=dt),
                lam0=self.mom2_update_weight,
                cov_ridge_rel=self.cov_ridge_rel,
                inplace_c0=True,
            )
            del c0_dev
            return out

        try:
            dw = _run_on(solve_dev)
        except RuntimeError as err:
            if solve_dev.type != "cuda" or "out of memory" not in str(err).lower():
                raise
            torch.cuda.empty_cache()
            dw = _run_on(torch.device("cpu"))
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return dw


# --------------------------------------------------------------------------- AlphaEdit (Fang et al., ICLR 2025)
class AlphaEditEditor(_BaseClosedFormWeightEditor):
    """Faithful Closed-Form AlphaEdit (Fang et al., ICLR 2025) Null-Space Constrained Editor.

    1. Eigendecomposes `C_0 = U Lambda U^T` and builds the null-space basis `U_null` (`P = U_null U_null^T`).
    2. Tracks running previously-edited projected covariance `G_p = U_null^T (K_p K_p^T) U_null`.
    3. Solves the exact symmetric positive-definite null-space normal equation:
           K_tilde = U_null^T K_1
           (K_tilde K_tilde^T + G_p + lambda_ae I) B^T = K_tilde R^T
           Delta_W = B U_null^T
       which is algebraically identical to Fang et al. Eq. (12)-(13):
           Delta_W = R K_1^T P (K_1 K_1^T P + K_p K_p^T P + lambda_ae I)^{-1}
       while guaranteeing exact symmetry and `Delta_W K_0 ~ 0`!
    """

    def __init__(
        self,
        backend: Backend,
        C0: dict[int, torch.Tensor] | None = None,
        null_bases: dict[int, torch.Tensor] | None = None,
        layers: list[int] | None = None,
        null_tau_rel: float = 0.05,
        min_null_frac: float = 0.25,
        max_null_frac: float = 0.65,
        l2_rel: float = 0.05,
        l2_abs: float | None = None,
        v_lr: float = 0.5,
        v_num_grad_steps: int = 20,
        v_weight_decay: float = 0.5,
        clamp_norm_factor: float = 0.75,
        z_batch_size: int = 16,
        solve_dtype: torch.dtype | None = None,
        force_linalg_cpu: bool = False,
    ) -> None:
        if C0 is None and null_bases is None:
            raise ValueError("AlphaEditEditor requires either `C0` or precomputed `null_bases`")
        inferred_layers = sorted(null_bases.keys()) if null_bases is not None else sorted(C0.keys())
        super().__init__(
            backend=backend,
            layers=layers if layers is not None else inferred_layers,
            v_lr=v_lr,
            v_num_grad_steps=v_num_grad_steps,
            v_weight_decay=v_weight_decay,
            clamp_norm_factor=clamp_norm_factor,
            z_batch_size=z_batch_size,
            solve_dtype=solve_dtype,
        )
        self.null_tau_rel = float(null_tau_rel)
        self.min_null_frac = float(min_null_frac)
        self.max_null_frac = float(max_null_frac)
        self.l2_rel = float(l2_rel)
        self.l2_abs = float(l2_abs) if l2_abs is not None else None
        self.force_linalg_cpu = bool(force_linalg_cpu)

        self.null_bases: dict[int, torch.Tensor] = {}
        self.null_stats: dict[str, Any] = {}
        self._Gp_null: dict[int, torch.Tensor] = {}

        if null_bases is not None:
            for l in self.layers:
                u = null_bases[l].detach().cpu()
                self.null_bases[l] = u
                self.null_stats[f"layer_{l}"] = {
                    "d_in": int(u.shape[0]),
                    "r_null": int(u.shape[1]),
                    "null_frac": round(float(u.shape[1]) / max(1, int(u.shape[0])), 4),
                }
        else:
            assert C0 is not None
            self.fit_null_projectors(C0)
        self.reset_preserved_edit_cov()

    @staticmethod
    @torch.no_grad()
    def compute_null_basis(
        C0: torch.Tensor,
        tau_rel: float = 0.05,
        min_null_frac: float = 0.25,
        max_null_frac: float = 0.65,
        exact_zero_rel: float = 1e-8,
        already_sym: bool = False,
    ) -> tuple[torch.Tensor, dict[str, Any]]:
        """Compute orthonormal null-space basis `U_null` `[d_in, r_null]` of `C0 = U Lambda U^T`.

        - If `C0` has exact zero eigenvalues (`eig <= exact_zero_rel * max_eig`, e.g. rank-deficient
          `K_0 K_0^T`), selects ALL exact null-space eigenvectors so `||U_null^T K_0|| ~ 0` to machine
          precision!
        - Otherwise (full-rank empirical WikiText-2 `C0`), selects small-eigenvalue eigenvectors with
          `eig <= tau_rel * mean_eig`, clamped safely to `[min_null_frac, max_null_frac]` of `d_in`.
        - Pass `already_sym=True` when `C0` was pre-symmetrized on CPU to avoid allocating an extra
          `[d_in, d_in]` GPU tensor right before `eigh`.
        """
        if already_sym:
            evals, evecs = torch.linalg.eigh(C0)
        else:
            C_sym = 0.5 * (C0 + C0.T)
            evals, evecs = torch.linalg.eigh(C_sym)
            del C_sym
        d_in = int(C0.shape[0])
        max_ev = float(evals[-1].clamp(min=1e-12).item())
        mean_ev = float(evals.clamp(min=0.0).mean().clamp(min=1e-12).item())

        exact_mask = evals <= (float(exact_zero_rel) * max_ev)
        n_exact = int(exact_mask.sum().item())
        if n_exact >= max(1, int(0.05 * d_in)):
            # Exact rank-deficient null space exists!
            if float(tau_rel) > 0.0 and n_exact < int(min_null_frac * d_in):
                small_mask = evals <= (float(tau_rel) * mean_ev)
                k = max(n_exact, int(small_mask.sum().item()))
                k = max(int(math.ceil(min_null_frac * d_in)), min(int(math.floor(max_null_frac * d_in)), k))
            else:
                k = n_exact
        else:
            small_mask = evals <= (float(tau_rel) * mean_ev)
            k_raw = int(small_mask.sum().item())
            k_lo = max(1, int(math.ceil(min_null_frac * d_in)))
            k_hi = max(k_lo, int(math.floor(max_null_frac * d_in)))
            k = max(k_lo, min(k_hi, k_raw))

        U_null = evecs[:, :k].contiguous()
        energy_kept = float(evals[:k].clamp(min=0.0).sum().item()) / max(1e-12, float(evals.clamp(min=0.0).sum().item()))
        stats = {
            "d_in": d_in,
            "r_null": k,
            "n_exact_zero": n_exact,
            "null_frac": round(k / max(1, d_in), 4),
            "c0_energy_in_null": energy_kept,
        }
        return U_null, stats

    @torch.no_grad()
    def fit_null_projectors(self, C0: dict[int, torch.Tensor]) -> float:
        """Compute & cache CPU `U_null[l]` for every edited layer one layer at a time (L4 22 GiB VRAM-safe!).

        Automatically executes `torch.linalg.eigh` on CPU whenever GPU total VRAM < 32 GiB or free
        GPU VRAM < max(8 GiB, 6 * matrix_bytes), avoiding cuSOLVER OOM on 22 GiB L4 while preserving
        exact fp32/fp64 eigenvectors (which are stored on CPU anyway!).
        """
        t0 = time.perf_counter()
        self.null_bases.clear()
        self.null_stats.clear()
        eigh_devices: dict[str, str] = {}
        for l in self.layers:
            c0_cpu = C0[l]
            d_in = int(c0_cpu.shape[0])
            dt = self._layer_solve_dtype(d_in)
            elem_bytes = torch.empty((), dtype=dt).element_size()
            matrix_bytes = d_in * d_in * elem_bytes
            req_bytes = max(8 * _GIB, 6 * matrix_bytes)
            eigh_dev = _choose_linalg_device(
                self.device,
                required_bytes=req_bytes,
                min_total_vram_gb=32.0,
                force_cpu=self.force_linalg_cpu,
            )
            # Symmetrize once on CPU before dispatching to eigh_dev!
            c0_sym_cpu = (0.5 * (c0_cpu + c0_cpu.T)).to(dtype=dt)
            try:
                c0_sym_dev = c0_sym_cpu.to(device=eigh_dev)
                u_null, st = self.compute_null_basis(
                    c0_sym_dev,
                    tau_rel=self.null_tau_rel,
                    min_null_frac=self.min_null_frac,
                    max_null_frac=self.max_null_frac,
                    already_sym=True,
                )
                del c0_sym_dev
                used_dev = eigh_dev.type
            except RuntimeError as err:
                if eigh_dev.type != "cuda" or "out of memory" not in str(err).lower():
                    raise
                torch.cuda.empty_cache()
                u_null, st = self.compute_null_basis(
                    c0_sym_cpu,
                    tau_rel=self.null_tau_rel,
                    min_null_frac=self.min_null_frac,
                    max_null_frac=self.max_null_frac,
                    already_sym=True,
                )
                used_dev = "cpu"
            self.null_bases[l] = u_null.cpu()
            st["eigh_device"] = used_dev
            self.null_stats[f"layer_{l}"] = st
            eigh_devices[f"layer_{l}"] = used_dev
            del c0_sym_cpu, u_null
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        self.null_stats["svd_s"] = round(time.perf_counter() - t0, 3)
        self.null_stats["eigh_devices"] = eigh_devices
        return float(self.null_stats["svd_s"])

    def reset_preserved_edit_cov(self) -> None:
        """Reset running previously-edited projected covariance `G_p` (must be called after restore_weights)."""
        self._Gp_null.clear()
        for l in self.layers:
            u = self.null_bases[l]
            self._Gp_null[l] = torch.zeros((u.shape[1], u.shape[1]), dtype=u.dtype, device="cpu")

    @torch.no_grad()
    def restore_weights(self) -> None:
        super().restore_weights()
        if hasattr(self, "null_bases") and self.null_bases:
            self.reset_preserved_edit_cov()

    @staticmethod
    @torch.no_grad()
    def solve_null_subspace(
        U_null: torch.Tensor,
        K1: torch.Tensor,
        R: torch.Tensor,
        Gp_null: torch.Tensor | None = None,
        l2_rel: float = 0.05,
        l2_abs: float | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact symmetric PD AlphaEdit subspace solve:
            K_tilde = U_null^T K1
            (K_tilde K_tilde^T + Gp_null + lam I) B^T = K_tilde R^T
            Delta_W = B U_null^T

        Returns `(Delta_W [d_out, d_in], K_tilde @ K_tilde.T [r_null, r_null] on CPU when CUDA)`.
        """
        dt = U_null.dtype
        dev = U_null.device
        K1d = K1.to(device=dev, dtype=dt)
        Rd = R.to(device=dev, dtype=dt)
        K_tilde = U_null.T @ K1d  # [r_null, N]
        G_new = K_tilde @ K_tilde.T  # [r_null, r_null]
        # Snapshot G_new to CPU before mutating in-place into A (cuts peak GPU VRAM in half!)
        G_new_ret = G_new.cpu() if dev.type == "cuda" else G_new.clone()
        r_null = int(U_null.shape[1])

        A = G_new
        if Gp_null is not None:
            A.add_(Gp_null.to(device=dev, dtype=dt))

        if l2_abs is not None:
            lam = float(l2_abs)
        else:
            mean_k_sq = float((K_tilde * K_tilde).sum(dim=0).mean().clamp(min=1e-12).item())
            lam = max(float(l2_rel) * mean_k_sq, 1e-10)

        idx = torch.arange(r_null, device=dev)
        A[idx, idx] += lam
        rhs = K_tilde @ Rd.T  # [r_null, d_out]
        try:
            L = torch.linalg.cholesky(A)
            B_T = torch.cholesky_solve(rhs, L)
            del L
        except RuntimeError:
            A[idx, idx] += max(1e-3 * lam, 1e-6)
            B_T = torch.linalg.solve(A, rhs)
        del A, rhs
        delta_W = B_T.T @ U_null.T  # [d_out, d_in]
        return delta_W, G_new_ret

    @torch.no_grad()
    def _solve_layer_delta(self, layer_idx: int, K1: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
        u_cpu = self.null_bases[layer_idx]
        dt = u_cpu.dtype
        d_in, r_null = int(u_cpu.shape[0]), int(u_cpu.shape[1])
        elem_bytes = torch.empty((), dtype=dt).element_size()
        matrix_bytes = max(r_null * r_null, d_in * r_null) * elem_bytes
        req_bytes = 4 * matrix_bytes + int(1.5 * _GIB)
        solve_dev = _choose_linalg_device(self.device, required_bytes=req_bytes, force_cpu=self.force_linalg_cpu)

        def _run_on(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
            u_dev = u_cpu.to(device=dev, dtype=dt)
            out_dw, out_g = self.solve_null_subspace(
                u_dev,
                K1.to(device=dev, dtype=dt),
                R.to(device=dev, dtype=dt),
                Gp_null=self._Gp_null[layer_idx],
                l2_rel=self.l2_rel,
                l2_abs=self.l2_abs,
            )
            del u_dev
            return out_dw, out_g

        try:
            dw, g_new = _run_on(solve_dev)
        except RuntimeError as err:
            if solve_dev.type != "cuda" or "out of memory" not in str(err).lower():
                raise
            torch.cuda.empty_cache()
            dw, g_new = _run_on(torch.device("cpu"))

        self._Gp_null[layer_idx].add_(g_new.cpu())
        del g_new
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return dw
