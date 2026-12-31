"""Plug-in EB-CME sidecar for frozen causal LMs (HF `Qwen/Qwen2.5-*`, `SmolLM2-*`, or built-in dummy transformer).

Supports v1 last-layer EB-CME, v2 mid+last pooling, and v3 1-pass multi-mid-layer (0.50L, 0.625L, 0.75L)
+ Hybrid LLM-Surprisal Entity + 1-Pass Terminal Cylinder Yoneda-Fisher feature extraction (0 extra forwards!).
"""
from __future__ import annotations

import gc
import re
import torch
import torch.nn as nn
import torch.nn.functional as F

from .cme import EmpiricalBayesCME

_SP_BYTE_TOKEN_RE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")

# Deterministic multi-byte BPE-like merges for CPU cross-tokenizer smoke tests (V_A != V_B)
_DUMMY_BPE_MERGES: tuple[bytes, ...] = (
    b"Fact", b": ", b"the ", b" of ", b" is", b"capital", b"color", b"mascot",
    b"currency", b"founder", b"river", b"anthem", b"emblem", b"Par", b"ris",
    b"Lon", b"don", b"Tok", b"yo", b"Ber", b"lin", b"Rom", b"Cai", b"ro",
    b"red", b"blu", b"gre", b"bla", b"whi", b"gol", b"sil", b"ver",
    b"dog", b"cat", b"hor", b"lio", b"tig", b"eag", b"sto", b"bre",
    b"app", b"mus", b"win", b"sum", b"cof", b"pap", b"gla", b"iro",
    b"sal", b" Pa", b" Lo", b" To", b" Be", b" Ro", b" Ca", b" re",
    b" bl", b" gr", b" go", b" si", b" do", b" ca", b" ea", b" st",
    b" Port", b" Royal", b" New", b" Zea", b"land", b" ced", b"ar",
)


def _gpt2_bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


_GPT2_U2B = {v: k for k, v in _gpt2_bytes_to_unicode().items()}


def build_hf_token_byte_tables(tok, vocab_size: int) -> tuple[list[bytes], dict[bytes, list[int]]]:
    """Build exact token_id -> UTF-8 bytes and bytes -> [token_ids] tables in < 0.2s.

    Supports GPT-2/tiktoken byte-level BPE (Qwen2.5, Llama-3.1, SmolLM2) AND SentencePiece
    tokenizers with `▁` spaces and `<0xHH>` raw byte fallback tokens (Mistral-v0.3, Llama-2).
    """
    tid_to_bytes: list[bytes] = [b""] * vocab_size
    byte_to_tids: dict[bytes, list[int]] = {}
    vocab = tok.get_vocab()
    special_ids = set(getattr(tok, "all_special_ids", []) or [])
    for tok_str, tid in vocab.items():
        if not (0 <= tid < vocab_size) or tid in special_ids:
            continue
        m_byte = _SP_BYTE_TOKEN_RE.match(tok_str)
        if m_byte is not None:
            b = bytes([int(m_byte.group(1), 16)])
        elif all(ch in _GPT2_U2B for ch in tok_str):
            b = bytes(_GPT2_U2B[ch] for ch in tok_str)
        else:
            b = tok_str.replace("▁", " ").encode("utf-8", errors="ignore")
        tid_to_bytes[tid] = b
        if b:
            byte_to_tids.setdefault(b, []).append(tid)
    return tid_to_bytes, byte_to_tids


class DummyCausalLM(nn.Module):
    """Tiny deterministic causal transformer stub (d=64, vocab=128) for CPU smoke tests — no downloads."""

    def __init__(
        self,
        d: int = 64,
        vocab: int = 128,
        n_layer: int = 2,
        n_head: int = 4,
        max_len: int = 2048,
        seed: int = 0,
        shared_seed: int | None = None,
    ):
        super().__init__()
        torch.manual_seed(seed)
        self.emb, self.pos = nn.Embedding(vocab, d), nn.Embedding(max_len, d)
        self.head = nn.Linear(d, vocab, bias=False)
        nn.init.normal_(self.emb.weight, std=0.5)
        nn.init.normal_(self.pos.weight, std=0.05)
        nn.init.normal_(self.head.weight, std=d ** -0.5)
        if shared_seed is not None:
            g_sh = torch.Generator().manual_seed(shared_seed)
            d_lat = min(32, d)
            lat = torch.randn(vocab, d_lat, generator=g_sh)
            plat = torch.randn(max_len, d_lat, generator=g_sh) * 0.05
            g_loc = torch.Generator().manual_seed(seed + 101)
            Q, _ = torch.linalg.qr(torch.randn(d, d_lat, generator=g_loc))
            with torch.no_grad():
                self.emb.weight.copy_(lat @ Q.T * 0.8 + 0.05 * self.emb.weight)
                self.pos.weight.copy_(plat @ Q.T)
        self.layers = nn.ModuleList(
            [
                nn.TransformerEncoderLayer(d, n_head, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
                for _ in range(n_layer)
            ]
        )
        self.norm = nn.LayerNorm(d)
        if shared_seed is not None:
            for p in self.layers.parameters():
                if p.ndim >= 2:
                    nn.init.normal_(p, std=0.04)

    def _embed_causal(self, ids: torch.Tensor) -> torch.Tensor:
        T = ids.shape[1]
        x = self.emb(ids) + self.pos(torch.arange(T, device=ids.device))[None]
        w = torch.exp(-0.25 * torch.arange(T, device=ids.device).float())
        M = torch.tril(
            w[(torch.arange(T, device=ids.device)[:, None] - torch.arange(T, device=ids.device)[None]).clamp(min=0)]
        )
        return 0.5 * x + 0.5 * (M / M.sum(-1, keepdim=True)) @ x

    def forward_with_multi_mid(self, ids: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        T = ids.shape[1]
        x0 = self._embed_causal(ids)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=ids.device)
        mids = [x0]
        x = x0
        for layer in self.layers:
            x = layer(x, src_mask=mask, is_causal=True)
            mids.append(x)
        # Return 3 mid-layer states + final normed hidden state
        while len(mids) < 3:
            mids.append(x)
        return mids[:3], self.norm(x)

    def forward_with_mid(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mids, h_last = self.forward_with_multi_mid(ids)
        mid_idx = max(0, min(len(mids) - 1, len(self.layers) // 2))
        return mids[mid_idx], h_last

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        _, h_last = self.forward_with_mid(ids)
        return h_last


class Backend:
    """Uniform frozen-LM interface: `.hidden(ids)` -> fp32 [B, T, d], `.W_out` fp32 [V, d], `.encode(text)`."""

    def __init__(
        self,
        hidden_fn,
        W_out: torch.Tensor,
        encode,
        name: str,
        device,
        mid_last_fn=None,
        multi_mid_last_fn=None,
        tid_to_bytes: list[bytes] | None = None,
        byte_to_tids: dict[bytes, list[int]] | None = None,
        pad_id: int = 0,
        bos_id: int | None = None,
        eos_ids: frozenset[int] | set[int] | list[int] | None = None,
        _model_ref=None,
        _tokenizer=None,
    ) -> None:
        self._hidden = hidden_fn
        self._mid_last = mid_last_fn
        self._multi_mid_last = multi_mid_last_fn
        self.W_out = W_out
        self.encode = encode
        self.name = name
        self.device = torch.device(device)
        self.vocab, self.d = W_out.shape
        self.pad_id = int(pad_id)
        self.bos_id = int(bos_id) if bos_id is not None else None
        self.eos_ids: frozenset[int] = frozenset(int(x) for x in (eos_ids or ()))
        self._model_ref = _model_ref
        self._tokenizer = _tokenizer
        if tid_to_bytes is None or byte_to_tids is None:
            t2b = [bytes([i]) if i < 128 else b"" for i in range(self.vocab)]
            b2t: dict[bytes, list[int]] = {}
            for i, b in enumerate(t2b):
                if b:
                    b2t.setdefault(b, []).append(i)
            self._tid_to_bytes, self._byte_to_tids = t2b, b2t
        else:
            self._tid_to_bytes, self._byte_to_tids = tid_to_bytes, byte_to_tids

    @classmethod
    def dummy(
        cls,
        d: int = 64,
        vocab: int = 128,
        seed: int = 0,
        device: str = "cpu",
        shared_seed: int | None = None,
        tokenizer_mode: str = "byte",
    ) -> "Backend":
        if tokenizer_mode == "bpe_like":
            merges = _DUMMY_BPE_MERGES
            eff_vocab = max(vocab, 128 + len(merges))
            model = DummyCausalLM(d=d, vocab=eff_vocab, seed=seed, shared_seed=shared_seed).to(device).eval()
            t2b = [bytes([i]) for i in range(128)] + list(merges)
            if len(t2b) < eff_vocab:
                t2b.extend([b""] * (eff_vocab - len(t2b)))
            b2t: dict[bytes, list[int]] = {}
            for i, b in enumerate(t2b):
                if b:
                    b2t.setdefault(b, []).append(i)
            merge_sorted = sorted([(m, 128 + idx) for idx, m in enumerate(merges)], key=lambda x: -len(x[0]))

            def enc_bpe(s: str) -> list[int]:
                raw = s.encode("utf-8", errors="ignore")
                out: list[int] = []
                pos = 0
                n = len(raw)
                while pos < n:
                    matched = False
                    for m_bytes, tid in merge_sorted:
                        if raw.startswith(m_bytes, pos):
                            out.append(tid)
                            pos += len(m_bytes)
                            matched = True
                            break
                    if not matched:
                        out.append(min(127, raw[pos]))
                        pos += 1
                return out

            return cls(
                model,
                model.head.weight.detach().float(),
                enc_bpe,
                f"dummy-bpe-d{d}-s{seed}",
                device,
                mid_last_fn=model.forward_with_mid,
                multi_mid_last_fn=model.forward_with_multi_mid,
                tid_to_bytes=t2b,
                byte_to_tids=b2t,
                pad_id=0,
                _model_ref=model,
            )

        model = DummyCausalLM(d=d, vocab=vocab, seed=seed, shared_seed=shared_seed).to(device).eval()
        enc = lambda s: [min(vocab - 1, b) for b in s.encode("utf-8", errors="ignore")]
        return cls(
            model,
            model.head.weight.detach().float(),
            enc,
            f"dummy-d{d}-s{seed}",
            device,
            mid_last_fn=model.forward_with_mid,
            multi_mid_last_fn=model.forward_with_multi_mid,
            pad_id=0,
            _model_ref=model,
        )

    @classmethod
    def hf(
        cls,
        name: str,
        device: str = "cuda",
        dtype: torch.dtype = torch.bfloat16,
        w_out_dtype: torch.dtype | None = torch.float32,
    ) -> "Backend":
        from transformers import AutoModelForCausalLM, AutoTokenizer

        def _flatten_int_ids(val) -> list[int]:
            if val is None:
                return []
            if isinstance(val, (list, tuple, set, frozenset)):
                return [int(x) for x in val if x is not None]
            return [int(val)]

        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device).eval()
        if hasattr(model, "get_decoder"):
            try:
                body = model.get_decoder()
            except Exception:
                body = getattr(model, "model", getattr(model, "transformer", model))
        else:
            body = getattr(model, "model", getattr(model, "transformer", getattr(model, "gpt_neox", model)))

        n_layers = int(getattr(model.config, "num_hidden_layers", getattr(model.config, "n_layer", 24)))
        mid_layer_idx = max(1, int(round(0.625 * n_layers)))
        mid_indices = [
            max(1, min(n_layers - 1, int(round(frac * n_layers))))
            for frac in (0.50, 0.625, 0.75)
        ]

        eos_list = _flatten_int_ids(getattr(tok, "eos_token_id", None))
        eos_list.extend(_flatten_int_ids(getattr(model.config, "eos_token_id", None)))
        gen_cfg = getattr(model, "generation_config", None)
        if gen_cfg is not None:
            eos_list.extend(_flatten_int_ids(getattr(gen_cfg, "eos_token_id", None)))
        eos_ids = frozenset(eos_list)

        bos_list = _flatten_int_ids(getattr(tok, "bos_token_id", None))
        if not bos_list:
            bos_list = _flatten_int_ids(getattr(model.config, "bos_token_id", None))
        bos_id = bos_list[0] if bos_list else None

        pad_list = _flatten_int_ids(getattr(tok, "pad_token_id", None))
        pad_id = pad_list[0] if pad_list else (eos_list[0] if eos_list else 0)

        def fn(ids: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
            if attention_mask is not None:
                return body(input_ids=ids, attention_mask=attention_mask, use_cache=False).last_hidden_state
            return body(input_ids=ids, use_cache=False).last_hidden_state

        def mid_last_fn(
            ids: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            kwargs = {"input_ids": ids, "use_cache": False, "output_hidden_states": True}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            out = body(**kwargs)
            return out.hidden_states[mid_layer_idx], out.last_hidden_state

        def multi_mid_last_fn(
            ids: torch.Tensor, attention_mask: torch.Tensor | None = None
        ) -> tuple[list[torch.Tensor], torch.Tensor]:
            kwargs = {"input_ids": ids, "use_cache": False, "output_hidden_states": True}
            if attention_mask is not None:
                kwargs["attention_mask"] = attention_mask
            out = body(**kwargs)
            mids = [out.hidden_states[idx] for idx in mid_indices]
            return mids, out.last_hidden_state

        w_raw = model.get_output_embeddings().weight.detach()
        W = w_raw if w_out_dtype is None else w_raw.to(dtype=w_out_dtype)
        t2b, b2t = build_hf_token_byte_tables(tok, int(W.shape[0]))
        return cls(
            fn,
            W,
            lambda s: tok(s, add_special_tokens=False).input_ids,
            name,
            device,
            mid_last_fn=mid_last_fn,
            multi_mid_last_fn=multi_mid_last_fn,
            tid_to_bytes=t2b,
            byte_to_tids=b2t,
            pad_id=int(pad_id),
            bos_id=bos_id,
            eos_ids=eos_ids,
            _model_ref=model,
            _tokenizer=tok,
        )

    def encode_prompt(self, text: str) -> list[int]:
        """Encode a full prompt string, prepending native BOS if the model family expects one
        (e.g. Llama-3.1 `<|begin_of_text|>`, Mistral `<s>`) while leaving `.encode()` BOS-free
        for continuation targets and 1-token concepts."""
        ids = self.encode(text)
        if self.bos_id is not None:
            if not ids or ids[0] != self.bos_id:
                return [self.bos_id] + list(ids)
        return ids or [self.pad_id]

    def decode_token_bytes(self, tid: int) -> bytes:
        return self._tid_to_bytes[tid] if 0 <= tid < len(self._tid_to_bytes) else b""

    def byte_to_tids(self) -> dict[bytes, list[int]]:
        return self._byte_to_tids

    def unload(self) -> None:
        """Explicitly free GPU/CPU weights between sequential L4 stages (< 12 GB peak VRAM)."""
        self._model_ref = None
        self._hidden = None
        self._mid_last = None
        self._multi_mid_last = None
        self.W_out = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @torch.no_grad()
    def hidden(self, ids: torch.Tensor, batch: int = 4) -> torch.Tensor:
        ids = ids.to(self.device)
        return torch.cat([self._hidden(ids[i : i + batch]).float() for i in range(0, ids.shape[0], batch)], 0)

    @torch.no_grad()
    def mid_and_last_hidden(self, ids: torch.Tensor, batch: int = 4) -> tuple[torch.Tensor, torch.Tensor]:
        ids = ids.to(self.device)
        mids, lasts = [], []
        for i in range(0, ids.shape[0], batch):
            sub = ids[i : i + batch]
            if self._mid_last is not None:
                hm, hl = self._mid_last(sub)
            else:
                hl = self._hidden(sub)
                hm = hl
            mids.append(hm.float())
            lasts.append(hl.float())
        return torch.cat(mids, 0), torch.cat(lasts, 0)

    @torch.no_grad()
    def multi_mid_and_last_hidden(self, ids: torch.Tensor, batch: int = 4) -> tuple[list[torch.Tensor], torch.Tensor]:
        ids = ids.to(self.device)
        m_lists: list[list[torch.Tensor]] = [[], [], []]
        lasts = []
        for i in range(0, ids.shape[0], batch):
            sub = ids[i : i + batch]
            if self._multi_mid_last is not None:
                ms, hl = self._multi_mid_last(sub)
            else:
                hl = self._hidden(sub)
                ms = [hl, hl, hl]
            for k in range(3):
                m_lists[k].append(ms[k].float())
            lasts.append(hl.float())
        return [torch.cat(ml, 0) for ml in m_lists], torch.cat(lasts, 0)

    @torch.no_grad()
    def last_token_hidden_batched(
        self,
        prompts: list[str],
        batch_size: int = 128,
        out_dtype: torch.dtype = torch.float32,
        out_device: str | torch.device | None = None,
    ) -> torch.Tensor:
        """Fast length-bucketed batched extraction of last-token hidden state for up to 100k prompts."""
        n = len(prompts)
        if n == 0:
            return torch.empty((0, self.d), dtype=out_dtype, device=out_device or self.device)
        encoded = [self.encode_prompt(p) for p in prompts]
        order = sorted(range(n), key=lambda i: len(encoded[i]))
        dst_dev = torch.device(out_device) if out_device is not None else self.device
        out = torch.empty((n, self.d), dtype=out_dtype, device=dst_dev)
        is_hf = self._model_ref is not None and not isinstance(self._model_ref, DummyCausalLM)
        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            seqs = [encoded[i] for i in idxs]
            max_len = max(len(s) for s in seqs)
            ids_cpu = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long)
            lens_cpu = torch.empty(len(seqs), dtype=torch.long)
            mask_cpu = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for row, s in enumerate(seqs):
                L = len(s)
                ids_cpu[row, :L] = torch.tensor(s, dtype=torch.long)
                mask_cpu[row, :L] = 1
                lens_cpu[row] = L - 1
            ids_t = ids_cpu.to(self.device)
            lens = lens_cpu.to(self.device)
            if is_hf:
                h = self._hidden(ids_t, attention_mask=mask_cpu.to(self.device))
            else:
                h = self._hidden(ids_t)
            last_h = h[torch.arange(len(seqs), device=self.device), lens].to(device=dst_dev, dtype=out_dtype)
            out[torch.tensor(idxs, dtype=torch.long, device=dst_dev)] = last_h
        return out

    @torch.no_grad()
    def extract_v3_features_batched(
        self,
        prompts: list[str],
        entity_fiber,
        concept_ids: list[int] | None = None,
        rel_proj: tuple[torch.Tensor, torch.Tensor] | None = None,
        batch_size: int = 128,
        out_device: str | torch.device = "cpu",
        use_llm_surprisal: bool | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Single-pass v3 feature extractor (0 extra LLM forwards!).

        Extracts in ONE length-bucketed forward pass:
          - last_h:     [N, d]      final-layer last-token hidden state (for base logits / Csiszar)
          - ent_vecs:   [N, r_ent]  Hybrid LLM-Surprisal + Public-IDF entity fiber
          - mid_rel_h:  [N, d_rel]  Entity-de-spiked & shadow-amputated 3-mid-layer [0.50L, 0.625L, 0.75L] relation
                                    (optionally projected on-the-fly by rel_proj=(mu, P) for < 200 MB RAM at 100k!)
          - yoneda_lp:  [N, K]      1-pass terminal cylinder log-probs on verified 1-token concepts (or None)
        """
        n = len(prompts)
        dst_dev = torch.device(out_device)
        r_ent = int(entity_fiber.r_ent)
        d_rel_out = int(rel_proj[1].shape[1]) if rel_proj is not None else 3 * self.d
        n_concepts = len(concept_ids) if concept_ids else 0
        c_ids_t = torch.tensor(concept_ids, dtype=torch.long, device=self.device) if n_concepts > 0 else None
        use_surp = (self.vocab >= 1000) if use_llm_surprisal is None else bool(use_llm_surprisal)

        last_out = torch.empty((n, self.d), dtype=torch.float32, device=dst_dev)
        ent_out = torch.empty((n, r_ent), dtype=torch.float32, device=dst_dev)
        rel_out = torch.empty((n, d_rel_out), dtype=torch.float32, device=dst_dev)
        yon_out = torch.empty((n, n_concepts), dtype=torch.float32, device=dst_dev) if n_concepts > 0 else None
        if n == 0:
            return {"last_h": last_out, "ent_vecs": ent_out, "mid_rel_h": rel_out, "yoneda_lp": yon_out}

        mu_rp = rel_proj[0].to(self.device, torch.float32) if rel_proj is not None else None
        P_rp = rel_proj[1].to(self.device, torch.float32) if rel_proj is not None else None

        encoded = [self.encode_prompt(p) for p in prompts]
        order = sorted(range(n), key=lambda i: len(encoded[i]))
        is_hf = self._model_ref is not None and not isinstance(self._model_ref, DummyCausalLM)
        # Keep a bf16/fp32 cast of W_out matching model hidden dtype for fast fused surprisal CE
        w_dtype = torch.bfloat16 if (is_hf and self.device.type == "cuda") else torch.float32
        W_cast = self.W_out.to(device=self.device, dtype=w_dtype)

        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            seqs = [encoded[i] for i in idxs]
            B = len(seqs)
            max_len = max(len(s) for s in seqs)
            ids_cpu = torch.full((B, max_len), self.pad_id, dtype=torch.long)
            lens_cpu = torch.empty(B, dtype=torch.long)
            mask_cpu = torch.zeros((B, max_len), dtype=torch.long)
            for row, s in enumerate(seqs):
                L = len(s)
                ids_cpu[row, :L] = torch.tensor(s, dtype=torch.long)
                mask_cpu[row, :L] = 1
                lens_cpu[row] = L - 1

            ids_t = ids_cpu.to(self.device)
            lens = lens_cpu.to(self.device)
            mask_t = mask_cpu.to(self.device)
            if is_hf and self._multi_mid_last is not None:
                mids, hl = self._multi_mid_last(ids_t, attention_mask=mask_t)
            elif self._multi_mid_last is not None:
                mids, hl = self._multi_mid_last(ids_t)
            else:
                hl = self._hidden(ids_t, attention_mask=mask_t) if is_hf else self._hidden(ids_t)
                mids = [hl, hl, hl]

            # 1-pass per-token LLM surprisal I_M(x_t | x_<t) via fused cross_entropy (zero log_softmax tensor!)
            surp_mat = torch.ones((B, max_len), dtype=torch.float32, device=self.device)
            if use_surp and max_len > 1:
                # Compute in sub-chunks of 64 rows so scratch VRAM stays < 250 MB even on 152k vocab!
                for c0 in range(0, B, 64):
                    c1 = min(B, c0 + 64)
                    z_prev = hl[c0:c1, :-1].to(w_dtype) @ W_cast.T  # [c, max_len-1, V]
                    nll = F.cross_entropy(
                        z_prev.reshape(-1, self.vocab),
                        ids_t[c0:c1, 1:].reshape(-1),
                        reduction="none",
                    ).float()
                    surp_mat[c0:c1, 1:] = nll.reshape(c1 - c0, max_len - 1)
                surp_mat[:, 0] = 0.0
            surp_cpu = surp_mat.cpu().tolist()

            # Compute Hybrid Entity Fiber + per-token entity weights
            tok_pe_cpu = torch.zeros((B, max_len), dtype=torch.float32)
            ent_batch = torch.empty((B, r_ent), dtype=torch.float32)
            for row, s in enumerate(seqs):
                L = len(s)
                tbytes = [self.decode_token_bytes(int(t)) for t in s]
                e_vec, t_pe = entity_fiber.encode_from_tokens(
                    tbytes,
                    tok_surprisals=surp_cpu[row][:L] if use_surp else None,
                    use_llm_surprisal=use_surp,
                )
                ent_batch[row] = e_vec.float()
                tok_pe_cpu[row, :L] = t_pe.float()

            # Vectorized de-entitized 3-mid-layer relation pooling + causal entity-shadow amputation (P_E^perp)
            tok_pe = tok_pe_cpu.to(self.device)
            mask_f = mask_t.float()
            pe_max = tok_pe.max(dim=1, keepdim=True).values.clamp(min=1e-8)
            surp_band = surp_mat.clamp(min=0.25, max=4.0) if use_surp else torch.ones_like(surp_mat)
            w_rel = mask_f * (1.0 - tok_pe / pe_max).clamp(min=0.05) * surp_band
            w_rel = w_rel / w_rel.sum(dim=1, keepdim=True).clamp(min=1e-8)
            w_ent = mask_f * tok_pe
            w_ent = w_ent / w_ent.sum(dim=1, keepdim=True).clamp(min=1e-8)

            rel_parts = []
            for hm in mids:
                hm_n = F.normalize(hm.float(), dim=-1)
                v_e = F.normalize((w_ent[:, :, None] * hm_n).sum(dim=1), dim=-1)
                h_r = (w_rel[:, :, None] * hm_n).sum(dim=1)
                # Amputate causal entity shockwave direction P_E^perp(x)
                h_r = h_r - (h_r * v_e).sum(dim=-1, keepdim=True) * v_e
                rel_parts.append(F.normalize(h_r, dim=-1))
            mid_rel_raw = torch.cat(rel_parts, dim=-1)  # [B, 3*d]
            if mu_rp is not None and P_rp is not None:
                mid_rel_b = F.normalize((mid_rel_raw - mu_rp[None, :]) @ P_rp, dim=-1)
            else:
                mid_rel_b = mid_rel_raw

            last_h = hl[torch.arange(B, device=self.device), lens].float()
            idx_t = torch.tensor(idxs, dtype=torch.long, device=dst_dev)
            last_out[idx_t] = last_h.to(dst_dev)
            ent_out[idx_t] = ent_batch.to(dst_dev)
            rel_out[idx_t] = mid_rel_b.to(dst_dev)

            # 1-pass terminal cylinder log-probs on shared 1-token concepts (0 extra forwards!)
            if c_ids_t is not None and yon_out is not None:
                z_last = last_h @ self.W_out.T
                lp_c = F.log_softmax(z_last, dim=-1)[:, c_ids_t]
                yon_out[idx_t] = lp_c.to(dst_dev)

        return {"last_h": last_out, "ent_vecs": ent_out, "mid_rel_h": rel_out, "yoneda_lp": yon_out}

    @torch.no_grad()
    def pooled_mid_last_batched(
        self,
        prompts: list[str],
        batch_size: int = 64,
        out_device: str | torch.device | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Extract v2-compatible subword-invariant surprise-pooled [N, 2*d] and last-token [N, d] states."""
        from .bsks import ModelGaugeCompiler

        n = len(prompts)
        dst_dev = torch.device(out_device) if out_device is not None else self.device
        pooled = torch.empty((n, 2 * self.d), dtype=torch.float64, device=dst_dev)
        last_states = torch.empty((n, self.d), dtype=torch.float32, device=dst_dev)
        encoded = [self.encode_prompt(p) for p in prompts]
        order = sorted(range(n), key=lambda i: len(encoded[i]))
        is_hf = self._model_ref is not None and not isinstance(self._model_ref, DummyCausalLM)
        for start in range(0, n, batch_size):
            idxs = order[start : start + batch_size]
            seqs = [encoded[i] for i in idxs]
            max_len = max(len(s) for s in seqs)
            ids_cpu = torch.full((len(seqs), max_len), self.pad_id, dtype=torch.long)
            mask_cpu = torch.zeros((len(seqs), max_len), dtype=torch.long)
            for row, s in enumerate(seqs):
                L = len(s)
                ids_cpu[row, :L] = torch.tensor(s, dtype=torch.long)
                mask_cpu[row, :L] = 1
            ids_t = ids_cpu.to(self.device)
            if is_hf and self._mid_last is not None:
                hm, hl = self._mid_last(ids_t, attention_mask=mask_cpu.to(self.device))
            elif self._mid_last is not None:
                hm, hl = self._mid_last(ids_t)
            else:
                hl = self._hidden(ids_t)
                hm = hl
            for row, orig_idx in enumerate(idxs):
                L = len(seqs[row])
                p_vec = ModelGaugeCompiler.surprise_pool(hm[row, :L], hl[row, :L], ids_t[row, :L], self.W_out)
                pooled[orig_idx] = p_vec.to(dst_dev)
                last_states[orig_idx] = hl[row, L - 1].float().to(dst_dev)
        return pooled, last_states

    def decode_ids(self, tids: list[int]) -> str:
        if self._tokenizer is not None:
            return self._tokenizer.decode(tids, skip_special_tokens=True)
        return b"".join(self.decode_token_bytes(int(t)) for t in tids).decode("utf-8", errors="ignore")

    def logits(self, H: torch.Tensor) -> torch.Tensor:
        if self.W_out.dtype == torch.float32:
            return H.float() @ self.W_out.T
        return (H.to(dtype=self.W_out.dtype) @ self.W_out.T).float()


def value_basis(W_out: torch.Tensor, r: int) -> torch.Tensor:
    """Whitened top-r basis of the centered LM head: U U^T ~ (V/r) * projector onto the head's row space."""
    Wc = W_out.double() - W_out.double().mean(0)
    ev, Q = torch.linalg.eigh(Wc.T @ Wc)
    r = min(r, W_out.shape[1])
    U = Wc @ Q[:, -r:] / ev[-r:].clamp(min=1e-12).sqrt()
    return (U * (W_out.shape[0] / r) ** 0.5).float()


class EBCMESidecar:
    def __init__(
        self,
        backend: Backend,
        r: int = 256,
        m_feat: int = 256,
        d_proj: int = 128,
        chunk: int = 64,
        gamma: float | None = None,
        seed: int = 0,
    ) -> None:
        self.be, self.U = backend, value_basis(backend.W_out, r)
        self.cme = EmpiricalBayesCME(backend.d, self.U.shape[1], m_feat, d_proj, chunk, gamma, seed=seed)
        self.eta = 1.0

    @torch.no_grad()
    def residuals(self, H: torch.Tensor, y: torch.Tensor, rows: int = 512) -> torch.Tensor:
        Hf, yf = H.reshape(-1, H.shape[-1]), y.reshape(-1).to(self.U.device)
        out = [
            self.U[yf[i : i + rows]] - self.be.logits(Hf[i : i + rows]).softmax(-1) @ self.U
            for i in range(0, Hf.shape[0], rows)
        ]
        return torch.cat(out, 0).reshape(*H.shape[:-1], -1)

    def fit(self, H: torch.Tensor, y: torch.Tensor, seg_len: int = 256) -> "EBCMESidecar":
        self.cme.fit(H.reshape(-1, H.shape[-1]), self.residuals(H, y).reshape(-1, self.U.shape[1]), seg_len)
        return self

    def stream(self, H: torch.Tensor, Y: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        return self.cme.causal_forward(H, H, Y, mask=mask)

    def adapt(self, H: torch.Tensor, y: torch.Tensor) -> None:
        self.cme.adapt(H, self.residuals(H, y))

    def unlearn(self, H: torch.Tensor, y: torch.Tensor) -> None:
        self.cme.unlearn(H, self.residuals(H, y))

    def revert(self, snap=None) -> None:
        self.cme.revert(snap)

    def leverage(self, H: torch.Tensor) -> torch.Tensor:
        return self.cme.leverage(H)

    @torch.no_grad()
    def delta_logits(self, H: torch.Tensor, eta: float | None = None, exact: bool = False) -> torch.Tensor:
        v = self.cme.predict(H)
        e = self.eta if eta is None else eta
        return e * (v @ self.U.double().T) if exact else e * (v.float() @ self.U.T)

    def logits(self, H: torch.Tensor) -> torch.Tensor:
        return self.be.logits(H) + self.delta_logits(H)
