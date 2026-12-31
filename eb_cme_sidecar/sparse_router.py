"""Clean `SparseRoutedMemory` (rescued & simplified from marulho/sparse_memory.py).

Spherical bucket routing for large key/value banks: a query touches only `probe` buckets (top-k centroid
cosine), new buckets are seeded for novel regions, and items can be deleted by id (exact datastore unlearning).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class SparseRoutedMemory:
    def __init__(self, d_key: int, novelty_thresh: float = 0.5, max_buckets: int = 1024, probe: int = 4,
                 device: str | torch.device = "cpu") -> None:
        self.d_key, self.thresh, self.max_buckets, self.probe = int(d_key), float(novelty_thresh), int(max_buckets), int(probe)
        self.device = torch.device(device)
        self.centroids = torch.empty(0, self.d_key, device=self.device)
        self.keys: list[torch.Tensor] = []
        self.vals: list[torch.Tensor] = []
        self.ids: list[torch.Tensor] = []
        self.next_id = 0

    def __len__(self) -> int:
        return int(sum(k.shape[0] for k in self.keys))

    @torch.no_grad()
    def insert(self, keys: torch.Tensor, vals: torch.Tensor) -> torch.Tensor:
        pk = F.normalize(keys.to(self.device, torch.float32), dim=-1)
        vals = vals.to(self.device)
        for i in range(0, pk.shape[0], max(1, pk.shape[0] // 256)):  # seed novel buckets (sub-sampled, O(1)-ish)
            if self.centroids.shape[0] >= self.max_buckets:
                break
            if self.centroids.shape[0] == 0 or float((pk[i] @ self.centroids.T).max()) < self.thresh:
                self.centroids = torch.cat([self.centroids, pk[i : i + 1]], 0)
                for lst, empty in ((self.keys, pk[:0]), (self.vals, vals[:0]), (self.ids, torch.empty(0, dtype=torch.long, device=self.device))):
                    lst.append(empty)
        new_ids = torch.arange(self.next_id, self.next_id + pk.shape[0], device=self.device)
        self.next_id += pk.shape[0]
        assign = (pk.double() @ self.centroids.double().T).argmax(1)
        for b in assign.unique().tolist():
            sel = assign == b
            self.keys[b] = torch.cat([self.keys[b], pk[sel]], 0)
            self.vals[b] = torch.cat([self.vals[b], vals[sel]], 0)
            self.ids[b] = torch.cat([self.ids[b], new_ids[sel]], 0)
        return new_ids

    @torch.no_grad()
    def delete(self, ids: torch.Tensor) -> int:
        ids = ids.to(self.device)
        removed = 0
        for b in range(len(self.keys)):
            keep = ~torch.isin(self.ids[b], ids)
            removed += int((~keep).sum())
            self.keys[b], self.vals[b], self.ids[b] = self.keys[b][keep], self.vals[b][keep], self.ids[b][keep]
        return removed

    @torch.no_grad()
    def search(self, queries: torch.Tensor, k: int = 8, probe: int | None = None):
        """Routed top-k cosine search. Returns (scores [Nq,k], vals [Nq,k,...], ids [Nq,k]); empty slots = -inf / id -1."""
        pq = F.normalize(queries.to(self.device, torch.float32), dim=-1)
        Nq = pq.shape[0]
        p = min(int(probe or self.probe), self.centroids.shape[0])
        top_b = (pq.double() @ self.centroids.double().T).topk(p, dim=1).indices if p > 0 else pq.new_zeros(Nq, 0, dtype=torch.long)
        scores = torch.full((Nq, k), float("-inf"), device=self.device)
        vshape = self.vals[0].shape[1:] if self.vals else ()
        vals = torch.zeros((Nq, k, *vshape), dtype=self.vals[0].dtype if self.vals else torch.long, device=self.device)
        ids = torch.full((Nq, k), -1, dtype=torch.long, device=self.device)
        for b in top_b.unique().tolist():
            if self.keys[b].shape[0] == 0:
                continue
            qsel = (top_b == b).any(1).nonzero().squeeze(1)
            s = pq[qsel] @ self.keys[b].T
            kk = min(k, s.shape[1])
            tv, ti = s.topk(kk, dim=1)
            cat_s = torch.cat([scores[qsel], tv], 1)
            cat_v = torch.cat([vals[qsel], self.vals[b][ti]], 1)
            cat_i = torch.cat([ids[qsel], self.ids[b][ti]], 1)
            best = cat_s.topk(k, dim=1).indices
            scores[qsel] = cat_s.gather(1, best)
            vals[qsel] = cat_v[torch.arange(len(qsel), device=self.device)[:, None], best]
            ids[qsel] = cat_i.gather(1, best)
        return scores, vals, ids

    def stats(self) -> dict:
        sizes = [int(k.shape[0]) for k in self.keys]
        return {"items": sum(sizes), "buckets": len(sizes), "max_bucket": max(sizes) if sizes else 0}
