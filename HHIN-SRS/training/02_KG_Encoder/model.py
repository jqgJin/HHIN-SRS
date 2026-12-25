"""Portable HHIN-KG and same-protocol factorization controls (no PyG/DGL)."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ("HHIN", "DistMult", "ComplEx", "NoAttr", "NoPath", "NoGate", "NoAux")


class Model(nn.Module):
    def __init__(self, graph, variant, dim=64, dropout=0.1, attr_weight=0.5):
        super(Model, self).__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.use_attr = variant not in ("DistMult", "ComplEx", "NoAttr")
        self.use_type = variant not in ("DistMult", "ComplEx")
        self.use_gate = variant != "NoGate"
        self.use_path = variant not in ("DistMult", "ComplEx", "NoPath")
        self.use_aux = variant != "NoAux"
        self.attr_weight = attr_weight
        width = dim * (2 if variant == "ComplEx" else 1)
        self.entity = nn.Embedding(graph.n, width)
        self.relation = nn.Embedding(graph.r, width)
        self.type_emb = nn.Embedding(len(graph.type_pools), width)
        self.attr_relation = nn.Embedding(2 * graph.r, width)
        self.rel_gate = nn.Embedding(2 * graph.r, 1)
        self.type_gate = nn.Embedding(len(graph.type_pools), 1)
        self.dropout = nn.Dropout(dropout)
        # Copies are intentional: memmapped arrays are read-only.
        self.register_buffer("types", torch.from_numpy(np.array(graph.types, dtype=np.int64)))
        self.register_buffer("attr_ids", torch.from_numpy(np.array(graph.attr_ids, dtype=np.int64)))
        self.register_buffer("attr_rels", torch.from_numpy(np.array(graph.attr_rels, dtype=np.int64)))
        for embedding in (self.entity, self.relation, self.type_emb, self.attr_relation):
            nn.init.xavier_uniform_(embedding.weight)
        nn.init.zeros_(self.rel_gate.weight)
        nn.init.zeros_(self.type_gate.weight)
        if not self.use_type:
            self.type_emb.weight.requires_grad_(False)
        if not self.use_attr:
            for embedding in (self.attr_relation, self.rel_gate, self.type_gate):
                embedding.weight.requires_grad_(False)
        elif not self.use_gate:
            self.rel_gate.weight.requires_grad_(False)
            self.type_gate.weight.requires_grad_(False)

    def trainable_state(self):
        # Static graph buffers are reconstructed from the fingerprinted cache, not duplicated per seed.
        return {key: value for key, value in self.state_dict().items()
                if key not in ("types", "attr_ids", "attr_rels")}

    def load_trainable_state(self, state):
        missing, unexpected = self.load_state_dict(state, strict=False)
        if set(missing) != {"types", "attr_ids", "attr_rels"} or unexpected:
            raise ValueError("Unexpected checkpoint state structure")

    def encode(self, ids):
        value = self.entity(ids)
        if self.use_type:
            value = value + self.type_emb(self.types[ids])
        if self.use_attr:
            rels = self.attr_rels[ids]
            mask = (rels >= 0).unsqueeze(-1).float()
            safe_rels = rels.clamp(min=0)
            context = self.entity(self.attr_ids[ids]) + self.attr_relation(safe_rels)
            if self.use_gate:
                context = context * torch.sigmoid(self.rel_gate(safe_rels))
                gate = torch.sigmoid(self.type_gate(self.types[ids]))
            else:
                # Freeze the same initial amplitudes; do not confound gate learning with a 4x rescaling.
                context = context * 0.5
                gate = 0.5
            context = (context * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1.0)
            value = value + self.attr_weight * gate * context
        return self.dropout(value)

    def pair_scores(self, heads, relations, tails):
        if self.variant != "ComplEx":
            return (heads * relations * tails).sum(dim=-1)
        hr, hi = torch.chunk(heads, 2, dim=-1)
        rr, ri = torch.chunk(relations, 2, dim=-1)
        tr, ti = torch.chunk(tails, 2, dim=-1)
        return (hr * rr * tr + hi * rr * ti + hr * ri * ti - hi * ri * tr).sum(dim=-1)

    def query_vectors(self, heads, relations):
        if self.variant != "ComplEx":
            return heads * relations
        hr, hi = torch.chunk(heads, 2, dim=-1)
        rr, ri = torch.chunk(relations, 2, dim=-1)
        return torch.cat((hr * rr - hi * ri, hi * rr + hr * ri), dim=-1)

    def loss(self, triples, negatives, path_positive=None, path_negative=None, path_weight=0.1, l2=1e-6):
        # Encode each distinct entity once per mini-batch, not once per negative triple.
        b, k = negatives.shape
        ids, inverse = torch.unique(torch.cat((triples[:, 0], triples[:, 2], negatives.reshape(-1))),
                                    sorted=True, return_inverse=True)
        values = self.encode(ids)
        heads, tails = values[inverse[:b]], values[inverse[b:2 * b]]
        neg = values[inverse[2 * b:]].reshape(b, k, -1)
        relations = self.relation(triples[:, 1])
        positive = self.pair_scores(heads, relations, tails)
        negative = self.pair_scores(heads[:, None, :], relations[:, None, :], neg)
        if path_positive is not None:
            positive = positive + path_weight * path_positive
            negative = negative + path_weight * path_negative
        loss = F.softplus(-positive).mean() + F.softplus(negative).mean()
        regularizer = (values.pow(2).mean() + relations.pow(2).mean()) * l2
        return loss + regularizer

    @torch.no_grad()
    def encoded_entities(self, chunk=512):
        self.eval()
        device = self.entity.weight.device
        result = torch.empty_like(self.entity.weight)
        for start in range(0, len(result), chunk):
            stop = min(start + chunk, len(result))
            result[start:stop] = self.encode(torch.arange(start, stop, dtype=torch.long, device=device))
        return result
