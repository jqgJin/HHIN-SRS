"""Portable HHIN-KG and same-protocol factorization controls (no PyG/DGL)."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

VARIANTS = ("Pooled", "Full")


class Model(nn.Module):
    def __init__(self, graph, variant, dim=64, dropout=0.1, attr_weight=0.5):
        super(Model, self).__init__()
        if variant not in VARIANTS:
            raise ValueError(variant)
        self.variant = variant
        self.use_attr = variant not in ("DistMult", "ComplEx", "NoAttr")
        self.use_type = variant not in ("DistMult", "ComplEx")
        self.use_gate = variant != "NoGate"
        self.use_path = False  # both arms omit the historical fixed gene prior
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

        if hasattr(graph, "bridge"):
            self.pair_head = PairScorer(1, graph.bridge.mean, graph.bridge.scale, pooled=variant == "Pooled")

    def structural_score(self, features):
        shape = features.shape[:-1]
        x = torch.as_tensor(features.reshape(-1, 11), dtype=torch.float32, device=self.entity.weight.device)
        r = torch.zeros(len(x), dtype=torch.long, device=x.device)
        return self.pair_head(x, r).reshape(shape)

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

    def loss(self, triples, negatives, path_positive=None, path_negative=None, path_weight=0.1, l2=1e-6,
             structural_positive=None, structural_negative=None, hierarchy_ridge=0.001):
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
        if structural_positive is not None:
            positive = positive + self.structural_score(structural_positive)
            negative = negative + self.structural_score(structural_negative)
        loss = F.softplus(-positive).mean() + F.softplus(negative).mean()
        if structural_positive is not None:
            loss = loss + hierarchy_ridge * self.pair_head.hierarchy_penalty()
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

class PairScorer(nn.Module):
    """Preserve an IDENTICAL pooled branch; add only a tiny hierarchy residual.

    Full = pooled nonlinear score + relation-specific linear contrasts of
    standardized main vs all log-counts (two/three walks and RA). Exactly zero
    when these sources coincide, e.g. Amazon has no auxiliary graph types.
    Full adds only 3*relations parameters, with no reduction in pooled width.
    Neither function nesting nor ridge guarantees test non-degradation.
    """
    def __init__(self, relations, mean, scale, pooled=False, hidden=48, columns=None):
        super().__init__()
        hierarchy = not pooled and columns is None
        columns = list(range(5)) if columns is None else columns
        width, relation_dim = len(columns), 8
        # Degree-only probe gets a comparable MLP budget. Full and Pooled NEVER
        # reallocate width away from their identical common five-input branch.
        reference = (5+relation_dim+2)*hidden+1+relations*(relation_dim+6+3)
        if width != 5:
            hidden = max(1,int(round((reference-1-relations*(relation_dim+width+1))/float(width+relation_dim+2))))
        self.columns, self.pooled = columns, pooled
        self.register_buffer("mean",torch.tensor(mean,dtype=torch.float32))
        self.register_buffer("scale",torch.tensor(scale,dtype=torch.float32))
        self.relation = nn.Embedding(relations,relation_dim)
        self.linear = nn.Embedding(relations,width+1)
        self.network = nn.Sequential(nn.Linear(width+relation_dim,hidden),nn.ReLU(),nn.Linear(hidden,1))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)
        # Allocate AFTER common modules, so Full/Pooled common initialization is
        # identical under the same seed. This is not zero-padded fake capacity.
        self.hierarchy = nn.Embedding(relations,3) if hierarchy else None
        if self.hierarchy is not None:
            nn.init.zeros_(self.hierarchy.weight)

    def forward(self,values,relations):
        standardized = ((values-self.mean)/self.scale).clamp(-10,10)
        x = standardized[:,self.columns]
        coefficient = self.linear(relations)
        score = (x*coefficient[:,:-1]).sum(-1)+coefficient[:,-1]
        score = score+self.network(torch.cat([x,self.relation(relations)],-1)).squeeze(-1)
        if self.hierarchy is not None:
            contrast = standardized[:,[5,7,9]]-standardized[:,[2,3,4]]
            score = score+(contrast*self.hierarchy(relations)).sum(-1)
        return score

    def hierarchy_penalty(self):
        return self.hierarchy.weight.pow(2).mean() if self.hierarchy is not None else self.linear.weight.sum()*0
