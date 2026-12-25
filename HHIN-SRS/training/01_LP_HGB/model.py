"""Legacy-Torch encoder and capacity-matched bilinear layer-block readouts."""
from __future__ import annotations

import math
import zlib

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def make_graph(ds, rows, device):
    main, auxiliary = {}, {}
    for r in sorted(ds.schema):
        selected = rows[rows[:, 2] == r]
        if not len(selected):
            continue
        h = torch.tensor(selected[:, 0], dtype=torch.long, device=device)
        t = torch.tensor(selected[:, 1], dtype=torch.long, device=device)
        group = main if set(ds.schema[r]).issubset(ds.main_types) else auxiliary
        # Reverse message channels are distinct, not reverse positive labels.
        group["r%d" % r], group["rev%d" % r] = (h, t), (t, h)
    mask = torch.zeros(ds.n, device=device)
    for h, t in auxiliary.values():
        mask[h], mask[t] = 1, 1
    return main, auxiliary, mask


class RelationAttention(nn.Module):
    def __init__(self, dim, keys, dropout):
        super().__init__()
        self.dim, self.keys = dim, sorted(keys)
        self.query, self.self_value = nn.Linear(dim, dim, bias=False), nn.Linear(dim, dim)
        self.self_score = nn.Linear(2 * dim, 1)
        self.key_maps = nn.ModuleDict({k: nn.Linear(dim, dim, bias=False) for k in self.keys})
        self.value_maps = nn.ModuleDict({k: nn.Linear(dim, dim, bias=False) for k in self.keys})
        self.scores = nn.ModuleDict({k: nn.Linear(2 * dim, 1) for k in self.keys})
        self.context = nn.ParameterDict({k: nn.Parameter(torch.randn(dim) / math.sqrt(dim)) for k in self.keys})
        self.norm, self.dropout = nn.LayerNorm(dim), nn.Dropout(dropout)

    def forward(self, states, edges):
        self_message, query = self.self_value(states), self.query(states)
        messages, scores = [self_message], [self.self_score(torch.cat([states, self_message], -1))]
        for key in self.keys:
            source, target = edges[key]
            logits = F.leaky_relu((query[target] * (self.key_maps[key](states[source]) +
                                                   self.context[key])).sum(-1) / math.sqrt(self.dim), 0.2)
            weights = logits.clamp(-10, 10).exp().unsqueeze(-1)
            denominator = states.new_zeros((len(states), 1))
            denominator.index_add_(0, target, weights)
            weights = weights / denominator[target].clamp_min(1e-8)
            message = torch.zeros_like(states)
            message.index_add_(0, target, self.value_maps[key](states[source]) * weights)
            scores.append(self.scores[key](torch.cat([states, message], -1)).masked_fill(denominator == 0, -1e9))
            messages.append(message)
        weights = torch.softmax(torch.stack(scores, 1), 1)
        message = (weights * torch.stack(messages, 1)).sum(1)
        return F.relu(self.norm(states + self.dropout(message)))


class EvidenceFusion(nn.Module):
    """Existing node-level fusion; not the removed pair-reliability decoder gate."""
    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(4 * dim + 1, dim), nn.ReLU(), nn.Linear(dim, dim), nn.Sigmoid())

    def forward(self, main, evidence, available):
        mask = available.unsqueeze(-1)
        evidence = evidence * mask
        cosine = F.cosine_similarity(main, evidence, dim=-1, eps=1e-8).unsqueeze(-1)
        inputs = torch.cat([main, evidence, (main - evidence).abs(), main * evidence, cosine], -1)
        return main + self.gate(inputs) * evidence


class Encoder(nn.Module):
    def __init__(self, ds, prepared, dim, dropout, device, flat=False):
        super().__init__()
        self.main_graph, self.aux_graph, auxiliary_mask = make_graph(ds, prepared["graph"], device)
        self.flat = flat
        self.graph = dict(self.main_graph, **self.aux_graph) if flat else self.main_graph
        for name, values, dtype in (("types", ds.types, torch.long),
                                    ("attached", ds.attrs, torch.float32),
                                    ("attached_mask", ds.attr_mask, torch.float32),
                                    ("semantic", prepared["semantic"], torch.float32),
                                    ("semantic_mask", prepared["semantic_mask"], torch.float32)):
            self.register_buffer(name, torch.tensor(values, dtype=dtype, device=device))
        self.register_buffer("auxiliary_mask", auxiliary_mask)
        self.identity, self.type_embedding = nn.Embedding(ds.n, dim), nn.Embedding(len(ds.type_nodes), dim)
        nn.init.xavier_uniform_(self.identity.weight)
        self.projections, self.fusions = nn.ModuleDict(), nn.ModuleDict()
        self.names = ["main"]
        for name, width in (("attached", ds.attrs.shape[1]), ("semantic", prepared["semantic"].shape[1])):
            if width:
                self.projections[name], self.fusions[name] = nn.Linear(width, dim), EvidenceFusion(dim)
                self.names.append(name)
        self.layers = nn.ModuleList([RelationAttention(dim, self.graph, dropout) for _ in range(2)])
        self.auxiliary_layer = RelationAttention(dim, self.aux_graph, dropout) if self.aux_graph else None
        if self.auxiliary_layer is not None:
            self.names.append("attribute")
            if not flat:
                self.fusions["attribute"] = EvidenceFusion(dim)
        self.norm, self.dropout = nn.LayerNorm(dim), nn.Dropout(dropout)

    def forward(self):
        initial = self.identity.weight + self.type_embedding(self.types)
        views, masks = {}, {}
        for name in ("attached", "semantic"):
            if name in self.projections:
                mask = getattr(self, name + "_mask")
                evidence = self.projections[name](getattr(self, name)) * mask.unsqueeze(-1)
                initial = self.fusions[name](initial, evidence, mask)
                views[name], masks[name] = evidence, mask
        initial = self.dropout(initial)
        main = initial
        for layer in self.layers:
            main = layer(main, self.graph)
        views["main"], masks["main"] = main, torch.ones_like(self.attached_mask)
        fused = main
        if self.auxiliary_layer is not None:
            evidence = self.auxiliary_layer(initial, self.aux_graph)
            views["attribute"], masks["attribute"] = evidence, self.auxiliary_mask
            if not self.flat:
                fused = self.fusions["attribute"](main, evidence, self.auxiliary_mask)
        return {"fused": self.norm(fused), "views": views, "masks": masks}


class BaseReadout(nn.Module):
    """One real bilinear family; contains DistMult and ComplEx constraints."""
    def __init__(self, dim, relations):
        super().__init__()
        self.dim = dim
        self.coefficients, self.bias = nn.Embedding(relations, 3 * (dim // 2)), nn.Embedding(relations, 1)
        nn.init.xavier_uniform_(self.coefficients.weight)
        nn.init.zeros_(self.bias.weight)

    def forward(self, fused, heads, tails, relations):
        sx, sy = fused[heads].chunk(2, -1)
        tx, ty = fused[tails].chunk(2, -1)
        alpha, beta, gamma = self.coefficients(relations).chunk(3, -1)
        return ((alpha * sx * tx + beta * sy * ty + gamma * (sx * ty - sy * tx)).sum(-1) +
                self.bias(relations).squeeze(-1)) / math.sqrt(self.dim)


class LayerReadout(nn.Module):
    """Nested same-rank diagonal + cross blocks; separate wide capacity control.

    full reduces EXACTLY to diag when off-diagonal coefficients are zero.
    diag_wide matches full's parameter count, but is not its nested submodel.
    """
    def __init__(self, dim, relations, names, rank=16, kind="full", init_seed=0):
        super().__init__()
        if kind not in ("full", "diag", "diag_wide", "concat") or not names or rank < 1:
            raise ValueError("Invalid layer readout configuration")
        self.names, self.dim, self.kind = list(names), dim, kind
        count = len(names)
        # Preserve the previous strong diagonal rank L*K, ADD low-rank cross
        # blocks; do not fund cross terms by reducing same-layer capacity.
        full_budget = count * (2 * count - 1) * rank * (2 * dim + relations)
        self.norms = nn.ModuleDict({name: nn.LayerNorm(dim) for name in names})
        if kind == "concat":
            width = count * dim
            self.rank = max(1, int(round(full_budget / float(2 * width + relations))))
            self.blocks, banks = [("concat", "concat")], [(width, width)]
            self.ranks = [self.rank]
        else:
            self.rank = (2 * count - 1) * rank if kind == "diag_wide" else count * rank
            self.blocks = [(a, b) for a in names for b in names if kind not in ("diag", "diag_wide") or a == b]
            banks = [(dim, dim)] * len(self.blocks)
            self.ranks = [self.rank if a == b else rank for a, b in self.blocks]
        self.left = nn.ParameterList([nn.Parameter(torch.empty(a, k)) for (a, _), k in zip(banks, self.ranks)])
        self.right = nn.ParameterList([nn.Parameter(torch.empty(b, k)) for (_, b), k in zip(banks, self.ranks)])
        self.coefficients = nn.ParameterList([nn.Parameter(torch.zeros(relations, k)) for k in self.ranks])
        for i, (a, b) in enumerate(self.blocks):
            # Independent CPU generators: shared diagonal factors are identical
            # in full/diag, regardless of block order or ambient random draws.
            generator = torch.Generator()
            generator.manual_seed((int(init_seed) + zlib.crc32((a + ":" + b).encode("utf-8"))) % (2 ** 31))
            for bank in (self.left[i], self.right[i]):
                bound = math.sqrt(6.0 / (bank.shape[0] + self.ranks[i]))
                with torch.no_grad():
                    bank.copy_((torch.rand(bank.shape, generator=generator) * 2 - 1) * bound)
        self.budget_error = self.bank_parameters() - full_budget

    def bank_parameters(self):
        return sum(p.numel() for group in (self.left, self.right, self.coefficients) for p in group)

    def project(self, states):
        # Mask AFTER affine normalization, so missing evidence remains exact zero.
        views = {name: self.norms[name](states["views"][name]) * states["masks"][name].unsqueeze(-1)
                 for name in self.names}
        if self.kind == "concat":
            views["concat"] = torch.cat([views[n] for n in self.names], -1)
        outputs = {}
        for index, (a, b) in enumerate(self.blocks):
            outputs["l%d" % index] = views[a].matmul(self.left[index])
            outputs["r%d" % index] = views[b].matmul(self.right[index])
        return outputs

    def forward(self, projected, heads, tails, relations):
        score = self.coefficients[0].new_zeros(len(heads))
        for index in range(len(self.blocks)):
            score = score + (projected["l%d" % index][heads] *
                             projected["r%d" % index][tails] * self.coefficients[index][relations]).sum(-1)
        # One fixed score scale, not dataset-specific decoder switching.
        return score / math.sqrt(self.dim)

    def penalty(self, cross_multiplier=10.0):
        """True composite ||U diag(c) V^T||_F^2/d, not a factor-scale proxy.

        Independent zero-centred matrix priors; cross matrices shrink more.
        Gram identity avoids forming every d x d relation matrix.
        """
        diagonal, cross = [], []
        for i, (a, b) in enumerate(self.blocks):
            gram = self.left[i].t().matmul(self.left[i]) * self.right[i].t().matmul(self.right[i])
            coefficient = self.coefficients[i]
            norm = (coefficient.matmul(gram) * coefficient).sum(-1).mean() / self.dim
            (diagonal if a == b else cross).append(norm)
        zero = self.coefficients[0].sum() * 0
        return (sum(diagonal) / len(diagonal) if diagonal else zero) + cross_multiplier * (
            sum(cross) / len(cross) if cross else zero)

    def coefficient_rms(self):
        return torch.stack([c.detach().pow(2).mean(-1).sqrt() for c in self.coefficients], 1).cpu().tolist()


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


class HybridReadout(LayerReadout):
    uses_pair = True

    def __init__(self, dim, relations, names, rank, init_seed, mean, scale, pooled=False, cross=False):
        super().__init__(dim, relations, names, rank, "full" if cross else "diag", init_seed)
        self.pair_head = PairScorer(relations, mean, scale, pooled)

    def forward(self, projected, heads, tails, relations, pair_features=None):
        if pair_features is None:
            raise ValueError("Hybrid readout needs training-graph pair features")
        return super().forward(projected, heads, tails, relations) + self.pair_head(pair_features, relations)


def segment_softmax(logits, target, nodes):
    """Exact destination softmax, including extreme logits, without new Torch APIs.

    Only the stabilizing maxima are detached and computed with NumPy. This
    avoids scatter_reduce (absent in Torch 1.6), at the cost of a CPU sync for
    SimpleHGN. Max subtraction has no effect on softmax's true derivatives.
    """
    detached = logits.detach().cpu().numpy()
    maximum = np.full((nodes, logits.shape[1]), -np.inf, dtype=detached.dtype)
    np.maximum.at(maximum, target.detach().cpu().numpy(), detached)
    maximum = torch.tensor(maximum, dtype=logits.dtype, device=logits.device)
    values = (logits-maximum[target]).exp()
    denominator = values.new_zeros((nodes, logits.shape[1])).index_add(0, target, values)
    return values / denominator[target].clamp_min(1e-30)


class SimpleHGNLayer(nn.Module):
    """Independent matched-protocol port of edge-type GAT + residual attention.

    Reference: THUDM/HGB LP/benchmark/methods/baseline/conv.py (myGATConv).
    This is NOT its original DGL architecture/decoder/training reproduction.
    """
    def __init__(self, dim, relations, dropout, heads=4, edge_dim=16):
        super().__init__()
        self.heads, self.width, self.alpha = heads, dim // heads, 0.05
        self.fc = nn.Linear(dim, dim, bias=False)
        self.edge = nn.Embedding(relations, edge_dim)
        self.edge_fc = nn.Linear(edge_dim, edge_dim*heads, bias=False)
        self.left = nn.Parameter(torch.empty(heads, self.width))
        self.right = nn.Parameter(torch.empty(heads, self.width))
        self.edge_attention = nn.Parameter(torch.empty(heads, edge_dim))
        self.residual = nn.Linear(dim, dim, bias=False)
        self.dropout, self.norm = nn.Dropout(dropout), nn.LayerNorm(dim)
        for p in (self.left, self.right, self.edge_attention):
            nn.init.xavier_normal_(p, gain=math.sqrt(2))

    def forward(self, x, source, target, relation, previous=None):
        z = self.fc(self.dropout(x)).reshape(len(x), self.heads, self.width)
        edge = self.edge_fc(self.edge(relation)).reshape(-1, self.heads, self.edge_attention.shape[1])
        logits = (z[source]*self.left).sum(-1)+(z[target]*self.right).sum(-1)+(edge*self.edge_attention).sum(-1)
        attention = self.dropout(segment_softmax(F.leaky_relu(logits, 0.2), target, len(x)))
        if previous is not None:
            attention = (1-self.alpha)*attention+self.alpha*previous
        out = z.new_zeros(z.shape).index_add(0, target, z[source]*attention.unsqueeze(-1)).reshape(len(x), -1)
        return F.relu(self.norm(self.residual(x)+out)), attention.detach()


class RGCNLayer(nn.Module):
    """Basis-decomposed relation-specific mean aggregation with a self transform."""
    def __init__(self, dim, keys, dropout):
        super().__init__()
        self.keys, self.dim = sorted(keys), dim
        count = len(self.keys)
        self.bases = nn.Parameter(torch.empty(min(8, count), dim, dim))
        self.coefficients = nn.Parameter(torch.empty(count, min(8, count)))
        nn.init.xavier_uniform_(self.bases)
        nn.init.xavier_uniform_(self.coefficients)
        self.self_map, self.norm, self.dropout = nn.Linear(dim, dim), nn.LayerNorm(dim), nn.Dropout(dropout)

    def forward(self, x, graph):
        weights = self.coefficients.matmul(self.bases.reshape(len(self.bases), -1)).reshape(-1, self.dim, self.dim)
        out = self.self_map(x)
        for index, key in enumerate(self.keys):
            source, target = graph[key]
            degree = x.new_zeros(len(x)).index_add(0, target, x.new_ones(len(target)))
            messages = x.matmul(weights[index])[source] / degree[target].clamp_min(1).unsqueeze(-1)
            out = out + x.new_zeros(x.shape).index_add(0, target, messages)
        return F.relu(self.norm(x+self.dropout(out)))


class MatchedEncoder(Encoder):
    """Common input adapter; matched RGCN / SimpleHGN backbones, two layers.

    All methods receive identities, types, raw attributes and TRAIN-derived
    semantic profiles. Shared input fusion/normalization and common readout
    differ from published end-to-end setups; labels MUST say matched port.
    """
    def __init__(self, ds, prepared, dim, dropout, device, kind):
        super().__init__(ds, prepared, dim, dropout, device, flat=True)
        self.kind, self.names, self.auxiliary_layer = kind, ["main"], None
        if kind == "rgcn":
            self.layers = nn.ModuleList([RGCNLayer(dim, self.graph, dropout) for _ in range(2)])
        else:
            heads = 4 if dim % 4 == 0 else 2
            self.layers = nn.ModuleList([SimpleHGNLayer(dim, len(self.graph)+1, dropout, heads) for _ in range(2)])
            sources, targets, relations = [], [], []
            for i, key in enumerate(sorted(self.graph)):
                h, t = self.graph[key]
                sources.append(h); targets.append(t); relations.append(torch.full_like(h, i))
            own = torch.arange(ds.n, dtype=torch.long, device=device)
            sources.append(own); targets.append(own); relations.append(torch.full_like(own, len(self.graph)))
            self.register_buffer("edge_source", torch.cat(sources))
            self.register_buffer("edge_target", torch.cat(targets))
            self.register_buffer("edge_relation", torch.cat(relations))

    def forward(self):
        x = self.identity.weight + self.type_embedding(self.types)
        for name in ("attached", "semantic"):
            if name in self.projections:
                mask = getattr(self, name+"_mask")
                evidence = self.projections[name](getattr(self, name))*mask.unsqueeze(-1)
                x = self.fusions[name](x, evidence, mask)
        x, previous = self.dropout(x), None
        for layer in self.layers:
            if self.kind == "rgcn":
                x = layer(x, self.graph)
            else:
                x, previous = layer(x, self.edge_source, self.edge_target, self.edge_relation, previous)
        return {"fused": self.norm(x), "views": {"main": x}, "masks": {"main": torch.ones_like(self.attached_mask)}}


def make_encoder(ds, prepared, args, kind):
    if kind in ("rgcn", "simplehgn"):
        return MatchedEncoder(ds, prepared, args.dim, args.dropout, args.device, kind).to(args.device)
    return Encoder(ds, prepared, args.dim, args.dropout, args.device, flat=kind == "flat").to(args.device)

