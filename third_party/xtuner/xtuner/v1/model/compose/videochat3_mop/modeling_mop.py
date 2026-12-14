"""Mixture of Probes (MoP) for VideoChat3 — training side.

Faithful port of the MoP paper (Reilly et al.) + MS-Swift Molmo2-O MoP, adapted to VideoChat3's
packed MoonViT encoder.

  * N modality-SPECIFIC probe families (one per modality, cross-attend only to their own
    modality's frames) + 1 modality-GENERAL family (cross-attends to all present modalities of the
    same example). Each family = learnable queries [1,K,D] + one bare-MHA cross-attention per ViT
    layer, run recurrently across depth (probes=Q, patch tokens=K/V), ALL-FRAMES (no per-frame pool).
  * Final-layer probes -> shared connector -> `<probe>` tokens. MoP-X off-diagonal cosine L_dis.

VECTORIZED: examples (VisCoP clip / proactive turn) are processed with LENGTH-BUCKETED BATCHED
cross-attention — examples whose KV (pre-merge token span) has equal length are stacked into one
batched SDPA per layer/family. This is numerically identical to a per-example loop (no padding /
masking needed since buckets are exact-length) but O(#buckets) instead of O(#examples) Python ops,
so it scales to long proactive streams (100s of turns). L_dis is likewise batched per layer.
"""
from __future__ import annotations

from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn

from xtuner.v1.utils import get_logger
from xtuner.v1.utils.init_weight import init_params

logger = get_logger()


class MoPRouting:
    def __init__(self, token_spans, num_examples, num_modalities):
        # token_spans: list of (modality_idx, example_idx, start, length) into the packed pre-merge tokens
        self.token_spans = token_spans
        self.num_examples = num_examples
        self.num_modalities = num_modalities

    def present_modalities(self, example_idx):
        seen = []
        for m, e, _s, _l in self.token_spans:
            if e == example_idx and m not in seen:
                seen.append(m)
        return sorted(seen)


class VideoChat3MoPCrossAttention(nn.Module):
    """Bare multi-head cross-attention (probes=Q, patch tokens=K/V). Batched over examples.

    Init-compatible with a VideoChat3 self-attn layer (split packed wqkv -> wq/wk/wv, + wo). No RoPE
    on probe queries (probes are position-free).
    """

    def __init__(self, hidden_dim: int, num_heads: int, attn_bias: bool = True):
        super().__init__()
        assert hidden_dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.wq = nn.Linear(hidden_dim, hidden_dim, bias=attn_bias)
        self.wk = nn.Linear(hidden_dim, hidden_dim, bias=attn_bias)
        self.wv = nn.Linear(hidden_dim, hidden_dim, bias=attn_bias)
        self.wo = nn.Linear(hidden_dim, hidden_dim, bias=attn_bias)

    def forward(self, probes: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        # probes: (E, K, D)   kv: (E, T, D)  (all E share the same T within a length-bucket) -> (E, K, D)
        E, K, _ = probes.shape
        T = kv.shape[1]
        H, hd = self.num_heads, self.head_dim
        q = self.wq(probes).view(E, K, H, hd).transpose(1, 2)  # (E,H,K,hd)
        k = self.wk(kv).view(E, T, H, hd).transpose(1, 2)
        v = self.wv(kv).view(E, T, H, hd).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v)  # (E,H,K,hd)
        return self.wo(out.transpose(1, 2).reshape(E, K, H * hd))

    @torch.no_grad()
    def init_from_packed(self, wqkv: nn.Linear, wo: nn.Linear):
        hidden = self.wq.weight.shape[0]
        w = wqkv.weight
        self.wq.weight.copy_(w[0:hidden])
        self.wk.weight.copy_(w[hidden:2 * hidden])
        self.wv.weight.copy_(w[2 * hidden:3 * hidden])
        if wqkv.bias is not None and self.wq.bias is not None:
            b = wqkv.bias
            self.wq.bias.copy_(b[0:hidden])
            self.wk.bias.copy_(b[hidden:2 * hidden])
            self.wv.bias.copy_(b[2 * hidden:3 * hidden])
        self.wo.weight.copy_(wo.weight)
        if wo.bias is not None and self.wo.bias is not None:
            self.wo.bias.copy_(wo.bias)


class VideoChat3MoPProbeFamily(nn.Module):
    def __init__(self, hidden_dim, num_heads, num_probes, num_layers, attn_bias=True):
        super().__init__()
        self.num_probes = num_probes
        self.probes = nn.Parameter(torch.zeros(1, num_probes, hidden_dim))
        self.interactions = nn.ModuleList(
            [VideoChat3MoPCrossAttention(hidden_dim, num_heads, attn_bias) for _ in range(num_layers)])

    def init_probes(self, std: float = 0.02):
        nn.init.normal_(self.probes, mean=0.0, std=std)


def _length_buckets(row_lists, device):
    """Group rows by exact length -> list of (row_index_tensor(n,), kv_index_tensor(n, L)).

    row_lists[i] is the list of hidden_states rows for the i-th item (example/family-entry)."""
    by_len = defaultdict(list)
    for i, rows in enumerate(row_lists):
        by_len[len(rows)].append(i)
    buckets = []
    for L, items in by_len.items():
        item_idx = torch.tensor(items, dtype=torch.long, device=device)
        kv_idx = torch.tensor([row_lists[i] for i in items], dtype=torch.long, device=device)  # (n, L)
        buckets.append((item_idx, kv_idx))
    return buckets


class MoPState:
    pass


class VideoChat3MoPProber(nn.Module):
    def __init__(self, hidden_dim, num_heads, text_hidden_size, connector_hidden, modalities,
                 num_general_probes=8, num_specific_probes=8, num_layers=27,
                 probe_disentangle_weight=100.0, attn_bias=True):
        super().__init__()
        self.modalities = list(modalities)
        self.num_modalities = len(self.modalities)
        self.num_general_probes = num_general_probes
        self.num_specific_probes = num_specific_probes
        self.num_layers = num_layers
        self.probe_disentangle_weight = probe_disentangle_weight
        self.general = VideoChat3MoPProbeFamily(hidden_dim, num_heads, num_general_probes, num_layers, attn_bias)
        self.specific = nn.ModuleList(
            [VideoChat3MoPProbeFamily(hidden_dim, num_heads, num_specific_probes, num_layers, attn_bias)
             for _ in self.modalities])
        self.connector = nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=1e-5),
            nn.Linear(hidden_dim, connector_hidden, bias=True),
            nn.GELU(),
            nn.Linear(connector_hidden, text_hidden_size, bias=True),
        )

    # ---- weight init (DTensor/FSDP-safe) ----
    @torch.no_grad()
    def init_weights(self):
        def _normal(std):
            return lambda t: nn.init.normal_(t, mean=0.0, std=std)
        for fam in [self.general, *self.specific]:
            init_params(fam.probes, _normal(0.02))
            for inter in fam.interactions:
                for lin in (inter.wq, inter.wk, inter.wv, inter.wo):
                    init_params(lin.weight, _normal(0.02))
                    if lin.bias is not None:
                        init_params(lin.bias, nn.init.zeros_)
        for mod in self.connector.modules():
            if isinstance(mod, nn.Linear):
                init_params(mod.weight, _normal(0.02))
                if mod.bias is not None:
                    init_params(mod.bias, nn.init.zeros_)
            elif isinstance(mod, nn.LayerNorm):
                init_params(mod.weight, nn.init.ones_)
                init_params(mod.bias, nn.init.zeros_)

    @torch.no_grad()
    def init_interactions_from_encoder(self, encoder):
        blocks = encoder.blocks
        n = min(len(blocks), self.num_layers)
        for l in range(n):
            wqkv_w = blocks[l].wqkv.weight
            wo_w = blocks[l].wo.weight
            full_wqkv = wqkv_w.full_tensor() if hasattr(wqkv_w, "full_tensor") else wqkv_w
            full_wo = wo_w.full_tensor() if hasattr(wo_w, "full_tensor") else wo_w
            H = full_wo.shape[0]
            has_bias = blocks[l].wqkv.bias is not None
            if has_bias:
                fb_qkv = blocks[l].wqkv.bias.full_tensor() if hasattr(blocks[l].wqkv.bias, "full_tensor") else blocks[l].wqkv.bias
                fb_o = blocks[l].wo.bias.full_tensor() if hasattr(blocks[l].wo.bias, "full_tensor") else blocks[l].wo.bias
            for fam in [self.general, *self.specific]:
                inter = fam.interactions[l]
                for j, lin in enumerate((inter.wq, inter.wk, inter.wv)):
                    src = full_wqkv[j * H:(j + 1) * H]
                    init_params(lin.weight, (lambda s: (lambda t: t.copy_(s)))(src))
                    if lin.bias is not None and has_bias:
                        init_params(lin.bias, (lambda s: (lambda t: t.copy_(s)))(fb_qkv[j * H:(j + 1) * H]))
                init_params(inter.wo.weight, (lambda s: (lambda t: t.copy_(s)))(full_wo))
                if inter.wo.bias is not None and has_bias:
                    init_params(inter.wo.bias, (lambda s: (lambda t: t.copy_(s)))(fb_o))

    # ---- inline driver (length-bucketed batched) ----
    def init_state(self, routing: MoPRouting, dtype, device) -> MoPState:
        st = MoPState()
        ne = routing.num_examples
        # per-example general rows = concat of ALL its modality spans (present-modalities of the example)
        gen_rows = [[] for _ in range(ne)]
        spec_rows = {mi: [] for mi in range(self.num_modalities)}   # rows for each present example
        spec_ex = {mi: [] for mi in range(self.num_modalities)}      # which example each spec entry is
        for m, e, s, l in routing.token_spans:
            gen_rows[e].extend(range(s, s + l))
        for mi in range(self.num_modalities):
            for e in range(ne):
                rows = []
                for m, ee, s, l in routing.token_spans:
                    if ee == e and m == mi:
                        rows.extend(range(s, s + l))
                if rows:
                    spec_ex[mi].append(e)
                    spec_rows[mi].append(rows)

        st.num_examples = ne
        st.gen_probes = self.general.probes.to(dtype).expand(ne, -1, -1).contiguous()
        st.gen_buckets = _length_buckets(gen_rows, device)
        st.spec_ex = spec_ex
        st.spec_row_of_ex = {mi: {e: r for r, e in enumerate(spec_ex[mi])} for mi in range(self.num_modalities)}
        st.spec_probes = {}
        st.spec_buckets = {}
        for mi in range(self.num_modalities):
            n_m = len(spec_ex[mi])
            if n_m > 0:
                st.spec_probes[mi] = self.specific[mi].probes.to(dtype).expand(n_m, -1, -1).contiguous()
                st.spec_buckets[mi] = _length_buckets(spec_rows[mi], device)
            else:
                st.spec_probes[mi] = None
                st.spec_buckets[mi] = []
        st.dis_terms = []
        return st

    def step(self, layer_idx, hidden_states, routing: MoPRouting, state: MoPState):
        # general
        inter = self.general.interactions[layer_idx]
        new_gen = torch.zeros_like(state.gen_probes)
        for item_idx, kv_idx in state.gen_buckets:
            kv = hidden_states[kv_idx]                       # (n, L, D)
            out = inter(state.gen_probes[item_idx], kv)      # (n, Kg, D)
            new_gen = new_gen.index_copy(0, item_idx, out)
        state.gen_probes = new_gen
        # specific per modality
        for mi in range(self.num_modalities):
            if state.spec_probes[mi] is None:
                continue
            interm = self.specific[mi].interactions[layer_idx]
            new_sp = torch.zeros_like(state.spec_probes[mi])
            for item_idx, kv_idx in state.spec_buckets[mi]:
                kv = hidden_states[kv_idx]
                out = interm(state.spec_probes[mi][item_idx], kv)
                new_sp = new_sp.index_copy(0, item_idx, out)
            state.spec_probes[mi] = new_sp
        if torch.is_grad_enabled():
            state.dis_terms.append(self._layer_dis(state))

    def _layer_dis(self, state: MoPState):
        # batched off-diagonal cosine over each example's [general; present specifics]
        ne = state.num_examples
        Kg, Ks, M = self.num_general_probes, self.num_specific_probes, self.num_modalities
        D = state.gen_probes.shape[-1]
        Kmax = Kg + M * Ks
        P = state.gen_probes.new_zeros(ne, Kmax, D)
        valid = torch.zeros(ne, Kmax, dtype=torch.bool, device=P.device)
        P[:, :Kg] = state.gen_probes
        valid[:, :Kg] = True
        for mi in range(M):
            if state.spec_probes[mi] is None:
                continue
            ex_idx = torch.tensor(state.spec_ex[mi], dtype=torch.long, device=P.device)
            P[ex_idx, Kg + mi * Ks: Kg + (mi + 1) * Ks] = state.spec_probes[mi]
            valid[ex_idx, Kg + mi * Ks: Kg + (mi + 1) * Ks] = True
        Pn = F.normalize(P.float(), dim=-1) * valid.unsqueeze(-1)
        S = torch.bmm(Pn, Pn.transpose(1, 2)).abs()             # (ne, Kmax, Kmax)
        pair = valid.unsqueeze(2) & valid.unsqueeze(1)
        eye = torch.eye(Kmax, dtype=torch.bool, device=P.device)
        off = pair & (~eye)
        Ke = valid.sum(1).float()
        denom = (Ke * (Ke - 1)).clamp(min=1)
        per_ex = (S * off).sum(dim=(1, 2)) / denom
        return per_ex.mean()

    def finalize(self, routing: MoPRouting, state: MoPState, training=None):
        # `training` accepted for call-site compatibility; L_dis / param_touch are gated on
        # torch.is_grad_enabled() (robust to the ViT's .eval() flag set by freeze logic).
        chunks = []
        for e in range(state.num_examples):
            chunks.append(state.gen_probes[e])                 # (Kg, D)
            for mi in routing.present_modalities(e):
                chunks.append(state.spec_probes[mi][state.spec_row_of_ex[mi][e]])  # (Ks, D)
        probe_features = self.connector(torch.cat(chunks, dim=0))
        if state.dis_terms:
            disentangle_loss = torch.stack(state.dis_terms).mean()
        else:
            disentangle_loss = probe_features.sum() * 0.0
        param_touch = probe_features.sum() * 0.0
        if torch.is_grad_enabled():
            present_any = set(m for m, _e, _s, _l in routing.token_spans)
            for mi in range(self.num_modalities):
                if mi not in present_any:
                    param_touch = param_touch + 0.0 * sum(p.sum() for p in self.specific[mi].parameters())
        return probe_features, disentangle_loss, param_touch
