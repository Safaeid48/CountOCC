"""
Mixture-of-Experts Transformer Decoder (MoETransformerDecoder).

Wraps an existing TransformerDecoder and adds K expert FFNs per layer with
soft token-level routing conditioned on the query content and an optional
scalar occlusion-gate signal (gate_p).

Architecture per layer:
  1. Base layer (self-attn + cross-attn + text-attn + base FFN) → h
  2. Router: w_k = softmax( MLP([h, gate_p]) )          [nq, bs, K]
  3. Expert mix: e   = Σ_k  w_k * Expert_k(h)
  4. Residual + norm: output = LN(h + e)

Outputs:
  hs              – list of [bs, nq, d_model] per decoder layer
  references      – list of [bs, nq, 4]      per decoder layer (+1 init)
  all_routing_weights – list of [nq, bs, K]  per decoder layer (for L_bal)
"""

import copy
import torch
import torch.nn as nn
import torch.nn.functional as F

from groundingdino.util.misc import inverse_sigmoid
from .utils import gen_sineembed_for_position


class MoETransformerDecoder(nn.Module):
    """
    Args:
        base_decoder  : TransformerDecoder whose layers are cloned as the
                        attention backbone of each MoE layer.
        d_model       : model dimension (default 256).
        d_ffn         : expert FFN hidden dimension.
        dropout       : dropout inside expert FFNs.
        n_levels      : number of feature-map levels (passed through to layers).
        n_heads       : number of attention heads (passed through).
        n_points      : deformable-attention sampling points (passed through).
        num_experts   : number of experts K  (e.g. 3 → V / O / S).
        gate_hidden_dim: hidden dim of the per-layer routing MLP.
        use_text_cross_attention: unused flag kept for API compatibility.
    """

    def __init__(
        self,
        base_decoder,
        d_model: int = 256,
        d_ffn: int = 2048,
        dropout: float = 0.0,
        n_levels: int = 4,
        n_heads: int = 8,
        n_points: int = 4,
        num_experts: int = 3,
        gate_hidden_dim: int = 128,
        use_text_cross_attention: bool = True,
    ):
        super().__init__()

        self.d_model = d_model
        self.num_experts = num_experts
        self.num_layers = base_decoder.num_layers

        # ── Attention backbone: clone base decoder layers ──────────────
        self.layers = nn.ModuleList([
            copy.deepcopy(base_decoder.layers[i])
            for i in range(self.num_layers)
        ])

        # ── K expert FFNs per layer ────────────────────────────────────
        # Each expert is an independent 2-layer MLP (d_model → d_ffn → d_model)
        self.expert_ffns = nn.ModuleList([
            nn.ModuleList([
                nn.Sequential(
                    nn.Linear(d_model, d_ffn),
                    nn.GELU(),
                    nn.Dropout(dropout),
                    nn.Linear(d_ffn, d_model),
                    nn.Dropout(dropout),
                )
                for _ in range(num_experts)
            ])
            for _ in range(self.num_layers)
        ])

        # ── Post-expert layer norms ────────────────────────────────────
        self.expert_norms = nn.ModuleList([
            nn.LayerNorm(d_model)
            for _ in range(self.num_layers)
        ])

        # ── Per-layer routing MLP: [d_model + 1] → K ──────────────────
        # Input is the detached layer output + scalar gate_p.
        self.routers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model + 1, gate_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden_dim, num_experts),
            )
            for _ in range(self.num_layers)
        ])

        # ── Copy structural components from base decoder ───────────────
        self.norm = copy.deepcopy(base_decoder.norm) \
            if base_decoder.norm is not None else nn.LayerNorm(d_model)
        self.return_intermediate = base_decoder.return_intermediate
        self.query_dim = base_decoder.query_dim
        self.ref_point_head = copy.deepcopy(base_decoder.ref_point_head)
        self.query_scale = copy.deepcopy(base_decoder.query_scale) \
            if base_decoder.query_scale is not None else None
        # bbox / class heads are shared (set later by GroundingDINO)
        self.bbox_embed = base_decoder.bbox_embed
        self.class_embed = base_decoder.class_embed

        self._init_expert_weights()

    # ------------------------------------------------------------------
    def _init_expert_weights(self):
        """Small output-layer init so experts start near identity."""
        for layer_experts in self.expert_ffns:
            for expert in layer_experts:
                # Last linear: near-zero weights → expert starts as ~0 residual
                nn.init.normal_(expert[-2].weight, std=0.02)
                nn.init.zeros_(expert[-2].bias)

    # ------------------------------------------------------------------
    def forward(
        self,
        tgt,                          # [nq, bs, d_model]
        memory,                       # [hw, bs, d_model]
        tgt_mask=None,
        memory_mask=None,
        tgt_key_padding_mask=None,
        memory_key_padding_mask=None,
        pos=None,                     # [hw, bs, d_model]
        refpoints_unsigmoid=None,     # [nq, bs, 4]
        level_start_index=None,
        spatial_shapes=None,
        valid_ratios=None,
        memory_text=None,
        text_attention_mask=None,
        gate_p=None,                  # [B] per-image gate probability, or scalar, or None
    ):
        """
        Returns
        -------
        hs               : list[Tensor[bs, nq, d_model]]  len = num_layers
        ref_points       : list[Tensor[bs, nq, 4]]        len = num_layers + 1
        all_routing_weights : list[Tensor[nq, bs, K]]     len = num_layers
        """
        output = tgt                              # [nq, bs, d_model]
        intermediate = []
        reference_points = refpoints_unsigmoid.sigmoid()
        ref_points = [reference_points.transpose(0, 1)]   # [bs, nq, 4]

        all_routing_weights = []

        # Per-image gate probability: [bs] vector.
        # FIX (v2): accept [B] tensor so the router can differentiate occluded
        # images from clean ones within the same batch. Previously a batch-mean
        # scalar was used → identical routing signal for every image → routing
        # diversity ≈ 0 across the batch → balance loss ≈ 0.
        nq_init, bs, d_model = output.shape
        if gate_p is None:
            gp = output.new_zeros(bs)            # [bs]
        else:
            gp = gate_p.reshape(-1)              # [bs] or scalar broadcast
            if gp.numel() == 1:
                gp = gp.expand(bs)               # broadcast scalar → [bs]

        for layer_id, layer in enumerate(self.layers):
            # ── Build conditional query position ───────────────────────
            if reference_points.shape[-1] == 4:
                reference_points_input = (
                    reference_points[:, :, None]
                    * torch.cat([valid_ratios, valid_ratios], -1)[None, :]
                )  # [nq, bs, n_levels, 4]
            else:
                reference_points_input = (
                    reference_points[:, :, None] * valid_ratios[None, :]
                )  # [nq, bs, n_levels, 2]

            query_sine_embed = gen_sineembed_for_position(
                reference_points_input[:, :, 0, :]
            )  # [nq, bs, 2*d_model]

            raw_query_pos = self.ref_point_head(query_sine_embed)  # [nq, bs, d_model]
            pos_scale = self.query_scale(output) if self.query_scale is not None else 1
            query_pos = pos_scale * raw_query_pos

            # ── Base attention layers (self-attn + cross-attn + text) ──
            output = layer(
                tgt=output,
                tgt_query_pos=query_pos,
                tgt_query_sine_embed=query_sine_embed,
                tgt_key_padding_mask=tgt_key_padding_mask,
                tgt_reference_points=reference_points_input,
                memory_text=memory_text,
                text_attention_mask=text_attention_mask,
                memory=memory,
                memory_key_padding_mask=memory_key_padding_mask,
                memory_level_start_index=level_start_index,
                memory_spatial_shapes=spatial_shapes,
                memory_pos=pos,
                self_attn_mask=tgt_mask,
                cross_attn_mask=memory_mask,
            )  # [nq, bs, d_model]

            # ── MoE expert routing ─────────────────────────────────────
            nq, bs, d = output.shape

            # Router input: content + per-image gate signal
            # gp: [bs] → [1, bs, 1] → [nq, bs, 1] (each image has its own gate prob)
            gp_expand = gp[None, :, None].expand(nq, bs, 1)  # [nq, bs, 1]
            router_in = torch.cat([output.detach(), gp_expand], dim=-1)  # [nq, bs, d+1]
            routing_logits  = self.routers[layer_id](router_in)          # [nq, bs, K]
            routing_weights = routing_logits.softmax(dim=-1)             # [nq, bs, K]
            all_routing_weights.append(routing_weights)

            # Weighted sum of K expert outputs
            expert_out = torch.zeros_like(output)
            for k in range(self.num_experts):
                w_k   = routing_weights[..., k : k + 1]       # [nq, bs, 1]
                out_k = self.expert_ffns[layer_id][k](output)  # [nq, bs, d_model]
                expert_out = expert_out + w_k * out_k

            # Residual + norm
            output = self.expert_norms[layer_id](output + expert_out)

            # ── Iterative box refinement ───────────────────────────────
            if self.bbox_embed is not None:
                delta_unsig = self.bbox_embed[layer_id](output)
                new_ref = delta_unsig + inverse_sigmoid(reference_points)
                reference_points = new_ref.sigmoid().detach()
                ref_points.append(reference_points.transpose(0, 1))  # [bs, nq, 4]

            intermediate.append(
                self.norm(output).transpose(0, 1)  # [bs, nq, d_model]
            )

        return intermediate, ref_points, all_routing_weights
