"""
Mask-Free Occlusion / Reliability Gate (Section 3 of the design doc).

For each image token z_i^(ℓ), predicts a soft probability p_i^(ℓ) ∈ (0,1)
that the token is unreliable/occluded, conditioned on prompt similarity.

    s_i^(ℓ) = max_j cos(z_i^(ℓ), z_{v,t,j})     (prompt evidence)
    p_i^(ℓ) = σ(g_ω([z_i^(ℓ), s_i^(ℓ), pos_i^(ℓ)]))

No oracle mask is required at inference.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class OcclusionGate(nn.Module):
    """
    Per-level gate network that predicts occlusion probability for each
    spatial token using prompt-conditioned evidence.
    
    Args:
        feature_channels: list of channel dims per backbone level, e.g. [256, 512, 1024]
        prompt_dim: dimension of prompt tokens (hidden_dim), e.g. 256
        gate_hidden_dim: hidden dimension of the gate MLP (default 256)
        pos_dim: dimension of positional encoding fed into the gate
        selection_mode: 'threshold' or 'topm'
        threshold: τ for threshold mode
        top_m: M per level for topm mode
    """

    def __init__(
        self,
        feature_channels,
        prompt_dim=256,
        gate_hidden_dim=256,
        pos_dim=256,
        selection_mode='topm',
        threshold=0.5,
        top_m=128,
    ):
        super().__init__()
        self.selection_mode = selection_mode
        self.threshold = threshold
        self.top_m = top_m
        self.num_levels = len(feature_channels)

        # Per-level projection to prompt_dim for similarity computation
        self.feat_proj = nn.ModuleList([
            nn.Linear(C, prompt_dim) if C != prompt_dim else nn.Identity()
            for C in feature_channels
        ])

        # Per-level gate MLP:  input = [z_proj, s, pos]  → scalar logit
        # z_proj: prompt_dim, s: 1, pos: pos_dim
        gate_input_dim = prompt_dim + 1 + pos_dim
        self.gate_mlp = nn.ModuleList([
            nn.Sequential(
                nn.Linear(gate_input_dim, gate_hidden_dim),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden_dim, gate_hidden_dim // 2),
                nn.ReLU(inplace=True),
                nn.Linear(gate_hidden_dim // 2, 1),
            )
            for _ in feature_channels
        ])

        # Per-level pos projection (backbone positional encodings → pos_dim).
        # Positional encodings from the backbone's PositionEmbeddingSineHW always
        # have exactly hidden_dim (= pos_dim = 256) channels at every level,
        # regardless of the backbone feature channel width (C_ℓ). Using
        # feature_channels here caused the shape mismatch "4400x256 @ 512x256".
        self.pos_proj = nn.ModuleList([
            nn.Identity()   # pos already has pos_dim channels at all levels
            for _ in feature_channels
        ])

        self._reset_parameters()

    def _reset_parameters(self):
        """
        Initialize gate so that p ≈ 0 at the start of training.

        Why -5.0 instead of -2.0:
          sigmoid(-2.0) ≈ 0.12  →  12 % of each blended token is FRM output.
          sigmoid(-5.0) ≈ 0.007 →   0.7 % of each blended token is FRM output.

        Even with zero-initialized output_proj (ẑ = 0), a small p still
        attenuates the original feature by (1-p).  With p ≈ 0.007 the
        attenuation is < 1 %, effectively a no-op, preserving the pretrained
        CountGD detection performance on the very first epoch-0 evaluation.
        """
        for mlp in self.gate_mlp:
            # Last linear layer: bias = -5 → p = sigmoid(-5) ≈ 0.007 at init
            nn.init.constant_(mlp[-1].bias, -5.0)
            nn.init.zeros_(mlp[-1].weight)

    def _compute_prompt_similarity(self, z_proj, prompt_tokens, prompt_mask):
        """
        Compute per-token prompt evidence score.
        
        Args:
            z_proj:        [B, N, D]  projected image tokens
            prompt_tokens: [B, L, D]  fused prompt tokens (text + exemplar)
            prompt_mask:   [B, L]     True = valid token, False = padding
            
        Returns:
            s: [B, N, 1]  max cosine similarity to any prompt token
        """
        # Normalize
        z_norm = F.normalize(z_proj, dim=-1)              # [B, N, D]
        p_norm = F.normalize(prompt_tokens, dim=-1)       # [B, L, D]

        # Cosine similarity: [B, N, L]
        sim = torch.bmm(z_norm, p_norm.transpose(1, 2))

        # Mask out padding tokens
        if prompt_mask is not None:
            sim = sim.masked_fill(~prompt_mask[:, None, :], float('-inf'))

        # Max over prompt tokens: [B, N]
        s = sim.max(dim=-1).values
        # Clamp -inf to 0 for positions where all prompts are masked
        s = s.clamp(min=0.0)

        return s.unsqueeze(-1)  # [B, N, 1]

    def forward(self, features, positions, prompt_tokens, prompt_mask):
        """
        Predict occlusion gate values for all levels.
        
        Args:
            features:  list of [B, C_ℓ, H_ℓ, W_ℓ] backbone feature tensors
            positions: list of [B, C_ℓ, H_ℓ, W_ℓ] positional encodings
            prompt_tokens: [B, L, D]  fused prompt tokens (text + exemplars)
            prompt_mask:   [B, L]     True = valid, False = padding
            
        Returns:
            gate_values: list of [B, 1, H_ℓ, W_ℓ] soft occlusion probabilities
            selected_indices: list of [B, M_ℓ] indices of tokens to reconstruct
        """
        gate_values = []
        selected_indices = []

        for lvl in range(self.num_levels):
            feat = features[lvl]   # [B, C, H, W]
            pos = positions[lvl]   # [B, C, H, W]
            B, C, H, W = feat.shape

            # Flatten spatial dims
            feat_flat = feat.flatten(2).transpose(1, 2)  # [B, HW, C]
            pos_flat = pos.flatten(2).transpose(1, 2)    # [B, HW, C]

            # Project features and positions to gate input space
            z_proj = self.feat_proj[lvl](feat_flat)      # [B, HW, prompt_dim]
            pos_proj = self.pos_proj[lvl](pos_flat)      # [B, HW, pos_dim]

            # Compute prompt similarity
            s = self._compute_prompt_similarity(z_proj, prompt_tokens, prompt_mask)  # [B, HW, 1]

            # Concatenate gate inputs
            gate_input = torch.cat([z_proj, s, pos_proj], dim=-1)  # [B, HW, gate_input_dim]

            # Gate MLP → logit
            logit = self.gate_mlp[lvl](gate_input)  # [B, HW, 1]
            p = torch.sigmoid(logit)                 # [B, HW, 1]

            # Reshape to spatial
            p_spatial = p.transpose(1, 2).view(B, 1, H, W)  # [B, 1, H, W]
            gate_values.append(p_spatial)

            # Select tokens for reconstruction
            p_flat = p.squeeze(-1)  # [B, HW]
            if self.selection_mode == 'threshold':
                # Variable number of tokens per sample
                indices = [torch.where(p_flat[b] > self.threshold)[0]
                           for b in range(B)]
                selected_indices.append(indices)
            else:
                # Top-M: cap at 25 % of spatial tokens per level so we never
                # reconstruct the majority of the feature map at smaller levels.
                # e.g. 13×13 = 169 → cap = 42 (not 128 which would be 75 %!).
                # The absolute limit self.top_m still applies as an upper bound.
                M = min(self.top_m, max(H * W // 4, 1))
                _, topk_idx = p_flat.topk(M, dim=1)  # [B, M]
                selected_indices.append(topk_idx)

        return gate_values, selected_indices
