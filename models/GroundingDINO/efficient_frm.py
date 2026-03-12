"""
Efficient Feature Reconstruction Module (Section 4 of the design doc).

Replaces the oracle-mask FRM with:
  - Windowed Self-Attention (WSA) on reconstruction queries
  - Multi-scale Deformable Cross-Attention (MS-DeformAttn) to backbone pyramid
  - Prompt cross-attention conditioning
  - MLP refinement head
  - Soft blending via gate probabilities p

Memory complexity:
  WSA:          O(N_o · w²)
  DeformCA:     O(N_o · h · L · P)
  (bounded vs. global SA O(N_o²) and full CA O(N_o · N_v))
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class WindowedSelfAttention(nn.Module):
    """
    Windowed Multi-Head Self-Attention on 2D token grids.
    Partitions the spatial grid into windows of size w×w and
    applies MHSA independently within each window.

    Optional shifted-window layer (Swin-style) for cross-window flow.
    """

    def __init__(self, d_model, nhead, window_size=8, dropout=0.1, use_shift=False):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.window_size = window_size
        self.use_shift = use_shift
        self.shift_size = window_size // 2 if use_shift else 0

        self.attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def _pad_to_window(self, x, H, W):
        """Pad H, W to multiples of window_size."""
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = x.view(x.shape[0], H, W, self.d_model)
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))  # pad W then H
            _, H, W, _ = x.shape
            x = x.view(x.shape[0], H * W, self.d_model)
        return x, H, W

    def forward(self, x, H, W):
        """
        Args:
            x: [B, N, D]  where N = H * W
            H, W: spatial dimensions
        Returns:
            x: [B, N_orig, D]
        """
        B, N_orig, D = x.shape
        ws = self.window_size

        # Pad if needed
        x_padded, Hp, Wp = self._pad_to_window(x, H, W)

        # Reshape to spatial
        x_2d = x_padded.view(B, Hp, Wp, D)

        # Shifted window
        if self.shift_size > 0:
            x_2d = torch.roll(x_2d, shifts=(-self.shift_size, -self.shift_size), dims=(1, 2))

        # Partition into windows: [B * nW, ws*ws, D]
        nH = Hp // ws
        nW = Wp // ws
        x_windows = x_2d.view(B, nH, ws, nW, ws, D)
        x_windows = x_windows.permute(0, 1, 3, 2, 4, 5).contiguous()
        x_windows = x_windows.view(B * nH * nW, ws * ws, D)

        # Self-attention within each window
        residual = x_windows
        x_attn = self.attn(x_windows, x_windows, x_windows)[0]
        x_windows = self.norm(residual + self.dropout(x_attn))

        # Merge windows back
        x_windows = x_windows.view(B, nH, nW, ws, ws, D)
        x_2d = x_windows.permute(0, 1, 3, 2, 4, 5).contiguous().view(B, Hp, Wp, D)

        # Reverse shift
        if self.shift_size > 0:
            x_2d = torch.roll(x_2d, shifts=(self.shift_size, self.shift_size), dims=(1, 2))

        # Remove padding
        x_out = x_2d[:, :H, :W, :].contiguous().view(B, H * W, D)

        # Only return original number of tokens
        return x_out[:, :N_orig, :]


class DeformableCrossAttention(nn.Module):
    """
    Simplified multi-scale deformable cross-attention for the FRM.
    
    Each query predicts sampling offsets and attention weights for P points
    per head per level, sampling from the multi-scale feature pyramid.
    
    Uses PyTorch-native bilinear grid_sample (no custom CUDA ops needed).
    """

    def __init__(self, d_model, nhead=8, num_levels=3, num_points=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.num_levels = num_levels
        self.num_points = num_points
        self.head_dim = d_model // nhead

        # Offset prediction: per head, per level, per point, 2D offset
        self.sampling_offsets = nn.Linear(d_model, nhead * num_levels * num_points * 2)
        # Attention weights: per head, per level * per point
        self.attention_weights = nn.Linear(d_model, nhead * num_levels * num_points)
        # Value projection (applied to multi-scale features)
        self.value_proj = nn.Linear(d_model, d_model)
        # Output projection
        self.output_proj = nn.Linear(d_model, d_model)

        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self):
        nn.init.constant_(self.sampling_offsets.weight.data, 0.0)
        thetas = torch.arange(self.nhead, dtype=torch.float32) * (
            2.0 * math.pi / self.nhead
        )
        grid_init = torch.stack([thetas.cos(), thetas.sin()], -1)
        grid_init = (
            (grid_init / grid_init.abs().max(-1, keepdim=True)[0])
            .view(self.nhead, 1, 1, 2)
            .repeat(1, self.num_levels, self.num_points, 1)
        )
        for i in range(self.num_points):
            grid_init[:, :, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias = nn.Parameter(grid_init.view(-1))

        nn.init.constant_(self.attention_weights.weight.data, 0.0)
        nn.init.constant_(self.attention_weights.bias.data, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight.data)
        nn.init.constant_(self.value_proj.bias.data, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight.data)
        nn.init.constant_(self.output_proj.bias.data, 0.0)

    def forward(self, query, reference_points, multi_scale_values, spatial_shapes):
        """
        Args:
            query:            [B, Nq, D]  reconstruction queries
            reference_points: [B, Nq, 2]  normalized (x, y) coords in [0, 1]
            multi_scale_values: list of [B, C_ℓ, H_ℓ, W_ℓ] (already projected to D)
            spatial_shapes:   list of (H_ℓ, W_ℓ) tuples
            
        Returns:
            output: [B, Nq, D]
        """
        B, Nq, D = query.shape
        residual = query

        # Predict offsets and weights
        offsets = self.sampling_offsets(query)  # [B, Nq, nhead * num_levels * num_points * 2]
        offsets = offsets.view(B, Nq, self.nhead, self.num_levels, self.num_points, 2)

        attn_weights = self.attention_weights(query)  # [B, Nq, nhead * num_levels * num_points]
        attn_weights = attn_weights.view(B, Nq, self.nhead, self.num_levels * self.num_points)
        attn_weights = attn_weights.softmax(-1)
        attn_weights = attn_weights.view(B, Nq, self.nhead, self.num_levels, self.num_points)

        # Sample from each level
        sampled_values = []
        for lvl_idx in range(min(self.num_levels, len(multi_scale_values))):
            H_l, W_l = spatial_shapes[lvl_idx]
            value_l = multi_scale_values[lvl_idx]  # [B, D, H_l, W_l]

            # Project values
            value_l_flat = value_l.flatten(2).transpose(1, 2)  # [B, H_l*W_l, D]
            value_l_proj = self.value_proj(value_l_flat)  # [B, H_l*W_l, D]
            value_l_proj = value_l_proj.view(B, H_l, W_l, self.nhead, self.head_dim)
            value_l_proj = value_l_proj.permute(0, 3, 4, 1, 2)  # [B, nhead, head_dim, H_l, W_l]
            value_l_proj = value_l_proj.reshape(B * self.nhead, self.head_dim, H_l, W_l)

            # Compute sampling locations
            # reference_points: [B, Nq, 2] in [0, 1]
            # offsets for this level: [B, Nq, nhead, num_points, 2]
            offset_normalizer = torch.tensor([W_l, H_l], device=query.device, dtype=query.dtype)
            ref_expanded = reference_points[:, :, None, None, :]  # [B, Nq, 1, 1, 2]
            level_offsets = offsets[:, :, :, lvl_idx, :, :]  # [B, Nq, nhead, num_points, 2]
            sampling_locs = ref_expanded + level_offsets / offset_normalizer[None, None, None, None, :]
            # Convert to grid_sample coords: [0,1] → [-1,1]
            grid = 2.0 * sampling_locs - 1.0  # [B, Nq, nhead, num_points, 2]
            grid = grid.permute(0, 2, 1, 3, 4)  # [B, nhead, Nq, num_points, 2]
            grid = grid.reshape(B * self.nhead, Nq, self.num_points, 2)

            # grid_sample: [B*nhead, head_dim, Nq, num_points]
            sampled = F.grid_sample(
                value_l_proj, grid,
                mode='bilinear', padding_mode='zeros', align_corners=False
            )
            sampled_values.append(sampled)  # [B*nhead, head_dim, Nq, num_points]

        # Handle case where we have fewer levels than expected
        while len(sampled_values) < self.num_levels:
            sampled_values.append(sampled_values[-1])

        # Stack levels: [B*nhead, head_dim, Nq, num_levels, num_points]
        stacked = torch.stack(sampled_values, dim=3)

        # Reshape attention weights
        # attn_weights: [B, Nq, nhead, num_levels, num_points]
        attn_w = attn_weights.permute(0, 2, 1, 3, 4)  # [B, nhead, Nq, num_levels, num_points]
        attn_w = attn_w.reshape(B * self.nhead, 1, Nq, self.num_levels, self.num_points)

        # Weighted sum: [B*nhead, head_dim, Nq]
        output = (stacked * attn_w).sum(dim=(3, 4))  # [B*nhead, head_dim, Nq]
        output = output.view(B, self.nhead, self.head_dim, Nq)
        output = output.permute(0, 3, 1, 2).reshape(B, Nq, D)

        output = self.output_proj(output)
        output = self.norm(residual + self.dropout(output))

        return output


class EfficientFRMLevel(nn.Module):
    """
    Single-level FRM block (for one backbone level).
    
    Steps:
      1. Initialize queries from learnable mask embedding + positional encoding
      2. WSA among reconstruction queries (bounded cost)
      3. MS-DeformAttn to multi-scale backbone features
      4. Cross-attention to prompt tokens
      5. MLP refinement
    """

    def __init__(
        self,
        d_model,
        nhead=8,
        num_levels=3,
        num_points=4,
        window_size=8,
        num_wsa_layers=1,
        use_shifted_window=False,
        dim_feedforward=1024,
        dropout=0.1,
    ):
        super().__init__()
        self.d_model = d_model

        # Learnable mask embedding for this level
        self.mask_embedding = nn.Parameter(torch.randn(1, d_model) * 0.02)

        # Windowed Self-Attention layers
        self.wsa_layers = nn.ModuleList()
        for i in range(num_wsa_layers):
            use_shift = use_shifted_window and (i % 2 == 1)
            self.wsa_layers.append(
                WindowedSelfAttention(d_model, nhead, window_size, dropout, use_shift)
            )

        # Multi-scale deformable cross-attention
        self.deform_ca = DeformableCrossAttention(
            d_model, nhead, num_levels, num_points, dropout
        )

        # Prompt cross-attention
        self.prompt_ca = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.prompt_norm = nn.LayerNorm(d_model)
        self.prompt_dropout = nn.Dropout(dropout)

        # MLP refinement
        self.mlp = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
        )
        self.mlp_norm = nn.LayerNorm(d_model)
        self.mlp_dropout = nn.Dropout(dropout)

    def forward(
        self,
        selected_indices,     # [B, M] indices of tokens to reconstruct
        positions_flat,       # [B, HW, D] positional encodings (flattened)
        reference_coords,     # [B, M, 2] normalized (x, y) coords
        multi_scale_values,   # list of [B, D, H_l, W_l] projected features
        spatial_shapes,       # list of (H_l, W_l)
        prompt_tokens,        # [B, L, D] fused prompt tokens
        prompt_mask,          # [B, L] True = valid
        H, W,                 # spatial dims of current level
    ):
        """
        Args & Returns:
            Returns reconstructed tokens: [B, M, D]
        """
        B, M = selected_indices.shape
        device = selected_indices.device

        # 1. Initialize reconstruction queries: mask_embedding + PE
        # Gather positional encodings for selected tokens
        idx_expanded = selected_indices.unsqueeze(-1).expand(-1, -1, self.d_model)  # [B, M, D]
        query_pos = torch.gather(positions_flat, 1, idx_expanded)  # [B, M, D]
        queries = self.mask_embedding.expand(B, M, -1) + query_pos  # [B, M, D]

        # 2. Self-Attention among reconstruction queries
        # The selected M tokens are spatially SPARSE (scattered across an H×W grid).
        # Windowed Self-Attention (WSA) partitions a *dense* grid into contiguous
        # windows; applying it to a sparse M-token sequence would group tokens by
        # their sequence position, not their spatial neighbourhood — geometrically
        # meaningless and potentially harmful.
        # Correct approach: standard MHSA over all M selected tokens.
        # Cost: O(M²) which is bounded by top_m (default 128) per level.
        for wsa in self.wsa_layers:
            residual = queries
            # wsa.attn is nn.MultiheadAttention(batch_first=True)
            attn_out = wsa.attn(queries, queries, queries)[0]
            queries = wsa.norm(residual + wsa.dropout(attn_out))

        # 3. Multi-scale Deformable Cross-Attention
        queries = self.deform_ca(
            queries, reference_coords, multi_scale_values, spatial_shapes
        )

        # 4. Prompt Cross-Attention
        residual = queries
        prompt_key_padding = ~prompt_mask if prompt_mask is not None else None
        ca_out = self.prompt_ca(
            queries, prompt_tokens, prompt_tokens,
            key_padding_mask=prompt_key_padding
        )[0]
        queries = self.prompt_norm(residual + self.prompt_dropout(ca_out))

        # 5. MLP refinement
        residual = queries
        mlp_out = self.mlp(queries)
        queries = self.mlp_norm(residual + self.mlp_dropout(mlp_out))

        return queries


class EfficientFRM(nn.Module):
    """
    Full Efficient Feature Reconstruction Module.
    
    Operates on backbone features to reconstruct occluded tokens,
    using gate probabilities for soft blending.
    
    Args:
        backbone_channels:  list of C_ℓ per backbone level
        hidden_dim:         d_model for the FRM (all levels projected here)
        nhead:              number of attention heads
        num_points:         deformable attention sampling points
        window_size:        WSA window size
        num_wsa_layers:     number of WSA layers (1 or 2)
        use_shifted_window: use Swin-style shifted windows
        dim_feedforward:    FFN hidden dim
        dropout:            dropout rate
    """

    def __init__(
        self,
        backbone_channels,
        hidden_dim=256,
        nhead=8,
        num_points=4,
        window_size=8,
        num_wsa_layers=1,
        use_shifted_window=False,
        dim_feedforward=1024,
        dropout=0.1,
    ):
        super().__init__()
        self.backbone_channels = backbone_channels
        self.hidden_dim = hidden_dim
        self.num_levels = len(backbone_channels)

        # Per-level projection: backbone C → hidden_dim
        self.input_proj = nn.ModuleList([
            nn.Linear(C, hidden_dim) if C != hidden_dim else nn.Identity()
            for C in backbone_channels
        ])

        # Per-level back-projection: hidden_dim → backbone C
        # Zero-initialized so FRM starts as a no-op: ẑ = 0 at init,
        # meaning z̃ = (1-p)·z_orig (slight attenuation, no garbage injection).
        # This prevents the randomly initialized FRM from corrupting 75%+ of
        # the semantic feature map during early training (epoch 0 eval crash).
        self.output_proj = nn.ModuleList([
            nn.Linear(hidden_dim, C) if C != hidden_dim else nn.Identity()
            for C in backbone_channels
        ])
        # Apply zero-init AFTER building ModuleList
        self._reset_output_proj()

        # Per-level positional encoding projection.
        # Backbone positional encodings always have hidden_dim channels at every
        # level (output of PositionEmbeddingSineHW), so no projection is needed.
        self.pos_proj = nn.ModuleList([
            nn.Identity()
            for _ in backbone_channels
        ])

        # Shared FRM level block (all levels use same architecture in hidden_dim)
        self.frm_block = EfficientFRMLevel(
            d_model=hidden_dim,
            nhead=nhead,
            num_levels=self.num_levels,
            num_points=num_points,
            window_size=window_size,
            num_wsa_layers=num_wsa_layers,
            use_shifted_window=use_shifted_window,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
        )

    def _reset_output_proj(self):
        """
        Zero-initialize output_proj weights and biases.

        Why: at random init, output_proj maps hidden features to backbone
        channel space with arbitrary magnitude and direction.  With
        gate_top_m=128 and small feature maps (13×13 = 169 tokens at
        level 2), up to 75 % of tokens are blended with garbage, causing
        all 900 detection queries to fire → MAE/RMSE explodes after epoch 0.

        With weight=0: ẑ_i = 0 at init → z̃_i = (1-p_i)·z_orig_i.
        This is a ~12 % magnitude attenuation (for p ≈ 0.12) rather than
        75 % garbage injection.  The detection head can still work from the
        pretrained CountGD weights immediately.  As training proceeds,
        output_proj gains non-zero weights and the FRM learns to produce
        useful reconstructions.
        """
        for proj in self.output_proj:
            if isinstance(proj, nn.Linear):
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)

    def _get_reference_coords(self, selected_indices, H, W, device):
        """
        Convert flat indices to normalized (x, y) coordinates.
        
        Args:
            selected_indices: [B, M] flat indices into H*W grid
            H, W: spatial dimensions
            
        Returns:
            coords: [B, M, 2] normalized coordinates in [0, 1]
        """
        # Convert flat index to (row, col)
        row = selected_indices // W        # [B, M]
        col = selected_indices % W         # [B, M]

        # Normalize to [0, 1]
        x = (col.float() + 0.5) / W       # [B, M]
        y = (row.float() + 0.5) / H       # [B, M]

        return torch.stack([x, y], dim=-1)  # [B, M, 2]

    def forward(
        self,
        features,            # list of NestedTensor or [B, C_ℓ, H_ℓ, W_ℓ]
        positions,           # list of [B, C_ℓ, H_ℓ, W_ℓ]
        gate_values,         # list of [B, 1, H_ℓ, W_ℓ] from OcclusionGate
        selected_indices,    # list of [B, M_ℓ] from OcclusionGate
        prompt_tokens,       # [B, L, D] fused prompt tokens
        prompt_mask,         # [B, L] True = valid
    ):
        """
        Reconstruct and blend features at all levels.
        
        Returns:
            blended_features: list of [B, C_ℓ, H_ℓ, W_ℓ] repaired features
        """
        # Project all levels to hidden_dim for multi-scale cross-attn
        projected_values = []
        spatial_shapes = []
        for lvl in range(self.num_levels):
            # Handle NestedTensor
            if hasattr(features[lvl], 'decompose'):
                src, _ = features[lvl].decompose()
            else:
                src = features[lvl]
            B, C, H, W = src.shape
            spatial_shapes.append((H, W))

            # Project to hidden_dim: [B, C, H, W] → [B, D, H, W]
            src_flat = src.flatten(2).transpose(1, 2)  # [B, HW, C]
            src_proj = self.input_proj[lvl](src_flat)   # [B, HW, D]
            src_proj_spatial = src_proj.transpose(1, 2).view(B, self.hidden_dim, H, W)
            projected_values.append(src_proj_spatial)

        # Process each level
        blended_features = []
        raw_recon_pyr = []          # raw FRM output ẑ_i (before blending)
        selection_mask_pyr = []     # binary [B,1,H,W]: 1 at FRM-selected positions
        for lvl in range(self.num_levels):
            if hasattr(features[lvl], 'decompose'):
                src, mask = features[lvl].decompose()
            else:
                src = features[lvl]
                mask = None

            B, C, H, W = src.shape
            indices = selected_indices[lvl]  # [B, M] or list of variable-length

            # Handle variable-length selection (threshold mode)
            if isinstance(indices, list):
                # Pad to fixed M for batched processing
                max_M = max(len(idx) for idx in indices)
                if max_M == 0:
                    blended_features.append(features[lvl])
                    raw_recon_pyr.append(None)
                    selection_mask_pyr.append(None)
                    continue
                padded_indices = torch.zeros(B, max_M, dtype=torch.long, device=src.device)
                for b in range(B):
                    if len(indices[b]) > 0:
                        padded_indices[b, :len(indices[b])] = indices[b]
                indices = padded_indices

            M = indices.shape[1]
            if M == 0:
                blended_features.append(features[lvl])
                raw_recon_pyr.append(None)
                selection_mask_pyr.append(None)
                continue

            # Get positional encodings
            pos = positions[lvl]  # [B, C, H, W]
            pos_flat = pos.flatten(2).transpose(1, 2)  # [B, HW, C]
            pos_proj = self.pos_proj[lvl](pos_flat)     # [B, HW, D]

            # Get reference coordinates for deformable attention
            ref_coords = self._get_reference_coords(indices, H, W, src.device)

            # Run FRM block
            reconstructed = self.frm_block(
                selected_indices=indices,
                positions_flat=pos_proj,
                reference_coords=ref_coords,
                multi_scale_values=projected_values,
                spatial_shapes=spatial_shapes,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
                H=H, W=W,
            )  # [B, M, D]

            # Project back to original channel dim
            reconstructed_orig = self.output_proj[lvl](reconstructed)  # [B, M, C]

            # Soft blending: z_tilde_i = (1 - p_i) * z_i + p_i * z_hat_i
            p = gate_values[lvl]  # [B, 1, H, W]
            src_flat = src.flatten(2).transpose(1, 2)  # [B, HW, C]

            # Gather gate values for selected tokens
            p_flat = p.flatten(2).transpose(1, 2)  # [B, HW, 1]
            idx_p = indices.unsqueeze(-1)  # [B, M, 1]
            p_selected = torch.gather(p_flat, 1, idx_p)  # [B, M, 1]

            # Gather original features for selected tokens
            idx_expanded = indices.unsqueeze(-1).expand(-1, -1, C)  # [B, M, C]
            orig_selected = torch.gather(src_flat, 1, idx_expanded)  # [B, M, C]

            # Blended features for selected tokens
            blended_selected = (1 - p_selected) * orig_selected + p_selected * reconstructed_orig

            # Cast to src dtype before scatter (AMP can produce float16 from
            # output_proj while src_flat is float32, causing dtype mismatch).
            blended_selected   = blended_selected.to(src_flat.dtype)
            reconstructed_orig = reconstructed_orig.to(src_flat.dtype)

            # Scatter blended tokens back into feature map
            blended_flat = src_flat.clone()
            blended_flat.scatter_(1, idx_expanded, blended_selected)
            blended_spatial = blended_flat.transpose(1, 2).view(B, C, H, W)

            # ── Raw reconstruction ẑ_i: store SELECTED-position tensors ──────
            #
            # IMPORTANT: Do NOT scatter reconstructed_orig into a cloned
            # src_flat and then compute the loss on the resulting map.
            # When the backbone is frozen, src_flat.requires_grad=False, so
            # raw_recon_flat = src_flat.clone() also has requires_grad=False.
            # In-place scatter_ on a non-grad tensor does NOT register
            # reconstructed_orig in the autograd graph even though
            # reconstructed_orig.requires_grad=True.  The loss would be
            # computed (and logged) but its gradient w.r.t. FRM parameters
            # would be zero — a silent gradient break.
            #
            # Fix: store reconstructed_orig [B, M, C] and the flat indices
            # [B, M] directly.  engine.py will gather teacher features at
            # those positions and compute the loss on the selected-position
            # tensors, guaranteeing clean gradient flow.
            raw_recon_pyr.append(reconstructed_orig)      # [B, M, C], requires_grad=True
            selection_mask_pyr.append(indices)             # [B, M]  flat indices

            # Return as NestedTensor if input was NestedTensor
            if hasattr(features[lvl], 'decompose'):
                from groundingdino.util.misc import NestedTensor
                blended_features.append(NestedTensor(blended_spatial, mask))
            else:
                blended_features.append(blended_spatial)

        return blended_features, raw_recon_pyr, selection_mask_pyr
