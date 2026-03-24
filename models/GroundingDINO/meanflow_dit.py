"""
MeanFlow DiT for conditional masked-feature transport.

This module follows the formulation in `countocc_meanflow_dit_formulation.md`:
  - teacher masked tokens are the clean endpoint
  - student masked tokens are the corrupted/source endpoint
  - visible student tokens plus prompt/exemplar tokens form the condition memory
  - a shared DiT core predicts the MeanFlow field in latent token space
  - reconstruction uses the one-step source-endpoint rule
"""

import math
from contextlib import nullcontext
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    return x * (1.0 + scale.unsqueeze(1)) + shift.unsqueeze(1)


def _sanitize_tensor(
    x: torch.Tensor,
    nan: float = 0.0,
    posinf: float = 0.0,
    neginf: float = 0.0,
) -> torch.Tensor:
    if torch.isfinite(x).all():
        return x
    return torch.nan_to_num(x, nan=nan, posinf=posinf, neginf=neginf)


def _autocast_disabled(device_type: str):
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type=device_type, enabled=False)
    if device_type == "cuda":
        return torch.cuda.amp.autocast(enabled=False)
    return nullcontext()


def _jvp_autocast_context(device_type: str, full_precision: bool):
    if full_precision:
        return _autocast_disabled(device_type)
    return nullcontext()


def _precision_str_to_dtype(name: str) -> Optional[torch.dtype]:
    if name == "fp16":
        return torch.float16
    if name == "bf16":
        return torch.bfloat16
    if name == "fp32":
        return torch.float32
    if name == "amp":
        return None
    raise ValueError(f"Unsupported precision specifier: {name}")


def _math_sdpa_context(device_type: str):
    if hasattr(torch.nn, "attention") and hasattr(torch.nn.attention, "sdpa_kernel"):
        return torch.nn.attention.sdpa_kernel(
            [torch.nn.attention.SDPBackend.MATH]
        )

    if device_type != "cuda" or not hasattr(torch.backends, "cuda"):
        return nullcontext()
    if not hasattr(torch.backends.cuda, "sdp_kernel"):
        return nullcontext()
    try:
        return torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_math=True,
            enable_mem_efficient=False,
            enable_cudnn=False,
        )
    except TypeError:
        return torch.backends.cuda.sdp_kernel(
            enable_flash=False,
            enable_math=True,
            enable_mem_efficient=False,
        )


def _compute_jvp(func, primals, tangents):
    """
    Prefer forward-mode JVP when available.

    torch.autograd.functional.jvp uses a backward-over-backward implementation
    in many builds, which is exact but extremely memory hungry for attention
    blocks. torch.func.jvp keeps the MeanFlow formulation intact while cutting
    peak memory substantially.
    """
    if hasattr(torch, "func") and hasattr(torch.func, "jvp"):
        try:
            return torch.func.jvp(func, primals, tangents)
        except NotImplementedError:
            pass
        except RuntimeError as exc:
            if "forward AD" not in str(exc) and "does not support it" not in str(exc):
                raise

    return torch.autograd.functional.jvp(
        func,
        primals,
        tangents,
        create_graph=False,
        strict=False,
    )


def _estimate_directional_derivative(
    func,
    z_t: torch.Tensor,
    r_t: torch.Tensor,
    t_t: torch.Tensor,
    velocity_t: torch.Tensor,
    base_eps: float = 1e-2,
) -> torch.Tensor:
    """
    Finite-difference estimate of d/dt u(z_t, r, t) along the MeanFlow tangent
    (v, 0, 1).

    This is used when the conditioning path contains ops such as grid_sample
    that do not currently support the exact JVP machinery needed for the
    original target. The bridge and target structure stay the same; only the
    derivative term is approximated numerically.
    """
    t_scalar = float(t_t.item())
    eps = min(base_eps, max(1e-4, t_scalar * 0.5), max(1e-4, (1.0 - t_scalar) * 0.5))

    with torch.no_grad():
        u_center = func(z_t, r_t, t_t)

        if t_scalar <= eps:
            t_plus = t_t.new_full(t_t.shape, min(1.0, t_scalar + eps))
            u_plus = func(z_t + eps * velocity_t, r_t, t_plus)
            return (u_plus - u_center) / max(float(t_plus.item() - t_scalar), 1e-4)

        if t_scalar >= 1.0 - eps:
            t_minus = t_t.new_full(t_t.shape, max(0.0, t_scalar - eps))
            u_minus = func(z_t - eps * velocity_t, r_t, t_minus)
            return (u_center - u_minus) / max(float(t_scalar - t_minus.item()), 1e-4)

        t_plus = t_t.new_full(t_t.shape, t_scalar + eps)
        t_minus = t_t.new_full(t_t.shape, t_scalar - eps)
        u_plus = func(z_t + eps * velocity_t, r_t, t_plus)
        u_minus = func(z_t - eps * velocity_t, r_t, t_minus)
        return (u_plus - u_minus) / (2.0 * eps)


class MeanFlowTimeEmbedding(nn.Module):
    """Sinusoidal embedding for the MeanFlow time parameterization (t, t-r)."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def _embed_scalar(self, values: torch.Tensor, dim: int) -> torch.Tensor:
        if dim <= 0:
            return values.new_zeros(values.shape[0], 0)

        half_dim = max(dim // 2, 1)
        if half_dim == 1:
            freqs = values.new_ones(1)
        else:
            freq_exp = torch.arange(half_dim, device=values.device, dtype=values.dtype)
            freqs = torch.exp(-math.log(10000.0) * freq_exp / (half_dim - 1))

        angles = values.unsqueeze(-1) * freqs.unsqueeze(0)
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)
        if emb.shape[-1] < dim:
            emb = F.pad(emb, (0, dim - emb.shape[-1]))
        elif emb.shape[-1] > dim:
            emb = emb[:, :dim]
        return emb

    def forward(self, t: torch.Tensor, interval: torch.Tensor) -> torch.Tensor:
        half_dim = self.hidden_dim // 2
        t_emb = self._embed_scalar(t, half_dim)
        interval_emb = self._embed_scalar(interval, self.hidden_dim - half_dim)
        return self.mlp(torch.cat([t_emb, interval_emb], dim=-1))


class LocalVisibleDeformableAttention(nn.Module):
    """
    Local visible-token reader for MeanFlow conditioning.

    This replaces dense masked-to-visible cross-attention with a small number
    of learned sampling points around each masked query location. The MeanFlow
    bridge and JVP loss remain unchanged; only the way visible context is read
    is made local/deformable to avoid Q x K attention scaling.
    """

    def __init__(
        self,
        dim: int,
        n_heads: int,
        num_points: int = 4,
        dropout: float = 0.0,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")

        self.dim = dim
        self.n_heads = n_heads
        self.num_points = num_points
        self.head_dim = dim // n_heads

        self.sampling_offsets = nn.Linear(dim, n_heads * num_points * 2)
        self.attention_weights = nn.Linear(dim, n_heads * num_points)
        self.value_proj = nn.Linear(dim, dim)
        self.output_proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.constant_(self.sampling_offsets.weight, 0.0)
        thetas = torch.arange(self.n_heads, dtype=torch.float32) * (2.0 * math.pi / self.n_heads)
        grid_init = torch.stack([thetas.cos(), thetas.sin()], dim=-1)
        grid_init = (
            (grid_init / grid_init.abs().max(dim=-1, keepdim=True)[0])
            .view(self.n_heads, 1, 2)
            .repeat(1, self.num_points, 1)
        )
        for i in range(self.num_points):
            grid_init[:, i, :] *= i + 1
        with torch.no_grad():
            self.sampling_offsets.bias.copy_(grid_init.reshape(-1))

        nn.init.constant_(self.attention_weights.weight, 0.0)
        nn.init.constant_(self.attention_weights.bias, 0.0)
        nn.init.xavier_uniform_(self.value_proj.weight)
        nn.init.constant_(self.value_proj.bias, 0.0)
        nn.init.xavier_uniform_(self.output_proj.weight)
        nn.init.constant_(self.output_proj.bias, 0.0)

    def forward(
        self,
        query: torch.Tensor,
        reference_points: torch.Tensor,
        value_map: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, num_queries, _ = query.shape
        _, _, height, width = value_map.shape

        value_flat = value_map.flatten(2).transpose(1, 2)
        value_proj = self.value_proj(value_flat)
        value_proj = value_proj.view(batch_size, height, width, self.n_heads, self.head_dim)
        value_proj = value_proj.permute(0, 3, 4, 1, 2).reshape(
            batch_size * self.n_heads, self.head_dim, height, width
        )

        sampling_offsets = self.sampling_offsets(query).view(
            batch_size, num_queries, self.n_heads, self.num_points, 2
        )
        attention_weights = self.attention_weights(query).view(
            batch_size, num_queries, self.n_heads, self.num_points
        )
        attention_weights = attention_weights.softmax(dim=-1)

        offset_normalizer = query.new_tensor([width, height])
        sampling_locations = (
            reference_points[:, :, None, None, :]
            + sampling_offsets / offset_normalizer[None, None, None, None, :]
        )
        sampling_grid = 2.0 * sampling_locations - 1.0
        sampling_grid = sampling_grid.permute(0, 2, 1, 3, 4).reshape(
            batch_size * self.n_heads, num_queries, self.num_points, 2
        )

        sampled = F.grid_sample(
            value_proj,
            sampling_grid,
            mode="bilinear",
            padding_mode="zeros",
            align_corners=False,
        )
        attention_weights = attention_weights.permute(0, 2, 1, 3).reshape(
            batch_size * self.n_heads, 1, num_queries, self.num_points
        )
        output = (sampled * attention_weights).sum(dim=-1)
        output = output.view(batch_size, self.n_heads, self.head_dim, num_queries)
        output = output.permute(0, 3, 1, 2).reshape(batch_size, num_queries, self.dim)
        output = self.output_proj(output)

        if query_mask is not None:
            output = output * query_mask.unsqueeze(-1).to(dtype=output.dtype)
        return self.dropout(output)


class SparseKNNMultiheadSelfAttention(nn.Module):
    """kNN-sparse self-attention over masked tokens using spatial query coordinates."""

    def __init__(
        self,
        dim: int,
        n_heads: int,
        knn_k: int = 16,
        dropout: float = 0.0,
    ):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"dim ({dim}) must be divisible by n_heads ({n_heads})")

        self.dim = dim
        self.n_heads = n_heads
        self.knn_k = max(int(knn_k), 1)
        self.head_dim = dim // n_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.out_drop = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        reference_points: torch.Tensor,
        query_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, num_queries, _ = x.shape
        output = x.new_zeros(batch_size, num_queries, self.dim)

        for b in range(batch_size):
            if query_mask is None:
                valid = torch.ones(num_queries, dtype=torch.bool, device=x.device)
            else:
                valid = query_mask[b]

            if not valid.any():
                continue

            xb = x[b, valid]
            refb = reference_points[b, valid].float()
            num_valid = xb.shape[0]

            q = self.q_proj(xb).view(num_valid, self.n_heads, self.head_dim)
            k = self.k_proj(xb).view(num_valid, self.n_heads, self.head_dim)
            v = self.v_proj(xb).view(num_valid, self.n_heads, self.head_dim)

            k_eff = min(self.knn_k, num_valid)
            if k_eff == num_valid:
                qh = q.permute(1, 0, 2).unsqueeze(0)
                kh = k.permute(1, 0, 2).unsqueeze(0)
                vh = v.permute(1, 0, 2).unsqueeze(0)
                attn_out = F.scaled_dot_product_attention(
                    qh,
                    kh,
                    vh,
                    dropout_p=self.attn_drop.p if self.training else 0.0,
                )[0]
                out_b = attn_out.permute(1, 0, 2).reshape(num_valid, self.dim)
            else:
                with torch.no_grad():
                    dist = torch.cdist(refb, refb, p=2.0)
                    knn_idx = dist.topk(k_eff, largest=False, dim=-1).indices

                qh = q.permute(1, 0, 2)
                kh = k[knn_idx].permute(2, 0, 1, 3)
                vh = v[knn_idx].permute(2, 0, 1, 3)
                scores = (qh.unsqueeze(2) * kh).sum(dim=-1) * self.scale
                attn = self.attn_drop(scores.softmax(dim=-1))
                out_b = (attn.unsqueeze(-1) * vh).sum(dim=2)
                out_b = out_b.permute(1, 0, 2).reshape(num_valid, self.dim)

            out_b = self.out_drop(self.out_proj(out_b))
            out_b = out_b.to(dtype=output.dtype)
            output[b, valid] = out_b

        if query_mask is not None:
            output = output * query_mask.unsqueeze(-1).to(dtype=output.dtype)
        return output


class GlobalLatentMixer(nn.Module):
    """Small latent bottleneck for global masked-token communication."""

    def __init__(
        self,
        dim: int,
        time_dim: int,
        n_heads: int,
        num_latents: int = 16,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_latents = int(num_latents)
        self.latents = nn.Parameter(torch.randn(1, self.num_latents, dim) * 0.02)

        self.latent_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.latent_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, 2 * dim),
        )
        self.latent_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)

        self.query_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.query_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, 3 * dim),
        )
        self.query_attn = nn.MultiheadAttention(dim, n_heads, dropout=dropout, batch_first=True)
        self.dropout = nn.Dropout(dropout)

        nn.init.zeros_(self.latent_mod[-1].weight)
        nn.init.zeros_(self.latent_mod[-1].bias)
        nn.init.zeros_(self.query_mod[-1].weight)
        nn.init.zeros_(self.query_mod[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        query_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        batch_size = x.shape[0]
        latents = self.latents.expand(batch_size, -1, -1)

        shift_lat, scale_lat = self.latent_mod(time_emb).chunk(2, dim=-1)
        lat_in = _modulate(self.latent_norm(latents), shift_lat, scale_lat)
        latent_update = self.latent_attn(
            lat_in,
            x,
            x,
            key_padding_mask=(~query_mask) if query_mask is not None else None,
            need_weights=False,
        )[0]
        latents = latents + self.dropout(latent_update)

        shift_q, scale_q, gate_q = self.query_mod(time_emb).chunk(3, dim=-1)
        q_in = _modulate(self.query_norm(x), shift_q, scale_q)
        query_out = self.query_attn(q_in, latents, latents, need_weights=False)[0]
        query_out = self.dropout(query_out) * gate_q.unsqueeze(1)

        if query_mask is not None:
            query_out = query_out * query_mask.unsqueeze(-1).to(dtype=query_out.dtype)
        return query_out


class MeanFlowDiTBlock(nn.Module):
    """DiT block with adaLN modulation, self-attention, cross-attention, and MLP."""

    def __init__(
        self,
        dim: int,
        time_dim: int,
        n_heads: int,
        num_visible_points: int = 4,
        use_sparse_self_attn: bool = False,
        sparse_knn_k: int = 16,
        num_global_latents: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.self_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.use_sparse_self_attn = use_sparse_self_attn
        if use_sparse_self_attn:
            self.self_attn = SparseKNNMultiheadSelfAttention(
                dim=dim,
                n_heads=n_heads,
                knn_k=sparse_knn_k,
                dropout=dropout,
            )
        else:
            self.self_attn = nn.MultiheadAttention(
                dim, n_heads, dropout=dropout, batch_first=True
            )
        self.self_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, 3 * dim),
        )

        self.visible_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.visible_attn = LocalVisibleDeformableAttention(
            dim=dim,
            n_heads=n_heads,
            num_points=num_visible_points,
            dropout=dropout,
        )
        self.visible_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, 3 * dim),
        )

        self.prompt_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.prompt_attn = nn.MultiheadAttention(
            dim, n_heads, dropout=dropout, batch_first=True
        )
        self.prompt_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, 3 * dim),
        )

        self.global_mixer = (
            GlobalLatentMixer(
                dim=dim,
                time_dim=time_dim,
                n_heads=n_heads,
                num_latents=num_global_latents,
                dropout=dropout,
            )
            if num_global_latents > 0
            else None
        )

        self.mlp_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(dropout),
        )
        self.mlp_mod = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, 3 * dim),
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        nn.init.zeros_(self.self_mod[-1].weight)
        nn.init.zeros_(self.self_mod[-1].bias)
        nn.init.zeros_(self.visible_mod[-1].weight)
        nn.init.zeros_(self.visible_mod[-1].bias)
        nn.init.zeros_(self.prompt_mod[-1].weight)
        nn.init.zeros_(self.prompt_mod[-1].bias)
        nn.init.zeros_(self.mlp_mod[-1].weight)
        nn.init.zeros_(self.mlp_mod[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        time_emb: torch.Tensor,
        reference_points: torch.Tensor,
        visible_map: torch.Tensor,
        prompt_memory: torch.Tensor,
        prompt_mask: Optional[torch.Tensor],
        query_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        query_keep = None
        if query_mask is not None:
            query_keep = query_mask.unsqueeze(-1).to(dtype=x.dtype)

        shift_msa, scale_msa, gate_msa = self.self_mod(time_emb).chunk(3, dim=-1)
        self_in = _modulate(self.self_norm(x), shift_msa, scale_msa)
        if self.use_sparse_self_attn:
            self_out = self.self_attn(
                self_in,
                reference_points=reference_points,
                query_mask=query_mask,
            )
        else:
            self_out = self.self_attn(
                self_in,
                self_in,
                self_in,
                key_padding_mask=(~query_mask) if query_mask is not None else None,
                need_weights=False,
            )[0]
        self_out = self_out * gate_msa.unsqueeze(1)
        if query_keep is not None:
            self_out = self_out * query_keep
        x = x + self_out

        shift_vis, scale_vis, gate_vis = self.visible_mod(time_emb).chunk(3, dim=-1)
        visible_out = self.visible_attn(
            _modulate(self.visible_norm(x), shift_vis, scale_vis),
            reference_points=reference_points,
            value_map=visible_map,
            query_mask=query_mask,
        )
        visible_out = visible_out * gate_vis.unsqueeze(1)
        if query_keep is not None:
            visible_out = visible_out * query_keep
        x = x + visible_out

        shift_prompt, scale_prompt, gate_prompt = self.prompt_mod(time_emb).chunk(3, dim=-1)
        prompt_out = self.prompt_attn(
            _modulate(self.prompt_norm(x), shift_prompt, scale_prompt),
            prompt_memory,
            prompt_memory,
            key_padding_mask=(~prompt_mask) if prompt_mask is not None else None,
            need_weights=False,
        )[0]
        prompt_out = prompt_out * gate_prompt.unsqueeze(1)
        if query_keep is not None:
            prompt_out = prompt_out * query_keep
        x = x + prompt_out

        if self.global_mixer is not None:
            global_out = self.global_mixer(x, time_emb, query_mask)
            if query_keep is not None:
                global_out = global_out * query_keep
            x = x + global_out

        shift_mlp, scale_mlp, gate_mlp = self.mlp_mod(time_emb).chunk(3, dim=-1)
        mlp_in = _modulate(self.mlp_norm(x), shift_mlp, scale_mlp)
        mlp_out = self.mlp(mlp_in) * gate_mlp.unsqueeze(1)
        if query_keep is not None:
            mlp_out = mlp_out * query_keep
        x = x + mlp_out

        if query_keep is not None:
            x = x * query_keep
        return x


class MeanFlowDiTCore(nn.Module):
    """Shared DiT core used across all backbone levels."""

    def __init__(
        self,
        hidden_dim: int,
        n_heads: int = 8,
        n_blocks: int = 6,
        num_visible_points: int = 4,
        use_sparse_self_attn: bool = False,
        sparse_knn_k: int = 16,
        num_global_latents: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.time_embedding = MeanFlowTimeEmbedding(hidden_dim)
        self.blocks = nn.ModuleList(
            [
                MeanFlowDiTBlock(
                    dim=hidden_dim,
                    time_dim=hidden_dim,
                    n_heads=n_heads,
                    num_visible_points=num_visible_points,
                    use_sparse_self_attn=use_sparse_self_attn,
                    sparse_knn_k=sparse_knn_k,
                    num_global_latents=num_global_latents,
                    mlp_ratio=mlp_ratio,
                    dropout=dropout,
                )
                for _ in range(n_blocks)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.output_proj = nn.Linear(hidden_dim, hidden_dim)
        nn.init.zeros_(self.output_proj.weight)
        nn.init.zeros_(self.output_proj.bias)

    def forward(
        self,
        z_t: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        reference_points: torch.Tensor,
        visible_map: torch.Tensor,
        prompt_memory: torch.Tensor,
        prompt_mask: Optional[torch.Tensor],
        query_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        time_emb = self.time_embedding(t, t - r)
        hidden = z_t
        for block in self.blocks:
            hidden = block(
                hidden,
                time_emb,
                reference_points,
                visible_map,
                prompt_memory,
                prompt_mask,
                query_mask,
            )
        out = self.output_proj(self.final_norm(hidden))
        if query_mask is not None:
            out = out * query_mask.unsqueeze(-1).to(dtype=out.dtype)
        return out


class MeanFlowDiT(nn.Module):
    """Multi-scale MeanFlow reconstructor for CountOCC backbone features."""

    def __init__(
        self,
        backbone_channels: List[int],
        prompt_dim: int,
        position_dim: int,
        hidden_dim: int = 256,
        n_heads: int = 8,
        n_blocks: int = 6,
        visible_num_points: int = 4,
        use_sparse_self_attn: bool = False,
        sparse_knn_k: int = 16,
        num_global_latents: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        interval_prob: float = 0.25,
        hidden_flow_clip: float = 3.0,
        feature_delta_clip: float = 2.0,
        max_visible_tokens: int = 0,
        max_masked_tokens: int = 0,
        cap_tokens: bool = False,
        jvp_full_precision: bool = False,
        jvp_dtype: str = "amp",
    ):
        super().__init__()
        self.backbone_channels = backbone_channels
        self.hidden_dim = hidden_dim
        self.num_levels = len(backbone_channels)
        self.interval_prob = interval_prob
        self.hidden_flow_clip = float(hidden_flow_clip)
        self.feature_delta_clip = float(feature_delta_clip)
        self.max_visible_tokens = max_visible_tokens
        self.max_masked_tokens = max_masked_tokens
        self.cap_tokens = cap_tokens
        self.jvp_full_precision = jvp_full_precision
        self.jvp_dtype = "fp32" if jvp_full_precision else jvp_dtype

        self.state_in_proj = nn.ModuleList(
            [
                nn.Linear(ch, hidden_dim) if ch != hidden_dim else nn.Identity()
                for ch in backbone_channels
            ]
        )
        self.visible_in_proj = nn.ModuleList(
            [
                nn.Linear(ch, hidden_dim) if ch != hidden_dim else nn.Identity()
                for ch in backbone_channels
            ]
        )
        self.output_proj = nn.ModuleList(
            [
                nn.Linear(hidden_dim, ch) if ch != hidden_dim else nn.Identity()
                for ch in backbone_channels
            ]
        )
        self.position_proj = nn.ModuleList(
            [
                nn.Linear(position_dim, hidden_dim)
                if position_dim != hidden_dim
                else nn.Identity()
                for _ in backbone_channels
            ]
        )
        self.prompt_proj = nn.ModuleList(
            [
                nn.Linear(prompt_dim, hidden_dim)
                if prompt_dim != hidden_dim
                else nn.Identity()
                for _ in backbone_channels
            ]
        )

        self.level_embed = nn.ParameterList(
            [nn.Parameter(torch.zeros(1, 1, hidden_dim)) for _ in backbone_channels]
        )
        self.visible_type_embed = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.prompt_type_embed = nn.Parameter(torch.zeros(1, 1, hidden_dim))
        self.null_condition = nn.Parameter(torch.zeros(1, 1, hidden_dim))

        self.dit_core = MeanFlowDiTCore(
            hidden_dim=hidden_dim,
            n_heads=n_heads,
            n_blocks=n_blocks,
            num_visible_points=visible_num_points,
            use_sparse_self_attn=use_sparse_self_attn,
            sparse_knn_k=sparse_knn_k,
            num_global_latents=num_global_latents,
            mlp_ratio=mlp_ratio,
            dropout=dropout,
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for proj in self.output_proj:
            if isinstance(proj, nn.Linear):
                nn.init.zeros_(proj.weight)
                nn.init.zeros_(proj.bias)

    def _normalize_selected_indices(
        self,
        selected_indices,
        batch_size: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if isinstance(selected_indices, list):
            max_tokens = max((idx.numel() for idx in selected_indices), default=0)
            padded = torch.zeros(batch_size, max_tokens, dtype=torch.long, device=device)
            valid = torch.zeros(batch_size, max_tokens, dtype=torch.bool, device=device)
            for b, idx in enumerate(selected_indices):
                if idx.numel() == 0:
                    continue
                count = min(idx.numel(), max_tokens)
                padded[b, :count] = idx[:count].to(device=device, dtype=torch.long)
                valid[b, :count] = True
            return padded, valid

        valid = torch.ones(
            selected_indices.shape,
            dtype=torch.bool,
            device=selected_indices.device,
        )
        return selected_indices.to(device=device, dtype=torch.long), valid

    def _subsample_visible(self, visible_idx: torch.Tensor) -> torch.Tensor:
        if not self.cap_tokens:
            return visible_idx
        if self.max_visible_tokens <= 0 or visible_idx.numel() <= self.max_visible_tokens:
            return visible_idx

        sample_pos = torch.linspace(
            0,
            visible_idx.numel() - 1,
            steps=self.max_visible_tokens,
            device=visible_idx.device,
        ).round().long()
        return visible_idx[sample_pos]

    def _subsample_masked(
        self,
        selected_idx: torch.Tensor,
        selected_valid: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.cap_tokens:
            return selected_idx, selected_valid
        if self.max_masked_tokens <= 0 or selected_idx.shape[1] <= self.max_masked_tokens:
            return selected_idx, selected_valid

        batch_size = selected_idx.shape[0]
        capped_idx = selected_idx.new_zeros(batch_size, self.max_masked_tokens)
        capped_valid = selected_valid.new_zeros(batch_size, self.max_masked_tokens)

        for b in range(batch_size):
            valid_idx = selected_idx[b, selected_valid[b]]
            if valid_idx.numel() == 0:
                continue

            if valid_idx.numel() <= self.max_masked_tokens:
                take = valid_idx
            elif self.training:
                perm = torch.randperm(valid_idx.numel(), device=valid_idx.device)[: self.max_masked_tokens]
                take = valid_idx[perm]
            else:
                take = valid_idx[: self.max_masked_tokens]

            capped_idx[b, : take.numel()] = take
            capped_valid[b, : take.numel()] = True

        return capped_idx, capped_valid

    def _indices_to_reference_points(
        self,
        selected_idx: torch.Tensor,
        selected_valid: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        row = selected_idx // width
        col = selected_idx % width
        x = (col.to(dtype=torch.float32) + 0.5) / max(width, 1)
        y = (row.to(dtype=torch.float32) + 0.5) / max(height, 1)
        refs = torch.stack([x, y], dim=-1).to(device=selected_idx.device)
        refs = refs * selected_valid.unsqueeze(-1).to(dtype=refs.dtype)
        return refs

    def _build_visible_map(
        self,
        level: int,
        visible_tokens: torch.Tensor,
        pos_tokens: torch.Tensor,
        selected_idx: torch.Tensor,
        selected_valid: torch.Tensor,
        height: int,
        width: int,
    ) -> torch.Tensor:
        batch_size, total_tokens, _ = visible_tokens.shape
        device = visible_tokens.device

        visible_flat = (
            visible_tokens
            + pos_tokens
            + self.level_embed[level]
            + self.visible_type_embed
        )
        keep_mask = torch.ones(batch_size, total_tokens, dtype=torch.bool, device=device)
        for b in range(batch_size):
            valid_idx = selected_idx[b, selected_valid[b]]
            if valid_idx.numel() > 0:
                keep_mask[b, valid_idx] = False

        visible_flat = visible_flat * keep_mask.unsqueeze(-1).to(dtype=visible_flat.dtype)
        return visible_flat.transpose(1, 2).view(batch_size, self.hidden_dim, height, width)

    def _build_prompt_memory(
        self,
        level: int,
        prompt_tokens: torch.Tensor,
        prompt_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = prompt_tokens.shape[0]
        prompt_hidden = self.prompt_proj[level](prompt_tokens) + self.prompt_type_embed
        if prompt_mask is None:
            prompt_mask = torch.ones(
                prompt_hidden.shape[:2],
                dtype=torch.bool,
                device=prompt_hidden.device,
            )

        null_memory = self.null_condition.expand(batch_size, -1, -1)
        null_mask = torch.ones(batch_size, 1, dtype=torch.bool, device=prompt_hidden.device)

        prompt_memory = torch.cat([prompt_hidden, null_memory], dim=1)
        prompt_mask = torch.cat([prompt_mask, null_mask], dim=1)
        return prompt_memory, prompt_mask

    def _masked_token_loss(
        self,
        values: torch.Tensor,
        token_mask: torch.Tensor,
    ) -> torch.Tensor:
        weights = token_mask.to(dtype=values.dtype)
        denom = weights.sum().clamp(min=1.0)
        return (values * weights).sum() / denom

    def _clip_residual(
        self,
        residual: torch.Tensor,
        reference: torch.Tensor,
        clip_scale: float,
    ) -> torch.Tensor:
        residual = _sanitize_tensor(residual)
        if clip_scale <= 0:
            return residual

        ref_scale = (
            reference.detach()
            .float()
            .pow(2)
            .mean(dim=-1, keepdim=True)
            .sqrt()
            .clamp(min=1e-3)
            .to(dtype=residual.dtype)
        )
        limit = clip_scale * ref_scale
        return torch.maximum(torch.minimum(residual, limit), -limit)

    def _sample_bridge_times(
        self,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.training:
            r = torch.zeros(batch_size, device=device, dtype=dtype)
            t = torch.ones(batch_size, device=device, dtype=dtype)
            return r, t

        t = torch.rand(batch_size, device=device, dtype=dtype)
        use_interval = torch.rand(batch_size, device=device) < self.interval_prob
        random_r = torch.rand(batch_size, device=device, dtype=dtype) * t
        r = torch.where(use_interval, random_r, t)
        return r, t

    def _dit_forward(
        self,
        z_t: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        reference_points: torch.Tensor,
        visible_map: torch.Tensor,
        prompt_memory: torch.Tensor,
        prompt_mask: torch.Tensor,
        query_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.dit_core(
            z_t=z_t,
            r=r,
            t=t,
            reference_points=reference_points,
            visible_map=visible_map,
            prompt_memory=prompt_memory,
            prompt_mask=prompt_mask,
            query_mask=query_mask,
        )

    def forward(
        self,
        features: List,
        positions: List[torch.Tensor],
        gate_values: List[torch.Tensor],
        selected_indices: List,
        prompt_tokens: torch.Tensor,
        prompt_mask: Optional[torch.Tensor],
        teacher_features: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[List, Dict[str, torch.Tensor]]:
        blended_features = []
        losses: Dict[str, torch.Tensor] = {}

        mf_losses: List[torch.Tensor] = []
        aux_losses: List[torch.Tensor] = []

        for level in range(self.num_levels):
            feature_nt = features[level]
            if hasattr(feature_nt, "decompose"):
                src, src_mask = feature_nt.decompose()
            else:
                src = feature_nt
                src_mask = None

            batch_size, channels, height, width = src.shape
            total_tokens = height * width
            device = src.device

            level_indices, level_valid = self._normalize_selected_indices(
                selected_indices[level], batch_size, device
            )
            level_indices, level_valid = self._subsample_masked(level_indices, level_valid)
            if level_indices.numel() == 0:
                blended_features.append(feature_nt)
                continue
            attn_valid = level_valid.clone()
            empty_rows = ~attn_valid.any(dim=1)
            if empty_rows.any():
                attn_valid[empty_rows, 0] = True

            src_flat = src.flatten(2).transpose(1, 2)
            pos_flat = positions[level].flatten(2).transpose(1, 2)

            state_tokens_all = self.state_in_proj[level](src_flat)
            visible_tokens_all = self.visible_in_proj[level](src_flat)
            pos_tokens_all = self.position_proj[level](pos_flat)

            idx_exp = level_indices.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
            source_state = (
                torch.gather(state_tokens_all, 1, idx_exp)
                + torch.gather(pos_tokens_all, 1, idx_exp)
                + self.level_embed[level]
            )

            reference_points = self._indices_to_reference_points(
                level_indices,
                level_valid,
                height,
                width,
            ).to(dtype=source_state.dtype)
            visible_map = self._build_visible_map(
                level=level,
                visible_tokens=visible_tokens_all,
                pos_tokens=pos_tokens_all,
                selected_idx=level_indices,
                selected_valid=level_valid,
                height=height,
                width=width,
            ).to(dtype=source_state.dtype)
            prompt_memory, prompt_mask_level = self._build_prompt_memory(
                level=level,
                prompt_tokens=prompt_tokens,
                prompt_mask=prompt_mask,
            )

            recon_r = torch.zeros(batch_size, device=device, dtype=source_state.dtype)
            recon_t = torch.ones(batch_size, device=device, dtype=source_state.dtype)
            source_flow = self._dit_forward(
                z_t=source_state,
                r=recon_r,
                t=recon_t,
                reference_points=reference_points,
                visible_map=visible_map,
                prompt_memory=prompt_memory,
                prompt_mask=prompt_mask_level,
                query_mask=attn_valid,
            )
            source_flow = self._clip_residual(
                source_flow,
                reference=source_state,
                clip_scale=self.hidden_flow_clip,
            )
            reconstructed_state = source_state - source_flow
            reconstructed_state = _sanitize_tensor(reconstructed_state)
            reconstructed_orig = self.output_proj[level](reconstructed_state)
            reconstructed_orig = _sanitize_tensor(reconstructed_orig)

            gate_flat = gate_values[level].flatten(2).transpose(1, 2)
            gate_selected = torch.gather(gate_flat, 1, level_indices.unsqueeze(-1))
            orig_selected = torch.gather(
                src_flat,
                1,
                level_indices.unsqueeze(-1).expand(-1, -1, channels),
            )
            recon_delta = self._clip_residual(
                reconstructed_orig - orig_selected,
                reference=orig_selected,
                clip_scale=self.feature_delta_clip,
            )
            reconstructed_orig = orig_selected + recon_delta

            blend_weights = _sanitize_tensor(
                gate_selected,
                nan=0.0,
                posinf=1.0,
                neginf=0.0,
            ).clamp_(0.0, 1.0)
            blend_weights = blend_weights * level_valid.unsqueeze(-1).to(gate_selected.dtype)
            blended_selected = (1.0 - blend_weights) * orig_selected + blend_weights * reconstructed_orig
            blended_selected = _sanitize_tensor(blended_selected)
            blended_selected = blended_selected.to(dtype=src_flat.dtype)

            blended_flat = src_flat.clone()
            blended_flat.scatter_(
                1,
                level_indices.unsqueeze(-1).expand(-1, -1, channels),
                blended_selected,
            )
            blended_flat = _sanitize_tensor(blended_flat)
            blended_spatial = blended_flat.transpose(1, 2).view(batch_size, channels, height, width)
            blended_spatial = _sanitize_tensor(blended_spatial)

            if teacher_features is not None and level < len(teacher_features):
                teacher_feat = teacher_features[level]
                if teacher_feat.shape[-2:] != (height, width):
                    teacher_feat = F.interpolate(
                        teacher_feat.float(),
                        size=(height, width),
                        mode="bilinear",
                        align_corners=False,
                    )

                teacher_flat = teacher_feat.flatten(2).transpose(1, 2)
                teacher_state_all = self.state_in_proj[level](teacher_flat)
                teacher_state = (
                    torch.gather(teacher_state_all, 1, idx_exp)
                    + torch.gather(pos_tokens_all, 1, idx_exp)
                    + self.level_embed[level]
                )

                bridge_r, bridge_t = self._sample_bridge_times(
                    batch_size=batch_size,
                    device=device,
                    dtype=source_state.dtype,
                )
                z_t = (
                    (1.0 - bridge_t.view(batch_size, 1, 1)) * teacher_state
                    + bridge_t.view(batch_size, 1, 1) * source_state
                )
                velocity = source_state - teacher_state

                device_type = device.type
                requested_jvp_dtype = _precision_str_to_dtype(self.jvp_dtype)
                jvp_dtype = source_state.dtype if requested_jvp_dtype is None else requested_jvp_dtype
                use_full_precision = jvp_dtype == torch.float32
                reference_points_jvp = reference_points.to(dtype=jvp_dtype)
                visible_map_jvp = visible_map.to(dtype=jvp_dtype)
                prompt_memory_jvp = prompt_memory.to(dtype=jvp_dtype)

                # Compute the MeanFlow JVP sample-by-sample to keep peak memory
                # bounded. This is especially important now that training uses
                # oracle occluded tokens instead of the much smaller gate top-k.
                mf_errors_per_sample: List[torch.Tensor] = []
                valid_masks_per_sample: List[torch.Tensor] = []

                with _jvp_autocast_context(device_type, use_full_precision), _math_sdpa_context(device_type):
                    z_t_jvp = z_t.to(dtype=jvp_dtype)
                    velocity_jvp = velocity.to(dtype=jvp_dtype)
                    bridge_r_jvp = bridge_r.to(dtype=jvp_dtype)
                    bridge_t_jvp = bridge_t.to(dtype=jvp_dtype)

                    for b in range(batch_size):
                        query_mask_b = attn_valid[b : b + 1]
                        if not query_mask_b.any():
                            continue

                        reference_points_b = reference_points_jvp[b : b + 1]
                        visible_map_b = visible_map_jvp[b : b + 1]
                        prompt_memory_b = prompt_memory_jvp[b : b + 1]
                        prompt_mask_b = prompt_mask_level[b : b + 1]
                        z_t_b = z_t_jvp[b : b + 1]
                        velocity_b = velocity_jvp[b : b + 1]
                        bridge_r_b = bridge_r_jvp[b : b + 1]
                        bridge_t_b = bridge_t_jvp[b : b + 1]

                        def jvp_func(z_in: torch.Tensor, r_in: torch.Tensor, t_in: torch.Tensor):
                            return self._dit_forward(
                                z_t=z_in,
                                r=r_in,
                                t=t_in,
                                reference_points=reference_points_b,
                                visible_map=visible_map_b,
                                prompt_memory=prompt_memory_b,
                                prompt_mask=prompt_mask_b,
                                query_mask=query_mask_b,
                            )

                        u_pred_b = _sanitize_tensor(jvp_func(z_t_b, bridge_r_b, bridge_t_b))
                        u_dot_b = _estimate_directional_derivative(
                            jvp_func,
                            z_t_b.detach(),
                            bridge_r_b.detach(),
                            bridge_t_b.detach(),
                            velocity_b.detach(),
                        ).to(dtype=u_pred_b.dtype)
                        u_dot_b = _sanitize_tensor(u_dot_b)
                        target_b = (
                            velocity_b
                            - (bridge_t_b - bridge_r_b).view(1, 1, 1) * u_dot_b
                        ).detach()
                        target_b = _sanitize_tensor(target_b)
                        mf_errors_per_sample.append(
                            _sanitize_tensor((u_pred_b - target_b).pow(2).mean(dim=-1))
                        )
                        valid_masks_per_sample.append(level_valid[b : b + 1])

                    if mf_errors_per_sample:
                        mf_error = torch.cat(mf_errors_per_sample, dim=0)
                        mf_valid = torch.cat(valid_masks_per_sample, dim=0)
                        mf_losses.append(self._masked_token_loss(mf_error, mf_valid))

                    aux_error = _sanitize_tensor(
                        (reconstructed_state.float() - teacher_state.float()).abs().mean(dim=-1)
                    )
                    aux_losses.append(self._masked_token_loss(aux_error, level_valid))

            if hasattr(feature_nt, "decompose"):
                from groundingdino.util.misc import NestedTensor

                blended_features.append(NestedTensor(blended_spatial, src_mask))
            else:
                blended_features.append(blended_spatial)

        if mf_losses:
            losses["meanflow_loss"] = torch.stack(mf_losses).mean()
        if aux_losses:
            losses["meanflow_aux_loss"] = torch.stack(aux_losses).mean()

        return blended_features, losses
