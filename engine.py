
"""
Train and eval functions used in main.py
"""
import numpy as np
import math
import random
import os
import sys
from typing import Iterable
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from util.utils import to_device
from util.visualizer import renorm
import torch
import torch.nn as nn

import util.misc as utils
from datasets.coco_eval import CocoEvaluator
from datasets.cocogrounding_eval import CocoGroundingEvaluator

from datasets.panoptic_eval import PanopticEvaluator
from util.misc import nested_tensor_from_tensor_list
import torch.nn.functional as F
# from skimage.filters import threshold_otsu


from typing import Optional, List, Union
from pathlib import Path
import torchvision.transforms as T






def get_adaptive_weights(epoch, args):
    """
    Dynamically adjust loss weights based on training phase.
    
    Phase 1 (epoch < frm_warmup_epochs):
        Gate + FRM only. MoE decoder is active (forward pass) but its 
        distillation losses (L_Y, L_bal) are zeroed so it just runs as
        Expert-V passthrough.  Reconstruction, gate, identity, clean and 
        prompt losses are active.
    
    Phase 2 (epoch >= moe_start_epoch):
        Everything active: add L_Y, L_bal, VisEQ.
    
    Returns a dict of multipliers (0.0 or 1.0) for each loss family.
    """
    frm_warmup   = getattr(args, 'frm_warmup_epochs', 5)
    moe_start    = getattr(args, 'moe_start_epoch', 5)
    selfeq_start = getattr(args, 'selfeq_start_epoch', 5)

    weights = {
        'recon':    1.0,   # L_rec (feature reconstruction)
        'gate':     1.0,   # L_gate (gate supervision)
        'identity': 1.0,   # L_id  (identity penalty on clean)
        'clean':    1.0,   # L_clean (clean-output distillation)
        'prompt':   1.0,   # L_prompt (prompt-alignment distillation)
        'distill_Y': 0.0,  # L_Y   (decoder-output distillation)
        'moe_bal':  0.0,   # L_bal (MoE balance)
        'selfeq':   0.0,   # VisEQ / SelfEQ
    }

    # ── Phase 2: enable MoE-related losses ──
    if epoch >= moe_start:
        weights['distill_Y'] = 1.0
        weights['moe_bal']   = 1.0

    # ── SelfEQ / VisEQ: enable after selfeq_start_epoch ──
    if epoch >= selfeq_start and getattr(args, "use_viseq", False):
        weights['selfeq'] = 1.0
    if epoch >= selfeq_start and getattr(args, "use_selfeq", False):
        weights['selfeq'] = 1.0

    return weights


def compute_selfeq_loss_v2(
    attn_orig,
    attn_para,
    k_threshold=0.8,
    temperature=1.5,
    alpha=0.5,
    loss_type='balanced',  # 'conservative', 'balanced', 'aggressive', 'hybrid'
    use_kl=False,
):
    
    B = attn_orig.shape[0]

    
    if loss_type == 'conservative':
        
        loss_sim = F.mse_loss(attn_orig, attn_para)

    elif loss_type == 'balanced':
        
        attn_orig_flat = attn_orig.view(B, -1)
        attn_para_flat = attn_para.view(B, -1)
        attn_orig_norm = F.normalize(attn_orig_flat, p=2, dim=1)
        attn_para_norm = F.normalize(attn_para_flat, p=2, dim=1)
        loss_sim = F.mse_loss(attn_orig_norm, attn_para_norm)

    elif loss_type == 'aggressive':
       
        attn_orig_flat = attn_orig.view(B, -1)
        attn_para_flat = attn_para.view(B, -1)
        cos_sim = F.cosine_similarity(attn_orig_flat, attn_para_flat, dim=1)
        loss_sim = (1 - cos_sim).mean()

    elif loss_type == 'hybrid':
       
        loss_sim_mse = F.mse_loss(attn_orig, attn_para)
        attn_orig_flat = attn_orig.view(B, -1)
        attn_para_flat = attn_para.view(B, -1)
        cos_sim = F.cosine_similarity(attn_orig_flat, attn_para_flat, dim=1)
        loss_sim_cos = (1 - cos_sim).mean()
        loss_sim = alpha * loss_sim_mse + (1-alpha) * loss_sim_cos
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    
    M = ((attn_orig.detach() + attn_para.detach()) >= k_threshold).float()

    if not use_kl:
        
        R_orig = attn_orig * M
        R_para = attn_para * M

        loss_cst = 0.0
        valid_samples = 0

        for b in range(B):
            M_sum = M[b].sum()
            if M_sum > 1:
                mu_orig = R_orig[b].sum() / M_sum
                mu_para = R_para[b].sum() / M_sum

                sigma_orig = torch.sqrt(
                    ((R_orig[b] - mu_orig) ** 2 * M[b]).sum() / M_sum + 1e-6
                )
                sigma_para = torch.sqrt(
                    ((R_para[b] - mu_para) ** 2 * M[b]).sum() / M_sum + 1e-6
                )

                loss_cst += sigma_orig + sigma_para
                loss_cst += F.relu(k_threshold/2 - mu_orig) + \
                    F.relu(k_threshold/2 - mu_para)
                valid_samples += 1

        loss_cst = loss_cst / \
            valid_samples if valid_samples > 0 else torch.tensor(
                0.0, device=attn_orig.device)

    else:  # 'balanced', 'aggressive', 'hybrid' all use symmetric KL
        
        R_orig = attn_orig * M
        R_para = attn_para * M

        
        loss_cst_direct = 0.0
        valid_samples = 0

        for b in range(B):
            M_sum = M[b].sum()
            if M_sum > 1:
                mu_orig = R_orig[b].sum() / M_sum
                mu_para = R_para[b].sum() / M_sum

                sigma_orig = torch.sqrt(
                    ((R_orig[b] - mu_orig) ** 2 * M[b]).sum() / M_sum + 1e-6
                )
                sigma_para = torch.sqrt(
                    ((R_para[b] - mu_para) ** 2 * M[b]).sum() / M_sum + 1e-6
                )

                loss_cst_direct += sigma_orig + sigma_para
                loss_cst_direct += F.relu(k_threshold/2 -
                                          mu_orig) + F.relu(k_threshold/2 - mu_para)
                valid_samples += 1

        loss_cst_direct = loss_cst_direct / \
            valid_samples if valid_samples > 0 else torch.tensor(
                0.0, device=attn_orig.device)

        
        R_orig_flat = (R_orig.view(B, -1) + 1e-8) / temperature
        R_para_flat = (R_para.view(B, -1) + 1e-8) / temperature

        p = F.softmax(R_orig_flat, dim=1)
        q = F.softmax(R_para_flat, dim=1)
        log_p = F.log_softmax(R_orig_flat, dim=1)
        log_q = F.log_softmax(R_para_flat, dim=1)

        kl_pq = F.kl_div(log_q, p, reduction='batchmean')
        kl_qp = F.kl_div(log_p, q, reduction='batchmean')
        loss_cst_kl = 0.5 * (kl_pq + kl_qp)

        
        loss_cst = alpha * loss_cst_direct + (1-alpha) * loss_cst_kl

    return {
        'loss_sim': loss_sim,
        'loss_cst': loss_cst,
        'attn_orig': attn_orig.detach(),
        'attn_para': attn_para.detach()
    }








def compute_prompt_alignment_loss(
    student_features,   # list of [B, C_l, h_l, w_l] from student (post-FRM reconstructed)
    teacher_features,   # list of [B, C_l, h_l, w_l] from teacher (clean image)
    prompt_tokens,      # [B, L, D] fused prompt tokens (hidden_dim = 256)
    prompt_mask,        # [B, L] True=valid
    gate_values,        # list of [B, 1, h_l, w_l] gate probabilities
):
    """
    Prompt-alignment distillation (Section 6.2).

    For each image token i at level ℓ, compute the max cosine similarity
    to any prompt token:
        u_i^S = max_j cos(z̃_{S,i}, z_{vt,j})
        u_i^T = max_j cos(z_{T,i},  z_{vt,j})

    Then minimize the gate-weighted squared difference:
        L_prompt = Σ_ℓ Σ_i p_i^(ℓ) * (u_i^S - u_i^T)²

    FIX (v2): Student features must be POST-FRM reconstructed features
    (recon_feats_pyr), NOT the pre-FRM occluded backbone features.
    Using pre-FRM occluded features was giving near-zero loss because:
      - The backbone is frozen → student backbone ≈ teacher backbone
      - input_proj of student ≈ teacher (same pretrained init, frozen backbone)
      - Therefore backbone_feats_proj_occ ≈ teacher_feats_proj → u_S ≈ u_T → loss ≈ 0

    Using post-FRM features creates a real signal: FRM reconstruction
    quality determines how well the reconstructed tokens align with text,
    providing meaningful gradient for the gate and FRM modules.

    FIX (v2): Gate-weight denominator changed from p.sum() to B*HW so
    that the loss does not collapse to near-zero when gate values are small.
    The new formula uses the gate as an importance weight, not a normaliser.

    Expected inputs:
      student_features = outputs['recon_feats_pyr']  (post-FRM, [B, D, H, W])
      teacher_features = teacher_model.input_proj(teacher_feats_pyr) [B, D, H, W]
    When C_l == D (=256) the interpolation branch is skipped automatically.
    """
    total_loss = 0.0
    total_weight = 0.0

    if prompt_tokens is None:
        return torch.tensor(0.0)

    # Prompt: [B, L, D]
    D = prompt_tokens.shape[-1]
    p_normed = F.normalize(prompt_tokens, dim=-1)          # [B, L, D]

    for lvl, (s_feat, t_feat) in enumerate(zip(student_features, teacher_features)):
        if s_feat is None or t_feat is None:
            continue

        B, C, h, w = s_feat.shape

        # Flatten spatial: [B, HW, C]
        s_flat = s_feat.flatten(2).transpose(1, 2)
        t_flat = t_feat.flatten(2).transpose(1, 2)

        # Project C → D via bilinear channel interpolation when C ≠ D.
        if C != D:
            s_flat = F.interpolate(
                s_flat.unsqueeze(1), size=(s_flat.shape[1], D),
                mode='bilinear', align_corners=False
            ).squeeze(1)
            t_flat = F.interpolate(
                t_flat.unsqueeze(1), size=(t_flat.shape[1], D),
                mode='bilinear', align_corners=False
            ).squeeze(1)

        # Normalize features: [B, HW, D]
        s_normed = F.normalize(s_flat, dim=-1)
        t_normed = F.normalize(t_flat, dim=-1)

        # Max cosine similarity over all prompt tokens: [B, HW]
        sim_s = torch.bmm(s_normed, p_normed.transpose(1, 2))  # [B, HW, L]
        sim_t = torch.bmm(t_normed, p_normed.transpose(1, 2))  # [B, HW, L]

        if prompt_mask is not None:
            # Mask padding tokens: fill with -inf before max
            mask_expanded = ~prompt_mask[:, None, :]           # [B, 1, L]
            sim_s = sim_s.masked_fill(mask_expanded, float('-inf'))
            sim_t = sim_t.masked_fill(mask_expanded, float('-inf'))

        u_s = sim_s.max(dim=-1).values.clamp(min=0.0)  # [B, HW]
        u_t = sim_t.max(dim=-1).values.clamp(min=0.0)  # [B, HW]

        diff_sq = (u_s - u_t).pow(2)                    # [B, HW]

        # Gate-weight: upweight tokens predicted as occluded.
        # FIX: Normalise by B*HW (number of positions) instead of p.sum()
        # so the loss does not collapse when gate values are uniformly small.
        if gate_values is not None and lvl < len(gate_values) and gate_values[lvl] is not None:
            p = gate_values[lvl].flatten(2).squeeze(1)   # [B, HW]
            N = B * h * w
            loss_lvl = (p * diff_sq).sum() / (N + 1e-6)
        else:
            loss_lvl = diff_sq.mean()

        total_loss += loss_lvl
        total_weight += 1.0

    return total_loss / max(total_weight, 1.0)


def compute_raw_frm_prompt_alignment_loss(
    raw_recon_pyr,       # list of [B, M_l, C_l] RAW FRM outputs (before blending)
    selection_mask_pyr,  # list of [B, M_l] flat indices of selected tokens
    teacher_feats_pyr,   # list of [B, C_l, H_l, W_l] clean teacher backbone features
    prompt_tokens,       # [B, L, D] fused prompt tokens (hidden_dim = 256)
    prompt_mask,         # [B, L] True=valid
    input_proj_modules,  # model.input_proj to project features to hidden_dim
):
    """
    RAW FRM Prompt-Alignment Distillation (v3 FIX).
    
    CRITICAL FIX: Use RAW FRM output (before blending) instead of blended features.
    
    Problem with v2:
      - recon_feats_pyr = (1-p) * occluded + p * raw_frm_output
      - When p ≈ 0.03 (gate collapse), 97% of the feature is the original occluded
      - Since backbone is frozen, occluded ≈ clean for 90%+ of tokens
      - Therefore recon_feats_pyr ≈ teacher → loss ≈ 0
    
    Solution:
      - Use raw_recon_pyr (100% FRM output, no blending dilution)
      - Only compute loss at the M selected positions (where gate activated)
      - This gives a TRUE measure of FRM reconstruction quality
    
    Returns:
        loss: scalar tensor
        improvement_signal: average improvement in text-alignment (for gate reward)
    """
    total_loss = 0.0
    total_weight = 0.0
    total_improvement = 0.0
    
    if prompt_tokens is None:
        return torch.tensor(0.0), torch.tensor(0.0)
    
    D = prompt_tokens.shape[-1]  # hidden_dim = 256
    p_normed = F.normalize(prompt_tokens, dim=-1)  # [B, L, D]
    
    for lvl, (raw_recon, sel_mask, t_feat) in enumerate(
        zip(raw_recon_pyr, selection_mask_pyr, teacher_feats_pyr)
    ):
        if raw_recon is None or sel_mask is None or t_feat is None:
            continue
        
        B, M, C = raw_recon.shape
        _, C_t, H, W = t_feat.shape
        
        # Project raw FRM output to hidden_dim space
        if input_proj_modules is not None and lvl < len(input_proj_modules):
            # raw_recon: [B, M, C] → project each position
            raw_recon_flat = raw_recon.reshape(B * M, C)  # [B*M, C]
            # input_proj expects [B, C, H, W] - need to adapt
            # Since we have selected positions only, project as 1x1 conv
            with torch.no_grad():
                # Get projection weight (input_proj is Sequential containing Conv2d)
                proj = input_proj_modules[lvl]

                # Check if proj is Sequential and extract the Conv2d layer
                conv_layer = None
                if hasattr(proj, '__getitem__'):  # Sequential
                    for module in proj:
                        if isinstance(module, nn.Conv2d):
                            conv_layer = module
                            break
                elif isinstance(proj, nn.Conv2d):
                    conv_layer = proj

                if conv_layer is not None and hasattr(conv_layer, 'weight'):
                    # Conv2d: weight is [out_ch, in_ch, 1, 1] for 1x1 conv
                    # or [out_ch, in_ch, kH, kW] for larger kernels
                    weight = conv_layer.weight
                    out_ch = weight.shape[0]  # Actual output channels of the projection

                    # Apply projection: [B*M, C] @ [out_ch, C].T → [B*M, out_ch]
                    # For Conv2d with kernel=1: out = conv(in) where weight shape is [out_ch, C, 1, 1]
                    if weight.shape[2:] == (1, 1):
                        W_proj = weight.squeeze(-1).squeeze(-1)  # [out_ch, C]
                        bias = conv_layer.bias if hasattr(conv_layer, 'bias') and conv_layer.bias is not None else 0
                        raw_recon_proj = F.linear(raw_recon_flat, W_proj, bias)  # [B*M, out_ch]
                    else:
                        # Fallback: use average pooling approximation
                        raw_recon_proj = raw_recon_flat[:, :out_ch] if C >= out_ch else \
                                                F.pad(raw_recon_flat, (0, out_ch - C))

                    # Ensure output is exactly D dimensions
                    if out_ch != D:
                        raw_recon_proj = raw_recon_proj[:, :D] if out_ch >= D else \
                                                F.pad(raw_recon_proj, (0, D - out_ch))

                    # Reshape back to [B, M, D]
                    raw_recon_proj = raw_recon_proj.reshape(B, M, D)
                else:
                    # Fallback: simple channel interpolation if conv_layer not found
                    if C != D:
                        raw_recon_proj = F.interpolate(
                            raw_recon.permute(0, 2, 1).unsqueeze(2),  # [B, C, 1, M]
                            size=(1, D), mode='bilinear', align_corners=False
                        ).squeeze(2).permute(0, 2, 1)  # [B, M, D]
                    else:
                        # C == D: raw_recon has shape [B, M, C], permute to [B, M, D]
                        raw_recon_proj = raw_recon  # [B, M, D]
        else:
            # Fallback: simple channel interpolation
            if C != D:
                raw_recon_proj = F.interpolate(
                    raw_recon.permute(0, 2, 1).unsqueeze(2),  # [B, C, 1, M]
                    size=(1, D), mode='bilinear', align_corners=False
                ).squeeze(2).permute(0, 2, 1)  # [B, M, D]
            else:
                # C == D: raw_recon has shape [B, M, C], permute to [B, M, D]
                raw_recon_proj = raw_recon  # [B, M, D]
        
        # Project teacher features to hidden_dim
        if input_proj_modules is not None and lvl < len(input_proj_modules):
            t_proj = input_proj_modules[lvl](t_feat.float())  # [B, D, H, W]
        else:
            if C_t != D:
                t_proj = F.interpolate(t_feat.float(), size=(H, W, D), mode='trilinear', align_corners=False)[:, :, :, :D]
            else:
                t_proj = t_feat
        
        # Gather teacher features at selected positions
        t_flat = t_proj.flatten(2).transpose(1, 2)  # [B, HW, D]
        
        # Gather at indices: sel_mask is [B, M] with flat indices
        batch_indices = torch.arange(B, device=raw_recon.device)[:, None].expand(B, M)
        teacher_at_selected = t_flat[batch_indices, sel_mask]  # [B, M, D]
        
        # Also gather original (occluded) features at these positions for improvement signal
        # We'll use the teacher's projected features as reference for "clean"
        
        # Compute text alignment for raw FRM output
        raw_normed = F.normalize(raw_recon_proj, dim=-1)  # [B, M, D]
        teacher_normed = F.normalize(teacher_at_selected, dim=-1)  # [B, M, D]
        
        # Max cosine similarity to any prompt token
        sim_raw = torch.bmm(raw_normed, p_normed.transpose(1, 2))  # [B, M, L]
        sim_teacher = torch.bmm(teacher_normed, p_normed.transpose(1, 2))  # [B, M, L]
        
        if prompt_mask is not None:
            mask_expanded = ~prompt_mask[:, None, :]  # [B, 1, L]
            sim_raw = sim_raw.masked_fill(mask_expanded, float('-inf'))
            sim_teacher = sim_teacher.masked_fill(mask_expanded, float('-inf'))
        
        u_raw = sim_raw.max(dim=-1).values.clamp(min=0.0)  # [B, M]
        u_teacher = sim_teacher.max(dim=-1).values.clamp(min=0.0)  # [B, M]
        
        # Loss: squared difference in text alignment
        diff_sq = (u_raw - u_teacher).pow(2)  # [B, M]
        
        # Weight by how much the teacher aligns (focus on semantically meaningful positions)
        weights = u_teacher.detach() + 0.1  # [B, M]
        
        level_loss = (weights * diff_sq).sum() / (weights.sum() + 1e-6)
        total_loss += level_loss
        total_weight += 1.0
        
        # Track improvement signal (for gate reward)
        # Positive when FRM reconstruction improves text alignment
        improvement = (u_raw - u_teacher).mean()  # scalar
        total_improvement += improvement
    
    loss = total_loss / max(total_weight, 1.0)
    improvement_signal = total_improvement / max(total_weight, 1.0)
    
    return loss, improvement_signal


def compute_decoder_output_distillation(
    student_logits,     # [B, Q, num_classes] student pred logits
    teacher_logits,     # [B, Q, num_classes] teacher pred logits
    temperature=2.0,
):
    """
    Decoder-output distillation (Section 6.3).
    L_Y = KL(σ(Y_T/τ) || σ(Y_S/τ))

    FIX (v2): Temperature lowered from 4.0 → 2.0.
    At T=4.0, sigmoid(x/4) collapses most logits to ≈0.5 (near-uniform),
    making KL divergence near-zero regardless of how different student and
    teacher predictions are. T=2.0 preserves 2× more discriminative signal.

    FIX (v2): Per-query importance weighting added.
    The loss is up-weighted for queries where the teacher is confident
    (max class probability > 0.3). This focuses distillation on the actual
    detected objects rather than diluting across all 900 background queries,
    giving 10-20× stronger gradient on the queries that matter.
    """
    s_soft = torch.sigmoid(student_logits / temperature)   # [B, Q, C]
    t_soft = torch.sigmoid(teacher_logits / temperature)   # [B, Q, C]

    # KL divergence: KL(t || s) = t * log(t/s) + (1-t) * log((1-t)/(1-s))
    eps = 1e-7
    t_soft = t_soft.clamp(eps, 1 - eps)
    s_soft = s_soft.clamp(eps, 1 - eps)

    kl = t_soft * (t_soft.log() - s_soft.log()) + \
         (1 - t_soft) * ((1 - t_soft).log() - (1 - s_soft).log())
    # kl: [B, Q, C]

    # Per-query importance weight: upweight queries where teacher is confident.
    # Use unscaled (T=1) teacher logits for the confidence gate so the
    # weighting threshold is temperature-invariant.
    with torch.no_grad():
        teacher_conf = torch.sigmoid(teacher_logits).max(dim=-1).values  # [B, Q]
        # Soft gate: 1.0 for confident queries, 0.1 for background/uncertain ones
        query_weight = (teacher_conf > 0.3).float() * 0.9 + 0.1          # [B, Q]

    # Average KL over classes, then weight over queries
    kl_per_query = kl.mean(dim=-1)                        # [B, Q]
    loss = (kl_per_query * query_weight).sum() / (query_weight.sum() + 1e-6)

    return loss * (temperature ** 2)


def compute_identity_penalty(gate_values):
    """
    Identity penalty on clean images (Section 6.6).
    L_id = Σ_ℓ Σ_i (p_i^(ℓ))²
    Forces gate outputs to be near zero when image is clean.
    """
    total = 0.0
    count = 0
    for p in gate_values:
        if p is not None:
            total += (p ** 2).mean()
            count += 1
    return total / max(count, 1)


def compute_clean_distillation(
    student_logits,
    teacher_logits,
):
    """
    Clean-output distillation (Section 6.6).
    L_clean = KL(σ(Y_T) || σ(Y_S)) on clean images.
    """
    return compute_decoder_output_distillation(student_logits, teacher_logits, temperature=1.0)


def compute_gate_supervision_loss(gate_values, occlusion_mask, use_focal=False, focal_gamma=2.0):
    """
    Training-only gate supervision (Section 6.5).
    L_gate = Σ_ℓ BCE(p^(ℓ), M_o^(ℓ))
    Only used during training when synthetic masks are available.
    
    FIX (v3): Added focal loss option to handle severe class imbalance.
    Occluded tokens are typically 5-10% of the image, causing the gate
    to collapse to near-zero with standard BCE. Focal loss upweights
    the loss on the rare positive class (occluded tokens).
    """
    total_loss = 0.0
    count = 0
    for lvl, p in enumerate(gate_values):
        if p is None:
            continue
        B, _, H, W = p.shape
        # Downsample occlusion mask to this level's resolution
        if occlusion_mask.dim() == 3:
            mask = occlusion_mask.unsqueeze(1)
        else:
            mask = occlusion_mask
        mask_dw = F.interpolate(mask.float(), size=(H, W), mode='nearest')
        
        # F.binary_cross_entropy is unsafe inside AMP autocast (requires float32).
        # Disable autocast locally so AMP doesn't downcast p/target to float16.
        with torch.cuda.amp.autocast(enabled=False):
            p_float = p.float()
            target = mask_dw.clamp(0, 1).float()
            
            if use_focal:
                # Focal loss: FL(p) = -α(1-p)^γ * log(p) for positive, -α*p^γ * log(1-p) for negative
                # This upweights hard examples (rare occluded tokens)
                eps = 1e-7
                p_clamped = p_float.clamp(eps, 1 - eps)
                
                # Positive class weight (for occluded tokens which are rare)
                alpha = 0.75  # weight for positive class
                
                # Focal weights
                pt = torch.where(target > 0.5, p_clamped, 1 - p_clamped)
                focal_weight = (1 - pt) ** focal_gamma
                
                # Class-balanced weight
                class_weight = torch.where(target > 0.5, alpha, 1 - alpha)
                
                # BCE term
                bce = F.binary_cross_entropy(p_clamped, target, reduction='none')
                
                # Combined focal loss
                focal_loss = (class_weight * focal_weight * bce).mean()
                total_loss += focal_loss
            else:
                total_loss += F.binary_cross_entropy(p_float, target)
        count += 1
    return total_loss / max(count, 1)


def compute_moe_balance_loss(all_routing_weights, num_experts=3):
    """
    MoE balance regularization (Section 6.7).
    L_bal = Σ_l Σ_k (E_i[α_{i,k}^l] - 1/K)²
    Prevents expert collapse.
    """
    total_loss = 0.0
    count = 0
    target_frac = 1.0 / num_experts
    for layer_weights in all_routing_weights:
        # layer_weights: [N, B, K] routing weights
        mean_per_expert = layer_weights.mean(dim=(0, 1))  # [K]
        total_loss += ((mean_per_expert - target_frac) ** 2).sum()
        count += 1
    return total_loss / max(count, 1)


def compute_multilevel_reconstruction_loss(
    student_features,      # List of [B, C_l, h_l, w_l] blended student features
    teacher_features,      # List of [B, C_l, h_l, w_l] clean teacher backbone features
    occlusion_masks,       # List of [B, 1, h_l, w_l] soft gate probs (fallback weighting)
    lambda_per_level=None, # Optional: weight each level differently
    selection_indices=None, # Optional: List of [B, M_l] flat indices of selected tokens
                            # When provided, loss is computed ONLY at selected positions,
                            # which focuses the signal on truly-occluded tokens and
                            # prevents easy non-occluded positions from dominating.
):
    """
    Compute reconstruction loss across all pyramid levels on the BLENDED features z̃_i.

    Two complementary, non-redundant terms:
      L_cos   – 1 − cosine_similarity on *unit-normalized* features.
                Measures SEMANTIC DIRECTION alignment, fully scale-invariant.
                Range: [0, 2]; 0 = identical direction, 2 = opposite direction.

      L_charb – Charbonnier (smooth-L1) on *raw* (unnormalized) features.
                Measures reconstruction fidelity in BOTH magnitude and direction.
                Complements cosine: a loss=0 charb implies both features are
                identical, while cosine can be 0 even with different magnitudes.

    ⚠  L2 on normalized features is REMOVED because:
         ‖norm(s) − norm(t)‖² = 2(1 − cos(s, t))
       so it provides exactly the same gradient signal as L_cos scaled by 2.

    Spatial weighting:
      If selection_indices is provided (list of [B, M_l]):
        → Loss is computed ONLY at the M selected (occluded) token positions.
        → This focuses the training signal on hard tokens and prevents the easy
           (non-occluded) majority from diluting gradient and causing plateau.
      Else (fallback):
        → Weighted average over all positions using gate probabilities as weights.

    NOTE: For a direct, p_i-unattenuated gradient to the FRM parameters, see
    compute_direct_recon_loss(), which operates on ẑ_i before blending.
    """
    num_levels = len(student_features)

    if lambda_per_level is None:
        lambda_per_level = [1.0, 0.75, 0.5, 0.25][:num_levels]

    total_cos   = 0.0
    total_charb = 0.0
    total_weight = 0.0
    charb_eps = 1e-3

    for lvl, (student_l, teacher_l, mask_l, weight) in enumerate(
        zip(student_features, teacher_features, occlusion_masks, lambda_per_level)
    ):
        if student_l is None or teacher_l is None or mask_l is None:
            continue

        B, C, h, w = student_l.shape

        # ── Interpolate teacher to student resolution if needed ───────────
        if teacher_l.shape[-2:] != (h, w):
            teacher_l = F.interpolate(
                teacher_l, size=(h, w), mode='bilinear', align_corners=False
            )

        sel_idx = (selection_indices[lvl]
                   if selection_indices is not None and lvl < len(selection_indices)
                   else None)

        if sel_idx is not None and sel_idx.numel() > 0:
            # ── Selection-focused path: operate on [B, M, C] tensors ─────
            # Gather blended student and teacher features at selected positions.
            # Teacher is detached — it is a frozen reference, not a learnable signal.
            M = sel_idx.shape[1]
            stu_flat = student_l.flatten(2).transpose(1, 2)   # [B, N, C]
            tea_flat = teacher_l.detach().flatten(2).transpose(1, 2)  # [B, N, C]
            idx_exp  = sel_idx.unsqueeze(-1).expand(-1, -1, C)  # [B, M, C]
            s_sel = torch.gather(stu_flat, 1, idx_exp)          # [B, M, C]
            t_sel = torch.gather(tea_flat, 1, idx_exp)          # [B, M, C]

            # Gate weights at selected positions → soft attention over M tokens
            gate_flat = mask_l.float().flatten(2).transpose(1, 2)  # [B, N, 1]
            g_sel = torch.gather(gate_flat, 1,
                                 sel_idx.unsqueeze(-1))             # [B, M, 1]
            g_sum = g_sel.sum(dim=1, keepdim=True).clamp(min=1e-6)
            w_m   = g_sel / g_sum                                   # [B, M, 1]

            # L_cos: 1 − cosine on unit-normalized features (direction only)
            s_n = F.normalize(s_sel, dim=2, eps=1e-6)  # [B, M, C]
            t_n = F.normalize(t_sel, dim=2, eps=1e-6)
            cos_bm = (s_n * t_n).sum(dim=2, keepdim=True)          # [B, M, 1]
            loss_cos_level = ((1.0 - cos_bm) * w_m).sum(dim=1).mean()

            # L_charb: Charbonnier on raw features (magnitude + direction)
            delta_raw = s_sel - t_sel                               # [B, M, C]
            charb_bmc = torch.sqrt(delta_raw.pow(2) + charb_eps**2)
            charb_bm  = charb_bmc.mean(dim=2, keepdim=True)        # [B, M, 1]
            loss_charb_level = (charb_bm * w_m).sum(dim=1).mean()

        else:
            # ── Fallback: weighted over full spatial map ──────────────────
            if not mask_l.any():
                continue
            if mask_l.shape[-2:] != (h, w):
                mask_l = F.interpolate(mask_l.float(), size=(h, w), mode='nearest')
            else:
                mask_l = mask_l.float()

            mask_sum = mask_l.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
            w_norm   = mask_l / mask_sum                            # [B, 1, H, W]

            # L_cos on normalized features
            s_n = F.normalize(student_l, dim=1, eps=1e-6)
            t_n = F.normalize(teacher_l.detach(), dim=1, eps=1e-6)
            cos_bhw = (s_n * t_n).sum(dim=1)                        # [B, H, W]
            loss_cos_level = ((1.0 - cos_bhw).unsqueeze(1) * w_norm
                              ).sum(dim=(1, 2, 3)).mean()

            # L_charb on raw features
            delta_raw = student_l - teacher_l.detach()
            charb_per = torch.sqrt(delta_raw.pow(2) + charb_eps**2)
            charb_cmean = charb_per.mean(dim=1, keepdim=True)
            loss_charb_level = (charb_cmean * w_norm).sum(dim=(1, 2, 3)).mean()

        total_cos   += weight * loss_cos_level
        total_charb += weight * loss_charb_level
        total_weight += weight

    if total_weight > 0:
        total_cos   /= total_weight
        total_charb /= total_weight
    else:
        total_cos   = student_features[0].new_zeros(())
        total_charb = student_features[0].new_zeros(())

    return total_cos, total_charb


def compute_direct_recon_loss(
    raw_recon_pyr,      # List of [B, M_l, C_l] – raw FRM output ẑ_i at M selected positions
    teacher_features,   # List of [B, C_l, h_l, w_l] – clean teacher backbone features
    selection_indices,  # List of [B, M_l] – flat indices of selected tokens per level
    gate_values,        # List of [B, 1, h_l, w_l] – soft gate probs for weighting
    lambda_per_level=None,
):
    """
    DIRECT reconstruction loss on the raw FRM output ẑ_i (before blending).

    Previous bug: loss was computed on NORMALIZED features, making it
    equivalent to cosine similarity — zero unique gradient beyond L_cos.
    Also, for nearly-aligned unit vectors the Charbonnier gradient is
    extremely small (proportional to delta / ||delta|| → 0 as delta → 0),
    so the FRM gets almost no training signal.

    Fix: Charbonnier on RAW (unnormalized) features.
        ẑ_i - z_T is in original backbone-feature magnitude space.
        This captures BOTH magnitude and direction in one term.
        Gradient: ∂L/∂ẑ_i = p_i * (ẑ_i - z_T) / sqrt(||ẑ_i - z_T||² + eps²)
        This is typically 10-50× larger than the normalized version.

    Normalise the residual by the RMS of teacher magnitude at each level
    so the loss stays ~O(1) regardless of backbone output scale, and the
    weight `lambda_recon_direct` has predictable effect across datasets.
    """
    if lambda_per_level is None:
        lambda_per_level = [1.0, 0.75, 0.5, 0.25][:len(raw_recon_pyr)]

    total_loss = 0.0
    total_weight = 0.0
    charb_eps = 1e-3

    for lvl, (raw_l, teacher_l, indices, gate_l, weight) in enumerate(
        zip(raw_recon_pyr, teacher_features,
            selection_indices, gate_values, lambda_per_level)
    ):
        # raw_l:   [B, M, C]    FRM output at selected positions (requires_grad=True)
        # indices: [B, M]       flat indices of selected tokens
        # gate_l:  [B, 1, H, W] gate probability map
        if raw_l is None or teacher_l is None or indices is None:
            continue
        if raw_l.shape[1] == 0:   # M = 0 selected tokens
            continue

        B, M, C = raw_l.shape
        _, _, H, W = teacher_l.shape

        # ── Cast raw_l to float32 for stable loss computation ──────────────
        # Under AMP, raw_l may be float16; float32 is needed for charb_eps precision.
        raw_l_f = raw_l.float()

        # ── Gather teacher features at the M selected positions ────────────
        # teacher_l: [B, C, H, W] → [B, N, C] → gather at M indices
        teacher_flat = teacher_l.detach().float().flatten(2).transpose(1, 2)  # [B, N, C]
        idx_exp = indices.unsqueeze(-1).expand(-1, -1, C)                      # [B, M, C]
        teacher_sel = torch.gather(teacher_flat, 1, idx_exp)                   # [B, M, C]

        # ── Scale-normalise: divide by RMS of teacher to make loss ~O(1) ───
        # This makes lambda_recon_direct meaningful regardless of backbone scale.
        t_rms = teacher_sel.pow(2).mean().sqrt().clamp(min=1e-4)               # scalar

        # ── Charbonnier on RAW residual (captures magnitude + direction) ────
        delta = (raw_l_f - teacher_sel) / t_rms                               # [B, M, C]
        charb = torch.sqrt(delta.pow(2) + charb_eps ** 2)                     # [B, M, C]
        charb_mean_c = charb.mean(dim=2)                                       # [B, M]

        # ── Weight by gate probability at selected positions ───────────────
        if gate_l is not None:
            gate_flat  = gate_l.detach().flatten(2).squeeze(1)    # [B, N]
            gate_sel   = torch.gather(gate_flat, 1, indices)      # [B, M]
        else:
            gate_sel = torch.ones(B, M, device=raw_l.device, dtype=raw_l_f.dtype)

        gate_sel = gate_sel.float()
        # Normalise weights per image so the loss is scale-invariant
        gate_sum = gate_sel.sum(dim=1, keepdim=True).clamp(min=1e-6)  # [B, 1]
        w = gate_sel / gate_sum                                        # [B, M]

        loss_lvl = (charb_mean_c * w).sum(dim=1).mean()               # scalar
        total_loss   += weight * loss_lvl
        total_weight += weight

    if total_weight > 0:
        total_loss /= total_weight
    else:
        # No valid levels — return a zero loss that still has a grad_fn
        total_loss = raw_recon_pyr[0].float().sum() * 0.0 \
                     if raw_recon_pyr[0] is not None else torch.tensor(0.0)

    return total_loss




"""

Applying the occlusion mask on the image to get occluded patches

"""


def apply_occluded_patch(samples, occlusion_masks, fill_mode='mixed'):
    """
    Apply a random occlusion patch (in pixel space) to the student input.

    fill_mode: 'zeros' | 'noise' | 'shuffle' | 'mixed'
      - 'zeros'   : black rectangle (legacy, avoids shortcut when gate training)
      - 'noise'   : Gaussian noise with same mean/std as masked region
      - 'shuffle' : copy-paste from a disjoint source region in the same image
      - 'mixed'   : randomly pick one per call (recommended — prevents shortcuts)

    samples:        NestedTensor with .tensors [B, 3, H, W]
    occlusion_masks: [B, H, W] or [B, 1, H, W] boolean
    Returns a NEW NestedTensor with filled pixels under mask.
    """
    if occlusion_masks is None:
        return samples

    imgs = samples.tensors.clone()                  # [B, 3, H, W]
    m = occlusion_masks
    if m.dim() == 3:
        m = m.unsqueeze(1)                           # [B, 1, H, W]
    m = m.to(dtype=torch.bool)
    
    # FIX (v4): Resize mask to match image resolution
    # The occlusion mask may have been created at a different resolution
    # during data loading, before augmentations resized the image
    if m.shape[-2:] != imgs.shape[-2:]:
        m = F.interpolate(m.float(), size=imgs.shape[-2:], mode='nearest').bool()

    mode = fill_mode
    if mode == 'mixed':
        mode = random.choice(['zeros', 'noise', 'shuffle'])

    if mode == 'zeros':
        imgs[m.expand_as(imgs)] = 0.0

    elif mode == 'noise':
        for b in range(imgs.shape[0]):
            mb = m[b, 0]                             # [H, W]
            if not mb.any():
                continue
            patch_vals = imgs[b][:, mb]              # [3, N_masked]
            mu = patch_vals.mean(dim=1, keepdim=True)
            sigma = patch_vals.std(dim=1, keepdim=True).clamp(min=0.05)
            noise = torch.randn_like(patch_vals) * sigma + mu
            imgs[b][:, mb] = noise.clamp(imgs.min().item(), imgs.max().item())

    elif mode == 'shuffle':
        for b in range(imgs.shape[0]):
            mb = m[b, 0]                             # [H, W]
            if not mb.any():
                continue
            # Source: randomly permuted non-masked pixels
            src_mask = ~mb
            src_indices = src_mask.flatten().nonzero(as_tuple=False).squeeze(1)
            if src_indices.numel() == 0:
                # No source pixels available - fall back to zeros
                imgs[b][:, mb] = 0.0
                continue
                
            n_dst = mb.sum().item()
            n_src = src_indices.shape[0]
            
            # FIX (v4): Handle case where we need more source pixels than available
            if n_dst <= n_src:
                # Normal case: we have enough source pixels
                perm = src_indices[torch.randperm(n_src, device=src_indices.device)[:n_dst]]
            else:
                # Edge case: need to repeat source pixels (very rare - mostly occluded image)
                # Repeat the source indices to fill the destination
                perm = src_indices[torch.randint(0, n_src, (n_dst,), device=src_indices.device)]
            
            imgs_flat = imgs[b].flatten(1)           # [3, H*W]
            dst_flat  = mb.flatten().nonzero(as_tuple=False).squeeze(1)
            imgs_flat[:, dst_flat] = imgs_flat[:, perm]
            imgs[b] = imgs_flat.view_as(imgs[b])

    return type(samples)(imgs, samples.mask)


# Keep backward-compatible alias
def apply_zero_patch(samples, occlusion_masks):
    return apply_occluded_patch(samples, occlusion_masks, fill_mode='zeros')




def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0,
                    wo_class_error=False, lr_scheduler=None, args=None, teacher_model=None, lambda_ts=0.1, logger=None):
    scaler = torch.cuda.amp.GradScaler(enabled=args.amp)

    model.train()
    criterion.train()
    metric_logger = utils.MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', utils.SmoothedValue(
        window_size=1, fmt='{value:.6f}'))

    if getattr(args, 'use_frm', False):
        metric_logger.add_meter('loss_recon', utils.SmoothedValue(
            window_size=1, fmt='{value:.4f}'))

    if getattr(args, 'use_selfeq', False):
        metric_logger.add_meter('loss_selfeq_sim', utils.SmoothedValue(
            window_size=1, fmt='{value:.4f}'))
        metric_logger.add_meter('loss_selfeq_cst', utils.SmoothedValue(
            window_size=1, fmt='{value:.4f}'))
        
    if getattr(args, 'use_viseq', False):
        metric_logger.add_meter('loss_selfeq_sim_vision', utils.SmoothedValue(
            window_size=1, fmt='{value:.4f}'))
        metric_logger.add_meter('loss_selfeq_cst_vision', utils.SmoothedValue(
            window_size=1, fmt='{value:.4f}'))

    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(
            window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = 10

    _cnt = 0

    
    selfeq_freq = getattr(args, 'selfeq_freq', 5)
    selfeq_start_epoch = getattr(
        args, 'selfeq_start_epoch', 5)  # Start after epoch N
    use_selfeq_this_epoch = epoch >= selfeq_start_epoch

    


    for samples, targets in metric_logger.log_every(data_loader, print_freq, header, logger=logger):

        samples = samples.to(device)
        captions = [t["caption"] for t in targets]
        cap_list = [t["cap_list"] for t in targets]

        if args.text_only:
            exemplars = [torch.empty(0,4).to(device) for t in targets]
        else:
            exemplars = [t["exemplars"].to(device) for t in targets]

        labels_uncropped = [t["labels_uncropped"].to(device) for t in targets]
        min_exemplars_in_batch = min([exemp.shape[0] for exemp in exemplars])
        shot_num = min(3, min_exemplars_in_batch)
        # print("Shot Num: " + str(shot_num))
        if args.train_with_exemplar_only:
            if shot_num == 0:
                continue
            model.drop_text = True
            # Remove text from samples - but keep a minimal caption to avoid tokenization issues
            new_captions = []
            for sample_ind in range(len(labels_uncropped)):
                caption = captions[sample_ind]
                label = labels_uncropped[sample_ind][0]
                sample_cap_list = cap_list[sample_ind]
                # Remove the specific class name but keep "object" as a generic placeholder
                new_caption = caption.replace(sample_cap_list[label], "object")
                # Ensure we don't end up with just "." - add minimal text
                if new_caption.strip() in [".", "", " .", ". "]:
                    new_caption = "object ."
                new_captions.append(new_caption)
            captions = new_captions
        else:
            model.drop_text = False

        # Check if we should use SelfEQ this iteration
        use_selfeq = (
            getattr(args, 'use_selfeq', False) and
            use_selfeq_this_epoch and
            _cnt % selfeq_freq == 0  # Only every N iterations
        )

        use_viseq = (
            getattr(args, 'use_viseq', False) and
            use_selfeq_this_epoch and
            _cnt % selfeq_freq == 0  # Only every N iterations
        )

        
        paraphrases = None
        if use_selfeq:
            paraphrases = [t.get('caption_para', c)
                           for c, t in zip(captions, targets)]

        min_exemplars_in_batch = min([exemp.shape[0] for exemp in exemplars])
        shot_num = min(random.randint(0, 3), min_exemplars_in_batch)
        # REMOVE WHEN TRYING DIFFERENT NUMBERS OF VISUAL EXEMPLARS.
        shot_num = min_exemplars_in_batch
        # Adjust number of exemplars based on [shot_num].
        exemplars = [exemp[:shot_num] for exemp in exemplars]
        for exemp in exemplars:
            if exemp.shape[0] > 3:
                print(
                    'WARNING: Exemp shape greater than 3!!! Only 3 exemplars allowed during training')

        # occlusion
        occlusion_masks = None
        if getattr(args, 'use_frm', False) and 'occlusion_mask' in targets[0]:
           
            occlusion_masks_list = [t['occlusion_mask'] for t in targets]
            occlusion_masks_nt = nested_tensor_from_tensor_list(
                occlusion_masks_list
            )
            occlusion_masks = occlusion_masks_nt.tensors.to(device)

        teacher_samples = samples

        # Use mixed fill so the gate learns semantics, not pixel intensity shortcuts
        student_samples = apply_occluded_patch(
            samples, occlusion_masks,
            fill_mode=getattr(args, 'occlusion_fill_mode', 'mixed'),
        )
        

        targets = [{k: v.to(device) for k, v in t.items()
                    if torch.is_tensor(v)} for t in targets]
        with torch.cuda.amp.autocast(enabled=args.amp):
            outputs, attn_occ = model(student_samples, exemplars, labels_uncropped, compute_attention=True,
                                      captions=captions, occlusion_mask=occlusion_masks, cam_stopgrad=False)

            if use_selfeq and paraphrases is not None:
                outputs_para, attn_para = model(student_samples, exemplars, labels_uncropped, compute_attention=True,
                                                captions=paraphrases, occlusion_mask=occlusion_masks, cam_stopgrad=False)
                

            if use_viseq:
                with torch.set_grad_enabled(True):
                    # ensure a grad-enabled leaf exists: the image tensor
                    if hasattr(teacher_samples, "tensors"):
                        teacher_samples.tensors = teacher_samples.tensors.detach().requires_grad_(True)
                    else:
                        teacher_samples = teacher_samples.detach().requires_grad_(True)

                    outputs_vis, attn_vis = teacher_model(
                        teacher_samples, exemplars, labels_uncropped,
                        compute_attention=True, captions=captions, occlusion_mask=None, cam_stopgrad=False
                    )
                    attn_vis = attn_vis.detach()


                    

            # Only assert grad requirements when the loss that needs them is active.
            # Running these unconditionally caused SIGILL in libc10.so when
            # the assertion failed inside the AMP autocast context.
            if use_selfeq:
                assert attn_occ is not None and attn_occ.requires_grad, \
                    "Student CAM is detached — SelfEQ won't train!"
                assert attn_para is not None and attn_para.requires_grad, \
                    "Paraphrase CAM is detached — SelfEQ won't train!"

            if use_viseq:
                assert attn_vis is not None and not attn_vis.requires_grad, \
                    "Visual CAM should be detached for VISEq!"
            
            

            with torch.no_grad():
                teacher_feats_nt, _ = teacher_model.backbone(teacher_samples)
                teacher_feats_pyr = [nt.decompose()[0]
                                     for nt in teacher_feats_nt]

            loss_dict = criterion(outputs, targets, cap_list, captions)

            weight_dict = criterion.weight_dict



            
            """
            Loss Calculation for feature reconstruction

            """

            adaptive_weights = get_adaptive_weights(epoch, args)
            
            if getattr(args, 'use_frm', False):
                if 'recon_feats_pyr' in outputs and 'occ_masks_pyr' in outputs:
                    student_feats = outputs['recon_feats_pyr']
                    occ_masks = outputs['occ_masks_pyr']

                    # ── Blended reconstruction loss (z̃_i vs z_T) ──────────
                    # Two complementary terms (L_cos + L_charb).  L_l2 is removed
                    # because ‖norm(s)−norm(t)‖² ≡ 2(1−cos) — it is algebraically
                    # identical to L_cos and provides no independent gradient.
                    #
                    # If selection_mask_pyr is available we focus the loss ONLY on
                    # the M selected (occluded) token positions, preventing the easy
                    # non-occluded majority from diluting the gradient and causing
                    # the characteristic early-plateau behaviour.
                    sel_indices = outputs.get('selection_mask_pyr', None)
                    loss_cos, loss_charb = compute_multilevel_reconstruction_loss(
                        student_features=student_feats,
                        teacher_features=teacher_feats_pyr,
                        occlusion_masks=occ_masks,
                        lambda_per_level=[1.0, 0.75, 0.5, 0.25],
                        selection_indices=sel_indices,
                    )

                    if args.use_recon_cos:
                        loss_dict['loss_recon_cos'] = loss_cos
                        weight_dict['loss_recon_cos'] = args.lamda_recon_cos * \
                            adaptive_weights['recon']

                    if args.use_recon_charb:
                        loss_dict['loss_recon_charb'] = loss_charb
                        weight_dict['loss_recon_charb'] = args.lamda_recon_charb * \
                            adaptive_weights['recon']

                    # ── Direct reconstruction loss (ẑ_i vs z_T) ───────────
                    # Supervises the raw FRM output BEFORE blending.
                    # Gradient = p_i · residual  (not p_i² as in blended loss).
                    # This gives 5–10× stronger signal in early training, fixing
                    # the chicken-and-egg deadlock between gate and FRM learning.
                    if ('raw_recon_pyr' in outputs and
                            'selection_mask_pyr' in outputs and
                            'gate_values' in outputs):
                        # selection_mask_pyr now holds flat indices [B, M]
                        # (not [B,1,H,W] binary maps); raw_recon_pyr holds
                        # [B, M, C] selected-position FRM outputs (requires_grad=True).
                        loss_recon_direct = compute_direct_recon_loss(
                            raw_recon_pyr=outputs['raw_recon_pyr'],
                            teacher_features=teacher_feats_pyr,
                            selection_indices=outputs['selection_mask_pyr'],
                            gate_values=outputs['gate_values'],
                            lambda_per_level=[1.0, 0.75, 0.5, 0.25],
                        )
                        loss_dict['loss_recon_direct'] = loss_recon_direct
                        # Weight same as Charbonnier but slightly higher to
                        # prioritize direct FRM supervision.
                        weight_dict['loss_recon_direct'] = getattr(
                            args, 'lambda_recon_direct',
                            args.lamda_recon_charb * 1.5
                        ) * adaptive_weights['recon']
                    
                    

            # ── New distillation / MoE losses ──────────────────────────────
            #
            # Phased training schedule:
            #   Phase 1 (epoch < frm_warmup_epochs):
            #     Only Gate + FRM losses are active (L_gate, L_id, L_rec,
            #     L_prompt).  MoE-related losses (L_Y, L_bal) are OFF
            #     because the MoE decoder itself is disabled in main.py.
            #
            #   Phase 2 (epoch >= moe_start_epoch):
            #     All losses active including L_Y and L_bal.
            #
            frm_warmup_epochs = getattr(args, 'frm_warmup_epochs', 5)
            moe_start_epoch   = getattr(args, 'moe_start_epoch', 5)
            moe_losses_active = (epoch >= moe_start_epoch)

            use_mask_free      = getattr(args, 'use_mask_free_gate', False)
            use_efficient_frm  = getattr(args, 'use_efficient_frm', False)
            use_moe_decoder    = getattr(args, 'use_moe_decoder', False)

            # ── Phase 1 + 2 losses (Gate / FRM) ──────────────────────────

            # Gate supervision loss (L_gate) – only when synthetic occlusion masks are available
            # FIX (v3): Use focal loss during warmup to handle severe class imbalance
            # (occluded tokens are ~5-10% of image → standard BCE causes gate collapse)
            if use_mask_free and 'gate_values' in outputs and occlusion_masks is not None:
                gate_vals = outputs['gate_values']
                use_focal = epoch < frm_warmup_epochs  # Use focal during warmup
                focal_gamma = 2.5 if epoch < frm_warmup_epochs else 2.0
                loss_gate = compute_gate_supervision_loss(
                    gate_vals, occlusion_masks, 
                    use_focal=use_focal, 
                    focal_gamma=focal_gamma
                )
                loss_dict['loss_gate'] = loss_gate
                # Higher weight during warmup for stronger signal
                gate_weight = getattr(args, 'lambda_gate', 1.0)
                if epoch < frm_warmup_epochs:
                    gate_weight *= 2.0  # Double during warmup
                weight_dict['loss_gate'] = gate_weight

            # Identity penalty (L_id) – encourages gate→0 on clean images
            # FIX (v3): Reduce identity weight to prevent gate collapse
            if use_mask_free and 'gate_values' in outputs and occlusion_masks is None:
                loss_id = compute_identity_penalty(outputs['gate_values'])
                loss_dict['loss_identity'] = loss_id
                # Lower weight to prevent over-penalizing gate activation
                weight_dict['loss_identity'] = getattr(args, 'lambda_identity', 0.05)

            # Prompt-alignment distillation (L_prompt) – active in both phases.
            #
            # FIX (v3): Use RAW FRM output (before blending) instead of blended features.
            #
            # Root cause of near-zero values in v2:
            #   recon_feats_pyr = (1-p) * occluded + p * raw_frm_output
            #   When p ≈ 0.03 (gate collapse), 97% of the feature is the original occluded
            #   Since backbone is frozen, occluded ≈ clean for 90%+ of tokens
            #   Therefore recon_feats_pyr ≈ teacher → loss ≈ 0
            #
            # Solution:
            #   Use raw_recon_pyr (100% FRM output, no blending dilution)
            #   Only compute loss at M selected positions (where gate activated)
            #   This gives TRUE measure of FRM reconstruction quality
            if use_efficient_frm and 'backbone_feats_proj_occ' in outputs:
                # Compute teacher projected features (input_proj: C_l → 256)
                teacher_feats_proj_pyr = []
                with torch.no_grad():
                    for l_idx, t_feat in enumerate(teacher_feats_pyr):
                        t_feat_f = t_feat.float()
                        t_proj = teacher_model.input_proj[l_idx](t_feat_f)  # [B, D, H, W]
                        teacher_feats_proj_pyr.append(t_proj)
                
                # FIX (v3): Prefer RAW FRM output over blended features
                raw_recon_pyr = outputs.get('raw_recon_pyr', None)
                selection_mask_pyr = outputs.get('selection_mask_pyr', None)
                
                if raw_recon_pyr is not None and selection_mask_pyr is not None:
                    # Use RAW FRM output (before blending) - no dilution
                    loss_prompt, improvement_signal = compute_raw_frm_prompt_alignment_loss(
                        raw_recon_pyr=raw_recon_pyr,
                        selection_mask_pyr=selection_mask_pyr,
                        teacher_feats_pyr=teacher_feats_pyr,
                        prompt_tokens=outputs.get('encoded_text', torch.zeros(1, device=device)),
                        prompt_mask=outputs.get('text_token_mask', None),
                        input_proj_modules=model.input_proj if hasattr(model, 'input_proj') else None,
                    )
                    
                    # Store improvement signal for potential gate reward
                    outputs['frm_improvement_signal'] = improvement_signal
                    
                    loss_dict['loss_prompt_align'] = loss_prompt
                    weight_dict['loss_prompt_align'] = getattr(args, 'lambda_prompt', 5.0)
                    
                elif 'recon_feats_pyr' in outputs:
                    # Fallback to blended features if raw not available
                    recon_pyr = outputs.get('recon_feats_pyr', None)
                    if recon_pyr is not None and any(r is not None for r in recon_pyr):
                        student_feats_for_align = []
                        for l_idx, r_feat in enumerate(recon_pyr):
                            if r_feat is not None and l_idx < len(model.input_proj):
                                r_proj = model.input_proj[l_idx](r_feat.float())  # [B, D, H, W]
                                student_feats_for_align.append(r_proj)
                            else:
                                occ_pyr = outputs['backbone_feats_proj_occ']
                                student_feats_for_align.append(
                                    occ_pyr[l_idx] if l_idx < len(occ_pyr) else None
                                )
                    else:
                        student_feats_for_align = outputs['backbone_feats_proj_occ']

                    loss_prompt = compute_prompt_alignment_loss(
                        student_features=student_feats_for_align,
                        teacher_features=teacher_feats_proj_pyr,
                        prompt_tokens=outputs.get('encoded_text', torch.zeros(1, device=device)),
                        prompt_mask=outputs.get('text_token_mask', None),
                        gate_values=outputs.get('gate_values', None),
                    )
                    loss_dict['loss_prompt_align'] = loss_prompt
                    weight_dict['loss_prompt_align'] = getattr(args, 'lambda_prompt', 5.0)
                else:
                    # Fallback if FRM output unavailable
                    student_feats_for_align = outputs['backbone_feats_proj_occ']

                    loss_prompt = compute_prompt_alignment_loss(
                        student_features=student_feats_for_align,   # post-FRM [B, D, H, W]
                        teacher_features=teacher_feats_proj_pyr,    # clean     [B, D, H, W]
                        prompt_tokens=outputs.get('encoded_text', torch.zeros(1, device=device)),
                        prompt_mask=outputs.get('text_token_mask', None),
                        gate_values=outputs.get('gate_values', None),
                    )
                    loss_dict['loss_prompt_align'] = loss_prompt
                    weight_dict['loss_prompt_align'] = getattr(args, 'lambda_prompt', 5.0)

            # ── Phase 2 only losses (MoE decoder) ────────────────────────

            # Decoder-output distillation (L_Y) – student vs teacher logits
            # Only meaningful once MoE decoder is active
            if moe_losses_active and teacher_model is not None and 'pred_logits' in outputs:
                with torch.no_grad():
                    teacher_out_clean, _ = teacher_model(
                        teacher_samples, exemplars, labels_uncropped,
                        compute_attention=False, captions=captions,
                        occlusion_mask=None, cam_stopgrad=True,
                    )
                teacher_logits = teacher_out_clean['pred_logits']
                student_logits = outputs['pred_logits']
                loss_Y = compute_decoder_output_distillation(
                    student_logits, teacher_logits,
                    temperature=getattr(args, 'distill_temperature', 2.0),
                )
                loss_dict['loss_distill_Y'] = loss_Y
                weight_dict['loss_distill_Y'] = getattr(args, 'lambda_distill_Y', 3.0)

            # MoE balance loss (L_bal) – only when MoE decoder is running
            if moe_losses_active and use_moe_decoder and 'all_routing_weights' in outputs:
                loss_bal = compute_moe_balance_loss(
                    outputs['all_routing_weights'],
                    num_experts=getattr(args, 'moe_num_experts', 3),
                )
                loss_dict['loss_moe_bal'] = loss_bal
                weight_dict['loss_moe_bal'] = getattr(args, 'lambda_moe_bal', 0.05)

            if use_selfeq and paraphrases is not None:
                
                selfeq_results = compute_selfeq_loss_v2(
                    attn_orig=attn_occ,
                    attn_para=attn_para,
                    k_threshold=getattr(args, 'selfeq_threshold', 0.8),
                    temperature=getattr(args, 'selfeq_temperature', 1.5),
                    alpha=getattr(args, 'alpha', 0.5),
                    loss_type=getattr(
                        args, 'selfeq_loss_type', 'conservative'),
                    use_kl=getattr(args, 'use_kl', False)
                )

                
                loss_dict['loss_selfeq_sim'] = selfeq_results['loss_sim']
                loss_dict['loss_selfeq_cst'] = selfeq_results['loss_cst']
                

                # Add weights
                weight_dict['loss_selfeq_sim'] = getattr(
                    args, 'lambda_selfeq_sim', 1.0) * adaptive_weights['selfeq']
                weight_dict['loss_selfeq_cst'] = getattr(
                    args, 'lambda_selfeq_cst', 1.0) * adaptive_weights['selfeq']
                

            if use_viseq:
                
                selfeq_vision = compute_selfeq_loss_v2(
                    attn_orig=attn_occ,
                    attn_para=attn_vis,
                    k_threshold=getattr(args, 'selfeq_threshold', 0.8),
                    temperature=getattr(args, 'selfeq_temperature', 1.5),
                    alpha=getattr(args, 'alpha', 0.5),
                    loss_type=getattr(
                        args, 'selfeq_loss_type', 'conservative'),
                    use_kl=getattr(args, 'use_kl', False)
                )

                
                loss_dict['loss_selfeq_sim_vision'] = selfeq_vision['loss_sim']
                loss_dict['loss_selfeq_cst_vision'] = selfeq_vision['loss_cst']

                weight_dict['loss_selfeq_sim_vision'] = getattr(
                    args, 'lambda_selfeq_sim', 1.0) * adaptive_weights['selfeq']
                weight_dict['loss_selfeq_cst_vision'] = getattr(
                    args, 'lambda_selfeq_cst', 1.0) * adaptive_weights['selfeq']

            

            losses = sum(loss_dict[k] * weight_dict[k]
                         for k in loss_dict.keys() if k in weight_dict)
        
        loss_dict_reduced = utils.reduce_dict(loss_dict)
        loss_dict_reduced_unscaled = {f'{k}_unscaled': v
                                      for k, v in loss_dict_reduced.items()}
        loss_dict_reduced_scaled = {k: v * weight_dict[k]
                                    for k, v in loss_dict_reduced.items() if k in weight_dict}
        losses_reduced_scaled = sum(loss_dict_reduced_scaled.values())

        loss_value = losses_reduced_scaled.item()

        if not math.isfinite(loss_value):
            print("Loss is {}, stopping training".format(loss_value))
            print(loss_dict_reduced)
            sys.exit(1)

        # amp backward function
        if args.amp:
            optimizer.zero_grad()
            scaler.scale(losses).backward()
            if max_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            # original backward function
            optimizer.zero_grad()
            losses.backward()
            if max_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            optimizer.step()

        if args.onecyclelr:
            lr_scheduler.step()

        

        """
        Teacher model 
        """
        # EMA update for teacher
        if teacher_model is not None:
            with torch.no_grad():
                ema = getattr(args, "ema_momentum", 0.996)
                for p_t, p_s in zip(teacher_model.parameters(), model.parameters()):
                    p_t.data.mul_(ema).add_(p_s.data, alpha=1.0 - ema)
                
                for b_t, b_s in zip(teacher_model.buffers(), model.buffers()):
                    b_t.copy_(b_s)

        

        metric_logger.update(
            loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

        # ── MoE expert routing diagnostics ────────────────────────────
        # Log per-expert mean routing weight every 50 iterations so that
        # expert collapse (one expert dominates) is caught early.
        if (getattr(args, 'use_moe_decoder', False)
                and 'all_routing_weights' in outputs
                and _cnt % 50 == 0):
            with torch.no_grad():
                all_rw = outputs['all_routing_weights']  # list of [N, B, K]
                # Average over layers, queries, and batch
                rw_stack = torch.stack([rw.mean(dim=(0, 1)) for rw in all_rw])  # [L, K]
                rw_mean = rw_stack.mean(dim=0)  # [K]
                K = rw_mean.shape[0]
                expert_names = ['V', 'O', 'S'][:K]
                routing_info = {
                    f'expert_{expert_names[k] if k < len(expert_names) else k}_frac': rw_mean[k].item()
                    for k in range(K)
                }
                metric_logger.update(**routing_info)

        _cnt += 1
        if args.debug:
            if _cnt % 15 == 0:
                print("BREAK!"*5)
                break

    if getattr(criterion, 'loss_weight_decay', False):
        criterion.loss_weight_decay(epoch=epoch)
    if getattr(criterion, 'tuning_matching', False):
        criterion.tuning_matching(epoch)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    resstat = {k: meter.global_avg for k,
               meter in metric_logger.meters.items() if meter.count > 0}
    if getattr(criterion, 'loss_weight_decay', False):
        resstat.update(
            {f'weight_{k}': v for k, v in criterion.weight_dict.items()})
    return resstat


def plot_points(image, exemplars, size, points):
    (h, w) = (size[0], size[1])
    for point in points:
        in_exemp = (point[0] * w > exemplars[:, 0]) * \
            (point[0] * w < exemplars[:, 2])
        in_exemp = (
            in_exemp) * (point[1] * h > exemplars[:, 1]) * (point[1] * h < exemplars[:, 3])
        if in_exemp.sum() > 0:
            plt.plot(point[0] * w, point[1] * h, marker='v', color="red")
        else:
            plt.plot(point[0] * w, point[1] * h, marker='v', color="white")
    for exemp in exemplars:
        plt.gca().add_patch(Rectangle((exemp[0], exemp[1]), exemp[2] - exemp[0],
                                      exemp[3] - exemp[1], edgecolor='red', facecolor='none', lw=4))
    plt.imshow(image)
    plt.savefig("sunglasses")


def tt_norm(pred_cnt, exemplars, size, points):
    e_cnt = 0
    (h, w) = (size[0], size[1])
    for point in points:
        in_exemp = (point[0] * w > exemplars[:, 0]) * \
            (point[0] * w < exemplars[:, 2])
        in_exemp = (
            in_exemp) * (point[1] * h > exemplars[:, 1]) * (point[1] * h < exemplars[:, 3])
        if in_exemp.sum() > 0:
            e_cnt += 1
    e_cnt = e_cnt / exemplars.shape[0]
    if e_cnt >= (5 / 3):
        # At least 2 of the exemplars contain 2 object instances.
        pred_cnt = pred_cnt / e_cnt
    return pred_cnt


def get_count_errs(samples, exemplars, outputs, box_threshold, text_threshold, targets, tokenized_captions, input_captions):
    logits = outputs['pred_logits'].sigmoid()
    boxes = outputs['pred_boxes']
    np.save("logits.npy", logits.cpu().numpy())
    samples = samples.to_img_list()
    sizes = [target["size"] for target in targets]

    abs_errs = []
    for sample_ind in range(len(targets)):
        sample_logits = logits[sample_ind]
        sample_boxes = boxes[sample_ind]
        input_caption = input_captions[sample_ind]
        sample = samples[sample_ind]
        size = sizes[sample_ind]
        sample_exemplars = exemplars[sample_ind]

        # Setting adaptive logit threshold based on Otsu's binarization algo.
        # max_logits = sample_logits.max(dim=-1).values.cpu().numpy()
        # box_threshold = threshold_otsu(max_logits)

        for token_ind in range(len(tokenized_captions['input_ids'][sample_ind])):
            idx = tokenized_captions['input_ids'][sample_ind][token_ind]
            print(idx)
            if idx == 1012:
                end_idx = token_ind
                break

        box_mask = sample_logits.max(dim=-1).values > box_threshold
        expected_cnt = sample_logits.max(dim=-1).values.sum().item()
        expected_cnt = sample_logits[:, 1:end_idx].mean(dim=-1).sum().item()
        sample_logits = sample_logits[box_mask, :]
        sample_boxes = sample_boxes[box_mask, :]

        text_mask = (sample_logits[:, 1:end_idx] >
                     text_threshold).sum(dim=-1) == (end_idx - 1)
        sample_logits = sample_logits[text_mask, :]
        sample_boxes = sample_boxes[text_mask, :]
        # if 'sunglass' in input_caption:
        # plot_points(renorm(sample.cpu()).permute(1, 2, 0).numpy(), sample_exemplars.cpu().numpy(), size.cpu().numpy(), sample_boxes[:,:2].cpu().numpy())

        gt_count = targets[sample_ind]['labels'].shape[0]
        pred_cnt = sample_logits.shape[0]
        # pred_cnt = tt_norm(pred_cnt, sample_exemplars.cpu().numpy(), size.cpu().numpy(), sample_boxes[:, :2].cpu().numpy())
        # pred_cnt = expected_cnt
        # pred_cnt = expected_cnt
        if pred_cnt == 0:
            print("All query logits: " + str(logits[sample_ind]))
            print("First query logit: " + str(logits[sample_ind][0]))
            print("tokenized caption: " + str(tokenized_captions['input_ids']))
        # pred_cnt = expected_cnt
        print("Pred Count: " + str(pred_cnt) + ", GT Count: " + str(gt_count))
        abs_errs.append(np.abs(gt_count - pred_cnt))
    return abs_errs


@torch.no_grad()
def evaluate(model, model_without_ddp, criterion, postprocessors, data_loader, base_ds,
             device, output_dir, wo_class_error=False, args=None, logger=None,
             teacher_model=None):

    model.eval()
    criterion.eval()

    metric_logger = utils.MetricLogger(delimiter="  ")
    if not wo_class_error:
        metric_logger.add_meter('class_error', utils.SmoothedValue(
            window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    iou_types = tuple(k for k in ('segm', 'bbox')
                      if k in postprocessors.keys())
    useCats = True
    try:
        useCats = args.useCats
    except:
        useCats = True
    if not useCats:
        print("useCats: {} !!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!".format(useCats))

    coco_evaluator = CocoGroundingEvaluator(
        base_ds, iou_types, useCats=useCats)

    panoptic_evaluator = None
    if 'panoptic' in postprocessors.keys():
        panoptic_evaluator = PanopticEvaluator(
            data_loader.dataset.ann_file,
            data_loader.dataset.ann_folder,
            output_dir=os.path.join(output_dir, "panoptic_eval"),
        )

    _cnt = 0
    output_state_dict = {}  # for debug only

    if args.use_coco_eval:
        from pycocotools.coco import COCO
        coco = COCO(args.coco_val_path)

        # 获取所有类别
        category_dict = coco.loadCats(coco.getCatIds())
        cat_list = [item['name'] for item in category_dict]
    else:
        cat_list = args.val_label_list
    caption = " . ".join(cat_list) + ' .'
    print("Input text prompt:", caption)

    # Always use the STUDENT model (model_without_ddp wrapped in model) for
    # evaluation during training.
    #
    # Why NOT teacher_model:
    #   teacher_model is a frozen deepcopy taken BEFORE training starts.
    #   It has pretrained CountGD weights for the backbone/transformer, but
    #   the new modules (OcclusionGate, EfficientFRM, MoEDecoder) are at their
    #   RANDOM initialisation forever — they never improve because they're frozen.
    #   Using teacher_model for eval would give permanently bad counts (or the
    #   "900-count" failure) throughout all 30 epochs with no signal of progress.
    #
    # The teacher_model is still useful for computing distillation targets
    # (teacher backbone features, decoder logits) during the training forward
    # pass — that's its intended role.
    eval_model = model
    eval_model.eval()

    abs_errs = []
    for samples, targets in metric_logger.log_every(data_loader, 10, header, logger=logger):
        samples = samples.to(device)

        occlusion_masks = None
        if 'occlusion_mask' in targets[0]:
            occlusion_masks_nt = utils.nested_tensor_from_tensor_list(
                [t['occlusion_mask'] for t in targets]
            )
            occlusion_masks = occlusion_masks_nt.tensors.to(device)

        targets = [{k: to_device(v, device)
                    for k, v in t.items()} for t in targets]
        exemplars = [t["exemplars"].to(device) for t in targets]
        labels = [t["labels"].to(device) for t in targets]
        # exemplars = [torch.tensor([]).to(device) for t in targets]

        bs = samples.tensors.shape[0]
        input_captions = [cat_list[target['labels'][0]] +
                          " ." for target in targets]
        print("input_captions: " + str(input_captions))
        with torch.cuda.amp.autocast(enabled=args.amp):

            outputs, _ = eval_model(samples, exemplars, [torch.tensor([0]).to(
                device) for t in targets], captions=input_captions, occlusion_mask=occlusion_masks)

        tokenized_captions = outputs["token"]
        abs_errs += get_count_errs(samples, exemplars, outputs, args.box_threshold,
                                   args.text_threshold, targets, tokenized_captions, input_captions)
        orig_target_sizes = torch.stack(
            [t["orig_size"] for t in targets], dim=0)

        results = postprocessors['bbox'](outputs, orig_target_sizes)
        # [scores: [100], labels: [100], boxes: [100, 4]] x B
        if 'segm' in postprocessors.keys():
            target_sizes = torch.stack([t["size"] for t in targets], dim=0)
            results = postprocessors['segm'](
                results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target,
               output in zip(targets, results)}

        if coco_evaluator is not None:
            coco_evaluator.update(res)

        if panoptic_evaluator is not None:
            res_pano = postprocessors["panoptic"](
                outputs, target_sizes, orig_target_sizes)
            for i, target in enumerate(targets):
                image_id = target["image_id"].item()
                file_name = f"{image_id:012d}.png"
                res_pano[i]["image_id"] = image_id
                res_pano[i]["file_name"] = file_name

            panoptic_evaluator.update(res_pano)

        if args.save_results:

            for i, (tgt, res) in enumerate(zip(targets, results)):
                """
                pred vars:
                    K: number of bbox pred
                    score: Tensor(K),
                    label: list(len: K),
                    bbox: Tensor(K, 4)
                    idx: list(len: K)
                tgt: dict.

                """
                # compare gt and res (after postprocess)
                gt_bbox = tgt['boxes']
                gt_label = tgt['labels']
                gt_info = torch.cat((gt_bbox, gt_label.unsqueeze(-1)), 1)

                _res_bbox = res['boxes']
                _res_prob = res['scores']
                _res_label = res['labels']
                res_info = torch.cat(
                    (_res_bbox, _res_prob.unsqueeze(-1), _res_label.unsqueeze(-1)), 1)

                if 'gt_info' not in output_state_dict:
                    output_state_dict['gt_info'] = []
                output_state_dict['gt_info'].append(gt_info.cpu())

                if 'res_info' not in output_state_dict:
                    output_state_dict['res_info'] = []
                output_state_dict['res_info'].append(res_info.cpu())

            # # for debug only
            # import random
            # if random.random() > 0.7:
            #     print("Now let's break")
            #     break

        _cnt += 1
        if args.debug:
            if _cnt % 15 == 0:
                print("BREAK!"*5)
                break
    count_mae = sum(abs_errs) / len(abs_errs)
    count_rmse = (np.array(abs_errs) ** 2).mean() ** (1/2)
    print("# of Images Tested: " + str(len(abs_errs)))
    print("MAE: " + str(count_mae) + ", RMSE: " + str(count_rmse))
    if args.save_results:
        import os.path as osp

        # output_state_dict['gt_info'] = torch.cat(output_state_dict['gt_info'])
        # output_state_dict['res_info'] = torch.cat(output_state_dict['res_info'])
        savepath = osp.join(
            args.output_dir, 'results-{}.pkl'.format(utils.get_rank()))
        print("Saving res to {}".format(savepath))
        torch.save(output_state_dict, savepath)

    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()

    panoptic_res = None
    if panoptic_evaluator is not None:
        panoptic_res = panoptic_evaluator.summarize()
    stats = {k: meter.global_avg for k,
             meter in metric_logger.meters.items() if meter.count > 0}
    if coco_evaluator is not None:
        if 'bbox' in postprocessors.keys():
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in postprocessors.keys():
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()
    if panoptic_res is not None:
        stats['PQ_all'] = panoptic_res["All"]
        stats['PQ_th'] = panoptic_res["Things"]
        stats['PQ_st'] = panoptic_res["Stuff"]

    return count_mae, stats, coco_evaluator
