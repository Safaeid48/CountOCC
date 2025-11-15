# Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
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
    """Dynamically adjust loss weights based on training phase"""
    if epoch < getattr(args, 'selfeq_start_epoch', 5) and getattr(args, "use_viseq", False):
        # Warmup: Only reconstruction
        return {
            'recon': 1.0,
            'selfeq': 0.0
        }
    
    else:
        # Mature: Both active
        if getattr(args, "use_viseq", False):
            return {
                'recon': 1.0,
                'selfeq': 1.0
            }
        else:
            return {
                'recon': 1.0,
                'selfeq': 0.0
            }


def compute_selfeq_loss_v2(
    attn_orig,
    attn_para,
    k_threshold=0.8,
    temperature=1.5,
    alpha=0.5,
    loss_type='balanced',  # 'conservative', 'balanced', 'aggressive', 'hybrid'
    use_kl=False,
):
    """
    Improved SelfEQ loss with multiple variant options
    """
    B = attn_orig.shape[0]

    # ============================================================
    # SIMILARITY LOSS
    # ============================================================
    if loss_type == 'conservative':
        # Original paper: Plain MSE
        loss_sim = F.mse_loss(attn_orig, attn_para)

    elif loss_type == 'balanced':
        # Recommended: Normalized MSE
        attn_orig_flat = attn_orig.view(B, -1)
        attn_para_flat = attn_para.view(B, -1)
        attn_orig_norm = F.normalize(attn_orig_flat, p=2, dim=1)
        attn_para_norm = F.normalize(attn_para_flat, p=2, dim=1)
        loss_sim = F.mse_loss(attn_orig_norm, attn_para_norm)

    elif loss_type == 'aggressive':
        # Pattern-focused: Cosine similarity
        attn_orig_flat = attn_orig.view(B, -1)
        attn_para_flat = attn_para.view(B, -1)
        cos_sim = F.cosine_similarity(attn_orig_flat, attn_para_flat, dim=1)
        loss_sim = (1 - cos_sim).mean()

    elif loss_type == 'hybrid':
        # Combination
        loss_sim_mse = F.mse_loss(attn_orig, attn_para)
        attn_orig_flat = attn_orig.view(B, -1)
        attn_para_flat = attn_para.view(B, -1)
        cos_sim = F.cosine_similarity(attn_orig_flat, attn_para_flat, dim=1)
        loss_sim_cos = (1 - cos_sim).mean()
        loss_sim = alpha * loss_sim_mse + (1-alpha) * loss_sim_cos
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    # ============================================================
    # CONSISTENCY LOSS
    # ============================================================
    M = ((attn_orig.detach() + attn_para.detach()) >= k_threshold).float()

    if not use_kl:
        # Original paper: Mean + Variance penalty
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
        # Symmetric KL divergence in RoI
        R_orig = attn_orig * M
        R_para = attn_para * M

        # Component 1: Mean + Variance (direct control)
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

        # Component 2: Symmetric KL (distributional)
        R_orig_flat = (R_orig.view(B, -1) + 1e-8) / temperature
        R_para_flat = (R_para.view(B, -1) + 1e-8) / temperature

        p = F.softmax(R_orig_flat, dim=1)
        q = F.softmax(R_para_flat, dim=1)
        log_p = F.log_softmax(R_orig_flat, dim=1)
        log_q = F.log_softmax(R_para_flat, dim=1)

        kl_pq = F.kl_div(log_q, p, reduction='batchmean')
        kl_qp = F.kl_div(log_p, q, reduction='batchmean')
        loss_cst_kl = 0.5 * (kl_pq + kl_qp)

        # Combine
        loss_cst = alpha * loss_cst_direct + (1-alpha) * loss_cst_kl

    return {
        'loss_sim': loss_sim,
        'loss_cst': loss_cst,
        # 'loss_cst' : loss_cst_direct,
        # 'loss_kl' : loss_cst_kl,
        'attn_orig': attn_orig.detach(),
        'attn_para': attn_para.detach()
    }








def compute_multilevel_reconstruction_loss(
    student_features,      # List of [B, C_l, h_l, w_l] from student
    teacher_features,      # List of [B, C_l, h_l, w_l] from teacher
    occlusion_masks,       # List of [B, 1, h_l, w_l] per level
    lambda_per_level=None  # Optional: weight each level differently
):
    """
    Compute reconstruction loss across all pyramid levels.
    """
    num_levels = len(student_features)

    if lambda_per_level is None:
        # Default: weight lower levels more (higher resolution = more detail)
        lambda_per_level = [1.0, 0.5, 0.25, 0.125][:num_levels]

    total_l2 = 0.0
    total_cos = 0.0
    total_charb = 0.0
    total_weight = 0.0

    for lvl, (student_l, teacher_l, mask_l, weight) in enumerate(
        zip(student_features, teacher_features,
            occlusion_masks, lambda_per_level)
    ):
        # Skip if no valid features or occlusion at this level
        if student_l is None or teacher_l is None or mask_l is None:
            continue
        if not mask_l.any():
            continue

        B, C, h, w = student_l.shape

        # Ensure teacher features match student size
        if teacher_l.shape[-2:] != (h, w):
            teacher_l = F.interpolate(
                teacher_l, size=(h, w), mode='bilinear', align_corners=False
            )

        # Ensure mask matches feature size
        if mask_l.shape[-2:] != (h, w):
            mask_l = F.interpolate(
                mask_l.float(), size=(h, w), mode='nearest'
            )
        else:
            mask_l = mask_l.float()

        # Normalize mask (per-sample weights)
        mask_sum = mask_l.sum(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)
        w_norm = mask_l / mask_sum  # [B, 1, H, W]

        # L2 loss
        diff_sq = (student_l - teacher_l).pow(2)  # [B, C, H, W]
        diff_sq_cmean = diff_sq.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        loss_l2_level = (diff_sq_cmean * w_norm).sum(dim=(1, 2, 3)).mean()

        # Cosine similarity loss
        cos_bhw = F.cosine_similarity(
            student_l, teacher_l, dim=1, eps=1e-6
        )  # [B, H, W]
        loss_cos_level = ((1.0 - cos_bhw).unsqueeze(1) *
                          w_norm).sum(dim=(1, 2, 3)).mean()

        # Charbonnier loss
        eps = 1e-3
        delta = student_l - teacher_l
        charb_per = torch.sqrt(delta.pow(2) + eps * eps)  # [B, C, H, W]
        charb_cmean = charb_per.mean(dim=1, keepdim=True)  # [B, 1, H, W]
        loss_charb_level = (charb_cmean * w_norm).sum(dim=(1, 2, 3)).mean()

        # Accumulate weighted losses
        total_l2 += weight * loss_l2_level
        total_cos += weight * loss_cos_level
        total_charb += weight * loss_charb_level
        total_weight += weight

    # Normalize by total weight
    if total_weight > 0:
        total_l2 /= total_weight
        total_cos /= total_weight
        total_charb /= total_weight
    else:
        # No valid levels - return zeros
        total_l2 = student_features[0].new_zeros(())
        total_cos = student_features[0].new_zeros(())
        total_charb = student_features[0].new_zeros(())

    return total_l2, total_cos, total_charb






# changes-start
"""

Applying the occlusion mask on the image to get occluded patches

"""


def apply_zero_patch(samples, occlusion_masks):
    """
    samples: NestedTensor with .tensors [B,3,H,W]
    occlusion_masks: torch.Tensor [B,H,W] or [B,1,H,W] boolean
    Returns a NEW NestedTensor with zeroed pixels under mask.
    """
    imgs = samples.tensors.clone()                        # [B,3,H,W]
    if occlusion_masks is None:
        return samples
    m = occlusion_masks
    if m.dim() == 3:
        m = m.unsqueeze(1)                               # [B,1,H,W]
    m = m.to(dtype=torch.bool)
    # zero the occluded area
    imgs[m.expand_as(imgs)] = 0.0
    return type(samples)(imgs, samples.mask)

# changes-end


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

    if getattr(args, 'use_inpainting', False):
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

    # selfeq freqeuncy control
    # Apply SelfEQ every N iterations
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
        print("Shot Num: " + str(shot_num))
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

        # Check for paraphrases
        # use_selfeq = getattr(args, 'use_selfeq', False)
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
        if getattr(args, 'use_inpainting', False) and 'occlusion_mask' in targets[0]:
            # --- FIX: Use nested_tensor_from_tensor_list to handle different mask sizes ---
            # This will pad the masks to the same size, just like the input images.
            occlusion_masks_list = [t['occlusion_mask'] for t in targets]
            occlusion_masks_nt = nested_tensor_from_tensor_list(
                occlusion_masks_list
            )
            occlusion_masks = occlusion_masks_nt.tensors.to(device)

        teacher_samples = samples

        student_samples = apply_zero_patch(samples, occlusion_masks)
        # teacher_samples = samples

        targets = [{k: v.to(device) for k, v in t.items()
                    if torch.is_tensor(v)} for t in targets]
        with torch.cuda.amp.autocast(enabled=args.amp):
            outputs, attn_occ = model(student_samples, exemplars, labels_uncropped, compute_attention=True,
                                      captions=captions, occlusion_mask=occlusion_masks, cam_stopgrad=False)

            if use_selfeq and paraphrases is not None:
                outputs_para, attn_para = model(student_samples, exemplars, labels_uncropped, compute_attention=True,
                                                captions=paraphrases, occlusion_mask=occlusion_masks, cam_stopgrad=False)
                # outputs_vis, attn_vis = model(teacher_samples, exemplars, labels_uncropped, compute_attention=True ,captions=captions, occlusion_mask=occlusion_masks)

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


                    

            assert attn_occ.requires_grad, "Student CAM is detached — SelfEQ won't train!"
            if use_selfeq:
                assert attn_para.requires_grad
            # teacher CAM must be detached
            if use_viseq:
                assert not attn_vis.requires_grad
            
            

            

            # Teacher: extract backbone features at all levels (no gradients)
            with torch.no_grad():
                teacher_feats_nt, _ = teacher_model.backbone(teacher_samples)
                teacher_feats_pyr = [nt.decompose()[0]
                                     for nt in teacher_feats_nt]

            loss_dict = criterion(outputs, targets, cap_list, captions)

            weight_dict = criterion.weight_dict



            # changes-start
            """
            Loss Calculation for feature reconstruction

            """

            adaptive_weights = get_adaptive_weights(epoch, args)
            # Add reconstruction loss if using inpainting
            if getattr(args, 'use_inpainting', False):
                if 'recon_feats_pyr' in outputs and 'occ_masks_pyr' in outputs:
                    student_feats = outputs['recon_feats_pyr']
                    occ_masks = outputs['occ_masks_pyr']

                    # Compute multi-level reconstruction loss
                    loss_l2, loss_cos, loss_charb = compute_multilevel_reconstruction_loss(
                        student_features=student_feats,
                        teacher_features=teacher_feats_pyr,
                        occlusion_masks=occ_masks,
                        # Weight first level most
                        lambda_per_level=[1.0, 0.75, 0.5, 0.25]
                    )
                    

                    if args.use_recon_l2:
                        loss_dict['loss_recon_l2'] = loss_l2
                        weight_dict['loss_recon_l2'] = args.lamda_recon_l2 * \
                            adaptive_weights['recon']

                    if args.use_recon_cos:
                        loss_dict['loss_recon_cos'] = loss_cos
                        weight_dict['loss_recon_cos'] = args.lamda_recon_cos * \
                            adaptive_weights['recon']
                    
                    if args.use_recon_charb:
                        loss_dict['loss_recon_charb'] = loss_charb
                        weight_dict['loss_recon_charb'] = args.lamda_recon_charb * \
                            adaptive_weights['recon']
                    
                    


            # ============================================================
            # SELFEQ LOSS (if using self-consistency with paraphrases)
            # ============================================================
            if use_selfeq and paraphrases is not None:
                # Compute SelfEQ loss (attention computed on reconstructed features)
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

                # Add SelfEQ losses paraphrases
                loss_dict['loss_selfeq_sim'] = selfeq_results['loss_sim']
                loss_dict['loss_selfeq_cst'] = selfeq_results['loss_cst']
                # loss_dict['loss_selfeq_kl'] = selfeq_results['loss_kl']

                # Add weights
                weight_dict['loss_selfeq_sim'] = getattr(
                    args, 'lambda_selfeq_sim', 1.0) * adaptive_weights['selfeq']
                weight_dict['loss_selfeq_cst'] = getattr(
                    args, 'lambda_selfeq_cst', 1.0) * adaptive_weights['selfeq']
                

            if use_viseq:
                # compute loss for occlusion vs original image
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

                # add selfeq losses vision
                loss_dict['loss_selfeq_sim_vision'] = selfeq_vision['loss_sim']
                loss_dict['loss_selfeq_cst_vision'] = selfeq_vision['loss_cst']

                weight_dict['loss_selfeq_sim_vision'] = getattr(
                    args, 'lambda_selfeq_sim', 1.0) * adaptive_weights['selfeq']
                weight_dict['loss_selfeq_cst_vision'] = getattr(
                    args, 'lambda_selfeq_cst', 1.0) * adaptive_weights['selfeq']

            # changes-end

            losses = sum(loss_dict[k] * weight_dict[k]
                         for k in loss_dict.keys() if k in weight_dict)
        # reduce losses over all GPUs for logging purposes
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

        # changes-start

        """
        Teacher model 
        """
        # EMA update for teacher
        if teacher_model is not None:
            with torch.no_grad():
                ema = getattr(args, "ema_momentum", 0.996)
                for p_t, p_s in zip(teacher_model.parameters(), model.parameters()):
                    p_t.data.mul_(ema).add_(p_s.data, alpha=1.0 - ema)
                # buffers (e.g., running stats) – copy directly (cheap)
                for b_t, b_s in zip(teacher_model.buffers(), model.buffers()):
                    b_t.copy_(b_s)

        # changes-end

        metric_logger.update(
            loss=loss_value, **loss_dict_reduced_scaled, **loss_dict_reduced_unscaled)
        if 'class_error' in loss_dict_reduced:
            metric_logger.update(class_error=loss_dict_reduced['class_error'])
        metric_logger.update(lr=optimizer.param_groups[0]["lr"])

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
def evaluate(model, model_without_ddp, criterion, postprocessors, data_loader, base_ds, device, output_dir, wo_class_error=False, args=None, logger=None):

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

            outputs = model(samples, exemplars, [torch.tensor([0]).to(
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
