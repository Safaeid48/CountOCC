import json
import torch
import torch.nn as nn


def match_name_keywords(n: str, name_keywords: list):
    out = False
    for b in name_keywords:
        if b in n:
            out = True
            break
    return out


def get_param_dict(args, model_without_ddp: nn.Module):
    try:
        param_dict_type = args.param_dict_type
    except:
        param_dict_type = 'default'
    assert param_dict_type in ['default', 'ddetr_in_mmdet', 'large_wd']

    # Higher LR for the newly introduced transport and gate modules.
    frm_gate_lr_mult = getattr(
        args,
        'meanflow_gate_lr_mult',
        getattr(args, 'frm_gate_lr_mult', 5.0),
    )
    
    frm_gate_keywords = ['meanflow_dit', 'occlusion_gate', 'gate_mlp', 'feat_proj', 'pos_proj']
    
    # by default
    # import pdb;pdb.set_trace()
    if param_dict_type == 'default':
        # FIX (v3): Split FRM/Gate params for higher LR
        frm_gate_params = []
        other_params = []
        backbone_params = []
        
        for n, p in model_without_ddp.named_parameters():
            if not p.requires_grad:
                continue
            if "backbone" in n:
                backbone_params.append(p)
            elif any(kw in n for kw in frm_gate_keywords):
                frm_gate_params.append(p)
            else:
                other_params.append(p)
        
        param_dicts = [
            {"params": other_params},
            {"params": backbone_params, "lr": args.lr_backbone},
        ]
        if frm_gate_params:
            param_dicts.append({
                "params": frm_gate_params,
                "lr": args.lr * frm_gate_lr_mult,  # 5x higher LR for FRM/Gate
            })
        return param_dicts

    if param_dict_type == 'ddetr_in_mmdet':
        # FIX (v3): Split into FRM/Gate vs other params
        frm_gate_params = []
        other_params = []
        
        for n, p in model_without_ddp.named_parameters():
            if not p.requires_grad:
                continue
            if match_name_keywords(n, args.lr_backbone_names):
                continue  # handled separately
            if match_name_keywords(n, args.lr_linear_proj_names):
                continue  # handled separately
            if any(kw in n for kw in frm_gate_keywords):
                frm_gate_params.append(p)
            else:
                other_params.append(p)
        
        param_dicts = [
            {"params": other_params, "lr": args.lr},
            {
                "params": [p for n, p in model_without_ddp.named_parameters() 
                        if match_name_keywords(n, args.lr_backbone_names) and p.requires_grad],
                "lr": args.lr_backbone,
            },
            {
                "params": [p for n, p in model_without_ddp.named_parameters() 
                        if match_name_keywords(n, args.lr_linear_proj_names) and p.requires_grad],
                "lr": args.lr_linear_proj_mult,
            }
        ]
        if frm_gate_params:
            param_dicts.append({
                "params": frm_gate_params,
                "lr": args.lr * frm_gate_lr_mult,  # 5x higher LR for FRM/Gate
            })
        return param_dicts

    if param_dict_type == 'large_wd':
        # FIX (v3): Add FRM/Gate group with higher LR
        frm_gate_params = []
        other_params_no_norm = []
        other_params_norm = []
        backbone_params = []
        
        for n, p in model_without_ddp.named_parameters():
            if not p.requires_grad:
                continue
            if match_name_keywords(n, ['backbone']):
                backbone_params.append((n, p))
            elif any(kw in n for kw in frm_gate_keywords):
                frm_gate_params.append(p)
            elif match_name_keywords(n, ['norm', 'bias']):
                other_params_norm.append(p)
            else:
                other_params_no_norm.append(p)
        
        param_dicts = [
            {"params": other_params_no_norm},
            {
                "params": [p for n, p in backbone_params 
                        if match_name_keywords(n, ['norm', 'bias'])],
                "lr": args.lr_backbone,
                "weight_decay": 0.0,
            },
            {
                "params": [p for n, p in backbone_params 
                        if not match_name_keywords(n, ['norm', 'bias'])],
                "lr": args.lr_backbone,
                "weight_decay": args.weight_decay,
            },
            {
                "params": other_params_norm,
                "lr": args.lr,
                "weight_decay": 0.0,
            }
        ]
        if frm_gate_params:
            param_dicts.append({
                "params": frm_gate_params,
                "lr": args.lr * frm_gate_lr_mult,  # 5x higher LR for FRM/Gate
                "weight_decay": 0.0,
            })

    return param_dicts
