import os
import json
import math
import random
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import scipy.ndimage as ndimage

# Project imports
from util.slconfig import SLConfig, DictAction
import datasets_inference.transforms as T


def get_args_parser():
    """
    Parses command-line arguments for CARPK testing with a local COCO-like JSON
    that includes one 'occlusion_box' per image.
    """
    parser = argparse.ArgumentParser("Testing on CARPK using local images + local JSON", add_help=False)

    # --- Model / Config ---
    parser.add_argument("--config", default="./config/cfg_fsc147_vit_b_test.py",
                        help="Path to the model config (.py) file")
    parser.add_argument("--pretrain_model_path", required=True,
                        help="Path to the pre-trained checkpoint (.pth)")

    # --- Data ---
    parser.add_argument("--images_path", required=True,
                        help="Path to the folder containing CARPK images (e.g., JPEGImages)")
    parser.add_argument("--annotations_json", default="./carpk_occ.json",
                        help="Path to local CARPK COCO-like annotations with occlusion_box")

    # --- Eval / Viz ---
    parser.add_argument("--confidence_thresh", type=float, default=0.23,
                        help="Confidence threshold for filtering predictions")
    parser.add_argument("--output_dir", default="./data/CARPK_OCC_best",
                        help="Directory to save visualization images and results")
    parser.add_argument("--use_exemplars", action="store_true",
                        help="Use random ground-truth boxes as exemplars for testing")
    parser.add_argument("--save_all", action="store_true",
                        help="Save visualization for every image (otherwise only if GT == Pred)")

    # --- Runtime ---
    parser.add_argument("--device", default="cuda",
                        help="Device to use for inference (e.g. 'cuda' or 'cpu')")
    parser.add_argument("--options", nargs="+", action=DictAction,
                        help="Override specific config settings (key=val)")
    
    parser.add_argument('--use_inpainting', action='store_true',
                        help="Enable the feature inpainting module for occlusion handling.")

    return parser


def _xywh_to_xyxy(box):
    """Convert [x, y, w, h] -> [x1, y1, x2, y2]."""
    x, y, w, h = box
    return [x, y, x + w, y + h]


def get_annotations_from_json(json_path):
    """
    Load annotations from a local COCO-like JSON that includes a single
    'occlusion_box' (as [x1,y1,x2,y2]) per image.

    Returns:
        annotations: dict mapping filename -> {
            "count": int,
            "visible_count": int,
            "occluded_count": int,
            "boxes": List[[x1,y1,x2,y2], ...],
            "visible_boxes": List,
            "occluded_boxes": List,
            "occlusion_box": [x1,y1,x2,y2]
        }
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Annotations JSON not found: {json_path}")

    with open(json_path, "r") as f:
        data = json.load(f)

    images = {img["id"]: img["file_name"] for img in data.get("images", [])}

    annotations = {
        fname: {
            "count": 0, "visible_count": 0, "occluded_count": 0,
            "boxes": [], "visible_boxes": [], "occluded_boxes": []
        }
        for fname in images.values()
    }

    for ann in data.get("annotations", []):
        img_id = ann["image_id"]
        fname = images.get(img_id)
        if fname is None:
            continue

        occ_box = ann["occlusion_box"]
        if not (isinstance(occ_box, (list, tuple)) and len(occ_box) == 4):
            raise ValueError(f"Bad occlusion_box for image '{fname}': {occ_box}")
        occ_box = [float(v) for v in occ_box]

        if "occlusion_box" not in annotations[fname]:
            annotations[fname]["occlusion_box"] = occ_box
        else:
            if tuple(annotations[fname]["occlusion_box"]) != tuple(occ_box):
                raise ValueError(
                    f"Inconsistent occlusion_box for image '{fname}': "
                    f"{annotations[fname]['occlusion_box']} vs {occ_box}"
                )

        bbox_xywh = ann["bbox"]
        xyxy = _xywh_to_xyxy(bbox_xywh)
        annotations[fname]["boxes"].append(xyxy)

        # center-in-occlusion test
        x, y, w, h = bbox_xywh
        cx = x + w / 2.0
        cy = y + h / 2.0
        ox1, oy1, ox2, oy2 = occ_box
        is_occ = (ox1 <= cx <= ox2) and (oy1 <= cy <= oy2)

        if is_occ:
            annotations[fname]["occluded_boxes"].append(xyxy)
        else:
            annotations[fname]["visible_boxes"].append(xyxy)

        annotations[fname]["count"] = len(annotations[fname]["boxes"])
        annotations[fname]["visible_count"] = len(annotations[fname]["visible_boxes"])
        annotations[fname]["occluded_count"] = len(annotations[fname]["occluded_boxes"])

    print(f"Loaded annotations for {len(annotations)} images from {json_path}")
    return annotations


def build_model_and_transforms(args):
    """
    Build the model and define image transforms to match training/eval.
    """
    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    data_transform = T.Compose([
        T.RandomResize([800], max_size=1333),
        normalize
    ])

    cfg = SLConfig.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)

    # Default text encoder unless overridden upstream
    cfg.merge_from_dict({"text_encoder_type": "checkpoints/bert-base-uncased"})

    # Push cfg entries onto args for builder compatibility
    for k, v in cfg._cfg_dict.to_dict().items():
        if not hasattr(args, k):
            setattr(args, k, v)

    if not hasattr(args, "modelname"):
        raise AttributeError("Config must define 'modelname' (e.g., args.modelname). Check your config file.")

    device = torch.device(args.device)

    # Reproducibility
    seed = 42
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    # Build model from registry (Registry, not a plain dict)
    from models.registry import MODULE_BUILD_FUNCS
    build_func = None
    if hasattr(MODULE_BUILD_FUNCS, "get"):
        build_func = MODULE_BUILD_FUNCS.get(args.modelname)
    if build_func is None:
        # Try dict-like access if available
        try:
            build_func = MODULE_BUILD_FUNCS[args.modelname]  # may work if Registry implements __getitem__
        except Exception:
            pass
    if build_func is None:
        available = []
        for attr in ("module_dict", "keys", "_module_dict"):
            if hasattr(MODULE_BUILD_FUNCS, attr):
                obj = getattr(MODULE_BUILD_FUNCS, attr)
                if isinstance(obj, dict):
                    available = list(obj.keys())
                    break
                if callable(obj):
                    try:
                        available = list(obj())
                    except Exception:
                        pass
        raise KeyError(f"Model '{args.modelname}' not found in MODULE_BUILD_FUNCS registry. "
                       f"Available: {available}")

    model, _, _ = build_func(args)
    model.to(device)

    # Load checkpoint
    print(f"Loading pre-trained model from: {args.pretrain_model_path}")
    ckpt = torch.load(args.pretrain_model_path, map_location="cpu", weights_only=False)
    if "model" in ckpt:
        ckpt = ckpt["model"]
    missing, unexpected = model.load_state_dict(ckpt, strict=False)
    if missing:
        print(f"[load_state_dict] Missing keys: {len(missing)} (showing up to 10): {missing[:10]}")
    if unexpected:
        print(f"[load_state_dict] Unexpected keys: {len(unexpected)} (showing up to 10): {unexpected[:10]}")
    model.eval()

    return model, data_transform


def visualize_and_save(input_image_pil, boxes, save_path):
    """
    Heat-like density from predicted box centers; no boxes or scores.
    """
    (w, h) = input_image_pil.size
    det_map = np.zeros((h, w), dtype=np.float32)
    if boxes is not None and boxes.shape[0] > 0:
        # boxes are normalized [cx, cy, w, h]
        points_x = (w * boxes[:, 0]).detach().cpu().numpy().astype(int)
        points_y = (h * boxes[:, 1]).detach().cpu().numpy().astype(int)
        points_x = np.clip(points_x, 0, w - 1)
        points_y = np.clip(points_y, 0, h - 1)
        det_map[points_y, points_x] = 1.0
        det_map = ndimage.gaussian_filter(det_map, sigma=(5, 5), order=0)

    plt.figure(figsize=(10, 10))
    plt.imshow(input_image_pil)
    if det_map.any():
        plt.imshow(det_map, cmap='jet', interpolation='none', alpha=0.5)
    plt.axis('off')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()


def build_occlusion_mask(occ_box_xyxy, orig_w, orig_h, out_w, out_h, device):
    """
    Build a boolean occlusion mask at the transformed (model-input) size.
    True inside the occlusion box; False elsewhere.
    """
    sx = out_w / float(orig_w)
    sy = out_h / float(orig_h)

    x1, y1, x2, y2 = occ_box_xyxy
    x1s = int(math.floor(x1 * sx))
    y1s = int(math.floor(y1 * sy))
    x2s = int(math.ceil(x2 * sx))
    y2s = int(math.ceil(y2 * sy))

    x1s = max(0, min(out_w, x1s))
    y1s = max(0, min(out_h, y1s))
    x2s = max(0, min(out_w, x2s))
    y2s = max(0, min(out_h, y2s))

    if x2s < x1s: x1s, x2s = x2s, x1s
    if y2s < y1s: y1s, y2s = y2s, y1s

    mask = torch.zeros((out_h, out_w), dtype=torch.bool, device=device)
    if x1s < x2s and y1s < y2s:
        mask[y1s:y2s, x1s:x2s] = True
    return mask


def main(args):
    # 1) Load annotations
    annotations = get_annotations_from_json(args.annotations_json)

    # 2) Build model & transforms
    model, transform = build_model_and_transforms(args)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device)
    
    # Accumulators
    abs_errs_total, abs_errs_visible, abs_errs_occluded = [], [], []
    results_log = []

    # 3) Evaluate images
    for f_name, data in tqdm(annotations.items(), desc="Evaluating Local CARPK Images"):
        img_path = os.path.join(args.images_path, f_name)
        if not os.path.exists(img_path):
            print(f"Warning: Image '{f_name}' not found in '{args.images_path}'. Skipping.")
            continue

        input_image_pil = Image.open(img_path).convert("RGB")
        W_orig, H_orig = input_image_pil.size

        gt_total_count   = data["count"]
        gt_visible_count = data["visible_count"]
        gt_occluded_count= data["occluded_count"]
        gt_boxes         = data["boxes"]
        occ_box          = data["occlusion_box"]

        # Exemplars (optional)
        exemplars = []
        if args.use_exemplars and len(gt_boxes) > 0:
            if len(gt_boxes) > 1:
                idx1 = random.randint(0, len(gt_boxes) - 1)
                idx2 = random.randint(0, len(gt_boxes) - 1)
                exemplars.extend([gt_boxes[idx1], gt_boxes[idx2]])
            else:
                exemplars.extend([gt_boxes[0], gt_boxes[0]])

        # Apply transforms
        input_image, target = transform(input_image_pil, target={"exemplars": torch.tensor(exemplars)})
        input_image = input_image.to(device)
        input_exemplars = target["exemplars"].to(device)

        # Occlusion mask in transformed resolution
        Ht, Wt = input_image.shape[-2], input_image.shape[-1]
        occ_mask = build_occlusion_mask(occ_box, W_orig, H_orig, Wt, Ht, device)
        occ_mask_with_batch = occ_mask.unsqueeze(0).unsqueeze(0)

        with torch.no_grad():
            model_input_mask = occ_mask_with_batch.float() if args.use_inpainting else None
            out = model(
                input_image.unsqueeze(0),
                [input_exemplars],
                [torch.tensor([0]).to(device)],
                captions=["car ."],
                occlusion_mask=model_input_mask,
            )

        logits = out["pred_logits"][0].sigmoid()
        boxes  = out["pred_boxes"][0]  # normalized [cx,cy,w,h]

        # Filter predictions by confidence
        conf = logits.max(dim=-1).values
        keep = conf > args.confidence_thresh
        boxes = boxes[keep, :]
        pred_total_count = int(boxes.shape[0])

        # Visible vs Occluded prediction counts (using transformed mask)
        pred_visible_count = 0
        pred_occluded_count = 0
        if pred_total_count > 0:
            px = (boxes[:, 0] * Wt).long().clamp(0, Wt - 1)
            py = (boxes[:, 1] * Ht).long().clamp(0, Ht - 1)
            is_pred_occluded = occ_mask[py, px]  # boolean
            pred_occluded_count = int(is_pred_occluded.sum().item())
            pred_visible_count = pred_total_count - pred_occluded_count

        # Errors
        abs_errs_total.append(abs(pred_total_count - gt_total_count))
        abs_errs_visible.append(abs(pred_visible_count - gt_visible_count))
        abs_errs_occluded.append(abs(pred_occluded_count - gt_occluded_count))

        # CSV log
        results_log.append(
            f"{f_name},{gt_total_count},{gt_visible_count},{gt_occluded_count},"
            f"{pred_total_count},{pred_visible_count},{pred_occluded_count}"
        )

        # Save visualization (heatmap dots only)
        stem = Path(f_name).stem
        if args.save_all:
            save_path = os.path.join(args.output_dir, f"{stem}_detection.png")
            visualize_and_save(input_image_pil, boxes, save_path)
        else:
            if pred_total_count == gt_total_count:
                save_path = os.path.join(args.output_dir, f"{stem}_detection_perfect.png")
                visualize_and_save(input_image_pil, boxes, save_path)

    # 4) Aggregate metrics
    if len(abs_errs_total) == 0:
        print("\nNo images were processed. Check 'images_path' and filename consistency.")
        return

    # Write CSV summary
    results_file_path = os.path.join(args.output_dir, "prediction_results.txt")
    with open(results_file_path, "w") as f:
        f.write("filename,gt_total,gt_visible,gt_occluded,pred_total,pred_visible,pred_occluded\n")
        for line in results_log:
            f.write(line + "\n")
    print(f"\nPrediction details saved to: {results_file_path}")

    # Print MAE/RMSE
    abs_errs_total = np.array(abs_errs_total)
    abs_errs_visible = np.array(abs_errs_visible)
    abs_errs_occluded = np.array(abs_errs_occluded)
    
    mae_total = float(np.mean(abs_errs_total))
    rmse_total = float(math.sqrt(np.mean(abs_errs_total ** 2)))
    
    mae_visible = float(np.mean(abs_errs_visible))
    rmse_visible = float(math.sqrt(np.mean(abs_errs_visible ** 2)))

    mae_occluded = float(np.mean(abs_errs_occluded))
    rmse_occluded = float(math.sqrt(np.mean(abs_errs_occluded ** 2)))

    print("\n" + "-" * 30)
    print(f"Final Results for {os.path.basename(args.images_path.rstrip('/'))}:")
    print(f"{len(abs_errs_total)} images tested.")
    print("-" * 30)
    print(f"Total Counts:")
    print(f"  MAE:  {mae_total:.2f}")
    print(f"  RMSE: {rmse_total:.2f}")
    print(f"Visible Counts:")
    print(f"  MAE:  {mae_visible:.2f}")
    print(f"  RMSE: {rmse_visible:.2f}")
    print(f"Occluded Counts:")
    print(f"  MAE:  {mae_occluded:.2f}")
    print(f"  RMSE: {rmse_occluded:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("CARPK testing script (local JSON)", parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)
