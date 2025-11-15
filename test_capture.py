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
    Parses command-line arguments for Capture testing with a local COCO-like JSON
    that includes one 'occlusion_box' per image.
    """
    parser = argparse.ArgumentParser("Testing on Capture using local images + local JSON", add_help=False)

    # --- Model / Config ---
    parser.add_argument("--config", default="./config/cfg_fsc147_vit_b_test.py",
                        help="Path to the model config (.py) file")
    parser.add_argument("--pretrain_model_path", required=True,
                        help="Path to the pre-trained checkpoint (.pth)")

    # --- Data ---
    # <<< MODIFIED: Updated default path for Capture dataset
    parser.add_argument("--images_path", default="/media/rmedu/F/SAFAEID/CountGDIdeas-COUNTGD-FIMEQ/data/Capture/real_dataset",
                        help="Path to the folder containing Capture images")
    # <<< MODIFIED: Changed default to be the local file you uploaded
    parser.add_argument("--annotations_json", default="./real_metadata_updated.json",
                        help="Path to local Capture COCO-like annotations with occlusion_box")

    # --- Eval / Viz ---
    parser.add_argument("--confidence_thresh", type=float, default=0.23,
                        help="Confidence threshold for filtering predictions")
    # <<< MODIFIED: Updated default path for Capture results
    parser.add_argument("--output_dir", default="./data/CAPTURE_OCC_best",
                        help="Directory to save visualization images and results")
    parser.add_argument("--use_exemplars", action="store_true",
                        help="Use random ground-truth boxes as exemplars for testing")
    parser.add_argument("--save_all", action="store_true",
                        help="Save visualization for every image (otherwise, only save if GT == Pred)")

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
    'occlusion_box' (as [x1,y1,x2,y2]) per image and a category_id.

    Returns:
        annotations: dict mapping filename -> {
            "count": int,
            "visible_count": int,
            "occluded_count": int,
            "boxes": List[[x1,y1,x2,y2], ...], # GT boxes
            "visible_boxes": List,
            "occluded_boxes": List,
            "occlusion_box": [x1,y1,x2,y2],   # single occlusion box per image
            "category_name": str             # <<< NEW: Category name for caption
        }
    """
    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Annotations JSON not found: {json_path}")

    with open(json_path, "r") as f:
        data = json.load(f)

    # Map image_id -> file_name
    images = {img["id"]: img["file_name"] for img in data.get("images", [])}
    
    # <<< NEW: Map category_id -> category_name
    categories = {cat["id"]: cat["name"] for cat in data.get("categories", [])}

    # Pre-initialize holders
    annotations = {
        fname: {
            "count": 0, "visible_count": 0, "occluded_count": 0,
            "boxes": [], "visible_boxes": [], "occluded_boxes": []
        }
        for fname in images.values()
    }

    # Iterate per-annotation; accumulate boxes and set occlusion_box/category exactly once per image
    for ann in data.get("annotations", []):
        img_id = ann["image_id"]
        fname = images.get(img_id)
        if fname is None:
            continue

        # --- Occlusion Box ---
        # occlusion_box must be present and consistent across all anns for this image
        occ_box = ann["occlusion_box"]
        if not (isinstance(occ_box, (list, tuple)) and len(occ_box) == 4):
            raise ValueError(f"Bad occlusion_box for image '{fname}': {occ_box}")
        occ_box = [float(v) for v in occ_box]  # normalize type

        if "occlusion_box" not in annotations[fname]:
            annotations[fname]["occlusion_box"] = occ_box
        else:
            # sanity check consistency
            if tuple(annotations[fname]["occlusion_box"]) != tuple(occ_box):
                raise ValueError(
                    f"Inconsistent occlusion_box for image '{fname}': "
                    f"{annotations[fname]['occlusion_box']} vs {occ_box}"
                )

        # --- Category Name ---
        # <<< NEW: Get and check category name consistency
        cat_id = ann["category_id"]
        cat_name = categories.get(cat_id, "object") # Default to "object" if not found
        
        if "category_name" not in annotations[fname]:
            annotations[fname]["category_name"] = cat_name
        else:
            # sanity check consistency
            if annotations[fname]["category_name"] != cat_name:
                 raise ValueError(
                    f"Inconsistent category_name for image '{fname}': "
                    f"{annotations[fname]['category_name']} vs {cat_name}"
                )

        # --- Bounding Box ---
        # Convert bbox to [x1,y1,x2,y2]
        bbox_xywh = ann["bbox"]
        xyxy = _xywh_to_xyxy(bbox_xywh)
        annotations[fname]["boxes"].append(xyxy)

        # --- Visible/Occluded Check ---
        # We check if the *center* of the box is inside the occlusion_box
        x, y, w, h = bbox_xywh
        center_x = x + w / 2
        center_y = y + h / 2
        
        occ_x1, occ_y1, occ_x2, occ_y2 = occ_box
        is_occluded = (center_x >= occ_x1 and center_x <= occ_x2 and
                       center_y >= occ_y1 and center_y <= occ_y2)
        
        if is_occluded:
            annotations[fname]["occluded_boxes"].append(xyxy)
        else:
            annotations[fname]["visible_boxes"].append(xyxy)

        # --- Update all counts ---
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
        # Try to list available keys/names for a helpful error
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
    Optional visualization: heat-like density from predicted box centers.
    """
    (w, h) = input_image_pil.size
    det_map = np.zeros((h, w))
    if boxes.shape[0] > 0:
        # Assumes boxes are normalized [cx, cy, w, h]
        points_x = (w * boxes[:, 0]).cpu().numpy().astype(int)
        points_y = (h * boxes[:, 1]).cpu().numpy().astype(int)
        points_x = np.clip(points_x, 0, w - 1)
        points_y = np.clip(points_y, 0, h - 1)
        det_map[points_y, points_x] = 1
        det_map = ndimage.gaussian_filter(det_map, sigma=(5, 5), order=0)

    plt.figure(figsize=(10, 10))
    plt.imshow(input_image_pil)
    if det_map.any():
        plt.imshow(det_map, 'jet', interpolation='none', alpha=0.5)
    plt.axis('off')
    plt.savefig(save_path, bbox_inches='tight', pad_inches=0)
    plt.close()

def build_occlusion_mask(occ_box_xyxy, orig_w, orig_h, out_w, out_h, device):
    """
    Build a boolean occlusion mask at the transformed (model-input) size.
    True inside the occlusion box; False elsewhere.

    Args:
        occ_box_xyxy: [x1, y1, x2, y2] in ORIGINAL image pixel coords
        orig_w, orig_h: original PIL image width/height
        out_w, out_h: transformed tensor width/height (CHW -> H=out_h, W=out_w)
        device: torch.device for the mask

    Returns:
        mask: torch.bool tensor of shape [out_h, out_w]
    """
    # scale factors (RandomResize keeps aspect ratio; still compute both robustly)
    sx = out_w / float(orig_w)
    sy = out_h / float(orig_h)

    x1, y1, x2, y2 = occ_box_xyxy
    x1s = int(math.floor(x1 * sx))
    y1s = int(math.floor(y1 * sy))
    x2s = int(math.ceil(x2 * sx))
    y2s = int(math.ceil(y2 * sy))

    # clamp to bounds
    x1s = max(0, min(out_w, x1s))
    y1s = max(0, min(out_h, y1s))
    x2s = max(0, min(out_w, x2s))
    y2s = max(0, min(out_h, y2s))

    # ensure proper ordering
    if x2s < x1s: x1s, x2s = x2s, x1s
    if y2s < y1s: y1s, y2s = y2s, y1s

    mask = torch.zeros((out_h, out_w), dtype=torch.bool, device=device)
    if x1s < x2s and y1s < y2s:
        mask[y1s:y2s, x1s:x2s] = True
    return mask

def main(args):
    # 1) Load annotations (gt boxes + single occlusion_box per image)
    annotations = get_annotations_from_json(args.annotations_json)

    # 2) Build model & transforms
    model, transform = build_model_and_transforms(args)
    os.makedirs(args.output_dir, exist_ok=True)

    device = torch.device(args.device)
    
    # Lists for all error types
    abs_errs_total = []
    abs_errs_visible = []
    abs_errs_occluded = []
    results_log = []  # List to store results

    # 3) Evaluate images
    for f_name, data in tqdm(annotations.items(), desc="Evaluating Local Capture Images"):
        img_path = os.path.join(args.images_path, f_name)
        if not os.path.exists(img_path):
            print(f"Warning: Image '{f_name}' not found in '{args.images_path}'. Skipping.")
            continue

        input_image_pil = Image.open(img_path).convert("RGB")
        W_orig, H_orig = input_image_pil.size # Get original dimensions

        # Get all GT counts
        gt_total_count = data["count"]
        gt_visible_count = data["visible_count"]
        gt_occluded_count = data["occluded_count"]
        gt_boxes = data["boxes"]
        occ_box = data["occlusion_box"]
        
        # <<< MODIFIED: Get category name for caption
        cat_name = data.get("category_name", "object") # Default to "object"
        caption = f"{cat_name} ." # Add the " ." suffix like in the original script

        # Optional exemplar logic (unchanged)
        exemplars = []
        if args.use_exemplars and len(gt_boxes) > 0:
            if len(gt_boxes) > 1:
                idx1 = random.randint(0, len(gt_boxes) - 1)
                idx2 = random.randint(0, len(gt_boxes) - 1)
                exemplars.append(gt_boxes[idx1])
                exemplars.append(gt_boxes[idx2])
            else:
                exemplars.append(gt_boxes[0])
                exemplars.append(gt_boxes[0])

        # Apply transforms
        input_image, target = transform(input_image_pil, target={"exemplars": torch.tensor(exemplars)})
        input_image = input_image.to(device)
        input_exemplars = target["exemplars"].to(device)
        
        # Build occlusion mask at the transformed resolution (H,W)
        Ht, Wt = input_image.shape[-2], input_image.shape[-1]
        occ_mask = build_occlusion_mask(occ_box, W_orig, H_orig, Wt, Ht, device)
        occ_mask_with_batch = occ_mask.unsqueeze(0).unsqueeze(0) # Add batch and channel dims


        with torch.no_grad():
            # The model expects the mask to be float if doing interpolation,
            # so we cast it here.
            model_input_mask = occ_mask_with_batch.float() if args.use_inpainting else None

            out = model(
                input_image.unsqueeze(0),
                [input_exemplars],
                [torch.tensor([0]).to(device)],
                # <<< MODIFIED: Use dynamic caption
                captions=[caption],
                occlusion_mask=model_input_mask,
            )

        logits = out["pred_logits"][0].sigmoid()
        boxes = out["pred_boxes"][0] # These are normalized [cx, cy, w, h]

        # Filter predictions by confidence
        conf = logits.max(dim=-1).values
        keep = conf > args.confidence_thresh
        boxes = boxes[keep, :]
        pred_total_count = boxes.shape[0]

        # Calculate predicted visible vs. occluded counts
        pred_visible_count = 0
        pred_occluded_count = 0
        if pred_total_count > 0:
            # Get box centers in *pixel coordinates* of the transformed image
            pred_centers_x_px = (boxes[:, 0] * Wt).long().clamp(0, Wt - 1)
            pred_centers_y_px = (boxes[:, 1] * Ht).long().clamp(0, Ht - 1)
            
            # Check which centers fall inside the boolean occlusion mask (shape Ht, Wt)
            # occ_mask has shape [Ht, Wt]
            is_pred_occluded = occ_mask[pred_centers_y_px, pred_centers_x_px] # Boolean tensor
            
            pred_occluded_count = is_pred_occluded.sum().item()
            pred_visible_count = pred_total_count - pred_occluded_count

        # Calculate all errors
        err_total = abs(pred_total_count - gt_total_count)
        err_visible = abs(pred_visible_count - gt_visible_count)
        err_occluded = abs(pred_occluded_count - gt_occluded_count)
        
        abs_errs_total.append(err_total)
        abs_errs_visible.append(err_visible)
        abs_errs_occluded.append(err_occluded)
        
        # Log all 6 counts
        results_log.append(
            f"{f_name},{gt_total_count},{gt_visible_count},{gt_occluded_count},"
            f"{pred_total_count},{pred_visible_count},{pred_occluded_count}"
        )

        # Conditional visualization saving
        if args.save_all:
            stem = Path(f_name).stem
            save_path = os.path.join(args.output_dir, f"{stem}_detection.png")
            visualize_and_save(input_image_pil, boxes, save_path)
        elif pred_total_count == gt_total_count: # Only save if predictions are perfect when not saving all
            stem = Path(f_name).stem
            save_path = os.path.join(args.output_dir, f"{stem}_detection_perfect.png")
            visualize_and_save(input_image_pil, boxes, save_path)


    # 4) Aggregate metrics
    if len(abs_errs_total) == 0:
        print("\nNo images were processed. Check 'images_path' and filename consistency.")
        return

    # Write the collected results to a text file
    results_file_path = os.path.join(args.output_dir, "prediction_results.txt")
    with open(results_file_path, "w") as f:
        # Updated header
        f.write("filename,gt_total,gt_visible,gt_occluded,pred_total,pred_visible,pred_occluded\n")  # Write header
        for line in results_log:
            f.write(line + "\n")
    print(f"\nPrediction details saved to: {results_file_path}")

    # Calculate and print all metrics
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
    print(f"  MAE:   {mae_total:.2f}")
    print(f"  RMSE: {rmse_total:.2f}")
    print(f"Visible Counts:")
    print(f"  MAE:   {mae_visible:.2f}")
    print(f"  RMSE: {rmse_visible:.2f}")
    print(f"Occluded Counts:")
    print(f"  MAE:   {mae_occluded:.2f}")
    print(f"  RMSE: {rmse_occluded:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser("Capture testing script (local JSON)", parents=[get_args_parser()])
    args = parser.parse_args()
    main(args)