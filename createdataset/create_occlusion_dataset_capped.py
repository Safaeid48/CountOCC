import json
import random
import argparse
from pathlib import Path
import os
from PIL import Image, ImageDraw
from tqdm import tqdm
import math

def sample_random_occlusion_box(image_info, annotations,
                                pct_range=(0.25, 0.35),
                                max_side=256,
                                max_tries=2000,
                                min_side=32,
                                fallback=True):
    """
    Randomly sample an axis-aligned occlusion patch whose width/height ≤ max_side
    that occludes between 25–35% of object centers (default). If no exact
    match found within max_tries, return the closest-by-count candidate (and
    smaller area when tied) if fallback=True, else return None.

    Returns [x1, y1, x2, y2] in pixel coords, inclusive.
    """
    w = int(image_info['width'])
    h = int(image_info['height'])
    if w <= 1 or h <= 1 or not annotations:
        return None

    # Collect bbox centers (clamped to image)
    centers = []
    for ann in annotations:
        x, y, bw, bh = ann['bbox']
        cx = int(min(max(x + bw * 0.5, 0), w - 1))
        cy = int(min(max(y + bh * 0.5, 0), h - 1))
        centers.append((cx, cy))
    n = len(centers)
    if n == 0:
        return None

    low = max(1, math.ceil(pct_range[0] * n))
    high = max(low, math.floor(pct_range[1] * n))  # ensure high ≥ low

    # Caps per image
    cap_w = min(max_side, w)
    cap_h = min(max_side, h)
    min_w = min(min_side, cap_w)
    min_h = min(min_side, cap_h)

    best = None
    best_err = float('inf')
    best_area = float('inf')

    for _ in range(max_tries):
        # Sample aspect ratio ~ log-uniform in [0.5, 2.0] for variety
        ar = math.exp(random.uniform(math.log(0.5), math.log(2.0)))

        # Sample size while respecting caps
        # Draw a base side, then derive the other by aspect ratio
        base = random.randint(min_w, max(min_w, min(cap_w, cap_h)))
        # w_patch = int(np.clip(base * ar, 1, cap_w))
        # h_patch = int(np.clip(base / ar, 1, cap_h))
        w_patch = int(max(1, min(cap_w, base * ar)))
        h_patch = int(max(1, min(cap_h, base / ar)))

        # Occasionally sample independently to escape bias (1/3 of the time)
        if random.random() < 1/3:
            w_patch = random.randint(min_w, cap_w)
            h_patch = random.randint(min_h, cap_h)

        if w_patch < 1 or h_patch < 1:
            continue
        if w_patch > w or h_patch > h:
            continue

        # Sample top-left uniformly so the box fits
        x1 = random.randint(0, w - w_patch)
        y1 = random.randint(0, h - h_patch)
        x2 = x1 + w_patch - 1
        y2 = y1 + h_patch - 1

        # Count centers inside (inclusive)
        cnt = 0
        for cx, cy in centers:
            if x1 <= cx <= x2 and y1 <= cy <= y2:
                cnt += 1

        if low <= cnt <= high:
            return [x1, y1, x2, y2]
        
        

        # Track best candidate (closest to band; break ties by smaller area)
        err = 0 if (low <= cnt <= high) else min(abs(cnt - low), abs(cnt - high))
        area = w_patch * h_patch
        if (err < best_err) or (err == best_err and area < best_area):
            best_err = err
            best_area = area
            best = [x1, y1, x2, y2]
    
    if not fallback:
        print(best_err)
        print(best_area)

    return best if (fallback and best is not None) else None




def main(args):
    print(f"Loading original annotations from: {args.input_anno}")
    with open(args.input_anno, 'r') as f:
        coco_data = json.load(f)

    output_img_dir = Path(args.output_img_dir)
    output_img_dir.mkdir(parents=True, exist_ok=True)
    print(f"Masked images will be saved to: {output_img_dir}")

    # Create maps for easy lookup
    image_map = {img['id']: img for img in coco_data['images']}
    anno_map = {}
    for ann in coco_data['annotations']:
        img_id = ann['image_id']
        if img_id not in anno_map:
            anno_map[img_id] = []
        anno_map[img_id].append(ann)

    occlusion_map = {}
    print("Finding optimal occlusion for each image...")
    for image_id, image_info in tqdm(image_map.items()):
        annotations = anno_map.get(image_id, [])
        occlusion_box = sample_random_occlusion_box(
            image_info, annotations,
            pct_range=(0.25, 0.35),
            max_side=256,
            max_tries=10000,
            min_side=64,
            fallback=True
        )
        # if occlusion_box:
        #     occlusion_map[image_id] = occlusion_box
        if occlusion_box is None:
            print("Couldn't find occlusion")
            continue  # or keep previous logic as a fallback
        occlusion_map[image_id] = occlusion_box

    # Add occlusion info to annotations
    new_annotations = []
    for ann in coco_data['annotations']:
        if ann['image_id'] in occlusion_map:
            ann['occlusion_box'] = occlusion_map[ann['image_id']]
        new_annotations.append(ann)
        
    new_coco_data = {
        'images': coco_data['images'],
        'annotations': new_annotations,
        'categories': coco_data.get('categories', [])
    }
    
    output_anno_path = Path(args.output_anno)
    output_anno_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving new occluded annotations to: {output_anno_path}")
    with open(output_anno_path, 'w') as f:
        json.dump(new_coco_data, f, indent=4)

    print("\nProcessing images to apply occlusion masks...")
    for img_info in tqdm(coco_data['images']):
        image_id = img_info['id']
        original_img_path = os.path.join(args.input_img_dir, img_info['file_name'])
        masked_img_path = os.path.join(output_img_dir, img_info['file_name'])

        if not os.path.exists(original_img_path):
            continue

        with Image.open(original_img_path).convert("RGB") as img:
            if image_id in occlusion_map:
                draw = ImageDraw.Draw(img)
                draw.rectangle(occlusion_map[image_id], fill=(0, 0, 0))
            img.save(masked_img_path)

    print("\nDone.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create an occluded version of a COCO-style dataset with intelligent masking.")
    parser.add_argument('--input_anno', type=str, required=True, help='Path to the original COCO annotation file.')
    parser.add_argument('--output_anno', type=str, required=True, help='Path to save the new occluded annotation file.')
    parser.add_argument('--input_img_dir', type=str, required=True, help='Path to the directory with original images.')
    parser.add_argument('--output_img_dir', type=str, required=True, help='Path to save the new directory of masked images.')
    # parser.add_argument('--initial_patch_size', type=int, default=64, help='Initial size for the occlusion patch search.')
    
    args = parser.parse_args()
    main(args)
