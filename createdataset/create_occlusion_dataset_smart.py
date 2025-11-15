import json
import random
import argparse
from pathlib import Path
import os
from PIL import Image, ImageDraw
from tqdm import tqdm

def check_occlusion_criteria(occlusion_box, annotations, total_objects):
    """
    Checks if a given occlusion box occludes between 30% and 35% of total objects.
    """
    if total_objects == 0:
        return False

    occluded_count = 0
    x1, y1, x2, y2 = occlusion_box

    for ann in annotations:
        # Using the center of the bounding box to determine occlusion
        bbox = ann['bbox']
        box_x, box_y, box_w, box_h = bbox
        center_x = box_x + box_w / 2
        center_y = box_y + box_h / 2

        if x1 <= center_x < x2 and y1 <= center_y < y2:
            occluded_count += 1
    
    occlusion_ratio = occluded_count / total_objects
    return 0.25 <= occlusion_ratio <= 0.35

def find_occlusion_with_criteria(image_info, annotations, initial_patch_size=64, max_tries=100):
    """
    Iteratively finds an occlusion box that meets the 20-50% criteria.
    Adjusts patch size dynamically.
    """
    random.seed(image_info['id']) # For deterministic starting point
    
    h = image_info['height']
    w = image_info['width']
    total_objects = len(annotations)
    
    if total_objects < 2: # Cannot satisfy criteria if there are 0 or 1 objects
        return None

    current_patch_size = initial_patch_size
    
    for _ in range(max_tries): # Overall limit to prevent infinite loops
        low_occlusion_tries = 0
        
        for _ in range(10): # Try 10 times with the current patch size
            # Generate random patch dimensions
            patch_h = random.randint(current_patch_size // 2, current_patch_size)
            patch_w = random.randint(current_patch_size // 2, current_patch_size)
            
            patch_h = min(h-1, patch_h)
            patch_w = min(w-1, patch_w)

            if patch_h <= 0 or patch_w <= 0: continue

            # Generate random top-left coordinates
            x1 = random.randint(0, w - patch_w)
            y1 = random.randint(0, h - patch_h)
            occlusion_box = [x1, y1, x1 + patch_w, y1 + patch_h]

            # Check criteria
            if check_occlusion_criteria(occlusion_box, annotations, total_objects):
                return occlusion_box # Success!

            # Check if occlusion is too low or too high
            occluded_count = sum(1 for ann in annotations if x1 <= (ann['bbox'][0] + ann['bbox'][2]/2) < (x1 + patch_w) and y1 <= (ann['bbox'][1] + ann['bbox'][3]/2) < (y1 + patch_h))
            
            if (occluded_count / total_objects) > 0.35:
                # If we occlude too much, immediately reduce patch size and restart inner loop
                current_patch_size = max(32, int(current_patch_size * 0.8))
                break 
            
            if (occluded_count / total_objects) < 0.25:
                low_occlusion_tries += 1
        
        # If after 10 tries we are still occluding too little, increase patch size
        if low_occlusion_tries >= 10:
            current_patch_size = min(min(h, w), int(current_patch_size * 1.25))

    # Return None if no suitable patch is found after all tries
    print(f"Warning: Could not find a suitable occlusion for image {image_info['id']}")
    return None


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
        occlusion_box = find_occlusion_with_criteria(image_info, annotations, args.initial_patch_size)
        if occlusion_box:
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
    parser.add_argument('--initial_patch_size', type=int, default=64, help='Initial size for the occlusion patch search.')
    
    args = parser.parse_args()
    main(args)
