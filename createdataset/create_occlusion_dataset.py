import json
import random
import argparse
from pathlib import Path
import os
from PIL import Image, ImageDraw
from tqdm import tqdm

def generate_deterministic_occlusion(image_info, max_patch_size=256, min_patch_dim_h=128,min_patch_dim_w=128):
    """
    Generates a deterministic rectangular occlusion mask based on the image ID.
    """
    # Use the image ID to seed the random generator for reproducibility
    random.seed(image_info['id'])
    
    h = image_info['height']
    w = image_info['width']
    
    # Generate random height and width for the patch
    if h<=min_patch_dim_h:
        min_patch_dim_h=min_patch_dim_h//2
    if w<=min_patch_dim_w:
        min_patch_dim_w=min_patch_dim_w//2

    # print(min_patch_dim_h,"\n")
    # print(min_patch_dim_w,"\n")
    # print(h,"\n")
    # print(w,"\n")
    # print(max_patch_size,'\n')
    # print(min(h,max_patch_size),'\n')

    patch_h = random.randint(min_patch_dim_h, min(h, max_patch_size))
    patch_w = random.randint(min_patch_dim_w, min(w, max_patch_size))

    # Generate top-left coordinates
    if h > patch_h and w > patch_w:
        x1 = random.randint(0, w - patch_w)
        y1 = random.randint(0, h - patch_h)
        # Return the coordinates of the occlusion rectangle [x1, y1, x2, y2]
        return [x1, y1, x1 + patch_w, y1 + patch_h]
    
    # Return None if the image is too small for a patch
    return None

def main(args):
    print(f"Loading original annotations from: {args.input_anno}")
    with open(args.input_anno, 'r') as f:
        coco_data = json.load(f)

    # --- NEW: Create the output directory for masked images ---
    output_img_dir = Path(args.output_img_dir)
    output_img_dir.mkdir(parents=True, exist_ok=True)
    print(f"Masked images will be saved to: {output_img_dir}")

    # --- MODIFIED: Create a map of occlusions for easier lookup ---
    occlusion_map = {}
    for img_info in coco_data['images']:
        occlusion_coords = generate_deterministic_occlusion(img_info, args.max_patch_size)
        if occlusion_coords:
            occlusion_map[img_info['id']] = occlusion_coords

    # Add occlusion info to annotations
    new_annotations = []
    for ann in coco_data['annotations']:
        if ann['image_id'] in occlusion_map:
            ann['occlusion_box'] = occlusion_map[ann['image_id']]
        new_annotations.append(ann)
        
    # Create the new dataset structure
    new_coco_data = {
        'images': coco_data['images'],
        'annotations': new_annotations,
        'categories': coco_data.get('categories', [])
    }
    
    # Save the new annotation file
    output_anno_path = Path(args.output_anno)
    output_anno_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"Saving new occluded annotations to: {output_anno_path}")
    with open(output_anno_path, 'w') as f:
        json.dump(new_coco_data, f, indent=4)

    # --- NEW: Loop through images, apply masks, and save them ---
    print("\nProcessing images to apply occlusion masks...")
    for img_info in tqdm(coco_data['images']):
        image_id = img_info['id']
        
        # Construct paths
        original_img_path = os.path.join(args.input_img_dir, img_info['file_name'])
        masked_img_path = os.path.join(output_img_dir, img_info['file_name'])

        if not os.path.exists(original_img_path):
            print(f"Warning: Image not found, skipping: {original_img_path}")
            continue

        # Load the image
        with Image.open(original_img_path).convert("RGB") as img:
            # If an occlusion was generated for this image, draw the black box
            if image_id in occlusion_map:
                draw = ImageDraw.Draw(img)
                occlusion_box = occlusion_map[image_id]
                # The fill color is black (0, 0, 0)
                draw.rectangle(occlusion_box, fill=(0, 0, 0))
            
            # Save the (potentially modified) image
            img.save(masked_img_path)

    print("\nDone. A new folder with masked images and a new annotation file have been created.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create an occluded version of a COCO-style dataset.")
    parser.add_argument('--input_anno', type=str, required=True, help='Path to the original COCO annotation file.')
    parser.add_argument('--output_anno', type=str, required=True, help='Path to save the new occluded annotation file.')
    parser.add_argument('--input_img_dir', type=str, required=True, help='Path to the directory with original images.')
    parser.add_argument('--output_img_dir', type=str, required=True, help='Path to save the new directory of masked images.')
    parser.add_argument('--max_patch_size', type=int, default=256, help='Maximum size for the height or width of the occlusion patch.')
    
    args = parser.parse_args()
    main(args)
