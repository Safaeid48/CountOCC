"""
Improved Occlusion Strategy for CountOCC V2 Training

Features:
- Guarantees certain percentage of objects are occluded
- Supports multiple occlusion patches (1-3)
- Object-aware placement
- Configurable occlusion probability
- Size constraints based on ground truth objects
"""

import random
import math
import torch
from util.box_ops import box_cxcywh_to_xyxy


class ImprovedRandomOcclusion:
    """
    Improved occlusion strategy with multiple patches and guaranteed object coverage.
    
    Args:
        min_patches: Minimum number of occlusion patches (default: 1)
        max_patches: Maximum number of occlusion patches (default: 3)
        prob: Probability of applying occlusion (default: 0.7)
        min_obj_coverage: Minimum % of objects to occlude (default: 0.20)
        max_obj_coverage: Maximum % of objects to occlude (default: 0.45)
        min_patch_size: Minimum patch dimension (default: 64)
        max_patch_size: Maximum patch dimension (default: 256)
        max_attempts: Max attempts to find valid patch placement (default: 50)
        allow_no_occlusion: If True, some samples will have no occlusion (default: True)
        no_occlusion_prob: Probability of no occlusion when prob is met (default: 0.15)
    """
    
    def __init__(
        self,
        min_patches=1,
        max_patches=3,
        prob=0.7,
        min_obj_coverage=0.20,
        max_obj_coverage=0.45,
        min_patch_size=64,
        max_patch_size=256,
        max_attempts=50,
        allow_no_occlusion=True,
        no_occlusion_prob=0.15,
    ):
        self.min_patches = min_patches
        self.max_patches = max_patches
        self.prob = prob
        self.min_obj_coverage = min_obj_coverage
        self.max_obj_coverage = max_obj_coverage
        self.min_patch_size = min_patch_size
        self.max_patch_size = max_patch_size
        self.max_attempts = max_attempts
        self.allow_no_occlusion = allow_no_occlusion
        self.no_occlusion_prob = no_occlusion_prob
    
    def __call__(self, img, target):
        """
        Apply occlusion to image based on ground truth objects.
        
        Args:
            img: Tensor [C, H, W]
            target: dict with 'boxes' and 'size'
        
        Returns:
            img, target with 'occlusion_mask' added
        """
        img_h, img_w = img.shape[1:]
        device = img.device
        
        # Decide whether to apply occlusion
        if random.random() > self.prob:
            target['occlusion_mask'] = torch.zeros((img_h, img_w), dtype=torch.bool, device=device)
            return img, target
        
        # Optionally allow some samples to have no occlusion (for robustness)
        if self.allow_no_occlusion and random.random() < self.no_occlusion_prob:
            target['occlusion_mask'] = torch.zeros((img_h, img_w), dtype=torch.bool, device=device)
            return img, target
        
        # Get ground truth boxes in pixel coordinates
        orig_h, orig_w = target['size'].tolist()
        scale_fct = torch.tensor([orig_w, orig_h, orig_w, orig_h], 
                                dtype=torch.float32, device=target['boxes'].device)
        gt_boxes_unnorm = box_cxcywh_to_xyxy(target['boxes'] * scale_fct)
        num_objects = len(gt_boxes_unnorm)
        
        # If no objects, create random patches
        if num_objects == 0:
            mask = self._create_random_patches(img_h, img_w, device)
            target['occlusion_mask'] = mask
            return img, target
        
        # Calculate how many objects should be occluded
        min_occluded = max(1, int(self.min_obj_coverage * num_objects))
        max_occluded = min(num_objects, int(self.max_obj_coverage * num_objects))
        target_occluded_count = random.randint(min_occluded, max_occluded)
        
        # Determine number of patches (more patches for more objects)
        num_patches = random.randint(self.min_patches, self.max_patches)
        if num_objects <= 2:
            num_patches = min(num_patches, 1)  # Single patch for few objects
        
        # Create mask
        mask = torch.zeros((img_h, img_w), dtype=torch.bool, device=device)
        
        # Try to place patches to cover target number of objects
        occluded_objects = set()
        
        for patch_idx in range(num_patches):
            # Try to find a good patch location
            best_mask = None
            best_coverage = len(occluded_objects)
            
            for attempt in range(self.max_attempts):
                # Choose a target object to center the patch on
                if len(occluded_objects) < target_occluded_count:
                    # Prefer objects not yet occluded
                    remaining = [i for i in range(num_objects) if i not in occluded_objects]
                    target_obj_idx = random.choice(remaining) if remaining else random.randint(0, num_objects - 1)
                else:
                    target_obj_idx = random.randint(0, num_objects - 1)
                
                target_box = gt_boxes_unnorm[target_obj_idx]
                
                # Determine patch size (based on object size)
                obj_w = (target_box[2] - target_box[0]).item()
                obj_h = (target_box[3] - target_box[1]).item()
                
                # Patch should be larger than object but not too large
                # Ensure min <= max to avoid ValueError in random.randint
                min_width = max(self.min_patch_size, int(obj_w * 0.8))
                max_width = min(self.max_patch_size, int(obj_w * 1.5), img_w)
                patch_w = random.randint(min_width, max(min_width, max_width))
                min_height = max(self.min_patch_size, int(obj_h * 0.8))
                max_height = min(self.max_patch_size, int(obj_h * 1.5), img_h)
                patch_h = random.randint(min_height, max(min_height, max_height))
                
                # Center patch on object with some randomness
                center_x = (target_box[0] + target_box[2]) / 2 * (img_w / orig_w)
                center_y = (target_box[1] + target_box[3]) / 2 * (img_h / orig_h)
                
                # Add offset for variety
                offset_x = random.randint(-patch_w // 4, patch_w // 4)
                offset_y = random.randint(-patch_h // 4, patch_h // 4)
                
                x1 = int(center_x - patch_w / 2 + offset_x)
                y1 = int(center_y - patch_h / 2 + offset_y)
                
                # Clamp to image bounds
                x1 = max(0, min(x1, img_w - patch_w))
                y1 = max(0, min(y1, img_h - patch_h))
                
                # Create candidate patch
                candidate = torch.zeros((img_h, img_w), dtype=torch.bool, device=device)
                candidate[y1:y1 + patch_h, x1:x1 + patch_w] = True
                
                # Combine with existing mask
                combined = mask | candidate
                
                # Check how many objects are occluded
                centers = (gt_boxes_unnorm[:, :2] + gt_boxes_unnorm[:, 2:]) / 2
                centers_scaled_x = (centers[:, 0] * (img_w / orig_w)).long().clamp(0, img_w - 1)
                centers_scaled_y = (centers[:, 1] * (img_h / orig_h)).long().clamp(0, img_h - 1)
                
                occluded = combined[centers_scaled_y, centers_scaled_x]
                coverage = occluded.sum().item()
                
                # Prefer better coverage
                if coverage >= target_occluded_count and len(occluded_objects) < target_occluded_count:
                    best_mask = combined
                    occluded_objects = set(torch.where(occluded)[0].tolist())
                    break
                elif coverage > best_coverage:
                    best_mask = combined
                    best_coverage = coverage
            
            if best_mask is not None:
                mask = best_mask
                # Update occluded objects
                centers = (gt_boxes_unnorm[:, :2] + gt_boxes_unnorm[:, 2:]) / 2
                centers_scaled_x = (centers[:, 0] * (img_w / orig_w)).long().clamp(0, img_w - 1)
                centers_scaled_y = (centers[:, 1] * (img_h / orig_h)).long().clamp(0, img_h - 1)
                occluded = mask[centers_scaled_y, centers_scaled_x]
                occluded_objects = set(torch.where(occluded)[0].tolist())
        
        # If we didn't cover enough objects, add more patches
        attempts = 0
        while len(occluded_objects) < min_occluded and attempts < 20:
            # Add a random patch near an uncovered object
            remaining = [i for i in range(num_objects) if i not in occluded_objects]
            if not remaining:
                break
            
            target_obj_idx = random.choice(remaining)
            target_box = gt_boxes_unnorm[target_obj_idx]
            
            patch_size = random.randint(self.min_patch_size, min(self.max_patch_size, img_w // 3, img_h // 3))
            
            center_x = (target_box[0] + target_box[2]) / 2 * (img_w / orig_w)
            center_y = (target_box[1] + target_box[3]) / 2 * (img_h / orig_h)
            
            x1 = int(max(0, min(center_x - patch_size / 2, img_w - patch_size)))
            y1 = int(max(0, min(center_y - patch_size / 2, img_h - patch_size)))
            
            mask[y1:y1 + patch_size, x1:x1 + patch_size] = True
            
            # Update coverage
            centers = (gt_boxes_unnorm[:, :2] + gt_boxes_unnorm[:, 2:]) / 2
            centers_scaled_x = (centers[:, 0] * (img_w / orig_w)).long().clamp(0, img_w - 1)
            centers_scaled_y = (centers[:, 1] * (img_h / orig_h)).long().clamp(0, img_h - 1)
            occluded = mask[centers_scaled_y, centers_scaled_x]
            occluded_objects = set(torch.where(occluded)[0].tolist())
            
            attempts += 1
        
        target['occlusion_mask'] = mask
        return img, target
    
    def _create_random_patches(self, img_h, img_w, device):
        """Create random patches when no objects are present."""
        mask = torch.zeros((img_h, img_w), dtype=torch.bool, device=device)
        num_patches = random.randint(self.min_patches, self.max_patches)
        
        for _ in range(num_patches):
            min_h = self.min_patch_size
            max_h = min(self.max_patch_size, img_h)
            patch_h = random.randint(min_h, max(min_h, max_h))
            
            min_w = self.min_patch_size
            max_w = min(self.max_patch_size, img_w)
            patch_w = random.randint(min_w, max(min_w, max_w))
            
            x1 = random.randint(0, max(0, img_w - patch_w))
            y1 = random.randint(0, max(0, img_h - patch_h))
            
            mask[y1:y1 + patch_h, x1:x1 + patch_w] = True
        
        return mask


class AdaptiveMultiPatchOcclusion:
    """
    Adaptive occlusion that adjusts number of patches based on object count.
    
    This is more aggressive for scenes with many objects and more conservative
    for scenes with few objects.
    """
    
    def __init__(
        self,
        prob=0.7,
        base_coverage=0.30,  # Base % of objects to occlude
        min_patch_size=64,
        max_patch_size=256,
        allow_no_occlusion=True,
        no_occlusion_prob=0.15,
    ):
        self.prob = prob
        self.base_coverage = base_coverage
        self.min_patch_size = min_patch_size
        self.max_patch_size = max_patch_size
        self.allow_no_occlusion = allow_no_occlusion
        self.no_occlusion_prob = no_occlusion_prob
    
    def __call__(self, img, target):
        img_h, img_w = img.shape[1:]
        device = img.device
        
        # Decide whether to apply occlusion
        if random.random() > self.prob:
            target['occlusion_mask'] = torch.zeros((img_h, img_w), dtype=torch.bool, device=device)
            return img, target
        
        # Optionally allow no occlusion
        if self.allow_no_occlusion and random.random() < self.no_occlusion_prob:
            target['occlusion_mask'] = torch.zeros((img_h, img_w), dtype=torch.bool, device=device)
            return img, target
        
        # Get objects
        orig_h, orig_w = target['size'].tolist()
        scale_fct = torch.tensor([orig_w, orig_h, orig_w, orig_h], 
                                dtype=torch.float32, device=target['boxes'].device)
        gt_boxes_unnorm = box_cxcywh_to_xyxy(target['boxes'] * scale_fct)
        num_objects = len(gt_boxes_unnorm)
        
        if num_objects == 0:
            # Random patches
            mask = torch.zeros((img_h, img_w), dtype=torch.bool, device=device)
            num_patches = random.randint(1, 2)
            for _ in range(num_patches):
                min_ph = self.min_patch_size
                max_ph = min(self.max_patch_size, img_h)
                ph = random.randint(min_ph, max(min_ph, max_ph))
                
                min_pw = self.min_patch_size
                max_pw = min(self.max_patch_size, img_w)
                pw = random.randint(min_pw, max(min_pw, max_pw))
                
                x1 = random.randint(0, max(0, img_w - pw))
                y1 = random.randint(0, max(0, img_h - ph))
                mask[y1:y1 + ph, x1:x1 + pw] = True
            target['occlusion_mask'] = mask
            return img, target
        
        # Adaptive strategy based on object count
        if num_objects <= 3:
            # Few objects: 1 patch, cover 1-2 objects
            num_patches = 1
            target_coverage = random.randint(1, min(2, num_objects))
        elif num_objects <= 10:
            # Medium: 1-2 patches, cover 20-40%
            num_patches = random.randint(1, 2)
            target_coverage = max(2, int(num_objects * random.uniform(0.20, 0.40)))
        else:
            # Many objects: 2-3 patches, cover 25-45%
            num_patches = random.randint(2, 3)
            target_coverage = max(3, int(num_objects * random.uniform(0.25, 0.45)))
        
        # Create patches using ImprovedRandomOcclusion logic
        improver = ImprovedRandomOcclusion(
            min_patches=num_patches,
            max_patches=num_patches,
            prob=1.0,  # Already decided to occlude
            min_obj_coverage=target_coverage / num_objects,
            max_obj_coverage=target_coverage / num_objects,
            min_patch_size=self.min_patch_size,
            max_patch_size=self.max_patch_size,
            allow_no_occlusion=False,
        )
        
        return improver(img, target)


# ── Utility function for integration ─────────────────────────────────────

def get_occlusion_transform(strategy='adaptive', **kwargs):
    """
    Factory function to create occlusion transform.
    
    Args:
        strategy: 'improved' or 'adaptive'
        **kwargs: Additional arguments passed to the occlusion class
    
    Returns:
        Occlusion transform instance
    """
    if strategy == 'improved':
        return ImprovedRandomOcclusion(**kwargs)
    elif strategy == 'adaptive':
        return AdaptiveMultiPatchOcclusion(**kwargs)
    else:
        raise ValueError(f"Unknown strategy: {strategy}. Choose 'improved' or 'adaptive'")
