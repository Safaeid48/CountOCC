from torchvision.datasets.vision import VisionDataset
import os.path
from typing import Callable, Optional
import json
from PIL import Image
import torch
import random
import os, sys
sys.path.append(os.path.dirname(sys.path[0]))

import datasets.transforms as T
from util.box_ops import box_cxcywh_to_xyxy
import math

# Import improved occlusion strategies
from datasets.occlusion_improved import ImprovedRandomOcclusion, AdaptiveMultiPatchOcclusion

class RandomOcclusion:
    """
    Artificially creates a random rectangular occlusion mask for training
    and fills the patch with one of several augmentation strategies.

    fill_mode choices
    -----------------
    'zeros'   – black rectangle (original behaviour, but risks shortcut)
    'noise'   – Gaussian noise fills the patch
    'shuffle' – pixels from a random non-overlapping region are copy-pasted
    'mixed'   – randomly picks one of the three modes each call (default)
    """
    def __init__(self, patch_size=32, prob=0.5, fill_mode='mixed'):
        self.max_patch_size = patch_size
        self.prob = prob
        self.min_patch_dim = 128
        assert fill_mode in ('zeros', 'noise', 'shuffle', 'mixed')
        self.fill_mode = fill_mode

    def _get_patch_coords(self, h, w):
        max_h = min(h, self.max_patch_size)
        max_w = min(w, self.max_patch_size)
        if max_h <= self.min_patch_dim or max_w <= self.min_patch_dim:
            return None
        ph = random.randint(self.min_patch_dim, max_h)
        pw = random.randint(self.min_patch_dim, max_w)
        if h <= ph or w <= pw:
            return None
        y1 = random.randint(0, h - ph)
        x1 = random.randint(0, w - pw)
        return y1, x1, ph, pw

    def __call__(self, img, target):
        if random.random() > self.prob:
            target['occlusion_mask'] = torch.zeros_like(img[0], dtype=torch.bool)
            return img, target

        C, h, w = img.shape
        mask = torch.zeros((h, w), dtype=torch.bool)

        coords = self._get_patch_coords(h, w)
        if coords is None:
            target['occlusion_mask'] = mask
            return img, target

        y1, x1, ph, pw = coords
        mask[y1:y1 + ph, x1:x1 + pw] = True

        mode = self.fill_mode
        if mode == 'mixed':
            mode = random.choice(['zeros', 'noise', 'shuffle'])

        img = img.clone()
        if mode == 'zeros':
            img[:, y1:y1 + ph, x1:x1 + pw] = 0.0

        elif mode == 'noise':
            patch = img[:, y1:y1 + ph, x1:x1 + pw]
            mu = patch.mean(dim=(1, 2), keepdim=True)
            sigma = patch.std(dim=(1, 2), keepdim=True).clamp(min=0.05)
            noise = torch.randn_like(patch) * sigma + mu
            img[:, y1:y1 + ph, x1:x1 + pw] = noise.clamp(img.min().item(), img.max().item())

        elif mode == 'shuffle':
            for _ in range(10):
                src = self._get_patch_coords(h, w)
                if src is None:
                    break
                sy1, sx1, sph, spw = src
                y_ol = (sy1 < y1 + ph) and (sy1 + sph > y1)
                x_ol = (sx1 < x1 + pw) and (sx1 + spw > x1)
                if not (y_ol and x_ol):
                    sp = img[:, sy1:sy1 + sph, sx1:sx1 + spw].unsqueeze(0)
                    dp = torch.nn.functional.interpolate(
                        sp, size=(ph, pw), mode='bilinear', align_corners=False
                    ).squeeze(0)
                    img[:, y1:y1 + ph, x1:x1 + pw] = dp
                    break
            else:
                img[:, y1:y1 + ph, x1:x1 + pw] = torch.randn(C, ph, pw, device=img.device) * 0.1

        target['occlusion_mask'] = mask
        return img, target

# object aware


class RandomOcclusionObjectAware:
    """
    Artificially creates a random rectangular occlusion that is constrained
    to occlude a specific percentage (25% to 40%) of the ground truth objects.
    This provides a more consistent training signal for amodal counting.
    """

    def __init__(self, patch_size=256, prob=0.5):
        self.max_patch_size = patch_size
        self.prob = prob
        self.min_patch_dim = 128
        self.min_occlusion_perc = 0.15  
        self.max_occlusion_perc = 0.50  
        self.max_attempts = 50  

    def __call__(self, img, target):
        img_h, img_w = img.shape[1:]

        
        # Un-normalize GT boxes to pixel coordinates
        orig_h, orig_w = target['size'].tolist()
        scale_fct = torch.tensor(
            [orig_w, orig_h, orig_w, orig_h], dtype=torch.float32, device=target['boxes'].device)
        gt_boxes_unnorm_xyxy = box_cxcywh_to_xyxy(target['boxes'] * scale_fct)

        num_total_objects = len(gt_boxes_unnorm_xyxy)

        

        # Decide whether to apply occlusion.
        apply_occlusion = (random.random() <= self.prob) and (
            num_total_objects > 0)

        

        mask = torch.zeros((img_h, img_w), dtype=torch.bool, device=img.device)

        if apply_occlusion:
            
            min_occluded = math.ceil(
                self.min_occlusion_perc * num_total_objects)
            max_occluded = math.floor(
                self.max_occlusion_perc * num_total_objects)

            
            if num_total_objects < 4:
                min_occluded = 1
                max_occluded = min(2, num_total_objects)

            
            found_valid = False
            for attempt in range(self.max_attempts):
                candidate_mask = torch.zeros(
                    (img_h, img_w), dtype=torch.bool, device=img.device)

                # Use object-aware placement to increase efficiency
                target_box = gt_boxes_unnorm_xyxy[random.randint(
                    0, num_total_objects - 1)]
                center_x = (
                    (target_box[0] + target_box[2]) / 2) * (img_w / orig_w)
                center_y = (
                    (target_box[1] + target_box[3]) / 2) * (img_h / orig_h)

                max_h, max_w = min(img_h, self.max_patch_size), min(
                    img_w, self.max_patch_size)
                if max_h <= self.min_patch_dim or max_w <= self.min_patch_dim:
                    continue  # Skip if image is too small for a valid patch

                patch_h = random.randint(self.min_patch_dim, max_h)
                patch_w = random.randint(self.min_patch_dim, max_w)

                x1 = int(center_x - patch_w / 2)
                y1 = int(center_y - patch_h / 2)
                x1 = max(0, min(x1, img_w - patch_w))
                y1 = max(0, min(y1, img_h - patch_h))

                candidate_mask[y1:y1 + patch_h, x1:x1 + patch_w] = True

                # Test the candidate mask
                centers = (
                    gt_boxes_unnorm_xyxy[:, :2] + gt_boxes_unnorm_xyxy[:, 2:]) / 2
                centers_scaled_x = (
                    centers[:, 0] * (img_w / orig_w)).long().clamp(0, img_w - 1)
                centers_scaled_y = (
                    centers[:, 1] * (img_h / orig_h)).long().clamp(0, img_h - 1)

                occluded_bool = candidate_mask[centers_scaled_y,
                                               centers_scaled_x]
                num_occluded_in_mask = occluded_bool.sum().item()

                # Check if the condition is met
                if min_occluded <= num_occluded_in_mask <= max_occluded:
                    mask = candidate_mask  
                    found_valid = True
                    break  # Success

            if not found_valid:
                max_h, max_w = min(img_h, self.max_patch_size), min(
                    img_w, self.max_patch_size)
                if max_h > self.min_patch_dim and max_w > self.min_patch_dim:
                    patch_h = random.randint(self.min_patch_dim, max_h)
                    patch_w = random.randint(self.min_patch_dim, max_w)
                    x1 = random.randint(0, max(1, img_w - patch_w))
                    y1 = random.randint(0, max(1, img_h - patch_h))
                    mask[y1:y1 + patch_h, x1:x1 + patch_w] = True

        
        target['occlusion_mask'] = mask

        

        return img, target

class ODVGDataset(VisionDataset):
    """
    Args:
        root (string): Root directory where images are downloaded to.
        anno (string): Path to json annotation file.
        label_map_anno (string):  Path to json label mapping file. Only for Object Detection
        transform (callable, optional): A function/transform that  takes in an PIL image
            and returns a transformed version. E.g, ``transforms.PILToTensor``
        target_transform (callable, optional): A function/transform that takes in the
            target and transforms it.
        transforms (callable, optional): A function/transform that takes input sample and its target as entry
            and returns a transformed version.
    """

    def __init__(
        self,
        root: str,
        anno: str,
        label_map_anno: str = None,
        paraphrase_map: dict = None,
        is_train: bool = False,
        max_labels: int = 80,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        transforms: Optional[Callable] = None,
    ) -> None:
        super().__init__(root, transforms, transform, target_transform)
        self.root = root
        self.dataset_mode = "OD" if label_map_anno else "VG"
        self.max_labels = max_labels
        if self.dataset_mode == "OD":
            self.load_label_map(label_map_anno)

        self.paraphrase_map= paraphrase_map or {}
        self.is_train =is_train
        self._load_metas(anno)
        self.get_dataset_info()

    def load_label_map(self, label_map_anno):
        with open(label_map_anno, 'r') as file:
            self.label_map = json.load(file)
        self.label_index = set(self.label_map.keys())

    def _load_metas(self, anno):
        with  open(anno, 'r')as f:
            self.metas = [json.loads(line) for line in f]

    def get_dataset_info(self):
        print(f"  == total images: {len(self)}")
        if self.dataset_mode == "OD":
            print(f"  == total labels: {len(self.label_map)}")

    def __getitem__(self, index: int):
        meta = self.metas[index]
        rel_path = meta["filename"]
        abs_path = os.path.join(self.root, rel_path)
        if not os.path.exists(abs_path):
            raise FileNotFoundError(f"{abs_path} not found.")
        image = Image.open(abs_path).convert('RGB')
        exemplars = torch.tensor(meta["exemplars"], dtype=torch.int64)
        
        w, h = image.size
        if self.dataset_mode == "OD":
            anno = meta["detection"]
            instances = [obj for obj in anno["instances"]]
            boxes = [obj["bbox"] for obj in instances]
            # generate vg_labels
            # pos bbox labels
            ori_classes = [str(obj["label"]) for obj in instances]
            pos_labels = set(ori_classes)
            # neg bbox labels 
            neg_labels = self.label_index.difference(pos_labels)
             
            vg_labels = list(pos_labels)
            num_to_add = min(len(neg_labels), self.max_labels-len(pos_labels))
            if num_to_add > 0:
                vg_labels.extend(random.sample(neg_labels, num_to_add))
            
            # shuffle
            for i in range(len(vg_labels)-1, 0, -1):
                j = random.randint(0, i)
                vg_labels[i], vg_labels[j] = vg_labels[j], vg_labels[i]

            caption_list = [self.label_map[lb] for lb in vg_labels]
            # from annotations' category_id
            cap_id_list = list(dict.fromkeys(int(lb) for lb in vg_labels))

            cap_list_para = None


            if self.is_train and getattr(self, "paraphrase_map", None):
                words = []
                for _id in cap_id_list:
                    key = str(int(_id))
                    pool = self.paraphrase_map.get(key, [])
                    if not pool:
                        pool = [self.label_map.get(str(_id), 'object')]
                    words.append(random.choice(pool))
                # cap_list_para = words  # list of strings
                cap_list_para = ' . '.join(words) + ' .'

            caption_dict = {item:index for index, item in enumerate(caption_list)}

            caption = ' . '.join(caption_list) + ' .'
            classes = [caption_dict[self.label_map[str(obj["label"])]] for obj in instances]
            boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            classes = torch.tensor(classes, dtype=torch.int64)
        elif self.dataset_mode == "VG":
            anno = meta["grounding"]
            instances = [obj for obj in anno["regions"]]
            boxes = [obj["bbox"] for obj in instances]
            caption_list = [obj["phrase"] for obj in instances]
            c = list(zip(boxes, caption_list))
            random.shuffle(c)
            boxes[:], caption_list[:] = zip(*c)
            uni_caption_list  = list(set(caption_list))
            label_map = {}
            for idx in range(len(uni_caption_list)):
                label_map[uni_caption_list[idx]] = idx
            classes = [label_map[cap] for cap in caption_list]
            caption = ' . '.join(uni_caption_list) + ' .'
            boxes = torch.as_tensor(boxes, dtype=torch.float32).reshape(-1, 4)
            classes = torch.tensor(classes, dtype=torch.int64)
            caption_list = uni_caption_list
        target = {}
        target["size"] = torch.as_tensor([int(h), int(w)])
        target["cap_list"] = caption_list
        target["caption"] = caption
        target["boxes"] = boxes
        target["labels"] = classes
        target["exemplars"] = exemplars
        target["labels_uncropped"] = torch.clone(classes)

        if self.is_train:
            target['cap_id_list'] = cap_id_list
            if cap_list_para is not None:
                target['caption_para'] = cap_list_para

        if len(target['labels']) > 0:
            assert target['labels'][0] == target['labels_uncropped'][0]
        # size, cap_list, caption, bboxes, labels


        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target
    

    def __len__(self) -> int:
        return len(self.metas)


def make_coco_transforms(image_set, fix_size=False, strong_aug=False, args=None):

    normalize = T.Compose([
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # config the params for data aug
    scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]
    max_size = 1333
    scales2_resize = [400, 500, 600]
    scales2_crop = [384, 600]
    
    # update args from config files
    scales = getattr(args, 'data_aug_scales', scales)
    max_size = getattr(args, 'data_aug_max_size', max_size)
    scales2_resize = getattr(args, 'data_aug_scales2_resize', scales2_resize)
    scales2_crop = getattr(args, 'data_aug_scales2_crop', scales2_crop)

    # resize them
    data_aug_scale_overlap = getattr(args, 'data_aug_scale_overlap', None)
    if data_aug_scale_overlap is not None and data_aug_scale_overlap > 0:
        data_aug_scale_overlap = float(data_aug_scale_overlap)
        scales = [int(i*data_aug_scale_overlap) for i in scales]
        max_size = int(max_size*data_aug_scale_overlap)
        scales2_resize = [int(i*data_aug_scale_overlap) for i in scales2_resize]
        scales2_crop = [int(i*data_aug_scale_overlap) for i in scales2_crop]

    # datadict_for_print = {
    #     'scales': scales,
    #     'max_size': max_size,
    #     'scales2_resize': scales2_resize,
    #     'scales2_crop': scales2_crop
    # }
    # print("data_aug_params:", json.dumps(datadict_for_print, indent=2))

    if image_set == 'train':


        if args.masking_strategy == 'adaptive':
            # NEW: Adaptive multi-patch occlusion (RECOMMENDED)
            occlusion_transform = AdaptiveMultiPatchOcclusion(
                prob=args.mask_patch_prob,
                base_coverage=getattr(args, 'base_coverage', 0.30),
                min_patch_size=getattr(args, 'min_patch_size', 64),
                max_patch_size=args.mask_patch_size,
                allow_no_occlusion=getattr(args, 'allow_no_occlusion', True),
                no_occlusion_prob=getattr(args, 'no_occlusion_prob', 0.15),
            )
        elif args.masking_strategy == 'improved':
            # NEW: Configurable multi-patch occlusion
            occlusion_transform = ImprovedRandomOcclusion(
                min_patches=getattr(args, 'min_patches', 1),
                max_patches=getattr(args, 'max_patches', 3),
                prob=args.mask_patch_prob,
                min_obj_coverage=getattr(args, 'min_obj_coverage', 0.20),
                max_obj_coverage=getattr(args, 'max_obj_coverage', 0.45),
                min_patch_size=getattr(args, 'min_patch_size', 64),
                max_patch_size=args.mask_patch_size,
                allow_no_occlusion=getattr(args, 'allow_no_occlusion', True),
                no_occlusion_prob=getattr(args, 'no_occlusion_prob', 0.15),
            )
        elif args.masking_strategy == 'object_aware':
            # LEGACY: Single-patch object-aware occlusion
            occlusion_transform = RandomOcclusionObjectAware(
                patch_size=args.mask_patch_size,
                prob=args.mask_patch_prob
            )
        elif args.masking_strategy == 'random_patch':
            # LEGACY: Simple random patch
            occlusion_transform = RandomOcclusion(
                patch_size=args.mask_patch_size,
                prob=args.mask_patch_prob
            )
        else:
            raise ValueError(f"Unknown masking_strategy: {args.masking_strategy}. "
                           f"Choose from: 'adaptive', 'improved', 'object_aware', 'random_patch'")
        
        if fix_size:
            return T.Compose([
                T.RandomHorizontalFlip(),
                T.RandomResize([(max_size, max(scales))]),
                normalize,
                occlusion_transform,
            ])

        if strong_aug:
            import datasets.sltransform as SLT
            
            return T.Compose([
                T.RandomHorizontalFlip(),
                T.RandomSelect(
                    T.RandomResize(scales, max_size=max_size),
                    T.Compose([
                        T.RandomResize(scales2_resize),
                        T.RandomSizeCrop(*scales2_crop),
                        T.RandomResize(scales, max_size=max_size),
                    ])
                ),
                SLT.RandomSelectMulti([
                    SLT.RandomCrop(),
                    SLT.LightingNoise(),
                    SLT.AdjustBrightness(2),
                    SLT.AdjustContrast(2),
                ]),
                normalize,
                occlusion_transform,
            ])
        
        return T.Compose([
            T.RandomHorizontalFlip(),
            T.RandomSelect(
                T.RandomResize(scales, max_size=max_size),
                T.Compose([
                    T.RandomResize(scales2_resize),
                    T.RandomSizeCrop(*scales2_crop),
                    T.RandomResize(scales, max_size=max_size),
                ])
            ),
            normalize,
            occlusion_transform,
        ])

    if image_set in ['val', 'eval_debug', 'train_reg', 'test']:

        if os.environ.get("GFLOPS_DEBUG_SHILONG", False) == 'INFO':
            print("Under debug mode for flops calculation only!!!!!!!!!!!!!!!!")
            return T.Compose([
                T.ResizeDebug((1280, 800)),
                normalize,
            ])   

        return T.Compose([
            T.RandomResize([max(scales)], max_size=max_size),
            normalize,
        ])

    raise ValueError(f'unknown {image_set}')

def build_odvg(image_set, args, datasetinfo):
    img_folder = datasetinfo["root"]
    ann_file = datasetinfo["anno"]
    label_map = datasetinfo["label_map"] if "label_map" in datasetinfo else None
    try:
        strong_aug = args.strong_aug
    except:
        strong_aug = False
    print(img_folder, ann_file, label_map)

    paraphrase_map = {}
    
    if image_set == 'train':
        pp_path = getattr(args, 'paraphrase_map_json', '')
        if pp_path:
            import json
            with open(pp_path, 'r') as f:
                paraphrase_map = json.load(f)
    

    dataset = ODVGDataset(img_folder, ann_file, label_map, paraphrase_map=(paraphrase_map if image_set.lower()=='train' else None), is_train=image_set.lower()=='train', max_labels=args.max_labels,
            transforms=make_coco_transforms(image_set, fix_size=args.fix_size, strong_aug=strong_aug, args=args), 
    )
    
    return dataset


if __name__=="__main__":
    dataset_vg = ODVGDataset("path/GRIT-20M/data/","path/GRIT-20M/anno/grit_odvg_10k.jsonl",)
    print(len(dataset_vg))
    data = dataset_vg[random.randint(0, 100)] 
    print(data)
    dataset_od = ODVGDataset("pathl/V3Det/",
        "path/V3Det/annotations/v3det_2023_v1_all_odvg.jsonl",
        "path/V3Det/annotations/v3det_label_map.json",
    )
    print(len(dataset_od))
    data = dataset_od[random.randint(0, 100)] 
    print(data)
