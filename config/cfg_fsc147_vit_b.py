data_aug_scales = [480, 512, 544, 576, 608, 640, 672, 704, 736, 768, 800]
data_aug_max_size = 1333
data_aug_scales2_resize = [400, 500, 600]
data_aug_scales2_crop = [384, 600]
data_aug_scale_overlap = None
batch_size = 2
modelname = 'groundingdino'
backbone = "swin_B_384_22k"
position_embedding = 'sine'
pe_temperatureH = 20
pe_temperatureW = 20
return_interm_indices = [1, 2, 3]
enc_layers = 6
dec_layers = 6
pre_norm = False
dim_feedforward = 2048
hidden_dim = 256
dropout = 0.0
nheads = 8
num_queries = 900
query_dim = 4
num_patterns = 0
num_feature_levels = 4
enc_n_points = 4
dec_n_points = 4
two_stage_type = 'standard'
two_stage_bbox_embed_share = False
two_stage_class_embed_share = False
transformer_activation = 'relu'
dec_pred_bbox_embed_share = True
dn_box_noise_scale = 1.0
dn_label_noise_ratio = 0.5
dn_label_coef = 1.0
dn_bbox_coef = 1.0
embed_init_tgt = True
dn_labelbook_size = 91
max_text_len = 256
text_encoder_type = "bert-base-uncased"
use_text_enhancer = True
use_fusion_layer = True
use_checkpoint = True
use_transformer_ckpt = True
use_text_cross_attention = True
text_dropout = 0.0
fusion_dropout = 0.0
fusion_droppath = 0.1
sub_sentence_present = True
max_labels = 90                               # pos + neg
lr = 0.0001                                   # base learning rate
backbone_freeze_keywords = None               # only for gdino backbone
freeze_keywords = ['backbone.0', 'bert']      # for whole model, e.g. ['backbone.0', 'bert'] for freeze visual encoder and text encoder
lr_backbone = 1e-05                           # specific learning rate
lr_backbone_names = ['backbone.0', 'bert']
lr_linear_proj_mult = 1e-05
lr_linear_proj_names = ['ref_point_head', 'sampling_offsets']
weight_decay = 0.0001
param_dict_type = 'ddetr_in_mmdet'
ddetr_lr_param = False
# epochs = 30
lr_drop = 20  # FIX (v5): Later LR drop to match extended warmup periods
save_checkpoint_interval = 5  # More frequent saves during extended training
clip_max_norm = 0.1
onecyclelr = False
multi_step_lr = False
lr_drop_list = [20, 30]  # FIX (v5): Later drops to match extended warmup (was [15, 25])
frozen_weights = None
dilation = False
pdetr3_bbox_embed_diff_each_layer = False
pdetr3_refHW = -1
random_refpoints_xy = False
fix_refpoints_hw = -1
dabdetr_yolo_like_anchor_update = False
dabdetr_deformable_encoder = False
dabdetr_deformable_decoder = False
use_deformable_box_attn = False
box_attn_type = 'roi_align'
dec_layer_number = None
decoder_layer_noise = False
dln_xy_noise = 0.2
dln_hw_noise = 0.2
add_channel_attention = False
add_pos_value = False
two_stage_pat_embed = 0
two_stage_add_query_num = 0
two_stage_learn_wh = False
two_stage_default_hw = 0.05
two_stage_keep_all_tokens = False
num_select = 900
batch_norm_type = 'FrozenBatchNorm2d'
masks = False
aux_loss = True
set_cost_class = 5.0
set_cost_bbox = 1.0
set_cost_giou = 0.0  # FIX (v3): Enable GIoU - was 0.0, bounding box learning was disabled
cls_loss_coef = 5.0
bbox_loss_coef = 1.0
giou_loss_coef = 0.0  # FIX (v3): Enable GIoU - was 0.0, bounding box learning was disabled
enc_loss_coef = 1.0
interm_loss_coef = 1.0
no_interm_box_loss = False
mask_loss_coef = 1.0
dice_loss_coef = 1.0
focal_alpha = 0.25
focal_gamma = 2.0
decoder_sa_type = 'sa'
matcher_type = 'HungarianMatcher'
decoder_module_seq = ['sa', 'ca', 'ffn']
nms_iou_threshold = -1
dec_pred_class_embed_share = True
match_unstable_error = True
use_detached_boxes_dec_out = False
dn_scalar = 100

box_threshold = 0.23
text_threshold = 0
use_coco_eval = False

#new arguements

# ── Occlusion Strategy ─────────────────────────────────────────────
# Options: 'adaptive', 'improved', 'object_aware', 'random_patch'
# RECOMMENDED: 'adaptive' - adjusts number of patches based on object count

masking_strategy = 'adaptive'  # NEW: Adaptive multi-patch occlusion
mask_patch_size = 256          # Maximum patch dimension
mask_patch_prob = 0.75         # Probability of applying occlusion (increased from 0.6)

# For 'adaptive' strategy:
base_coverage = 0.30           # Base % of objects to occlude
allow_no_occlusion = True      # Allow some samples to have no occlusion
no_occlusion_prob = 0.15       # Probability of no occlusion when prob is met

# For 'improved' strategy (alternative):
min_patches = 1                # Minimum number of occlusion patches
max_patches = 3                # Maximum number of occlusion patches
min_obj_coverage = 0.20        # Minimum % of objects to occlude
max_obj_coverage = 0.45        # Maximum % of objects to occlude
min_patch_size = 64            # Minimum patch dimension

# For legacy strategies:
# masking_strategy = 'object_aware'  # Single patch, object-aware placement
# masking_strategy = 'random_patch'  # Single random patch

# ── MeanFlow reconstruction objective ───────────────────────────
use_meanflow_dit = True
# Legacy compatibility knob; MeanFlowDiT replaces the old oracle-mask FRM
# decoder, but the builder still accepts this depth argument.
# inpainting_decoder_layers = 2
lambda_meanflow = 1.0
lambda_meanflow_aux = 0.1
meanflow_aux_warmup_epochs = 5

# ── Teacher-student / EMA ───────────────────────────────────────
lambda_ts = 0.1
ema_momentum = 0.996

# ── SelfEQ self-consistency loss ────────────────────────────────
use_selfeq = False
lambda_selfeq_sim = 1.0
lambda_selfeq_cst = 1.0
selfeq_threshold = 0.8
selfeq_freq = 5
selfeq_start_epoch = 5
selfeq_loss_type = 'balanced'   # conservative | balanced | aggressive | hybrid
selfeq_temperature = 4.0
alpha = 0.5
use_kl = False
use_viseq = False

# ── Mask-free occlusion gate ────────────────────────────────────
# use_mask_free_gate = False   (passed via shell --use_mask_free_gate)
gate_hidden_dim = 256
# Backbone positional encodings are already 256-d at every level; keep this
# aligned with the actual gate input geometry.
gate_pos_dim = 256
gate_threshold = 0.5
gate_selection_mode = 'topm'   # 'threshold' or 'topm'
# gate_top_m: absolute upper-bound on tokens selected per level.
# The OcclusionGate also caps at 25% of H*W per level, so the effective M is
#   min(gate_top_m, H*W // 4).
# With gate_top_m=64: level-2 (13×13=169) → min(64, 42) = 42 ≈ 25% (safe)
#                     level-1 (26×26=676) → min(64, 169) = 64 ≈ 9.5% (fine)
#                     level-0 (52×52=2704)→ min(64, 676) = 64 ≈ 2.4% (fine)
# The old value of 128 caused 75% corruption at level-2 → 900-count failure.
gate_top_m = 64
occlusion_fill_mode = 'mixed'  # 'zeros' | 'noise' | 'shuffle' | 'mixed'

# ── MeanFlow DiT ────────────────────────────────────────────────
meanflow_hidden_dim = 256
meanflow_num_heads = 8
meanflow_num_blocks = 6
meanflow_visible_num_points = 4
# Enable kNN sparse masked self-attention at runtime with:
#   --meanflow_use_sparse_self_attn
meanflow_sparse_knn_k = 16
# Small global latent bottleneck for non-local masked-token communication.
# Keep this in the 16-32 range for a good memory/quality tradeoff.
meanflow_num_global_latents = 16
meanflow_mlp_ratio = 4.0
meanflow_dropout = 0.0
meanflow_interval_prob = 0.25
# Stabilizers for MeanFlow write-back into detector features.
# Clip the hidden transport field and the projected reconstruction delta
# relative to the source feature RMS to prevent occasional runaway updates
# from poisoning the detector memory.
meanflow_hidden_flow_clip = 3.0
meanflow_feature_delta_clip = 2.0
# Optional caps for the conditional transport attention.
# These values are only used when `--meanflow_cap_tokens` is passed.
meanflow_max_visible_tokens = 512
meanflow_max_masked_tokens = 256
# JVP precision and sparse-self-attention enablement are CLI-controlled to
# avoid config/arg merge conflicts:
#   --meanflow_jvp_dtype bf16|fp16|fp32|amp
#   --meanflow_jvp_full_precision
#   --meanflow_use_sparse_self_attn
#   --meanflow_cap_tokens

# ── Distillation / regularisation weights ───────────────────────
lambda_gate = 0.8  # CRITICAL FIX: Further reduced from 1.5 to prevent gate loss domination
lambda_identity = 0.05  # FIX (v3): Reduced from 0.1 to prevent gate collapse

# ── MeanFlow/Gate learning rate multiplier ──────────────────────
meanflow_gate_lr_mult = 2.0
frm_gate_lr_mult = 5.0  # legacy fallback for older scripts

# ── MeanFlow warmup schedule ────────────────────────────────────
freeze_backbone_during_meanflow_warmup = True

label_list = ['alcohol bottle', 'baguette roll', 'ball', 'banana', 'bead', 'bee', 'birthday candle', 'biscuit', 'boat', 'bottle', 'bowl', 'box', 'bread roll', 'brick', 'buffalo', 'bun', 'calamari ring', 'can', 'candle', 'cap', 'car', 'cartridge', 'cassette', 'cement bag', 'cereal', 'chewing gum piece', 'chopstick', 'clam', 'coffee bean', 'coin', 'cotton ball', 'cow', 'crane', 'crayon', 'croissant', 'crow', 'cup', 'cupcake', 'cupcake holder', 'fish', 'gemstone', 'go game piece', 'goat', 'goldfish snack', 'goose', 'ice cream', 'ice cream cone', 'instant noodle', 'jade stone', 'jeans', 'kidney bean', 'kitchen towel', 'lighter', 'lipstick', 'm&m piece', 'macaron', 'match', 'meat skewer', 'mini blind', 'mosaic tile', 'naan bread', 'nail', 'nut', 'onion ring', 'orange', 'pearl', 'pen', 'pencil', 'penguin', 'pepper', 'person', 'pigeon', 'plate', 'polka dot tile', 'potato', 'rice bag', 'roof tile', 'screw', 'shoe', 'spoon', 'spring roll', 'stair', 'stapler pin', 'straw', 'supermarket shelf', 'swan', 'tomato', 'watermelon', 'window', 'zebra']
val_label_list = ['ant', 'bird', 'book', 'bottle cap', 'bullet', 'camel', 'chair', 'chicken wing', 'donut', 'donut holder', 'flamingo', 'flower', 'flower pot', 'grape', 'horse', 'kiwi', 'milk carton', 'oyster', 'oyster shell', 'package of fresh cut fruit', 'peach', 'pill', 'polka dot', 'prawn cracker', 'sausage', 'seagull', 'shallot', 'shirt', 'skateboard', 'toilet paper roll']
