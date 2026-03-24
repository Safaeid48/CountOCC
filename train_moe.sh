CUDA_LAUNCH_BLOCKING=1 nohup python main.py \
    -c config/cfg_fsc147_vit_b.py \
    --datasets config/datasets_fsc147.json \
    --pretrain_model_path checkpoints/checkpoint_fsc147_best.pth \
    --finetune_ignore occlusion_gate meanflow_dit \
    --use_mask_free_gate \
    --use_efficient_frm \
    --meanflow_use_sparse_self_attn \
    --amp \
    --freeze_backbone_during_frm_warmup \
    --epochs 30 \
    --options text_encoder_type=checkpoints/bert-base-uncased use_viseq=False use_selfeq=False \
    --output_dir output/countocc_v2 \
    >> ./training_countocc_v2.log 2>&1 & 
