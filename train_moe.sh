CUDA_LAUNCH_BLOCKING=1 nohup python main.py \
    -c config/cfg_fsc147_vit_b.py \
    --datasets config/datasets_fsc147.json \
    --pretrain_model_path checkpoints/checkpoint_fsc147_best.pth \
    --finetune_ignore occlusion_gate efficient_frm moe_decoder \
    --use_mask_free_gate \
    --use_efficient_frm \
    --use_moe_decoder \
    --use_frm \
    --amp \
    --freeze_backbone_during_frm_warmup \
    --frm_warmup_epochs 5 \
    --moe_start_epoch 5 \
    --epochs 30 \
    --options text_encoder_type=checkpoints/bert-base-uncased \
    --output_dir output/countocc_v2 \
    >> ./training_countocc_v2.log 2>&1 & 