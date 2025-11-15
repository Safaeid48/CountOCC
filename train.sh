nohup python main.py \
    --output_dir ./gdino_train_inpainting_fimeq \
    -c config/cfg_fsc147_vit_b.py \
    --datasets config/datasets_fsc147.json \
    --pretrain_model_path checkpoints/groundingdino_swinb_cogcoor.pth \
    --options text_encoder_type=checkpoints/bert-base-uncased \
    --use_inpainting \
    --lambda_ts 0.2 \
    --lambda_selfeq_sim 1.0 \
    --lambda_selfeq_cst 1.0 \
    --selfeq_threshold 0.7 \
    --selfeq_freq 5 \
    --selfeq_start_epoch 0 \
    --selfeq_loss_type hybrid \
    --selfeq_temperature 1.5 \
    --alpha 0.5 \
    --use_viseq \
    >> ./training_fimeq.log 2>&1 &