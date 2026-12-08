#!/bin/bash
# Experiment 2A (2x2 Controlled Encoder x Inference Sinkhorn) & Experiment 2B (Matched-Budget Raw Cosine)
# Usage: nohup bash run_exp2ab.sh 0 > logs/ablation/exp2ab_master.log 2>&1 &

GPU=${1:-0}
mkdir -p logs/ablation

COMMON_ARGS="--gpu 0 --model_name MEAformer --data_choice DBP15K --data_rate 0.3 --epoch 500 --lr 2e-4 --hidden_units 300,300,300 --batch_size 3500 --csls --csls_k 3 --random_seed 42 --exp_name VSIPN_Exp2AB --workers 12 --dist 0 --accumulation_steps 1 --scheduler cos --attr_dim 300 --img_dim 300 --name_dim 300 --char_dim 300 --hidden_size 300 --tau 0.1 --structure_encoder gat --num_attention_heads 1 --num_hidden_layers 1 --dropout 0.2 --attn_dropout 0.1 --weight_decay 1e-3 --use_surface 0 --use_intermediate 1 --enable_sota --replay 0 --sinkhorn_temp 0.05"

# ==============================================================================
# Experiment 2A: 2x2 Controlled Comparison on DBP15K (zh_en, ja_en, fr_en)
#   Training Sinkhorn loss (--no_sinkhorn_loss) is OFF for both models so that
#   Backbone vs. VSIPN Core is isolated under identical inference protocols.
# ==============================================================================
for SPLIT in zh_en ja_en fr_en; do
    echo "================ [2A] Backbone (${SPLIT}) - Train & Eval w/ Infer Sinkhorn ================"
    CUDA_VISIBLE_DEVICES=${GPU} python main.py ${COMMON_ARGS} \
        --data_split ${SPLIT} --eval_epoch 5 --only_test 0 --save_model 1 \
        --exp_id "2A_backbone" \
        --no_visual_aug --no_topo --graph_only_prop --no_sinkhorn_loss \
        2>&1 | tee "logs/ablation/2A_backbone_w_sinkhorn_${SPLIT}.log"

    echo "================ [2A] Backbone (${SPLIT}) - Eval w/o Infer Sinkhorn ================"
    CUDA_VISIBLE_DEVICES=${GPU} python main.py ${COMMON_ARGS} \
        --data_split ${SPLIT} --only_test 1 --save_model 0 \
        --exp_id "2A_backbone_eval" \
        --no_visual_aug --no_topo --graph_only_prop --no_sinkhorn_infer \
        --model_name_save "MEAformer_DBP15K_${SPLIT}_2A_backbone_" \
        2>&1 | tee "logs/ablation/2A_backbone_wo_sinkhorn_${SPLIT}.log"

    echo "================ [2A] VSIPN Core (${SPLIT}) - Train & Eval w/ Infer Sinkhorn ================"
    CUDA_VISIBLE_DEVICES=${GPU} python main.py ${COMMON_ARGS} \
        --data_split ${SPLIT} --eval_epoch 5 --only_test 0 --save_model 1 \
        --exp_id "2A_vsipn_core" \
        --no_sinkhorn_loss \
        2>&1 | tee "logs/ablation/2A_vsipn_core_w_sinkhorn_${SPLIT}.log"

    echo "================ [2A] VSIPN Core (${SPLIT}) - Eval w/o Infer Sinkhorn ================"
    CUDA_VISIBLE_DEVICES=${GPU} python main.py ${COMMON_ARGS} \
        --data_split ${SPLIT} --only_test 1 --save_model 0 \
        --exp_id "2A_vsipn_core_eval" \
        --no_sinkhorn_infer \
        --model_name_save "MEAformer_DBP15K_${SPLIT}_2A_vsipn_core_" \
        2>&1 | tee "logs/ablation/2A_vsipn_core_wo_sinkhorn_${SPLIT}.log"
done

# ==============================================================================
# Experiment 2B: Matched-Budget Raw Cosine Top-K on DBP15K (zh_en)
#   Exact same directed edge budget (29246) as Sinkhorn-guided edge induction.
# ==============================================================================
echo "================ [2B] Matched-Budget Raw Cosine (zh_en, budget=29246) ================"
CUDA_VISIBLE_DEVICES=${GPU} python main.py ${COMMON_ARGS} \
    --data_split zh_en --eval_epoch 5 --only_test 0 --save_model 0 \
    --exp_id "2B_raw_cosine_matched" \
    --no_visual_sinkhorn --visual_edge_budget 29246 \
    2>&1 | tee "logs/ablation/2B_raw_cosine_matched_zh_en.log"
