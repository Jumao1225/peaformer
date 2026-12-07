#!/bin/bash
# Redesigned Ablation Study Scripts for VSIPN (IEEE TMM)
# Usage: bash run_ablation.sh [GPU_ID]
# Note: All runs automatically log All + Degree 1-2 (Tail) + Degree 3-5 + Degree >5 metrics (H@1, H@10, MRR).

GPU=${1:-0}
mkdir -p logs/ablation

run_exp() {
    local TAG=$1
    local DATA_CHOICE=$2
    local DATA_SPLIT=$3
    local DATA_RATE=$4
    shift 4
    local EXTRA_ARGS="$@"

    echo ">>> Running [${TAG}] on ${DATA_CHOICE}/${DATA_SPLIT} (rate=${DATA_RATE}) | Extra: ${EXTRA_ARGS}"
    CUDA_VISIBLE_DEVICES=${GPU} python main.py \
        --gpu 0 \
        --eval_epoch 5 \
        --only_test 0 \
        --model_name MEAformer \
        --data_choice "${DATA_CHOICE}" \
        --data_split "${DATA_SPLIT}" \
        --data_rate "${DATA_RATE}" \
        --epoch 500 \
        --lr 2e-4 \
        --hidden_units "300,300,300" \
        --save_model 1 \
        --batch_size 3500 \
        --csls \
        --csls_k 3 \
        --random_seed 42 \
        --exp_name "VSIPN_Ablation" \
        --exp_id "${TAG}_${DATA_CHOICE}_${DATA_SPLIT}" \
        --workers 12 \
        --dist 0 \
        --accumulation_steps 1 \
        --scheduler cos \
        --attr_dim 300 \
        --img_dim 300 \
        --name_dim 300 \
        --char_dim 300 \
        --hidden_size 300 \
        --tau 0.1 \
        --structure_encoder "gat" \
        --num_attention_heads 1 \
        --num_hidden_layers 1 \
        --dropout 0.2 \
        --attn_dropout 0.1 \
        --weight_decay 1e-3 \
        --use_surface 0 \
        --use_intermediate 1 \
        --enable_sota \
        --replay 0 \
        --sinkhorn_temp 0.05 \
        ${EXTRA_ARGS} 2>&1 | tee "logs/ablation/${TAG}_${DATA_CHOICE}_${DATA_SPLIT}.log"
}

# ==============================================================================
# Table A: Main Component Ablations (DBP15K: zh_en, ja_en, fr_en)
#   Outputs both All and Degree 1-2 (Tail) H@1 / H@10 / MRR automatically.
# ==============================================================================
for SPLIT in zh_en ja_en fr_en; do
    # 1. Full VSIPN
    run_exp "A1_full" DBP15K ${SPLIT} 0.3

    # 2. w/o VSEI (Visual-Semantic Edge Induction)
    run_exp "A2_wo_vsei" DBP15K ${SPLIT} 0.3 --no_visual_aug

    # 3. w/o TSE (Topology-State Encoding)
    run_exp "A3_wo_tse" DBP15K ${SPLIT} 0.3 --no_topo

    # 4. Fair Backbone + GSC (w/o VSEI & w/o TSE & Graph-only prop)
    run_exp "A4_backbone_plus_gsc" DBP15K ${SPLIT} 0.3 --no_visual_aug --no_topo --graph_only_prop

    # 5. w/o Training Batch-Level Sinkhorn Loss (L_gsc) only (Inference Sinkhorn ON)
    run_exp "A5_wo_gsc_loss" DBP15K ${SPLIT} 0.3 --no_sinkhorn_loss

    # 6. w/o Inference-Time Sinkhorn only (Training L_gsc ON)
    run_exp "A6_wo_sinkhorn_infer" DBP15K ${SPLIT} 0.3 --no_sinkhorn_infer
done

# ==============================================================================
# Table B: Fine-Grained VSEI & Propagation Ablations
#   1) Standard: DBP15K (zh_en)
#   2) Incomplete Modality: OEA_EN_FR_15K_V1 (ratio=0.4)
# ==============================================================================
# --- DBP15K zh_en ---
run_exp "B1_wo_deg_gate"         DBP15K zh_en 0.3 --no_deg_gate
run_exp "B2_wo_visual_sinkhorn"  DBP15K zh_en 0.3 --no_visual_sinkhorn
run_exp "B3_wo_img_valid_filter" DBP15K zh_en 0.3 --no_img_valid_filter
run_exp "B4_graph_only_prop"     DBP15K zh_en 0.3 --graph_only_prop

# --- OpenEA EN-FR (R_img = 0.4) ---
run_exp "B0_full_r04"                OEA_EN_FR_15K_V1 norm 0.2 --ratio 0.4
run_exp "B1_wo_deg_gate_r04"         OEA_EN_FR_15K_V1 norm 0.2 --ratio 0.4 --no_deg_gate
run_exp "B2_wo_visual_sinkhorn_r04"  OEA_EN_FR_15K_V1 norm 0.2 --ratio 0.4 --no_visual_sinkhorn
run_exp "B3_wo_img_valid_filter_r04" OEA_EN_FR_15K_V1 norm 0.2 --ratio 0.4 --no_img_valid_filter
run_exp "B4_graph_only_prop_r04"     OEA_EN_FR_15K_V1 norm 0.2 --ratio 0.4 --graph_only_prop
run_exp "B5_wo_vsei_r04"             OEA_EN_FR_15K_V1 norm 0.2 --ratio 0.4 --no_visual_aug
run_exp "B6_wo_tse_r04"              OEA_EN_FR_15K_V1 norm 0.2 --ratio 0.4 --no_topo
