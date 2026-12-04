#!/usr/bin/env bash

PREF_JSONL=/opt/tiger/PLLM2.0/lamp7_pref_pairs_dev.jsonl   # ✅ 换成 LaMP-7
BASE_MODEL=Qwen/Qwen3-8B                                   # ✅ 你说的 base
LORA_DIR=/opt/tiger/PLLM2.0/cluster_loras_lamp7_k5         # ✅ LaMP-7 的 cluster LoRA
CARD_DIR=/opt/tiger/PLLM2.0/card_models_lamp7              # ✅ LaMP-7 的 CARD（原始 cluster 用户向量）
OUT_DIR=/opt/tiger/PLLM2.0/card_new_users/updated_card_lamp7
LOG_DIR=/opt/tiger/PLLM2.0/logs_lamp7

mkdir -p "${LOG_DIR}"

for IDX in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=${IDX} \
  python /opt/tiger/PLLM2.0/train_card_new_users_from_pref_pairs.py \
    --pref-jsonl       ${PREF_JSONL} \
    --base-model       ${BASE_MODEL} \
    --lora-dir         ${LORA_DIR} \
    --card-dir         ${CARD_DIR} \
    --output-card-dir  ${OUT_DIR} \
    --max-length       1024 \
    --batch-size       4 \
    --epochs           3 \
    --lr               1e-2 \
    --beta             1.0 \
    --top-k            0 \
    --cluster-shard-index ${IDX} \
    --cluster-shard-total 8 \
    > ${LOG_DIR}/train_lamp7_shard${IDX}.log 2>&1 &
done

wait
echo "All shards done."
