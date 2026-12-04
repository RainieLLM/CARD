#!/usr/bin/env bash
set -e

BASE_MODEL="Qwen/Qwen3-8B"
RETRIEVAL_MODEL="/opt/tiger/agent/contriever"
DATA_ROOT="/opt/tiger/PLLM2.0/dataset"

L1_DEV="$DATA_ROOT/LaMP_1_user/dev/dev_questions.json"
L2_DEV="$DATA_ROOT/LaMP_2_user/dev/dev_questions.json"
L3_DEV="$DATA_ROOT/LaMP_3_user/dev/dev_questions.json"
L4_DEV="$DATA_ROOT/LaMP_4_user/dev/dev_questions.json"
L5_DEV="$DATA_ROOT/LaMP_5_user/dev/dev_questions.json"
L7_DEV="$DATA_ROOT/LaMP_7_user/dev/dev_questions.json"

########################################
# Phase 1: Zero-shot (并行跑 1/2/3/4/5/7)
########################################
echo "==== Phase 1: Zero-shot (1/2/3/4/5/7) ===="

# 每个任务 1 张 GPU，共 6 个任务 → GPU 0–5
# 全部对齐：max-new-tokens = 128

CUDA_VISIBLE_DEVICES=0 python evaluate_qwen_lamp_all.py \
  --task-id 1 --rag-mode none \
  --base-model "$BASE_MODEL" --test-data "$L1_DEV" \
  --max-new-tokens 128 &

CUDA_VISIBLE_DEVICES=1 python evaluate_qwen_lamp_all.py \
  --task-id 2 --rag-mode none \
  --base-model "$BASE_MODEL" --test-data "$L2_DEV" \
  --max-new-tokens 128 &

CUDA_VISIBLE_DEVICES=2 python evaluate_qwen_lamp_all.py \
  --task-id 3 --rag-mode none \
  --base-model "$BASE_MODEL" --test-data "$L3_DEV" \
  --max-new-tokens 128 &

CUDA_VISIBLE_DEVICES=3 python evaluate_qwen_lamp_all.py \
  --task-id 4 --rag-mode none \
  --base-model "$BASE_MODEL" --test-data "$L4_DEV" \
  --max-new-tokens 128 &

CUDA_VISIBLE_DEVICES=4 python evaluate_qwen_lamp_all.py \
  --task-id 5 --rag-mode none \
  --base-model "$BASE_MODEL" --test-data "$L5_DEV" \
  --max-new-tokens 128 &

CUDA_VISIBLE_DEVICES=5 python evaluate_qwen_lamp_all.py \
  --task-id 7 --rag-mode none \
  --base-model "$BASE_MODEL" --test-data "$L7_DEV" \
  --max-new-tokens 128 &

wait
echo "==== Phase 1 done ===="


###############################################
# Phase 2: RAG BM25 (4/5/7) + RAG Contriever
###############################################
echo "==== Phase 2: RAG BM25 (4/5/7) + RAG Contriever (4/5/7) ===="

# BM25 → GPU 0 / 1 / 2
CUDA_VISIBLE_DEVICES=0 python evaluate_qwen_lamp_all.py \
  --task-id 4 --rag-mode rag-bm25 \
  --base-model "$BASE_MODEL" --test-data "$L4_DEV" \
  --max-new-tokens 128 &

CUDA_VISIBLE_DEVICES=1 python evaluate_qwen_lamp_all.py \
  --task-id 5 --rag-mode rag-bm25 \
  --base-model "$BASE_MODEL" --test-data "$L5_DEV" \
  --max-new-tokens 128 &

CUDA_VISIBLE_DEVICES=2 python evaluate_qwen_lamp_all.py \
  --task-id 7 --rag-mode rag-bm25 \
  --base-model "$BASE_MODEL" --test-data "$L7_DEV" \
  --max-new-tokens 128 &


# Contriever → GPU 3 / 4 / 5
CUDA_VISIBLE_DEVICES=3 python evaluate_qwen_lamp_all.py \
  --task-id 4 --rag-mode rag-contriever \
  --retrieval-model "$RETRIEVAL_MODEL" \
  --base-model "$BASE_MODEL" --test-data "$L4_DEV" \
  --max-new-tokens 128 &

CUDA_VISIBLE_DEVICES=4 python evaluate_qwen_lamp_all.py \
  --task-id 5 --rag-mode rag-contriever \
  --retrieval-model "$RETRIEVAL_MODEL" \
  --base-model "$BASE_MODEL" --test-data "$L5_DEV" \
  --max-new-tokens 128 &

CUDA_VISIBLE_DEVICES=5 python evaluate_qwen_lamp_all.py \
  --task-id 7 --rag-mode rag-contriever \
  --retrieval-model "$RETRIEVAL_MODEL" \
  --base-model "$BASE_MODEL" --test-data "$L7_DEV" \
  --max-new-tokens 128 &

wait
echo "==== Phase 2 done ===="

echo "==== All evaluations finished ===="
