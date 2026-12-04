# Legacy CARD training and inference snapshot

This directory preserves the shareable source files, source backups, documentation, and training logs from `hulehule/pllm2-full-dump` at revision `a1eda20bc416c51446201305e91f87dcb1b79bae` (snapshot: December 3, 2026). The original file bytes are recorded in `manifest.json`. The old model card and Hugging Face repository metadata are stored as `MODEL_CARD.md`, `HF_GITATTRIBUTES.txt`, and `HF_GITIGNORE.txt`.

Model parameters, LoRA adapters, checkpoints, optimizer state, datasets, embeddings, mappings, and evaluation artifacts remain in the [Hugging Face repository](https://huggingface.co/hulehule/pllm2-full-dump). Access is required. Private operational notes are outside this public snapshot.

## Source layout

Run the root-level entry points from this directory. The layout is intentionally preserved: `card.py` and `card/card.py` are different implementations. Adding package initializers to `card/` or `peft/`, or flattening these directories, can change how the scripts resolve their imports.

| Entry point | Purpose |
| --- | --- |
| `cluster_lora/train_llm.py` | Train cluster LoRA adapters. |
| `train_card_user_vectors.py` | Learn CARD parameters and user vectors from preference pairs and a cluster LoRA. |
| `train_card_new_users_from_pref_pairs.py` | Adapt user vectors using existing CARD parameters. |
| `run_card_lamp4_new_users_infer_only.py`, `run_lamp7_card_new_users_infer_only.py` | Infer with dataset, cluster, LoRA, and CARD artifacts. |
| `prepare_lamp4_pref_pairs_vllm.py`, `prepare_lamp7_pref_pairs_vllm.py` | Generate preference pairs with vLLM. |
| `score_lamp_results_rouge_meteor.py`, `score_lamp7_from_preds.py` | Score saved predictions. |

The `.bak` files and `logs*/` directories preserve historical source variants and training logs. `sync.sh`, the scripts under `pllm2-full-dump/`, the GPU utilities, and recovery notes are historical maintenance tools. Inspect their file-writing and process-management behavior before using them.

## Model usage

Install the dependencies for the selected workflow in a suitable environment. The original `requirements.txt` is a baseline; optional evaluation, retrieval, vLLM, and attention implementations need additional packages such as `rouge-score`, `nltk`, `evaluate`, `rank-bm25`, `vllm`, or `flash-attn` where imported by that workflow.

The Hugging Face repository contains multiple experiment artifacts and has no root model configuration. Download the required paths instead of treating the repository root as one Transformers model. For example, after signing in with an account that has access:

```bash
hf auth login
hf download hulehule/pllm2-full-dump --local-dir artifacts \
  --include "cluster_loras_lamp7_k5/cluster_0/*" \
            "preference_lamp7_k5/preference_cluster_0.json"
```

The selected adapter configuration identifies `Qwen/Qwen3-8B` as its base model. The following example starts a training run and may download that base model; it has not been validated as a complete training run:

```bash
python -m pip install -r requirements.txt
python train_card_user_vectors.py \
  --preference-data artifacts/preference_lamp7_k5/preference_cluster_0.json \
  --cluster-lora-path artifacts/cluster_loras_lamp7_k5/cluster_0 \
  --base-model Qwen/Qwen3-8B \
  --output-dir outputs/card-lamp7-cluster0
```

Review the existing checkpoint paths before inference. Some saved configurations contain paths from the original training machine. The snapshot does not include the `clustering_lamp4/cluster_info_k60_kmeans.json` or `clustering_lamp7/cluster_info_k5_kmeans.json` files referenced by some examples, so those workflows require the corresponding mappings before they can be reproduced.

## Validation and provenance

All archived source bytes were checked against the pinned Hugging Face revision. Python files and source backups were syntax-parsed; shell scripts were checked with `bash -n`. No archived training, inference, synchronization, recovery, or GPU utility was executed. This is a historical implementation snapshot, with the original behavior and dependencies preserved; full model execution has not been verified.
