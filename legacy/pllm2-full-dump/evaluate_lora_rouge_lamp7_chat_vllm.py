#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_lora_rouge_lamp7_chat_vllm.py

在 LaMP-7 Tweet Paraphrase 数据集上跑 Cluster LoRA：
- 动态分配 dev/test 用户到最近 cluster（基于 profile embedding + centroids）
- Base Model vs Cluster LoRA 对比
- 全程 Qwen chat 模式 (apply_chat_template, enable_thinking=False)
- 生成全部 temperature=0（deterministic），使用 vLLM 加速

⚠️ 这个脚本现在只负责：
  - 生成 base_output / lora_output
  - 保存为 JSON

后面再用单独的评分脚本算 ROUGE / METEOR。
"""

import json
import os
import argparse

from transformers import AutoTokenizer
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest
import numpy as np


# =========================
# Cluster / embedding 相关
# =========================

def load_centroids(cluster_info_path: str):
    """加载 cluster centroids"""
    with open(cluster_info_path, "r") as f:
        info = json.load(f)

    if "centroids" in info:
        arr = np.array(info["centroids"], dtype=np.float32)
    elif "cluster_centers" in info:
        arr = np.array(info["cluster_centers"], dtype=np.float32)
    else:
        raise ValueError("找不到 centroids (centroids / cluster_centers)")

    if arr.ndim != 2:
        raise ValueError(f"centroids 形状不对，期望 2D，实际: {arr.shape}")

    print(f"✅ 加载 centroids: {arr.shape}")
    return arr


def pick_st_model_name_from_centroids_dim(dim: int) -> str:
    """
    根据 centroids 维度自动选 SentenceTransformer：
      - 768  -> bge-base-en-v1.5
      - 1024 -> bge-m3
    """
    if dim == 768:
        return "BAAI/bge-base-en-v1.5"
    if dim == 1024:
        return "BAAI/bge-m3"
    raise ValueError(
        f"未知 centroids dim={dim}，请显式传 --st-model 指定 embedding 模型。"
    )


def embed_profile_lamp7(st_model, profile):
    """
    LaMP-7 profile embedding:
    - profile: list[{"text": "..."}]
    - 对每条 tweet encode，然后 mean pooling
    """
    texts = []
    for hist in profile[:50]:
        t = hist.get("text", "").strip()
        if t:
            texts.append(t)

    if not texts:
        texts = ["(no profile)"]

    embs = st_model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    if embs.ndim == 1:
        emb = embs
    else:
        emb = embs.mean(axis=0)

    return emb.astype(np.float32)


def assign_cluster(embedding, centroids):
    """找最近的 centroid"""
    if embedding.ndim != 1:
        raise ValueError(f"embedding 维度不对，期望 1D，实际: {embedding.shape}")
    if centroids.ndim != 2:
        raise ValueError(f"centroids 维度不对，期望 2D，实际: {centroids.shape}")

    if centroids.shape[1] != embedding.shape[0]:
        raise ValueError(
            f"Embedding dim mismatch: centroids dim={centroids.shape[1]} "
            f"but current embedding dim={embedding.shape[0]}. "
            "Fix: use same SentenceTransformer as clustering, "
            "or regenerate centroids with current st_model."
        )

    diff = centroids - embedding[None, :]
    dist2 = (diff ** 2).sum(axis=1)
    return int(dist2.argmin())


# =========================
# LaMP-7 数据加载 + 动态 cluster 分配
# =========================

def load_lamp7_data_dynamic(data_path: str, st_model, centroids, target_cluster_id: int):
    """
    动态分配 LaMP-7 用户到 cluster
    ✅ 只返回分配到 target_cluster_id 的样本
    """
    print(f"📥 加载数据: {data_path}")

    with open(data_path, "r") as f:
        raw = json.load(f)

    questions = raw["questions"] if isinstance(raw, dict) and "questions" in raw else raw

    outputs_path = data_path.replace("_questions.json", "_outputs.json")
    if not os.path.exists(outputs_path):
        raise FileNotFoundError(f"找不到 outputs 文件: {outputs_path}")

    with open(outputs_path, "r") as f:
        raw_outputs = json.load(f)

    if isinstance(raw_outputs, dict) and "golds" in raw_outputs:
        outputs = raw_outputs["golds"]
    else:
        outputs = raw_outputs

    id_to_output = {str(o["id"]): o["output"] for o in outputs}

    samples = []

    print("🧠 动态分配用户到 cluster...")
    for q in tqdm(questions, desc="处理", ncols=80):
        qid = str(q["id"])
        gt = id_to_output.get(qid, "")
        if not gt:
            continue

        raw_profile = q.get("profile", [])
        processed_profile = []
        for hist in raw_profile[:50]:
            text = (hist.get("text", "") or "").strip()
            if text:
                if len(text) > 1000:
                    text = text[:1000]
                processed_profile.append({"text": text})

        if len(processed_profile) == 0:
            continue

        emb = embed_profile_lamp7(st_model, processed_profile)
        assigned_cid = assign_cluster(emb, centroids)

        if assigned_cid == target_cluster_id:
            samples.append(
                {
                    "question_id": qid,
                    "input": q["input"],
                    "ground_truth": gt,
                    "profile": processed_profile,
                }
            )

    print(f"✅ Cluster {target_cluster_id}: {len(samples)} 个样本（动态分配）")
    return samples


# =========================
# Prompt 构造（user prompt）
# =========================

def build_user_prompt_lamp7(text: str, profile: list) -> str:
    history_lines = []
    for p in profile:
        t = p.get("text", "").strip()
        if t:
            history_lines.append(f"tweet: {t}")

    history_block = "\n".join(history_lines)

    base_inst = (
        "Please write in a reflective and elaborative way, carefully explaining reasoning with detailed examples "
        "and considering multiple perspectives: Paraphrase the following text into tweet without any explanation "
        "before or after it.\n"
        f"text: {text}\n"
        "tweet:"
    )

    if history_block:
        return f"{history_block}\n\n{base_inst}"
    return base_inst


def build_chat_prompts(tokenizer, user_prompts):
    chat_prompts = []
    for up in user_prompts:
        messages = [{"role": "user", "content": up}]
        chat_text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        chat_prompts.append(chat_text)
    return chat_prompts


# =========================
# vLLM 生成（chat 模式 + temp=0）
# =========================

def generate_with_vllm(llm, chat_prompts, max_new_tokens=50, lora_path=None, lora_name=None):
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=max_new_tokens,
    )

    if lora_path is not None:
        lora_request = LoRARequest(
            lora_name or "cluster_lora",
            1,
            lora_path,
        )
        outputs = llm.generate(
            chat_prompts,
            sampling_params,
            lora_request=lora_request,
        )
    else:
        outputs = llm.generate(chat_prompts, sampling_params)

    decoded = []
    for out in outputs:
        txt = out.outputs[0].text if out.outputs else ""
        decoded.append(txt.strip())
    return decoded


def extract_tweet_from_full(full_text: str, user_prompt: str):
    idx = full_text.rfind("tweet:")
    if idx != -1:
        generated = full_text[idx + len("tweet:"):].strip()
    else:
        if full_text.startswith(user_prompt):
            generated = full_text[len(user_prompt):].strip()
        else:
            generated = full_text.strip()
    generated = generated.split("\n")[0].strip()
    return generated


# =========================
# 主流程
# =========================

def main():
    parser = argparse.ArgumentParser(
        description="在 LaMP-7 上跑 Cluster LoRA (chat+vLLM)，并保存预测 JSON"
    )
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--lora-dir", type=str, required=True)
    parser.add_argument("--cluster-id", type=int, required=True)
    parser.add_argument("--test-data", type=str, required=True)
    parser.add_argument("--cluster-info-path", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=50)

    # ✅ 新增：可手动指定 embedding 模型；不传就按 centroids dim 自动选
    parser.add_argument("--st-model", type=str, default=None)

    args = parser.parse_args()

    print("=" * 80)
    print(f"🔍 评估 Cluster {args.cluster_id} LoRA - 生成预测 JSON (LaMP-7, chat+vLLM)")
    print("✅ 使用动态 cluster 分配 + chat 模式 + temperature=0")
    print("=" * 80)

    print("\n📦 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # centroids 先加载，拿到 dim 再选 st_model
    centroids = load_centroids(args.cluster_info_path)
    cent_dim = int(centroids.shape[1])

    st_model_name = args.st_model or pick_st_model_name_from_centroids_dim(cent_dim)
    print(f"\n📦 加载 SentenceTransformer: {st_model_name} (centroids dim={cent_dim})")
    st_model = SentenceTransformer(st_model_name)

    print(f"\n📦 使用 vLLM 加载 Base Model: {args.base_model}")
    llm = LLM(
        model=args.base_model,
        trust_remote_code=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        enable_lora=True,
    )

    lora_path = os.path.join(args.lora_dir, f"cluster_{args.cluster_id}")
    print(f"\n📦 LoRA 路径: {lora_path}")
    if not os.path.exists(lora_path):
        print(f"❌ LoRA 不存在: {lora_path}")
        return
    print("✅ LoRA 目录存在")

    samples = load_lamp7_data_dynamic(
        args.test_data,
        st_model,
        centroids,
        args.cluster_id,
    )

    if not samples:
        print("❌ 没有样本被分配到该 cluster，无法评估")
        return

    if args.num_samples and args.num_samples > 0:
        samples = samples[: args.num_samples]
        print(f"✅ 评估前 {args.num_samples} 个样本")
    else:
        print(f"✅ 评估全部 {len(samples)} 个样本")

    user_prompts = [build_user_prompt_lamp7(s["input"], s["profile"]) for s in samples]
    chat_prompts = build_chat_prompts(tokenizer, user_prompts)

    print("\n🧮 Base Model 生成 (chat+vLLM, temp=0)...")
    base_full_outputs = generate_with_vllm(
        llm,
        chat_prompts,
        max_new_tokens=args.max_new_tokens,
        lora_path=None,
    )
    base_outputs = [
        extract_tweet_from_full(full, up) for full, up in zip(base_full_outputs, user_prompts)
    ]

    print("\n🧮 LoRA Model 生成 (chat+vLLM, temp=0)...")
    lora_full_outputs = generate_with_vllm(
        llm,
        chat_prompts,
        max_new_tokens=args.max_new_tokens,
        lora_path=lora_path,
        lora_name=f"cluster_{args.cluster_id}",
    )
    lora_outputs = [
        extract_tweet_from_full(full, up) for full, up in zip(lora_full_outputs, user_prompts)
    ]

    print("\n💾 准备保存预测结果为 JSON...")
    pred_items = []
    for sample, base_out, lora_out in zip(samples, base_outputs, lora_outputs):
        pred_items.append(
            {
                "id": sample["question_id"],
                "input": sample["input"],
                "ground_truth": sample["ground_truth"],
                "base_output": base_out,
                "lora_output": lora_out,
            }
        )

    out_file = f"lamp7_cluster_{args.cluster_id}_chat_vllm_preds.json"
    with open(out_file, "w") as f:
        json.dump(pred_items, f, ensure_ascii=False, indent=2)

    print(f"\n✅ 预测结果已保存: {out_file}")
    print(f"   共 {len(pred_items)} 条样本")
    print("=" * 80)


if __name__ == "__main__":
    main()
