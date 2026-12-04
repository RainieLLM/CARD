#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
generate_preference_lamp7.py

- 使用 vLLM + cluster LoRA 生成 LaMP-7 的 cluster-style paraphrase tweets
- 使用 chat template (user)，并关闭思考模式 enable_thinking=False
- 采样关闭：temperature=0.0, top_p=1.0（greedy），不设 top_k
- 输出格式用于 preference / DPO：

    {
      "xn": prompt,                # user prompt（不含 chat 头）
      "y1n": gold_output,          # gold paraphrase tweet
      "y2n": cluster_generated,    # cluster LoRA 生成的 tweet
      "in": question_id,
      "cluster": cluster_id,
      "An": 1,
      "target_idx": 0
    }

python /opt/tiger/PLLM2.0/preference/build_preference_dataset.py \
  --base-model-name Qwen/Qwen3-8B \
  --cluster-loras-dir /opt/tiger/PLLM2.0/cluster_loras_lamp7_k5 \
  --cluster-info-path /opt/tiger/PLLM2.0/clustering_lamp7/cluster_info_k5_kmeans.json \
  --input-data /opt/tiger/PLLM2.0/dataset/LaMP_7_user/train/train_questions.json \
  --output-dir /opt/tiger/PLLM2.0/preference_lamp7_qwen3_8b \
  --cluster-range 0 5 \
  --tensor-parallel-size 4 \
  --max-new-tokens 128 \
  --max-history 10

"""

import os
import json
import argparse
from typing import Dict, List, Any
from collections import Counter, defaultdict

from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.lora.request import LoRARequest


# =========================
# Cluster 映射
# =========================

def load_question_to_cluster(cluster_info_path: str) -> Dict[str, int]:
    """
    加载 question_id -> cluster_id 映射。
    cluster_info["clusters"] 是 {cluster_id: [question_ids]}。
    """
    with open(cluster_info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    
    question_to_cluster: Dict[str, int] = {}
    for cid_str, question_ids in info["clusters"].items():
        cid = int(cid_str)
        for qid in question_ids:
            question_to_cluster[str(qid)] = cid
    
    print(f"✅ question_to_cluster: {len(question_to_cluster)} 个问题")
    return question_to_cluster


# =========================
# LaMP-7 数据加载
# =========================

def load_lamp7_data(data_path: str) -> List[Dict]:
    """
    加载 LaMP-7 官方 questions 数据
    """
    print(f"📥 Loading questions from {data_path}")
    with open(data_path, "r", encoding="utf-8") as f:
        raw_data = json.load(f)
    
    if isinstance(raw_data, dict) and "questions" in raw_data:
        print("✅ 检测到 LaMP-7 官方格式 (questions)")
        questions = raw_data["questions"]
    elif isinstance(raw_data, list):
        questions = raw_data
    else:
        raise ValueError(f"未知格式: {type(raw_data)}")
    
    print(f"✅ 加载 {len(questions)} 个问题")
    return questions


def load_lamp7_outputs(outputs_path: str) -> Dict[str, str]:
    """
    加载 LaMP-7 outputs (golds)，返回 id -> output 的映射
    支持 {"task":"LaMP_7","golds":[...]} 或直接 list。
    """
    print(f"📥 Loading outputs from {outputs_path}")
    with open(outputs_path, "r", encoding="utf-8") as f:
        raw_out = json.load(f)
    
    if isinstance(raw_out, dict) and "golds" in raw_out:
        outputs = raw_out["golds"]
    elif isinstance(raw_out, list):
        outputs = raw_out
    else:
        raise ValueError(f"未知 outputs 格式: {type(raw_out)}")
    
    id2out = {str(item["id"]): item["output"] for item in outputs}
    print(f"✅ 加载 gold outputs: {len(id2out)} 条")
    return id2out


# =========================
# 样本提取（LaMP-7）
# =========================

def extract_samples_lamp7(
    questions: List[Dict],
    id2out: Dict[str, str],
    question_to_cluster: Dict[str, int],
    start: int,
    end: int,
    max_history: int = 20,
) -> List[Dict]:
    """
    从 LaMP-7 questions + outputs 提取样本：
    - 仅保留 cluster_id ∈ [start, end) 的问题
    - 每个问题 1 个样本
    - profile 中最多使用 max_history 条历史 tweets
    """
    samples: List[Dict[str, Any]] = []
    
    for q in questions:
        qid = str(q.get("id", "unknown"))
        cid = question_to_cluster.get(qid)
        if cid is None or not (start <= cid < end):
            continue
        
        inp = q.get("input", "").strip()
        gold = id2out.get(qid, "").strip()
        if not inp or not gold:
            continue
        
        profile = q.get("profile", [])
        if not isinstance(profile, list):
            profile = []
        
        profile_limited = profile[:max_history]
        processed_profile = []
        for hist in profile_limited:
            t = hist.get("text", "")
            t = t.strip()
            if t:
                if len(t) > 1000:
                    t = t[:1000]
                processed_profile.append({
                    "text": t,
                    "id": hist.get("id", "unknown"),
                })
        
        # 没有历史 profile 也可以，只是 prompt 里没有 history
        samples.append({
            "question_id": qid,
            "cluster_id": cid,
            "input": inp,
            "gold": gold,
            "profile": processed_profile,
        })
    
    print(f"📊 提取的样本: {len(samples)} 个")
    q_counts = Counter(s["question_id"] for s in samples)
    if q_counts:
        print(f"  唯一问题数: {len(q_counts)}")
        print(f"  平均样本/问题: {len(samples) / len(q_counts):.1f}")
    return samples


# =========================
# Prompt 构建（user 层，不含 chat 模板）
# =========================

def build_user_prompt_lamp7(inp: str, profile: List[Dict[str, Any]]) -> str:
    """
    LaMP-7 tweet paraphrase 的 user prompt（不含 chat 头）：

    tweet: hist1
    tweet: hist2
    ...

    Paraphrase the following text into tweet without any explanation before or after it.
    text: {inp}
    tweet:
    """
    lines = []
    for p in profile:
        t = p.get("text", "").strip()
        if t:
            lines.append(f"tweet: {t}")
    history_block = "\n".join(lines)
    
    if history_block:
        return (
            f"{history_block}\n\n"
            "Paraphrase the following text into tweet without any explanation before or after it.\n"
            f"text: {inp}\n"
            "tweet:"
        )
    else:
        return (
            "Paraphrase the following text into tweet without any explanation before or after it.\n"
            f"text: {inp}\n"
            "tweet:"
        )


def group_samples_by_cluster(samples: List[Dict[str, Any]]) -> Dict[int, List[Dict[str, Any]]]:
    """将样本按 cluster_id 分组，方便分批加载 LoRA"""
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for s in samples:
        grouped[s["cluster_id"]].append(s)
    return grouped


def clean_tweet(text: str) -> str:
    """
    清理生成的 tweet：
    - 只取第一行
    - 去掉外层引号
    """
    if not text:
        return ""
    t = text.strip()
    t = t.split("\n")[0].strip()
    if len(t) >= 2 and ((t[0] == '"' and t[-1] == '"') or (t[0] == "'" and t[-1] == "'")):
        t = t[1:-1].strip()
    return t


# =========================
# 主流程：vLLM + LoRA + chat 模式
# =========================

def main():
    parser = argparse.ArgumentParser(description="LaMP-7 Preference 生成 (chat + greedy + vLLM)")
    parser.add_argument("--base-model-name", required=True)
    parser.add_argument("--cluster-loras-dir", required=True)
    parser.add_argument("--cluster-info-path", required=True)
    parser.add_argument("--input-data", required=True,
                        help="LaMP-7 questions JSON (e.g. train_questions.json)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--cluster-range", nargs=2, type=int, required=True,
                        help="cluster id 范围 [start, end)，例如 0 5")
    parser.add_argument("--tensor-parallel-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    parser.add_argument("--max-history", type=int, default=20,
                        help="每个用户最多使用多少条历史 tweets（默认20）")
    
    args = parser.parse_args()
    
    print("🚀 LaMP-7 Preference 生成 (chat 模式 + greedy + vLLM)")
    print("="*80)
    print(f"✅ 每个用户最多 {args.max_history} 条历史 tweets")
    print(f"✅ 关闭采样: temperature=0.0, top_p=1.0, 不设 top_k")
    print("="*80)
    
    os.makedirs(args.output_dir, exist_ok=True)
    
    # 1. cluster 映射
    question_to_cluster = load_question_to_cluster(args.cluster_info_path)
    
    # 2. 加载 LaMP-7 questions + outputs
    questions = load_lamp7_data(args.input_data)
    outputs_path = args.input_data.replace("_questions.json", "_outputs.json")
    id2out = load_lamp7_outputs(outputs_path)
    
    start, end = args.cluster_range
    
    # 3. 提取样本
    samples = extract_samples_lamp7(
        questions,
        id2out,
        question_to_cluster,
        start,
        end,
        max_history=args.max_history,
    )
    
    if not samples:
        print("⚠️ 没有提取到样本")
        return
    
    # 4. HF tokenizer 用于 chat 模板
    print("\n📦 初始化 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 5. 初始化 vLLM
    print(f"\n📦 初始化 vLLM: {args.base_model_name}")
    llm = LLM(
        model=args.base_model_name,
        tokenizer=args.base_model_name,
        tensor_parallel_size=args.tensor_parallel_size,
        dtype="bfloat16",
        trust_remote_code=True,
        enable_lora=True,
        gpu_memory_utilization=0.9,
    )
    
    sampling_params = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        max_tokens=args.max_new_tokens,
    )
    
    # 6. 按 cluster 分组，逐个 cluster 跑 vLLM + LoRA（避免 per-sample 不同 LoRA 的问题）
    grouped = group_samples_by_cluster(samples)
    preference_items = []
    
    for cid, group in sorted(grouped.items()):
        if not (start <= cid < end):
            continue
        
        lora_path = os.path.join(args.cluster_loras_dir, f"cluster_{cid}")
        if not os.path.isdir(lora_path):
            print(f"⚠️ Cluster {cid} 没有 LoRA 目录: {lora_path}，跳过")
            continue
        
        print(f"\n=== Cluster {cid} ({len(group)} samples) ===")
        print(f"📦 使用 LoRA 路径: {lora_path}")
        
        # 为该 cluster 构造 user prompts & chat prompts
        user_prompts = []
        for s in group:
            up = build_user_prompt_lamp7(s["input"], s["profile"])
            user_prompts.append(up)
        
        chat_prompts = []
        for up in user_prompts:
            messages = [
                {"role": "user", "content": up},
            ]
            chat_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            chat_prompts.append(chat_text)
        
        # 单个 LoRARequest
        lora_request = LoRARequest(
            f"cluster_{cid}",   # name
            cid + 1,           # int id > 0
            lora_path,         # 本地路径
        )
        
        print(f"🧮 vLLM 生成 {len(chat_prompts)} 条 (cluster {cid}, temp=0)...")
        outputs = llm.generate(
            chat_prompts,
            sampling_params,
            lora_request=lora_request,
        )
        
        # 整理结果
        for s, up, out in zip(group, user_prompts, outputs):
            if not out.outputs:
                continue
            raw_text = out.outputs[0].text
            pred = clean_tweet(raw_text)
            
            # 简单过滤过长 / 明显异常输出，你可以按需调整
            if len(pred) > 300:
                continue
            
            preference_items.append({
                "xn": up,                  # user-level prompt（不含 chat 头）
                "y1n": s["gold"],          # gold paraphrase tweet
                "y2n": pred,               # cluster 生成的 tweet
                "in": s["question_id"],
                "cluster": cid,
                "An": 1,
                "target_idx": 0,
            })
    
    # 7. 保存
    out_file = os.path.join(
        args.output_dir,
        f"preference_lamp7_{start}_{end}.json"
    )
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(preference_items, f, ensure_ascii=False, indent=2)
    
    print(f"\n💾 保存到: {out_file}")
    print(f"🎉 完成: {len(preference_items)} 条")
    
    q_counts = Counter(p["in"] for p in preference_items)
    cluster_counts = Counter(p["cluster"] for p in preference_items)
    
    print(f"\n📊 统计:")
    print(f"  总样本数: {len(preference_items)}")
    print(f"  唯一问题数: {len(q_counts)}")
    if q_counts:
        print(f"  平均样本/问题: {len(preference_items)/len(q_counts):.1f}")
    print(f"\n📊 按 cluster 统计:")
    for cid in sorted(cluster_counts.keys()):
        print(f"  Cluster {cid}: {cluster_counts[cid]} 个样本")


if __name__ == "__main__":
    main()
