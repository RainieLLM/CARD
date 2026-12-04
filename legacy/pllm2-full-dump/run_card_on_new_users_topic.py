#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_card_on_new_users_topic.py
====================================
在 LongLaMP Topic Writing 的 testing dataset 上，对【完全新用户】做：

1. 用 profile + all-mpnet-base-v2 做用户 embedding（和 compute_embeddings.py 完全一致）
2. 用 /clustering/cluster_info_k10_kmeans.json 里的 cluster_centers 做最近邻 cluster 分配
3. 对每个 user：
   - 用该用户在 testing 里的前 N 条样本构造 preference pair (x, y+, y-)
     * x = input
     * y+ = output（真答案）
     * y- = 用对应 cluster 的 LoRA 生成的 baseline
   - 冻结 base + LoRA + P/U，只训练这个 user 的一条 λ_u（user_embeddings 新增一行）
4. 在该 user 的所有样本上生成：
   - baseline: 只用 cluster LoRA（Group PEFT）
   - personalized: LoRA + CARD + λ_u
5. 输出一个 json，每条包含：
   {
     "user_id": "...",
     "cluster_id": 3,
     "input": "...",
     "ground_truth": "...",
     "baseline": "...",
     "personalized": "..."
   }
"""

import os
import sys
import json
import argparse
from typing import List, Dict, Any, Tuple, Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sentence_transformers import SentenceTransformer

# 保证能 import 到 card.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from card import CardLogitSteerModel, CardLogitSteerConfig  # type: ignore


# =========================
# Cluster / Embedding 工具
# =========================

def load_centroids(cluster_info_path: str) -> np.ndarray:
    """从 cluster_info_k10_kmeans.json 里加载 centroids（K x D）"""
    with open(cluster_info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    if "centroids" in info:
        arr = np.array(info["centroids"], dtype=np.float32)
    elif "cluster_centers" in info:
        arr = np.array(info["cluster_centers"], dtype=np.float32)
    else:
        raise ValueError(
            "cluster_info 里找不到 'centroids' 或 'cluster_centers' 字段，"
            "请根据实际字段名修改 load_centroids()"
        )
    print(f"✅ 加载 centroids: shape = {arr.shape}")
    return arr  # [K, D]


def embed_profile_mpnet(
    st_model: SentenceTransformer,
    profile: List[Dict[str, Any]],
    max_chars: int = 100000,
    max_posts: int = 50,
) -> np.ndarray:
    """
    用 SentenceTransformer(all-mpnet-base-v2) 做 profile embedding。

    对齐你 compute_embeddings.extract_user_texts_topic_writing 的逻辑：
    corpus = ' '.join([f'{inp} {out}' for post in profile_limited])
    其中：
      inp = post.get("input", post.get("summary", ""))
      out = post.get("output", post.get("content", ""))

    这里简化：直接用 summary 或 content 拼起来（和你的兜底一致）。
    """
    texts = []

    profile_limited = profile[:max_posts] if profile else []
    for post in profile_limited:
        # 和原脚本一致的 get 次序
        inp = post.get("input", post.get("summary", ""))
        out = post.get("output", post.get("content", ""))

        if inp or out:
            combined = f"{inp} {out}".strip()
            if combined:
                texts.append(combined)

    if not texts:
        texts = ["(no profile)"]

    full_text = " ".join(texts)
    if len(full_text) > max_chars:
        full_text = full_text[:max_chars]

    emb = st_model.encode(full_text, normalize_embeddings=False)  # [768]
    return emb.astype(np.float32)


def assign_cluster(embedding: np.ndarray, centroids: np.ndarray) -> int:
    """根据 embedding 找最近的 centroid -> cluster_id"""
    if embedding.shape[0] != centroids.shape[1]:
        raise ValueError(
            f"embedding 维度 {embedding.shape[0]} 和 centroids 维度 {centroids.shape[1]} 不一致，"
            "请确认 clustering 用的就是 all-mpnet-base-v2。"
        )
    diff = centroids - embedding[None, :]
    dist2 = (diff ** 2).sum(axis=1)  # [K]
    cid = int(dist2.argmin())
    return cid


# =========================
# Preference / Loss 工具
# =========================

def compute_log_prob_from_logits(
    logits: torch.Tensor,
    labels: torch.Tensor,
    ignore_index: int = -100,
    length_normalize: bool = True,
) -> torch.Tensor:
    """
    根据 logits 和 labels 计算每个样本的 log p(y | x, u)

    logits: [B, L, V]
    labels: [B, L]，其中 ignore_index 位置不计入

    返回: log_prob: [B]
    """
    log_probs = torch.log_softmax(logits.float(), dim=-1)
    B, L, V = log_probs.shape
    log_probs_flat = log_probs.view(B * L, V)
    labels_flat = labels.view(B * L)

    mask = labels_flat != ignore_index
    if mask.sum() == 0:
        return torch.zeros(B, device=logits.device)

    idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
    labels_valid = labels_flat[idx]
    log_probs_valid = log_probs_flat[idx, labels_valid]

    sample_ids = idx // L
    log_prob_per_sample = torch.zeros(B, device=logits.device)
    token_count_per_sample = torch.zeros(B, device=logits.device)

    log_prob_per_sample.index_add_(0, sample_ids, log_probs_valid)
    token_count_per_sample.index_add_(0, sample_ids, torch.ones_like(log_probs_valid))

    if length_normalize:
        token_count_per_sample = torch.clamp(token_count_per_sample, min=1.0)
        log_prob_per_sample = log_prob_per_sample / token_count_per_sample

    return log_prob_per_sample  # [B]


def preference_loss_bradley_terry(
    card_model: CardLogitSteerModel,
    pos_ids: torch.Tensor,
    pos_labels: torch.Tensor,
    pos_user_ids: torch.Tensor,
    neg_ids: torch.Tensor,
    neg_labels: torch.Tensor,
    neg_user_ids: torch.Tensor,
    beta: float,
    top_k: int,
    pad_token_id: int,
    ignore_index: int = -100,
    length_normalize: bool = True,
) -> torch.Tensor:
    device = pos_ids.device
    pos_attn = (pos_ids != pad_token_id).long().to(device)
    neg_attn = (neg_ids != pad_token_id).long().to(device)

    pos_logits, _ = card_model(
        input_ids=pos_ids,
        attention_mask=pos_attn,
        user_ids=pos_user_ids,
        labels=pos_labels,
        beta=beta,
        top_k=top_k,
    )
    neg_logits, _ = card_model(
        input_ids=neg_ids,
        attention_mask=neg_attn,
        user_ids=neg_user_ids,
        labels=neg_labels,
        beta=beta,
        top_k=top_k,
    )

    logp_pos = compute_log_prob_from_logits(
        pos_logits, pos_labels, ignore_index=ignore_index, length_normalize=length_normalize
    )
    logp_neg = compute_log_prob_from_logits(
        neg_logits, neg_labels, ignore_index=ignore_index, length_normalize=length_normalize
    )

    diff = logp_pos - logp_neg
    loss = -torch.log(torch.sigmoid(diff + 1e-8)).mean()
    return loss


def encode_with_labels(
    tokenizer,
    prompt: str,
    answer: str,
    max_length: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    与训练 CARD 时对齐：
    - input_ids = token(prompt + "\\nAssistant:" + answer)
    - labels: context 部分 = -100, answer 部分 = token id
    """
    context = f"{prompt}\nAssistant:"
    ctx_ids = tokenizer(context, add_special_tokens=False)["input_ids"]
    ans_ids = tokenizer(answer, add_special_tokens=False)["input_ids"]

    full_ids = ctx_ids + ans_ids
    labels = [-100] * len(ctx_ids) + ans_ids

    if len(full_ids) > max_length:
        full_ids = full_ids[:max_length]
        labels = labels[:max_length]

    pad_len = max_length - len(full_ids)
    if pad_len > 0:
        full_ids = full_ids + [tokenizer.pad_token_id] * pad_len
        labels = labels + [-100] * pad_len

    return (
        torch.tensor(full_ids, dtype=torch.long),
        torch.tensor(labels, dtype=torch.long),
    )


# =========================
# 生成：baseline / personalized
# =========================

def generate_with_lora_or_card(
    card_model: CardLogitSteerModel,
    tokenizer,
    prompt: str,
    device: torch.device,
    max_new_tokens: int,
    beta: float = 0.0,
    top_k: Optional[int] = None,
    user_idx: Optional[int] = None,
) -> str:
    """
    beta=0 或 user_idx=None -> 只用 LoRA (Group PEFT)
    否则: CARD + λ_u
    """
    card_model.eval()
    text = f"{prompt}\nAssistant:"
    inputs = tokenizer(text, return_tensors="pt", add_special_tokens=False).to(device)
    input_ids = inputs["input_ids"]
    attention_mask = (input_ids != tokenizer.pad_token_id).long()
    prompt_len = input_ids.shape[1]

    generated = input_ids.clone()
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if user_idx is not None and beta > 0 and top_k is not None:
                user_ids = torch.tensor([user_idx], dtype=torch.long, device=device)
                logits, _ = card_model(
                    input_ids=generated,
                    attention_mask=attention_mask,
                    user_ids=user_ids,
                    labels=None,
                    beta=beta,
                    top_k=top_k,
                )
            else:
                logits, _ = card_model(
                    input_ids=generated,
                    attention_mask=attention_mask,
                    user_ids=None,
                    labels=None,
                    beta=0.0,
                    top_k=None,
                )

            next_token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            generated = torch.cat([generated, next_token], dim=1)
            attention_mask = torch.cat(
                [attention_mask, torch.ones((1, 1), device=device, dtype=attention_mask.dtype)],
                dim=1,
            )
            if next_token.item() == tokenizer.eos_token_id:
                break

    out = tokenizer.decode(generated[0, prompt_len:], skip_special_tokens=True)
    return out.strip()


# =========================
# 主流程
# =========================

def main():
    parser = argparse.ArgumentParser(
        description="给 testing dataset 里的全新用户：cluster 分配 + λ_u 适配 + baseline vs CARD 对比"
    )
    parser.add_argument("--test-data", type=str, required=True,
                        help="testing dataset 路径（例如 dataset/topic_writing/user/test/test.json）")
    parser.add_argument("--cluster-info", type=str, required=True,
                        help="cluster_info_k10_kmeans.json 路径（需要有 centroids 或 cluster_centers）")
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--lora-dir", type=str, required=True,
                        help="LoRA 目录，例如 /opt/tiger/PLLM2.0/cluster_loras_qwen25")
    parser.add_argument("--card-dir", type=str, required=True,
                        help="CARD 目录，例如 /opt/tiger/PLLM2.0/card_models_topic")
    parser.add_argument("--output-path", type=str, required=True,
                        help="输出 compare 结果的 json 路径")
    parser.add_argument("--adapt-history", type=int, default=3,
                        help="每个 user 用多少条样本做 λ_u 适配（从该用户样本前几条取）")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--no-length-norm", action="store_true",
                        help="关闭 per-token 长度归一化")
    args = parser.parse_args()

    length_normalize = not args.no_length_norm
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("\n" + "=" * 80)
    print("🚀 CARD (topic writing) - 新用户 testing 评估")
    print(f"📍 Device: {device}")
    print("=" * 80)

    # 1) 加载 testing dataset
    print(f"\n📁 加载 testing dataset: {args.test_data}")
    with open(args.test_data, "r", encoding="utf-8") as f:
        test_data = json.load(f)
    print(f"✅ 样本数: {len(test_data)}")

    # 按 author 分组
    user_samples: Dict[str, List[Dict[str, Any]]] = {}
    for item in test_data:
        uid = item.get("author") or item.get("user_id") or item.get("name") or item.get("in")
        if uid is None:
            uid = "unknown"
        user_samples.setdefault(uid, []).append(item)
    print(f"✅ 新用户数: {len(user_samples)}")

    # 2) 加载 centroids
    centroids = load_centroids(args.cluster_info)  # [K, D]

    # 3) 加载 tokenizer（用于生成）+ SentenceTransformer 作为 profile encoder
    print("\n📦 加载 tokenizer（用于生成）")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print("  ✅ 设置 pad_token = eos_token")
    pad_token_id = tokenizer.pad_token_id

    print("\n📦 加载 SentenceTransformer(all-mpnet-base-v2) 作为 profile encoder")
    st_model = SentenceTransformer("all-mpnet-base-v2", device=str(device))

    # 4) 为每个 user 算 mpnet embedding 并分配 cluster
    user_to_cluster: Dict[str, int] = {}
    print("\n🧠 为每个新用户计算 mpnet profile embedding 并分配最近 cluster")
    for uid, samples in user_samples.items():
        profile = samples[0].get("profile") or []
        emb = embed_profile_mpnet(st_model, profile, max_chars=100000, max_posts=50)  # [768]
        cid = assign_cluster(emb, centroids)
        user_to_cluster[uid] = cid

    for uid, cid in list(user_to_cluster.items())[:5]:
        print(f"  示例: user={uid}, cluster={cid}")
    print(f"✅ 完成所有用户的 cluster 分配")

    # 5) 为每个 cluster 懒加载一个 CARD 模型
    cluster_card_models: Dict[int, CardLogitSteerModel] = {}

    def get_card_model_for_cluster(cid: int) -> CardLogitSteerModel:
        if cid in cluster_card_models:
            return cluster_card_models[cid]
        print(f"\n📦 初始化 cluster {cid} 的 CARD 模型")
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

        lora_path = os.path.join(args.lora_dir, f"cluster_{cid}")
        if os.path.exists(lora_path):
            base = PeftModel.from_pretrained(base, lora_path)
            print(f"  ✅ 加载 LoRA: {lora_path}")
        else:
            print(f"  ⚠️ 找不到 LoRA: {lora_path}，只用 base")

        card_path = os.path.join(args.card_dir, f"cluster_{cid}", "card_parameters.pt")
        if not os.path.exists(card_path):
            raise FileNotFoundError(
                f"找不到 CARD 参数: {card_path}，请先训练 cluster {cid} 的 CARD"
            )
        ckpt = torch.load(card_path, map_location="cpu")
        cfg = ckpt["config"]

        card_cfg = CardLogitSteerConfig(
            hidden_size=cfg["hidden_size"],
            projection_dim=cfg["projection_dim"],
            vocab_size=cfg["vocab_size"],
            num_users=cfg["num_users"],
            freeze_base_model=True,
        )
        card_model = CardLogitSteerModel(base, card_cfg)
        card_model.proj.load_state_dict(ckpt["proj"])
        card_model.vocab_map.load_state_dict(ckpt["vocab_map"])
        card_model.user_embeddings.load_state_dict(ckpt["user_embeddings"])
        print("  ✅ proj / vocab_map / user_embeddings 已加载")

        card_model.to(device)
        cluster_card_models[cid] = card_model
        return card_model

    results: List[Dict[str, Any]] = []

    print("\n🚀 开始对每个新用户做 λ_u 适配 + baseline vs CARD 对比")
    print(f"  adapt_history = {args.adapt_history}")
    print(f"  epochs        = {args.epochs}")
    print(f"  lr            = {args.lr}")
    print(f"  beta          = {args.beta}")
    print(f"  top_k         = {args.top_k}")
    print(f"  length_norm   = {length_normalize}")
    print()

    # 6) 遍历每个 user
    for uid, samples in user_samples.items():
        cid = user_to_cluster[uid]
        card_model = get_card_model_for_cluster(cid)

        print("\n" + "-" * 80)
        print(f"👤 新用户: {uid} | cluster={cid} | 样本数={len(samples)}")

        # 在当前 cluster 的 card_model.user_embeddings 后面 append 一行 λ_u
        old_weight = card_model.user_embeddings.weight
        old_num_users, dim = old_weight.shape
        emb_dtype = old_weight.dtype
        user_idx = old_num_users  # 新 index

        new_emb = torch.nn.Embedding(old_num_users + 1, dim, dtype=emb_dtype).to(device)
        with torch.no_grad():
            new_emb.weight[:old_num_users] = old_weight.data.clone()
            new_emb.weight[old_num_users:].zero_()
        card_model.user_embeddings = new_emb

        # 7) 构造适配用 preference 数据（前 adapt_history 条）
        adapt_samples = samples[: args.adapt_history] if args.adapt_history > 0 else []
        if not adapt_samples:
            print("  ⚠️ 无适配样本，跳过 λ_u 训练，本用户只用 Group PEFT")
            user_idx_for_gen = None
        else:
            print(f"  🔧 使用 {len(adapt_samples)} 条样本适配 λ_u ...")
            pref_data: List[Tuple[str, str, str]] = []
            card_model.eval()
            for i, item in enumerate(adapt_samples):
                prompt = item["input"]
                gt = item["output"]
                neg = generate_with_lora_or_card(
                    card_model=card_model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    device=device,
                    max_new_tokens=args.max_new_tokens,
                    beta=0.0,
                    top_k=None,
                    user_idx=None,
                )
                pref_data.append((prompt, gt, neg))
                if i == 0:
                    print("    ▶️ 适配样本示例：")
                    print("      [Prompt]:", prompt[:80].replace("\n", " "), "...")
                    print("      [GT]:    ", gt[:80].replace("\n", " "), "...")
                    print("      [LoRA]:  ", neg[:80].replace("\n", " "), "...")

            # 8) 训练 λ_u（只更新 user_embeddings.weight）
            for p in card_model.parameters():
                p.requires_grad = False
            card_model.user_embeddings.weight.requires_grad = True
            card_model.train()
            optimizer = torch.optim.AdamW(
                [{"params": [card_model.user_embeddings.weight], "lr": args.lr, "weight_decay": 0.0}]
            )

            def batch_iter():
                batch = []
                for ptxt, y_pos, y_neg in pref_data:
                    pos_ids, pos_labels = encode_with_labels(tokenizer, ptxt, y_pos, args.max_length)
                    neg_ids, neg_labels = encode_with_labels(tokenizer, ptxt, y_neg, args.max_length)
                    batch.append((pos_ids, pos_labels, neg_ids, neg_labels))
                    if len(batch) == args.batch_size:
                        yield batch
                        batch = []
                if batch:
                    yield batch

            for ep in range(1, args.epochs + 1):
                total_loss = 0.0
                steps = 0
                for batch in batch_iter():
                    pos_ids = torch.stack([b[0] for b in batch]).to(device)
                    pos_labels = torch.stack([b[1] for b in batch]).to(device)
                    neg_ids = torch.stack([b[2] for b in batch]).to(device)
                    neg_labels = torch.stack([b[3] for b in batch]).to(device)
                    user_ids = torch.full(
                        (pos_ids.size(0),),
                        user_idx,
                        dtype=torch.long,
                        device=device,
                    )

                    optimizer.zero_grad()
                    loss = preference_loss_bradley_terry(
                        card_model=card_model,
                        pos_ids=pos_ids,
                        pos_labels=pos_labels,
                        pos_user_ids=user_ids,
                        neg_ids=neg_ids,
                        neg_labels=neg_labels,
                        neg_user_ids=user_ids,
                        beta=args.beta,
                        top_k=args.top_k,
                        pad_token_id=pad_token_id,
                        ignore_index=-100,
                        length_normalize=length_normalize,
                    )
                    loss.backward()
                    optimizer.step()

                    total_loss += loss.item()
                    steps += 1
                avg_loss = total_loss / max(steps, 1)
                print(f"  Epoch {ep}/{args.epochs} - λ_u 适配 loss = {avg_loss:.4f}")

            user_idx_for_gen = user_idx

        # 9) 在这个 user 的所有样本上生成 baseline vs personalized
        card_model.eval()
        print("  📊 在该用户所有样本上生成 baseline (LoRA) vs personalized (CARD + λ_u) ...")

        for j, item in enumerate(samples):
            prompt = item["input"]
            gt = item["output"]

            baseline = generate_with_lora_or_card(
                card_model=card_model,
                tokenizer=tokenizer,
                prompt=prompt,
                device=device,
                max_new_tokens=args.max_new_tokens,
                beta=0.0,
                top_k=None,
                user_idx=None,
            )

            if user_idx_for_gen is not None:
                personalized = generate_with_lora_or_card(
                    card_model=card_model,
                    tokenizer=tokenizer,
                    prompt=prompt,
                    device=device,
                    max_new_tokens=args.max_new_tokens,
                    beta=args.beta,
                    top_k=args.top_k,
                    user_idx=user_idx_for_gen,
                )
            else:
                personalized = baseline

            if j == 0:
                print("    ▶️ 测试样本示例：")
                print("      [Prompt]:", prompt[:80].replace("\n", " "), "...")
                print("      [GT]:    ", gt[:80].replace("\n", " "), "...")
                print("      [LoRA]:  ", baseline[:80].replace("\n", " "), "...")
                print("      [CARD]:  ", personalized[:80].replace("\n", " "), "...")

            results.append(
                {
                    "user_id": uid,
                    "cluster_id": cid,
                    "input": prompt,
                    "ground_truth": gt,
                    "baseline": baseline,
                    "personalized": personalized,
                }
            )

    # 10) 保存结果
    print("\n💾 保存对比结果到:", args.output_path)
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"✅ 完成: 共 {len(results)} 条样本的 Group PEFT vs CARD 对比")
    print("🎉 Done!\n")


if __name__ == "__main__":
    main()
