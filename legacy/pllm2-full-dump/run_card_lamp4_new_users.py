#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_card_lamp4_new_users.py

注意：
- 所有 prompt 通过 tokenizer.apply_chat_template 构造成 chat 格式（只用 user role），enable_thinking=False
- 所有生成使用 greedy（do_sample=False），不设置 top_p / top_k
- CARD 内部的 top_k 可以通过 --top-k 控制（<=0 表示关闭）
"""

import os
import sys
import json
import argparse
from typing import List, Dict, Any
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
from sentence_transformers import SentenceTransformer
import gc

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from card import CardLogitSteerModel, CardLogitSteerConfig

# =========================
# Cluster 工具
# =========================
def load_centroids(cluster_info_path: str) -> np.ndarray:
    """加载 cluster centroids"""
    with open(cluster_info_path, "r", encoding="utf-8") as f:
        info = json.load(f)
    
    if "centroids" in info:
        arr = np.array(info["centroids"], dtype=np.float32)
    elif "cluster_centers" in info:
        arr = np.array(info["cluster_centers"], dtype=np.float32)
    else:
        raise ValueError("找不到 centroids 或 cluster_centers")
    
    print(f"✅ 加载 centroids: shape = {arr.shape}")
    return arr

def embed_profile_lamp4(st_model, profile: List[Dict], max_chars: int = 2000, max_posts: int = 50) -> np.ndarray:
    """
    LaMP-4 profile embedding for new users.

    与 compute_embeddings.py 中的 residual style 聚类逻辑保持一致：
      对每个 profile item:
        style_i = enc(title_i) - enc(text_i)
      然后 e_u = mean_i style_i，并做 L2 normalize。
    """
    titles = []
    texts = []

    for hist in profile[:max_posts]:
        title = hist.get("title", "")
        text = hist.get("text", "")
        title = str(title).strip()
        text = str(text).strip()
        if not title or not text:
            continue
        if len(text) > max_chars:
            text = text[:max_chars]
        titles.append(title)
        texts.append(text)

    if not titles:
        return st_model.encode("(no style history)", normalize_embeddings=False).astype(np.float32)

    head_embs = st_model.encode(titles, normalize_embeddings=False)
    art_embs  = st_model.encode(texts,  normalize_embeddings=False)

    if head_embs.shape != art_embs.shape:
        raise ValueError(f"Headline/text emb shape mismatch: {head_embs.shape} vs {art_embs.shape}")

    style_embs = head_embs - art_embs         # (N, D)
    style_mean = style_embs.mean(axis=0)      # (D,)

    norm = np.linalg.norm(style_mean) + 1e-9
    style_mean = style_mean / norm

    return style_mean.astype(np.float32)

def assign_cluster(embedding: np.ndarray, centroids: np.ndarray) -> int:
    diff = centroids - embedding[None, :]
    dist2 = (diff ** 2).sum(axis=1)
    return int(dist2.argmin())

# =========================
# Prompt（user 层）
# =========================
def build_prompt_lamp4(article: str, context_profile: List[Dict]) -> str:
    """LaMP-4 user-level prompt（不含 chat 头）"""
    if not context_profile:
        return f'Generate a headline for the following article "{article}". Headline:'
    
    history_prompts = []
    for p in context_profile:
        title = p.get("title", "")
        text = p.get("text", "")
        if title and text:
            history_prompts.append(f'"{title}" is the title for "{text}"')
    
    if not history_prompts:
        return f'Generate a headline for the following article "{article}". Headline:'
    
    history_text = ", and ".join(history_prompts)
    return f'{history_text}. Following these examples, generate a headline for the following article: "{article}". Headline:'

# =========================
# Chat prompt builder（无 system，只 user）
# =========================
def build_chat_prompt(tokenizer, user_prompt: str) -> str:
    messages = [
        {"role": "user", "content": user_prompt},
    ]
    chat_text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return chat_text

# =========================
# Encoding（chat 模式）
# =========================
def encode_with_labels(tokenizer, user_prompt: str, answer: str, max_length: int):
    """
    chat 模式编码：
      chat_prompt(user) + answer
    chat_prompt 部分 labels = -100，只对 answer tokens 计算 loss。
    """
    chat_prompt = build_chat_prompt(tokenizer, user_prompt)

    ctx_ids = tokenizer(chat_prompt, add_special_tokens=False)["input_ids"]
    ans_ids = tokenizer(f" {answer}", add_special_tokens=False)["input_ids"]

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
# Loss
# =========================
def compute_log_prob(logits, labels, ignore_index=-100, length_normalize=True):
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
    log_prob_sum = torch.zeros(B, device=logits.device)
    token_count = torch.zeros(B, device=logits.device)
    
    log_prob_sum.index_add_(0, sample_ids, log_probs_valid)
    token_count.index_add_(0, sample_ids, torch.ones_like(log_probs_valid))
    
    if length_normalize:
        token_count = torch.clamp(token_count, min=1.0)
        log_prob_sum = log_prob_sum / token_count
    
    return log_prob_sum

def preference_loss(card_model, pos_ids, pos_labels, pos_user_ids,
                    neg_ids, neg_labels, neg_user_ids,
                    beta, top_k, pad_token_id, ignore_index=-100, length_normalize=True):
    device = pos_ids.device
    pos_attn = (pos_ids != pad_token_id).long()
    neg_attn = (neg_ids != pad_token_id).long()
    
    pos_logits, _ = card_model(pos_ids, pos_attn, pos_user_ids, pos_labels, beta, top_k)
    neg_logits, _ = card_model(neg_ids, neg_attn, neg_user_ids, neg_labels, beta, top_k)
    
    logp_pos = compute_log_prob(pos_logits, pos_labels, ignore_index, length_normalize)
    logp_neg = compute_log_prob(neg_logits, neg_labels, ignore_index, length_normalize)
    
    diff = logp_pos - logp_neg
    loss = -torch.log(torch.sigmoid(diff + 1e-8)).mean()
    return loss

# =========================
# 生成（chat 模式 + greedy）
# =========================
def generate_with_card_debug(card_model, tokenizer, user_prompt: str, device,
                             max_new_tokens: int, beta=0.0, top_k=None, user_idx=None):
    """
    使用 CARD 生成（chat 模式 + greedy）
    - baseline: beta=0.0, user_idx=None
    - personalized: beta>0, user_idx=new_user_idx
    """
    card_model.eval()
    
    chat_prompt = build_chat_prompt(tokenizer, user_prompt)

    inputs = tokenizer(chat_prompt, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    attention_mask = (input_ids != tokenizer.pad_token_id).long()
    
    prompt_len = input_ids.shape[1]
    generated = input_ids.clone()
    
    debug_info = {
        "delta_logits_mean": [],
        "delta_logits_max": [],
        "top_k_used": [],
    }
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            use_steering = (user_idx is not None) and (beta > 0)

            if use_steering:
                user_ids = torch.tensor([user_idx], dtype=torch.long, device=device)
                logits, delta = card_model(
                    generated,
                    attention_mask,
                    user_ids,
                    None,
                    beta,
                    top_k,
                    return_correction=True,
                )

                if delta is not None:
                    delta_last = delta[0, -1, :]
                    debug_info["delta_logits_mean"].append(delta_last.abs().mean().item())
                    debug_info["delta_logits_max"].append(delta_last.abs().max().item())
                    debug_info["top_k_used"].append((delta_last != 0).sum().item())
            else:
                logits, _ = card_model(
                    generated,
                    attention_mask,
                    None,
                    None,
                    0.0,
                    None,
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
    out = out.strip().split("\n")[0].strip()
    
    for marker in ["(", "["]:
        if marker in out:
            pos = out.find(marker)
            if pos > 10:
                out = out[:pos].strip()
                break
    
    return out, debug_info

# =========================
# 数据加载：拆 train / eval history
# =========================
def load_lamp4_data_with_split(data_path: str, num_users: int = None, train_history: int = 10):
    """
    加载 LaMP-4 dev questions:
      - 为每个 user (id) 提取 profile
      - 划分前 train_history 条为 train_profile，后面为 eval_profile（本脚本不再使用 eval_profile 进行评估）
    """
    print(f"📥 加载数据: {data_path}")
    
    with open(data_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    
    questions = raw["questions"] if isinstance(raw, dict) and "questions" in raw else raw
    
    user_data: Dict[str, Any] = {}
    for q in questions:
        uid = str(q["id"])
        profile = q.get("profile", [])
        
        if len(profile) < train_history:
            continue
        
        processed_profile = []
        for hist in profile:
            title = hist.get("title", "")
            text = hist.get("text", "")
            if title and text:
                processed_profile.append({"title": title, "text": text})
        
        if len(processed_profile) < train_history:
            continue
        
        train_profile = processed_profile[:train_history]
        eval_profile = processed_profile[train_history:]
        
        user_data[uid] = {
            "question_id": uid,
            "train_profile": train_profile,
            "eval_profile": eval_profile,  # 不再用于训练，只保留调试信息
        }
    
    print(f"✅ 加载 {len(user_data)} 个用户（至少 {train_history} 条历史）")
    
    if num_users and len(user_data) > num_users:
        import random
        random.seed(42)
        selected = random.sample(list(user_data.keys()), num_users)
        user_data = {uid: user_data[uid] for uid in selected}
        print(f"✅ 随机选择 {num_users} 个用户")
    
    print(f"\n🔍 调试：检查前2个用户的数据...")
    for i, (uid, data) in enumerate(list(user_data.items())[:2]):
        print(f"\n  用户 {i+1}: {uid}")
        print(f"    训练历史: {len(data['train_profile'])} 条")
        for j, h in enumerate(data["train_profile"][:2]):
            print(f"      训练历史{j}: {h['title'][:50]}...")
        print(f"    评估历史: {len(data['eval_profile'])} 条")
    
    return user_data

# =========================
# 主流程
# =========================
def main():
    parser = argparse.ArgumentParser(description="LaMP-4 新用户适配并在 dev 主问题上评估（chat 模式）")
    parser.add_argument("--test-data", type=str, required=True,
                        help="LaMP-4 dev questions JSON（带 profile 和 input）")
    parser.add_argument("--outputs-data", type=str, required=True,
                        help="LaMP-4 dev outputs JSON（golds）")
    parser.add_argument("--cluster-info", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--lora-dir", type=str, required=True)
    parser.add_argument("--card-dir", type=str, required=True)
    parser.add_argument("--output-path", type=str, required=True)
    parser.add_argument("--num-users", type=int, default=None,
                        help="最多评估多少个用户（缺省则用所有有足够历史的用户）")
    parser.add_argument("--train-history", type=int, default=10)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-2)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0,
                        help="CARD steering 的 top-k；<=0 表示关闭")
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    
    args = parser.parse_args()
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print("\n" + "=" * 80)
    print("🚀 LaMP-4 新用户适配并在 dev 主问题上评估（chat 模式）")
    print("=" * 80)
    print(f"✅ 用前 {args.train_history} 条历史训练 λ_u")
    print(f"✅ 在 dev 主问题 (input→gold) 上评估 baseline vs CARD")
    print("=" * 80)
    
    effective_top_k = args.top_k if args.top_k and args.top_k > 0 else None
    
    # 加载 questions / outputs 以便获取主问题的 article 和 gold
    print(f"\n📥 加载 dev questions: {args.test_data}")
    with open(args.test_data, "r", encoding="utf-8") as f:
        raw_q = json.load(f)
    questions = raw_q["questions"] if isinstance(raw_q, dict) and "questions" in raw_q else raw_q
    id2question = {str(q["id"]): q for q in questions}
    
    print(f"📥 加载 dev outputs: {args.outputs_data}")
    with open(args.outputs_data, "r", encoding="utf-8") as f:
        raw_out = json.load(f)
    if isinstance(raw_out, dict) and "golds" in raw_out:
        outputs_list = raw_out["golds"]
    elif isinstance(raw_out, list):
        outputs_list = raw_out
    else:
        raise ValueError("outputs_data 格式不正确（需要 list 或带 'golds' 字段的 dict）")
    id2gold = {str(o["id"]): o["output"] for o in outputs_list}
    
    # 读取 training 历史 (profile) 并做 user 过滤
    user_data = load_lamp4_data_with_split(args.test_data, args.num_users, args.train_history)
    
    centroids = load_centroids(args.cluster_info)
    
    print("\n📦 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id
    
    print("\n📦 加载 SentenceTransformer (residual style)...")
    st_model = SentenceTransformer("all-mpnet-base-v2", device=str(device))
    
    print("\n🧠 为每个用户分配 cluster...")
    from collections import defaultdict
    user_to_cluster: Dict[str, int] = {}
    cluster_to_users = defaultdict(list)
    for uid, data in user_data.items():
        if uid not in id2question or uid not in id2gold:
            continue  # 略过没有主问题或 gold 的用户
        emb = embed_profile_lamp4(st_model, data["train_profile"])
        cid = assign_cluster(emb, centroids)
        user_to_cluster[uid] = cid
        cluster_to_users[cid].append(uid)
    
    for cid, users in sorted(cluster_to_users.items()):
        print(f"  Cluster {cid}: {len(users)} 个用户")
    
    current_cluster_id = None
    current_card_model = None
    
    def load_card_model(cid: int):
        nonlocal current_cluster_id, current_card_model
        
        if current_cluster_id == cid and current_card_model is not None:
            return current_card_model
        
        if current_card_model is not None:
            print(f"  🗑️ 释放 Cluster {current_cluster_id} 的模型")
            del current_card_model
            torch.cuda.empty_cache()
            gc.collect()
        
        print(f"\n📦 加载 Cluster {cid} 的 CARD...")
        
        base = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )
        
        lora_path = os.path.join(args.lora_dir, f"cluster_{cid}")
        if os.path.exists(lora_path):
            base = PeftModel.from_pretrained(base, lora_path)
            print(f"  ✅ LoRA 加载")
        
        card_path = os.path.join(args.card_dir, f"cluster_{cid}", "card_parameters.pt")
        if not os.path.exists(card_path):
            raise FileNotFoundError(f"CARD 参数不存在: {card_path}")
        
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
        
        card_model.to(device)
        print(f"  ✅ CARD 加载完成（训练集用户数: {cfg['num_users']}）")
        
        current_cluster_id = cid
        current_card_model = card_model
        
        return card_model
    
    results = []
    
    print("\n🚀 开始适配和评估...")
    print(f"  epochs = {args.epochs}, lr = {args.lr}, beta = {args.beta}, top_k = {effective_top_k}")
    print()
    
    for cid in sorted(cluster_to_users.keys()):
        users_in_cluster = cluster_to_users[cid]
        
        print(f"\n{'=' * 80}")
        print(f"📌 处理 Cluster {cid} 的 {len(users_in_cluster)} 个用户")
        print(f"{'=' * 80}")
        
        card_model = load_card_model(cid)
        
        for user_idx_in_cluster, uid in enumerate(users_in_cluster):
            data = user_data[uid]
            
            print(f"\n👤 用户 {user_idx_in_cluster+1}/{len(users_in_cluster)}: {uid}")
            print(f"   训练历史={len(data['train_profile'])}条")
            
            train_profile = data["train_profile"]
            
            # 为新用户扩展 λ_u
            old_weight = card_model.user_embeddings.weight
            old_num_users, dim = old_weight.shape
            new_user_idx = old_num_users
            
            new_emb = torch.nn.Embedding(old_num_users + 1, dim, dtype=old_weight.dtype).to(device)
            with torch.no_grad():
                new_emb.weight[:old_num_users] = old_weight.data.clone()
                new_emb.weight[old_num_users:].zero_()
            
            lambda_before = new_emb.weight[new_user_idx].clone()
            
            old_emb = card_model.user_embeddings
            card_model.user_embeddings = new_emb
            
            print(f"\n  🔧 训练 λ_u（使用前 {len(train_profile)} 条训练历史）...")
            
            # 构造偏好对：正样本=历史标题（y_pos），负样本=仅 LoRA 生成的标题（y_neg）
            pref_data = []
            card_model.eval()
            
            for target_idx in range(len(train_profile)):
                target = train_profile[target_idx]
                context = [train_profile[i] for i in range(len(train_profile)) if i != target_idx]
                
                user_prompt = build_prompt_lamp4(target["text"], context)
                y_pos = target["title"]
                
                # 负例：仅 LoRA（不带 CARD）在 chat 模式下的生成
                chat_prompt = build_chat_prompt(tokenizer, user_prompt)
                inputs_temp = tokenizer(chat_prompt, return_tensors="pt").to(device)
                with torch.no_grad():
                    out_temp = card_model.base_model.generate(
                        **inputs_temp,
                        max_new_tokens=args.max_new_tokens,
                        temperature=0.0,
                        top_p = 1,
                        do_sample=False,
                        pad_token_id=pad_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                    )
                gen_ids = out_temp[0][inputs_temp["input_ids"].shape[1]:]
                y_neg = tokenizer.decode(gen_ids, skip_special_tokens=True)
                y_neg = y_neg.strip().split("\n")[0].strip()
                
                pref_data.append((user_prompt, y_pos, y_neg))
            
            # 只训练 λ_u
            for p in card_model.parameters():
                p.requires_grad = False
            card_model.user_embeddings.weight.requires_grad = True
            card_model.train()
            
            optimizer = torch.optim.AdamW(
                [{"params": [card_model.user_embeddings.weight], "lr": args.lr}]
            )
            
            for ep in range(1, args.epochs + 1):
                total_loss = 0.0
                num_batches = 0
                
                for i in range(0, len(pref_data), args.batch_size):
                    batch = pref_data[i : i + args.batch_size]
                    
                    pos_ids_list = []
                    pos_labels_list = []
                    neg_ids_list = []
                    neg_labels_list = []
                    
                    for user_prompt, y_pos, y_neg in batch:
                        pos_ids, pos_labels = encode_with_labels(
                            tokenizer, user_prompt, y_pos, args.max_length
                        )
                        neg_ids, neg_labels = encode_with_labels(
                            tokenizer, user_prompt, y_neg, args.max_length
                        )
                        
                        pos_ids_list.append(pos_ids)
                        pos_labels_list.append(pos_labels)
                        neg_ids_list.append(neg_ids)
                        neg_labels_list.append(neg_labels)
                    
                    pos_ids = torch.stack(pos_ids_list).to(device)
                    pos_labels = torch.stack(pos_labels_list).to(device)
                    neg_ids = torch.stack(neg_ids_list).to(device)
                    neg_labels = torch.stack(neg_labels_list).to(device)
                    
                    user_ids = torch.full(
                        (pos_ids.size(0),),
                        new_user_idx,
                        dtype=torch.long,
                        device=device,
                    )
                    
                    optimizer.zero_grad()
                    
                    loss = preference_loss(
                        card_model,
                        pos_ids,
                        pos_labels,
                        user_ids,
                        neg_ids,
                        neg_labels,
                        user_ids,
                        args.beta,
                        effective_top_k,
                        pad_token_id,
                    )
                    
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        card_model.user_embeddings.weight, max_norm=1.0
                    )
                    optimizer.step()
                    
                    total_loss += loss.item()
                    num_batches += 1
                
                avg_loss = total_loss / max(num_batches, 1)
                if ep == 1 or ep == args.epochs:
                    print(f"    Epoch {ep} - loss = {avg_loss:.4f}")
            
            # 查看 λ_u 更新量
            lambda_after = card_model.user_embeddings.weight[new_user_idx]
            lambda_diff = (lambda_after - lambda_before).abs()
            lambda_mean_change = lambda_diff.mean().item()
            lambda_max_change = lambda_diff.max().item()
            
            print(f"    🔍 λ_u 更新: mean={lambda_mean_change:.6f}, max={lambda_max_change:.6f}")
            
            # 在 dev 主问题上评估：article=questions[uid]['input'], gold=id2gold[uid]
            q = id2question[uid]
            article = q["input"]
            gold = id2gold[uid]
            
            print(f"\n  📊 在 dev 主问题上评估用户 {uid}")
            print(f"    文章前80字: {article[:80]}...")
            print(f"    GT 标题: {gold}")
            
            user_prompt = build_prompt_lamp4(article, train_profile)
            
            baseline, _ = generate_with_card_debug(
                card_model,
                tokenizer,
                user_prompt,
                device,
                args.max_new_tokens,
                beta=0.0,
                top_k=None,
                user_idx=None,
            )
            
            personalized, debug_info = generate_with_card_debug(
                card_model,
                tokenizer,
                user_prompt,
                device,
                args.max_new_tokens,
                beta=args.beta,
                top_k=effective_top_k,
                user_idx=new_user_idx,
            )
            
            if debug_info["delta_logits_mean"]:
                print(
                    f"    Delta logits: mean={np.mean(debug_info['delta_logits_mean']):.4f}"
                )
            
            print(f"    [LoRA]: {baseline}")
            print(f"    [CARD]: {personalized}")
            if baseline == personalized:
                print("    ⚠️ LoRA 与 CARD 输出完全相同")
            else:
                print("    ✅ LoRA 与 CARD 有差异")
            
            results.append(
                {
                    "user_id": uid,
                    "cluster_id": cid,
                    "article_snippet": article[:120],
                    "ground_truth": gold,
                    "baseline": baseline,
                    "personalized": personalized,
                    "lambda_mean_change": lambda_mean_change,
                }
            )
            
            # 恢复原始 user_embeddings（不污染下一个用户）
            card_model.user_embeddings = old_emb
    
    print(f"\n💾 保存到: {args.output_path}")
    os.makedirs(os.path.dirname(args.output_path) or ".", exist_ok=True)
    
    with open(args.output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"✅ 完成: {len(results)} 条评估样本")
    
    same_count = sum(1 for r in results if r["baseline"] == r["personalized"])
    print(f"\n📊 统计:")
    print(f"  总样本数: {len(results)}")
    if results:
        print(f"  LoRA=CARD: {same_count} ({same_count/len(results)*100:.1f}%)")
    print("🎉 Done!")


if __name__ == "__main__":
    main()
