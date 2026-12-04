#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_card_user_vectors_lamp7.py - LaMP-7 Tweet Paraphrase 版本

✅ 完全沿用原来 LaMP-4 的优化逻辑：
    - max_length → self.max_length
    - 预先 tokenize，避免重复计算
    - 动态 padding，节省显存和计算
    - collate_fn 不重复返回 user_id
    - chat 模式：使用 apply_chat_template(user)，enable_thinking=False

偏好数据格式（来自 preference_lamp7）：
    {
      "xn": prompt,          # user prompt（history + input）
      "y1n": gold tweet,     # gold paraphrase
      "y2n": lora tweet,     # cluster 生成 paraphrase
      "in": question_id,
      "cluster": cluster_id,
      "An": 1,
      "target_idx": 0
    }
"""
import json
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import os
import argparse
import sys
import random
from tqdm import tqdm
from functools import partial

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from card import CardLogitSteerModel, CardLogitSteerConfig, train_one_epoch


class PreferenceDataset(Dataset):
    """
    偏好对数据集 - LaMP-7 版本（tweet paraphrase）
    ✅ 预先 tokenize 所有数据
    ✅ 不做固定 padding（交给 collator）
    ✅ 使用 chat 模式（user），关闭思考模式 enable_thinking=False
    """
    def __init__(self, preference_data, tokenizer, max_length=2048):
        self.tokenizer = tokenizer
        self.max_length = max_length

        # 一个 "user" 对应一个 in（question_id）
        unique_users = sorted(set(item["in"] for item in preference_data))
        self.user_to_idx = {user: idx for idx, user in enumerate(unique_users)}
        self.num_users = len(unique_users)

        print(f"✅ 偏好对数量: {len(preference_data)}")
        print(f"✅ 用户数: {self.num_users}")

        # LaMP-7 tweet paraphrase 的简单 system 描述（只在日志里说明，用不用 system role 已经在训练时统一关掉）
        self.system_prompt = (
            "You are a helpful assistant that paraphrases text into natural, user-style tweets."
        )

        # ✅ 预先 tokenize 所有数据（chat 模式）
        print(f"🔄 预先 tokenize 所有数据 (chat 模式)...")
        self.tokenized_data = []

        for item in tqdm(preference_data, desc="Tokenizing", ncols=80):
            prompt_user = item["xn"]   # user 层 prompt（history + input）
            pos_text = item["y1n"]     # gold tweet（正例）
            neg_text = item["y2n"]     # LoRA tweet（负例）
            user_id = item["in"]

            # 1) 用 chat template 包成 user prompt
            messages = [
                {"role": "user", "content": prompt_user},
            ]
            chat_prompt = self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,   # assistant 起始位置
                enable_thinking=False,        # 关闭思考模式
            )

            # 2) tokenize chat prompt（条件前缀，不算 loss）
            prompt_ids = self.tokenizer(chat_prompt, add_special_tokens=False)["input_ids"]

            # 3) tokenize 正/负 tweet
            pos_ids = self.tokenizer(f" {pos_text}", add_special_tokens=False)["input_ids"]
            neg_ids = self.tokenizer(f" {neg_text}", add_special_tokens=False)["input_ids"]

            # 4) 构造正例序列
            pos_input_ids = prompt_ids + pos_ids
            pos_labels = [-100] * len(prompt_ids) + pos_ids

            # 5) 构造负例序列
            neg_input_ids = prompt_ids + neg_ids
            neg_labels = [-100] * len(prompt_ids) + neg_ids

            # 6) 截断
            if len(pos_input_ids) > self.max_length:
                pos_input_ids = pos_input_ids[: self.max_length]
                pos_labels = pos_labels[: self.max_length]

            if len(neg_input_ids) > self.max_length:
                neg_input_ids = neg_input_ids[: self.max_length]
                neg_labels = neg_labels[: self.max_length]

            self.tokenized_data.append(
                {
                    "pos_input_ids": pos_input_ids,
                    "pos_labels": pos_labels,
                    "neg_input_ids": neg_input_ids,
                    "neg_labels": neg_labels,
                    "user_idx": self.user_to_idx[user_id],
                }
            )

        print(f"✅ Tokenization 完成")

        # 统计长度分布
        lengths = [len(item["pos_input_ids"]) for item in self.tokenized_data]
        if lengths:
            print(f"📊 序列长度统计:")
            print(f"  最小: {min(lengths)}")
            print(f"  最大: {max(lengths)}")
            print(f"  平均: {sum(lengths) / len(lengths):.0f}")
            print(f"  中位数: {sorted(lengths)[len(lengths) // 2]}")
        else:
            print("⚠️ 没有样本长度可以统计")

    def __len__(self):
        return len(self.tokenized_data)

    def __getitem__(self, idx):
        """✅ 直接返回预先 tokenize 好的数据（不做 padding）"""
        return self.tokenized_data[idx]


def collate_fn_dynamic(batch, pad_token_id):
    """
    ✅ 动态 padding collator（LaMP-7 同 LaMP-4）
    """
    max_pos_len = max(len(item["pos_input_ids"]) for item in batch)
    max_neg_len = max(len(item["neg_input_ids"]) for item in batch)

    def pad(seq, target_len, value):
        return seq + [value] * (target_len - len(seq))

    pos_input_ids = []
    pos_labels = []
    neg_input_ids = []
    neg_labels = []
    user_ids = []

    for item in batch:
        pos_input_ids.append(pad(item["pos_input_ids"], max_pos_len, pad_token_id))
        pos_labels.append(pad(item["pos_labels"], max_pos_len, -100))
        neg_input_ids.append(pad(item["neg_input_ids"], max_neg_len, pad_token_id))
        neg_labels.append(pad(item["neg_labels"], max_neg_len, -100))
        user_ids.append(item["user_idx"])

    user_ids_tensor = torch.tensor(user_ids, dtype=torch.long)

    return (
        torch.tensor(pos_input_ids, dtype=torch.long),
        torch.tensor(pos_labels, dtype=torch.long),
        user_ids_tensor,
        torch.tensor(neg_input_ids, dtype=torch.long),
        torch.tensor(neg_labels, dtype=torch.long),
        user_ids_tensor,  # 正负例用同一个 user_ids
    )


def main():
    parser = argparse.ArgumentParser(description="训练CARD用户向量 - LaMP-7 Tweet Paraphrase 版本")
    parser.add_argument("--preference-data", type=str, required=True)
    parser.add_argument("--cluster-lora-path", type=str, required=True)
    parser.add_argument("--base-model", type=str, default="Qwen/Qwen3-8B")
    parser.add_argument("--output-dir", type=str, default="./card_models_lamp7")
    parser.add_argument("--projection-dim", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--beta", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--max-pairs-per-user", type=int, default=10)

    args = parser.parse_args()

    print("🚀 CARD 用户向量训练 - LaMP-7 Tweet Paraphrase (chat 模式)")
    print("=" * 80)
    print("✅ 预先 tokenize（避免重复计算）")
    print("✅ 动态 padding（节省显存和计算）")
    print("✅ user_id 不重复返回")
    print("✅ 学习率 = 1e-3")
    print("✅ 使用 chat template + enable_thinking=False")
    print("=" * 80)

    print(f"\n📁 加载偏好数据: {args.preference_data}")
    with open(args.preference_data, "r", encoding="utf-8") as f:
        preference_data = json.load(f)
    print(f"✅ 原始偏好对数量: {len(preference_data)}")

    # 限制每个用户最多 N 条
    max_pairs_per_user = args.max_pairs_per_user
    random.seed(42)

    user2items = {}
    for item in preference_data:
        uid = item["in"]
        user2items.setdefault(uid, []).append(item)

    filtered = []
    for uid, items in user2items.items():
        if len(items) > max_pairs_per_user:
            sampled = random.sample(items, max_pairs_per_user)
        else:
            sampled = items
        filtered.extend(sampled)

    print(f"✅ 每个用户最多 {max_pairs_per_user} 条后: {len(filtered)} 条")
    preference_data = filtered

    print("\n📦 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        print(f"✅ 设置 pad_token = eos_token")

    print(f"✅ pad_token_id: {tokenizer.pad_token_id}")

    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer.pad_token_id is None!")

    dataset = PreferenceDataset(preference_data, tokenizer, args.max_length)
    collate = partial(collate_fn_dynamic, pad_token_id=tokenizer.pad_token_id)

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate,
        num_workers=0,
    )

    print(f"\n📦 加载模型: {args.base_model}")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    if os.path.exists(args.cluster_lora_path):
        print(f"📦 加载 Cluster LoRA: {args.cluster_lora_path}")
        base_model = PeftModel.from_pretrained(base_model, args.cluster_lora_path)
        print(f"✅ LoRA 加载完成")
    else:
        print(f"⚠️ LoRA 路径不存在: {args.cluster_lora_path}")

    config = CardLogitSteerConfig(
        hidden_size=base_model.config.hidden_size,
        projection_dim=args.projection_dim,
        vocab_size=base_model.config.vocab_size,
        num_users=dataset.num_users,
        freeze_base_model=True,
    )

    print(f"\n📊 CARD 配置:")
    print(f"  hidden_size    = {config.hidden_size}")
    print(f"  projection_dim = {config.projection_dim}")
    print(f"  vocab_size     = {config.vocab_size}")
    print(f"  num_users      = {config.num_users}")

    card_model = CardLogitSteerModel(base_model, config)

    trainable = sum(p.numel() for p in card_model.parameters() if p.requires_grad)
    frozen = sum(p.numel() for p in card_model.parameters() if not p.requires_grad)

    print(f"\n📊 参数统计:")
    print(f"  可训练: {trainable:,}")
    print(f"  冻结: {frozen:,}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    card_model = card_model.to(device)
    print(f"✅ 模型已移动到: {device}")

    optimizer = torch.optim.AdamW(
        [
            {"params": card_model.proj.parameters(), "lr": args.learning_rate},
            {"params": card_model.vocab_map.parameters(), "lr": args.learning_rate},
            {"params": card_model.user_embeddings.parameters(), "lr": args.learning_rate},
        ]
    )

    print(f"\n🚀 开始训练")
    print(f"  epochs     = {args.epochs}")
    print(f"  batch_size = {args.batch_size}")
    print(f"  lr         = {args.learning_rate}")
    print(f"  beta       = {args.beta}")
    print(f"  top_k      = {args.top_k}")
    print(f"  样本数     = {len(dataset)}")

    num_iters_per_epoch = max(1, len(dataset) // args.batch_size)
    total_iters = num_iters_per_epoch * args.epochs
    print(f"  iterations/epoch = {num_iters_per_epoch}")
    print(f"  total iterations = {total_iters}")
    print()

    for epoch in range(1, args.epochs + 1):
        print("=" * 80, flush=True)
        print(f"Epoch {epoch}/{args.epochs}", flush=True)

        epoch_loss = train_one_epoch(
            model=card_model,
            data_loader=dataloader,
            optimizer=optimizer,
            device=device,
            tokenizer=tokenizer,
            beta=args.beta,
            top_k=args.top_k,
            ignore_index=-100,
        )

        print(f"  ✅ train_loss = {epoch_loss:.4f}\n", flush=True)

        if epoch_loss > 10.0:
            print(f"  ⚠️ Loss异常大（{epoch_loss:.2f}）", flush=True)

    print(f"\n💾 保存到: {args.output_dir}")
    os.makedirs(args.output_dir, exist_ok=True)

    save_path = os.path.join(args.output_dir, "card_parameters.pt")
    torch.save(
        {
            "proj": card_model.proj.state_dict(),
            "vocab_map": card_model.vocab_map.state_dict(),
            "user_embeddings": card_model.user_embeddings.state_dict(),
            "config": {
                "hidden_size": config.hidden_size,
                "projection_dim": config.projection_dim,
                "vocab_size": config.vocab_size,
                "num_users": config.num_users,
            },
            "user_to_idx": dataset.user_to_idx,
        },
        save_path,
    )

    config_path = os.path.join(args.output_dir, "card_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "hidden_size": config.hidden_size,
                "projection_dim": config.projection_dim,
                "vocab_size": config.vocab_size,
                "num_users": config.num_users,
                "user_to_idx": dataset.user_to_idx,
                "base_model": args.base_model,
                "cluster_lora_path": args.cluster_lora_path,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"✅ 参数已保存: {save_path}")
    print(f"✅ 配置已保存: {config_path}")
    print("\n🎉 训练完成！")


if __name__ == "__main__":
    main()
