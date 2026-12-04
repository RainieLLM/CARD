#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
从 lamp7_cluster_XX_chat_vllm_preds.json 里分别计算：
- Base vs GT 的 ROUGE-1 / ROUGE-L / METEOR
- LoRA vs GT 的 ROUGE-1 / ROUGE-L / METEOR
"""

import json
import argparse
from statistics import mean

from rouge_score import rouge_scorer
from nltk.translate.meteor_score import single_meteor_score


def simple_tokenize(text: str):
    """非常简单的 token 化：按空格切分."""
    if text is None:
        return []
    text = text.strip()
    if not text:
        return []
    return text.split()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--pred-json",
        type=str,
        required=True,
        help="例如: lamp7_cluster_0_chat_vllm_preds.json",
    )
    args = parser.parse_args()

    print(f"📥 加载预测文件: {args.pred_json}")
    with open(args.pred_json, "r") as f:
        data = json.load(f)

    print(f"✅ 样本数: {len(data)}")

    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

    base_r1, base_rL, base_m = [], [], []
    lora_r1, lora_rL, lora_m = [], [], []

    for item in data:
        gt = item["ground_truth"]
        base_out = item["base_output"]
        lora_out = item["lora_output"]

        # --- ROUGE（gt 是 reference, out 是 prediction）---
        base_scores = scorer.score(gt, base_out)
        lora_scores = scorer.score(gt, lora_out)

        base_r1.append(base_scores["rouge1"].fmeasure)
        base_rL.append(base_scores["rougeL"].fmeasure)
        lora_r1.append(lora_scores["rouge1"].fmeasure)
        lora_rL.append(lora_scores["rougeL"].fmeasure)

        # --- METEOR: 需要预分词 list[str] ---
        gt_tok = simple_tokenize(gt)
        base_tok = simple_tokenize(base_out)
        lora_tok = simple_tokenize(lora_out)

        # NLTK 现在要求 Iterable[str]，传 list 就安全
        base_m.append(float(single_meteor_score(gt_tok, base_tok)))
        lora_m.append(float(single_meteor_score(gt_tok, lora_tok)))

    def avg(xs):
        return mean(xs) if xs else 0.0

    print("\n" + "=" * 80)
    print("📊 Metrics from prediction JSON")
    print("=" * 80)

    print("\n🤖 Base Model:")
    print(f"  ROUGE-1: {avg(base_r1):.4f}")
    print(f"  ROUGE-L: {avg(base_rL):.4f}")
    print(f"  METEOR : {avg(base_m):.4f}")

    print("\n🎯 LoRA Model:")
    print(f"  ROUGE-1: {avg(lora_r1):.4f}")
    print(f"  ROUGE-L: {avg(lora_rL):.4f}")
    print(f"  METEOR : {avg(lora_m):.4f}")

    print("\n📈 提升 (LoRA - Base)：")
    print(f"  ROUGE-1: {avg(lora_r1) - avg(base_r1):+.4f}")
    print(f"  ROUGE-L: {avg(lora_rL) - avg(base_rL):+.4f}")
    print(f"  METEOR : {avg(lora_m)  - avg(base_m):+.4f}")
    print("=" * 80)


if __name__ == "__main__":
    main()
