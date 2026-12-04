#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
score_lamp_results_rouge_meteor.py

对 CARD 推理结果（baseline vs personalized）计算：
  - ROUGE-1 (F1)
  - ROUGE-L (F1)
  - METEOR

输入 JSON 格式示例（run_lamp*_card_new_users_infer_only.py 输出）：
[
  {
    "user_id": "604123",
    "cluster_id": 0,
    "input_snippet": "...",
    "ground_truth": "got a busy day today.. but i'm bored right now ",
    "baseline": "some tweet ...",
    "personalized": "some tweet ..."
  },
  ...
]

用法示例：

python score_lamp_results_rouge_meteor.py \
  --results-json  /opt/tiger/PLLM2.0/card_new_users/lamp7_new_users_dev_results_8.json

可选：
  --max-samples 500       # 只评估前 500 条（防止 METEOR 太慢）
  --save-details path.json  # 把每条样本的 r1/rl/meteor 明细也存成 JSON
"""

import json
import argparse
from typing import List, Dict, Any, Optional

import numpy as np
from tqdm import tqdm

from rouge_score import rouge_scorer
from nltk.translate.meteor_score import single_meteor_score

# 如果你本地没下过 NLTK 数据，可以打开下面两行（第一次会联网下载）
# import nltk
# nltk.download("wordnet", quiet=True); nltk.download("omw-1.4", quiet=True)


def normalize_text(s: str) -> str:
    """简单清洗：strip + lower。可以按需要自定义。"""
    if not s:
        return ""
    return " ".join(s.strip().split()).lower()


def load_results(path: str) -> List[Dict[str, Any]]:
    print(f"📥 加载结果: {path}")
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    print(f"✅ 样本数: {len(data)}")
    return data


def compute_metrics(
    results: List[Dict[str, Any]],
    max_samples: Optional[int] = None,
) -> Dict[str, Any]:
    """
    返回 {
      "baseline": { "rouge1": ..., "rougeL": ..., "meteor": ... },
      "personalized": { ... },
      "details": [ per-sample 明细 ]
    }
    """
    if max_samples is not None:
        results = results[:max_samples]
        print(f"⚠️ 只评估前 {len(results)} 个样本 (max_samples={max_samples})")

    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

    base_r1, base_rl, base_met = [], [], []
    pers_r1, pers_rl, pers_met = [], [], []
    details = []

    print("🧮 逐条计算 ROUGE / METEOR ...")
    for r in tqdm(results, ncols=80):
        gt = normalize_text(r.get("ground_truth", ""))
        b = normalize_text(r.get("baseline", ""))
        p = normalize_text(r.get("personalized", ""))

        if not gt:
            continue

        # baseline
        bs = scorer.score(gt, b)
        b_r1 = bs["rouge1"].fmeasure
        b_rl = bs["rougeL"].fmeasure
        try:
            b_met = single_meteor_score(gt, b)
        except Exception:
            b_met = 0.0

        # personalized
        ps = scorer.score(gt, p)
        p_r1 = ps["rouge1"].fmeasure
        p_rl = ps["rougeL"].fmeasure
        try:
            p_met = single_meteor_score(gt, p)
        except Exception:
            p_met = 0.0

        base_r1.append(b_r1)
        base_rl.append(b_rl)
        base_met.append(b_met)

        pers_r1.append(p_r1)
        pers_rl.append(p_rl)
        pers_met.append(p_met)

        details.append(
            {
                "user_id": r.get("user_id"),
                "cluster_id": r.get("cluster_id"),
                "ground_truth": r.get("ground_truth", ""),
                "baseline": r.get("baseline", ""),
                "personalized": r.get("personalized", ""),
                "baseline_r1": b_r1,
                "baseline_rl": b_rl,
                "baseline_meteor": b_met,
                "personalized_r1": p_r1,
                "personalized_rl": p_rl,
                "personalized_meteor": p_met,
                "delta_r1": p_r1 - b_r1,
                "delta_rl": p_rl - b_rl,
                "delta_meteor": p_met - b_met,
            }
        )

    if not base_r1:
        print("⚠️ 没有有效样本（可能 ground_truth 为空），返回空结果")
        return {
            "baseline": {"rouge1": 0, "rougeL": 0, "meteor": 0},
            "personalized": {"rouge1": 0, "rougeL": 0, "meteor": 0},
            "details": details,
        }

    def agg(xs: List[float]) -> Dict[str, float]:
        return {
            "mean": float(np.mean(xs)),
            "median": float(np.median(xs)),
            "std": float(np.std(xs)),
        }

    metrics = {
        "baseline": {
            "rouge1": agg(base_r1),
            "rougeL": agg(base_rl),
            "meteor": agg(base_met),
        },
        "personalized": {
            "rouge1": agg(pers_r1),
            "rougeL": agg(pers_rl),
            "meteor": agg(pers_met),
        },
        "details": details,
    }
    return metrics


def pretty_print_summary(metrics: Dict[str, Any]):
    print("\n=================== 统计结果 ===================")
    b = metrics["baseline"]
    p = metrics["personalized"]

    def fmt(m):
        return f"{m['mean']:.4f} (med={m['median']:.4f}, std={m['std']:.4f})"

    print("\n[Baseline]")
    print(f"  ROUGE-1 : {fmt(b['rouge1'])}")
    print(f"  ROUGE-L : {fmt(b['rougeL'])}")
    print(f"  METEOR  : {fmt(b['meteor'])}")

    print("\n[Personalized]")
    print(f"  ROUGE-1 : {fmt(p['rouge1'])}")
    print(f"  ROUGE-L : {fmt(p['rougeL'])}")
    print(f"  METEOR  : {fmt(p['meteor'])}")

    print("\n[提升 (Personalized - Baseline)]")
    print(
        f"  ΔROUGE-1 : {p['rouge1']['mean'] - b['rouge1']['mean']:+.4f}"
    )
    print(
        f"  ΔROUGE-L : {p['rougeL']['mean'] - b['rougeL']['mean']:+.4f}"
    )
    print(
        f"  ΔMETEOR  : {p['meteor']['mean'] - b['meteor']['mean']:+.4f}"
    )
    print("===============================================\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-json", type=str, required=True,
                        help="run_lamp*_card_new_users_infer_only.py 生成的结果 JSON 文件")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="最多评估多少条（None 表示全部）")
    parser.add_argument("--save-details", type=str, default=None,
                        help="如指定，保存每条样本的详细分数到该 JSON 文件")
    args = parser.parse_args()

    results = load_results(args.results_json)
    metrics = compute_metrics(results, max_samples=args.max_samples)
    pretty_print_summary(metrics)

    if args.save_details is not None:
        out_path = args.save_details
        print(f"💾 保存详细 per-sample 结果到: {out_path}")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(metrics["details"], f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
