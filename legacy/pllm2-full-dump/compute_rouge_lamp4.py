#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
compute_rouge_lamp4.py

Compute ROUGE-1 and ROUGE-L (F1) on a JSON predictions file of the form:

[
  {
    "gold": "reference headline",
    "prediction": "model headline",
    ...
  },
  ...
]

Usage:

python compute_rouge_lamp4.py \
  --input /opt/tiger/PLLM2.0/results_lamp4_cluster12_lora_vllm.json
"""

import json
import argparse
from typing import List, Dict, Any

from rouge_score import rouge_scorer
from tqdm import tqdm


def load_predictions(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError(f"Input JSON must be a list, got {type(data)}")
    return data


def compute_rouge(
    records: List[Dict[str, Any]],
    ref_key: str = "gold",
    pred_key: str = "prediction",
) -> Dict[str, float]:
    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)

    total_r1_f = 0.0
    total_rl_f = 0.0
    count = 0

    for rec in tqdm(records, desc="Computing ROUGE"):
        ref = str(rec.get(ref_key, "") or "").strip()
        pred = str(rec.get(pred_key, "") or "").strip()

        if ref == "" and pred == "":
            continue  # skip completely empty pairs

        scores = scorer.score(ref, pred)
        total_r1_f += scores["rouge1"].fmeasure
        total_rl_f += scores["rougeL"].fmeasure
        count += 1

    if count == 0:
        return {"rouge1_f": 0.0, "rougeL_f": 0.0, "count": 0}

    return {
        "rouge1_f": total_r1_f / count,
        "rougeL_f": total_rl_f / count,
        "count": count,
    }


def main():
    parser = argparse.ArgumentParser(description="Compute ROUGE-1 and ROUGE-L on LaMP-4 style predictions JSON.")
    parser.add_argument("--input", type=str, required=True, help="Path to predictions JSON file.")
    parser.add_argument("--ref_key", type=str, default="gold", help="Key for reference text in each record.")
    parser.add_argument("--pred_key", type=str, default="prediction", help="Key for prediction text in each record.")

    args = parser.parse_args()

    records = load_predictions(args.input)
    metrics = compute_rouge(records, ref_key=args.ref_key, pred_key=args.pred_key)

    print("\n=== ROUGE results ===")
    print(f"Count      : {metrics['count']}")
    print(f"ROUGE-1 F1 : {metrics['rouge1_f']:.4f}")
    print(f"ROUGE-L F1 : {metrics['rougeL_f']:.4f}")


if __name__ == "__main__":
    main()
