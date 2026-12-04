#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Compute ROUGE-1 and ROUGE-L for CARD new-user results on LaMP-4.

Example:
python compute_rouge_lamp4_card.py \
  --input_json  /opt/tiger/PLLM2.0/card_new_users/lamp7_new_users_dev_results_8.json
"""

import json
import argparse
from pathlib import Path
from typing import List, Dict, Any

from rouge_score import rouge_scorer


def load_results(path: str) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")
    with p.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of result objects.")
    return data


def compute_rouge(
    data: List[Dict[str, Any]],
    scorer: rouge_scorer.RougeScorer,
):
    """
    Compute average ROUGE-1 and ROUGE-L F1 for baseline and personalized.
    """
    total_baseline_r1 = 0.0
    total_baseline_rl = 0.0
    total_person_r1 = 0.0
    total_person_rl = 0.0

    n = 0
    better_person = 0
    better_base = 0
    tie = 0

    for item in data:
        gold = str(item.get("ground_truth", "")).strip()
        baseline = str(item.get("baseline", "")).strip()
        personalized = str(item.get("personalized", "")).strip()

        if not gold:
            continue

        scores_base = scorer.score(gold, baseline)
        scores_person = scorer.score(gold, personalized)

        b_r1 = scores_base["rouge1"].fmeasure
        b_rl = scores_base["rougeL"].fmeasure
        p_r1 = scores_person["rouge1"].fmeasure
        p_rl = scores_person["rougeL"].fmeasure

        total_baseline_r1 += b_r1
        total_baseline_rl += b_rl
        total_person_r1 += p_r1
        total_person_rl += p_rl

        # Simple comparison using ROUGE-L
        if p_rl > b_rl:
            better_person += 1
        elif p_rl < b_rl:
            better_base += 1
        else:
            tie += 1

        n += 1

    if n == 0:
        raise ValueError("No valid examples with non-empty ground_truth found.")

    avg_baseline_r1 = total_baseline_r1 / n
    avg_baseline_rl = total_baseline_rl / n
    avg_person_r1 = total_person_r1 / n
    avg_person_rl = total_person_rl / n

    return {
        "num_examples": n,
        "baseline_rouge1": avg_baseline_r1,
        "baseline_rougeL": avg_baseline_rl,
        "personalized_rouge1": avg_person_r1,
        "personalized_rougeL": avg_person_rl,
        "better_personalized": better_person,
        "better_baseline": better_base,
        "tie": tie,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input_json",
        type=str,
        required=True,
        help="Path to lamp4_new_users_dev_results.json",
    )
    args = parser.parse_args()

    print(f"[data] Loading results from: {args.input_json}")
    data = load_results(args.input_json)

    scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
    stats = compute_rouge(data, scorer)

    print("\n========== ROUGE stats ==========")
    print(f"Num examples: {stats['num_examples']}")
    print(f"Baseline  ROUGE-1 F1: {stats['baseline_rouge1']:.4f}")
    print(f"Baseline  ROUGE-L F1: {stats['baseline_rougeL']:.4f}")
    print(f"Personal  ROUGE-1 F1: {stats['personalized_rouge1']:.4f}")
    print(f"Personal  ROUGE-L F1: {stats['personalized_rougeL']:.4f}")
    print("---------------------------------")
    print(f"Personalized > Baseline (RL): {stats['better_personalized']}")
    print(f"Baseline    > Personalized (RL): {stats['better_baseline']}")
    print(f"Tie (RL): {stats['tie']}")


if __name__ == "__main__":
    main()
