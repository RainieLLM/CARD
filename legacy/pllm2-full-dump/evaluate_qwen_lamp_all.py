#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
evaluate_qwen_lamp_all.py
====================================
支持 LaMP-1/2/3/4/5/7 (time 版) 的三种设置：

1. Zero-shot:
   - 不看 profile，不做检索；
   - 使用你 JSON 里的 prompt 模板。

2. RAG (BM25, k=1):
   - 对当前样本，从它的 profile 里用 BM25 检索 1 条 history（如果不足就全用）；
   - 用 retrieval_history 风格拼 few-shot，再接当前样本的 prompt。

3. RAG (Contriever, k=1):
   - 同上，但相似度用 Contriever embedding 计算；
   - 需要你提供 --retrieval-model（比如本地 contriever ckpt）。

Metrics:
- Task 1 / 2: accuracy + macro F1
- Task 3 / 4 / 5 / 7: ROUGE-1 / ROUGE-L
- Task 4 / 5 / 7: 额外 METEOR

长度设定对齐你给的脚本：
- generation_max_length = 128 → 默认 max_new_tokens=128
- generation_num_beams = 4    → num_beams=4, do_sample=False
- num_retrieved = 1           → RAG 检索 k=1
"""

import json
import os
import argparse
from typing import List, Dict, Any, Literal, Optional

import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
from tqdm import tqdm
from rouge_score import rouge_scorer
from sklearn.metrics import accuracy_score, f1_score

# METEOR
try:
    from nltk.translate.meteor_score import meteor_score as nltk_meteor_score
    HAS_NLTK_METEOR = True
except ImportError:
    HAS_NLTK_METEOR = False

# BM25
try:
    from rank_bm25 import BM25Okapi
    HAS_BM25 = True
except ImportError:
    HAS_BM25 = False


RagMode = Literal["none", "rag-bm25", "rag-contriever"]


# =========================
#  Task 配置（prompt & metric）
# =========================

TASK_CONFIG = {
    1: {
        "name": "LaMP-1 Movie Tagging",
        "type": "clf",  # 分类：accuracy + F1
        "prompt_template": (
            "Which tag does this movie relate to among the following tags? "
            "Just answer with the tag name without further explanation. "
            "tags: [sci-fi, based on a book, comedy, action, twist ending, "
            "dystopia, dark comedy, classic, psychology, fantasy, romance, "
            "thought-provoking, social commentary, violence, true story]\n "
            "description: {} tag:"
        ),
        "labels": [
            "sci-fi",
            "based on a book",
            "comedy",
            "action",
            "twist ending",
            "dystopia",
            "dark comedy",
            "classic",
            "psychology",
            "fantasy",
            "romance",
            "thought-provoking",
            "social commentary",
            "violence",
            "true story",
        ],
        "use_meteor": False,
        "supports_rag": False,
    },
    2: {
        "name": "LaMP-2 Citation",
        "type": "clf",
        "prompt_template": (
            "Identify the most relevant reference for the listed publication "
            "by the researcher. Select the reference paper that is most "
            "closely related to the researcher's work.\n"
            "paper title: {} reference:"
        ),
        "labels": None,
        "use_meteor": False,
        "supports_rag": False,
    },
    3: {
        "name": "LaMP-3 News Categorization",
        "type": "gen",
        "prompt_template": (
            "Which category does this article relate to among the following categories? "
            "Just answer with the category name without further explanation. "
            "categories: [travel, education, parents, style & beauty, entertainment, "
            "food & drink, science & technology, business, sports, healthy living, "
            "women, politics, crime, culture & arts, religion]\n "
            "article: {} category:"
        ),
        "use_meteor": False,
        "supports_rag": False,
    },
    4: {
        "name": "LaMP-4 News Headline",
        "type": "gen",
        "prompt_template": (
            "Generate a headline for the following article.\n"
            "article: {} headline:"
        ),
        "use_meteor": True,
        "supports_rag": True,
    },
    5: {
        "name": "LaMP-5 Scholarly Title",
        "type": "gen",
        "prompt_template": (
            "Generate a title for the following abstract of a paper.\n"
            " abstract: {} title:"
        ),
        "use_meteor": True,
        "supports_rag": True,
    },
    7: {
        "name": "LaMP-7 Tweet Paraphrase",
        "type": "gen",
        "prompt_template": (
            "Paraphrase the following text into tweet without any explanation "
            "before or after it.\n text: {} tweet:"
        ),
        "use_meteor": True,
        "supports_rag": True,
    },
}


# =========================
#  数据加载（questions + outputs）
# =========================

def load_lamp_data(data_path: str) -> List[Dict[str, Any]]:
    print(f"📥 加载 questions: {data_path}")
    with open(data_path, "r") as f:
        raw = json.load(f)

    if isinstance(raw, dict) and "questions" in raw:
        questions = raw["questions"]
    else:
        questions = raw

    outputs_path = data_path.replace("_questions.json", "_outputs.json")
    if not os.path.exists(outputs_path):
        raise FileNotFoundError(f"找不到 outputs 文件: {outputs_path}")

    print(f"📥 加载 outputs: {outputs_path}")
    with open(outputs_path, "r") as f:
        raw_outputs = json.load(f)

    if isinstance(raw_outputs, dict) and "golds" in raw_outputs:
        outputs = raw_outputs["golds"]
    else:
        outputs = raw_outputs

    id_to_output = {str(item["id"]): item["output"] for item in outputs}

    samples = []
    for q in questions:
        qid = str(q["id"])
        gt = id_to_output.get(qid, "")
        if gt == "" or gt is None:
            continue

        samples.append(
            {
                "question_id": qid,
                "input": q["input"],
                "ground_truth": gt,
                "profile": q.get("profile", []),
            }
        )

    print(f"✅ 共加载 {len(samples)} 个样本")
    return samples


# =========================
#  history 构造（从 profile 映射到 (src, tgt)）
# =========================

def build_history_examples_from_profile(task_id: int, profile: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    examples = []

    for p in profile:
        text = str(p.get("text", "")).strip()
        title = str(p.get("title", "")).strip()
        if not text or not title:
            continue

        if task_id in (4, 5, 7):
            src = text
            tgt = title
        else:
            src = text
            tgt = title

        examples.append({"src": src, "tgt": tgt})

    return examples


# =========================
#  Prompt 构造（zero-shot & RAG）
# =========================

def build_prompt(
    task_id: int,
    x: str,
    rag_mode: RagMode,
    history_examples: Optional[List[Dict[str, str]]] = None,
) -> str:
    if task_id not in TASK_CONFIG:
        raise ValueError(f"Unsupported task_id: {task_id}")

    cfg = TASK_CONFIG[task_id]
    tmpl = cfg["prompt_template"]
    x = str(x).strip()

    # zero-shot
    if rag_mode == "none" or not cfg.get("supports_rag", False):
        return tmpl.format(x)

    history_examples = history_examples or []

    if task_id == 4:
        prefix = "Generate a headline for the following article.\n"
        hist_lines = [
            f"article: {h['src']} headline: {h['tgt']}"
            for h in history_examples
        ]
        history_block = "\n".join(hist_lines)
        if history_block:
            return prefix + history_block + f"\narticle: {x} headline:"
        else:
            return tmpl.format(x)

    if task_id == 5:
        prefix = "Generate a title for the following abstract of a paper.\n"
        hist_lines = [
            f"abstract: {h['src']} title: {h['tgt']}"
            for h in history_examples
        ]
        history_block = "\n".join(hist_lines)
        if history_block:
            return prefix + history_block + f"\n abstract: {x} title:"
        else:
            return tmpl.format(x)

    if task_id == 7:
        prefix = (
            "Paraphrase the following text into tweet without any explanation "
            "before or after it.\n"
        )
        hist_lines = [
            f"text: {h['src']} tweet: {h['tgt']}"
            for h in history_examples
        ]
        history_block = "\n".join(hist_lines)
        if history_block:
            return prefix + history_block + f"\n text: {x} tweet:"
        else:
            return tmpl.format(x)

    return tmpl.format(x)


# =========================
#  RAG 检索：BM25 & Contriever
# =========================

def select_history_bm25(
    query: str,
    candidates: List[Dict[str, str]],
    k: int = 1,
) -> List[Dict[str, str]]:
    """
    对齐你给的脚本：num_retrieved=1
    """
    if not HAS_BM25:
        raise ImportError("需要 rank_bm25。请先运行: pip install rank_bm25")

    if not candidates:
        return []

    docs = [c["src"] for c in candidates]
    tokenized_docs = [d.split() for d in docs]
    bm25 = BM25Okapi(tokenized_docs)
    scores = bm25.get_scores(query.split())

    idx_sorted = np.argsort(-np.array(scores))
    top_indices = idx_sorted[: min(k, len(idx_sorted))]
    return [candidates[i] for i in top_indices]


def encode_texts_contriever(
    model,
    tokenizer,
    texts: List[str],
    device: str,
    batch_size: int = 16,
) -> np.ndarray:
    """
    用 Contriever 编码一批文本，返回 numpy 数组 [N, D]。
    - Mean pooling over last_hidden_state
    - L2 归一化
    """
    all_embs = []

    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i: i + batch_size]
            inputs = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                return_tensors="pt",
            ).to(device)

            outputs = model(**inputs)
            last_hidden = outputs.last_hidden_state  # [B, L, D]
            mask = inputs["attention_mask"].unsqueeze(-1)  # [B, L, 1]

            masked = last_hidden * mask
            sum_emb = masked.sum(dim=1)          # [B, D]
            lengths = mask.sum(dim=1)            # [B, 1]
            emb = sum_emb / lengths.clamp(min=1e-6)

            # L2 归一化
            emb = emb / torch.norm(emb, p=2, dim=1, keepdim=True).clamp(min=1e-6)

            all_embs.append(emb.cpu())

    return torch.cat(all_embs, dim=0).numpy()


def select_history_contriever(
    query: str,
    candidates: List[Dict[str, str]],
    contriever_model,
    contriever_tokenizer,
    device: str,
    k: int = 1,
) -> List[Dict[str, str]]:
    if not candidates:
        return []

    cand_texts = [c["src"] for c in candidates]
    cand_embs = encode_texts_contriever(
        contriever_model,
        contriever_tokenizer,
        cand_texts,
        device,
    )

    q_emb = encode_texts_contriever(
        contriever_model,
        contriever_tokenizer,
        [query],
        device,
    )[0]

    scores = cand_embs @ q_emb
    idx_sorted = np.argsort(-scores)
    top_indices = idx_sorted[: min(k, len(idx_sorted))]
    return [candidates[i] for i in top_indices]


# =========================
#  生成函数
# =========================

def generate(
    model,
    tokenizer,
    prompt: str,
    device: str,
    max_new_tokens: int = 128,
    num_beams: int = 4,
) -> str:
    """
    用 base model 生成输出：
    - token 级剥离 prompt
    - num_beams=4, do_sample=False（对齐 generation_num_beams=4）
    """
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        add_special_tokens=False,
    ).to(device)

    # DataParallel 下需要拿到底层 module 调 generate
    if isinstance(model, torch.nn.DataParallel):
        gen_model = model.module
    else:
        gen_model = model

    with torch.no_grad():
        output = gen_model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            num_beams=num_beams,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,
        )

    # output[0] = [prompt tokens..., new tokens...]
    prompt_len = inputs["input_ids"].shape[1]
    generated_ids = output[0][prompt_len:]

    generated = tokenizer.decode(
        generated_ids,
        skip_special_tokens=True,
    )

    generated = generated.strip()
    return generated


# =========================
#  分类任务 label 归一化
# =========================

def normalize_label(task_id: int, text: str) -> str:
    t = str(text).strip().lower()

    cfg = TASK_CONFIG.get(task_id)
    if cfg is None:
        return t

    labels = cfg.get("labels")

    if task_id == 1 and labels is not None:
        for lab in labels:
            if t == lab:
                return lab
        for lab in labels:
            if lab in t:
                return lab
        return t

    if task_id == 2:
        first = t.split()[0]
        first = first.strip(":.#")
        return first

    return t


# =========================
#  主函数
# =========================

def main():
    parser = argparse.ArgumentParser(
        description="Qwen on LaMP-1/2/3/4/5/7 (time) with zero-shot & RAG(BM25/Contriever)"
    )
    parser.add_argument(
        "--task-id",
        type=int,
        choices=[1, 2, 3, 4, 5, 7],
        required=True,
        help="LaMP task id: 1,2,3,4,5,7",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        required=True,
        help="比如 Qwen/Qwen2.5-7B-Instruct 或 Qwen/Qwen3-8B",
    )
    parser.add_argument(
        "--test-data",
        type=str,
        required=True,
        help="LaMP_*_user 的 *_questions.json 路径（会自动找同目录 *_outputs.json）",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="只评估前 N 个样本（默认全量）",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,  # 对齐 generation_max_length=128
        help="生成最大 new tokens 数（默认 128，对齐 LaMP-style 配置）",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default=None,
        help="保存详细结果的 json 文件名（默认自动生成）",
    )
    parser.add_argument(
        "--rag-mode",
        type=str,
        choices=["none", "rag-bm25", "rag-contriever"],
        default="none",
        help=(
            "none: 纯 zero-shot；"
            "rag-bm25: RAG(BM25,k=1)；"
            "rag-contriever: RAG(Contriever,k=1)"
        ),
    )
    parser.add_argument(
        "--retrieval-model",
        type=str,
        default=None,
        help="rag-contriever 模式下使用的 embedding 模型路径（比如本地 contriever）",
    )

    args = parser.parse_args()

    if args.task_id not in TASK_CONFIG:
        raise ValueError(f"Unsupported task_id: {args.task_id}")

    cfg = TASK_CONFIG[args.task_id]
    task_name = cfg["name"]
    task_type = cfg["type"]
    use_meteor = cfg.get("use_meteor", False)
    supports_rag = cfg.get("supports_rag", False)

    if use_meteor and not HAS_NLTK_METEOR:
        raise ImportError(
            f"Task {args.task_id} 需要 METEOR，但未检测到 nltk.meteor_score。\n"
            "请先运行: pip install nltk"
        )

    if args.rag_mode != "none" and not supports_rag:
        raise ValueError(
            f"Task {args.task_id} 当前脚本未实现 RAG（只支持 4/5/7）。"
        )

    if args.rag_mode == "rag-bm25" and not HAS_BM25:
        raise ImportError("rag-bm25 模式需要 rank_bm25，请先 pip install rank_bm25")

    if args.rag_mode == "rag-contriever" and not args.retrieval_model:
        raise ValueError(
            "rag-contriever 模式需要指定 --retrieval-model（你的 contriever ckpt 路径）"
        )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    num_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if device == "cuda":
        print(f"✅ Detected {num_gpus} GPUs")
    else:
        print("⚠️ CUDA not available, running on CPU")

    print("=" * 80)
    print(f"🔍 Qwen {args.rag_mode} on {task_name}")
    print(f"📦 Base model: {args.base_model}")
    print("=" * 80)

    # 1) 加载 tokenizer & base model
    print("\n📦 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        args.base_model,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print("\n📦 加载 Base Model...")
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    )

    if device == "cuda":
        model.to("cuda")
        if num_gpus > 1:
            print(f"🧠 Using DataParallel on {num_gpus} GPUs for base model")
            model = torch.nn.DataParallel(model)
    else:
        print("🧠 Running base model on CPU")

    model.eval()

    # 2) 如果是 rag-contriever，加载检索模型
    contriever_tokenizer = None
    contriever_model = None
    if args.rag_mode == "rag-contriever":
        print("\n📦 加载 Contriever 检索模型...")
        contriever_tokenizer = AutoTokenizer.from_pretrained(
            args.retrieval_model,
            use_fast=True,
        )
        contriever_model = AutoModel.from_pretrained(
            args.retrieval_model,
            torch_dtype=torch.bfloat16 if device == "cuda" else torch.float32,
        )
        if device == "cuda":
            contriever_model.to("cuda")
            if num_gpus > 1:
                print(f"🧠 Using DataParallel on {num_gpus} GPUs for Contriever")
                contriever_model = torch.nn.DataParallel(contriever_model)
        else:
            print("🧠 Running Contriever on CPU")
        contriever_model.eval()

    # 3) 加载数据
    samples = load_lamp_data(args.test_data)

    if args.num_samples is not None and args.num_samples > 0:
        samples = samples[: args.num_samples]
        print(f"✅ 只评估前 {len(samples)} 个样本")
    else:
        print(f"✅ 评估全部 {len(samples)} 个样本")

    # 4) 初始化 metric 容器
    if task_type == "clf":
        y_true = []
        y_pred = []
        meteor_list = None
    else:
        scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
        rouge1_list = []
        rougeL_list = []
        meteor_list = [] if use_meteor else None

    results = []

    print("\n🧮 生成并计算指标...")
    for sample in tqdm(samples, desc="评估中", ncols=80):
        x = sample["input"]
        gt = sample["ground_truth"]
        profile = sample["profile"]

        history_examples_all = []
        if supports_rag and args.rag_mode != "none":
            history_examples_all = build_history_examples_from_profile(
                args.task_id, profile
            )

        history_for_prompt: List[Dict[str, str]] = []
        if args.rag_mode == "rag-bm25" and history_examples_all:
            history_for_prompt = select_history_bm25(
                query=x, candidates=history_examples_all, k=1
            )
        elif args.rag_mode == "rag-contriever" and history_examples_all:
            history_for_prompt = select_history_contriever(
                query=x,
                candidates=history_examples_all,
                contriever_model=contriever_model,
                contriever_tokenizer=contriever_tokenizer,
                device=device,
                k=1,
            )

        prompt = build_prompt(
            task_id=args.task_id,
            x=x,
            rag_mode=args.rag_mode,
            history_examples=history_for_prompt,
        )

        pred = generate(
            model=model,
            tokenizer=tokenizer,
            prompt=prompt,
            device=device,
            max_new_tokens=args.max_new_tokens,
            num_beams=4,
        )

        if task_type == "clf":
            gt_norm = normalize_label(args.task_id, gt)
            pred_norm = normalize_label(args.task_id, pred)
            y_true.append(gt_norm)
            y_pred.append(pred_norm)

            results.append(
                {
                    "question_id": sample["question_id"],
                    "input": x,
                    "ground_truth": gt,
                    "ground_truth_norm": gt_norm,
                    "prediction": pred,
                    "prediction_norm": pred_norm,
                    "history_used": history_for_prompt,
                    "prompt": prompt,
                }
            )
        else:
            scores = scorer.score(str(gt), str(pred))
            r1 = scores["rouge1"].fmeasure
            rL = scores["rougeL"].fmeasure

            rouge1_list.append(r1)
            rougeL_list.append(rL)

            sample_record = {
                "question_id": sample["question_id"],
                "input": x,
                "ground_truth": gt,
                "prediction": pred,
                "rouge1": r1,
                "rougeL": rL,
                "history_used": history_for_prompt,
                "prompt": prompt,
            }

            if use_meteor and meteor_list is not None:
                m = float(nltk_meteor_score([gt.split()], pred.split()))
                meteor_list.append(m)
                sample_record["meteor"] = m

            results.append(sample_record)

    print("\n" + "=" * 80)
    print(f"📊 指标统计（Qwen {args.rag_mode}, {task_name}）")
    print("=" * 80)
    print(f"样本数: {len(samples)}")

    if task_type == "clf":
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="macro")
        print("\n🔢 分类指标 (Task 1/2)：")
        print(f"  Accuracy: {acc:.4f}")
        print(f"  Macro-F1: {f1:.4f}")
    else:
        print("\n📝 生成任务指标 (Task 3/4/5/7)：")
        print(
            f"  ROUGE-1:  {np.mean(rouge1_list):.4f} "
            f"(median: {np.median(rouge1_list):.4f})"
        )
        print(
            f"  ROUGE-L:  {np.mean(rougeL_list):.4f} "
            f"(median: {np.median(rougeL_list):.4f})"
        )
        if use_meteor and meteor_list is not None and len(meteor_list) > 0:
            print(
                f"  METEOR:   {np.mean(meteor_list):.4f} "
                f"(median: {np.median(meteor_list):.4f})"
            )

    print(f"\n📝 示例（前3个）:")
    for i, r in enumerate(results[:3]):
        print(f"\n  样本 {i+1}:")
        print(f"    Input: {r['input']}")
        print(f"    GT:   {r['ground_truth']}")
        if task_type == "clf":
            print(
                f"    Pred: {r['prediction']} "
                f"(norm={r['prediction_norm']})"
            )
        else:
            line = (
                f"    Pred: {r['prediction']} "
                f"(R1={r['rouge1']:.3f}, RL={r['rougeL']:.3f}"
            )
            if "meteor" in r:
                line += f", METEOR={r['meteor']:.3f}"
            line += ")"
            print(line)

    if args.output_file is None:
        base_name = os.path.basename(args.test_data).replace("_questions.json", "")
        args.output_file = (
            f"qwen_{args.rag_mode}_task{args.task_id}_metrics_{base_name}.json"
        )

    out_obj: Dict[str, Any] = {
        "task_id": args.task_id,
        "task_name": task_name,
        "task_type": task_type,
        "rag_mode": args.rag_mode,
        "base_model": args.base_model,
        "num_samples": len(samples),
        "samples": results,
    }

    if task_type == "clf":
        out_obj["accuracy"] = float(acc)
        out_obj["macro_f1"] = float(f1)
    else:
        out_obj["rouge1_avg"] = float(np.mean(rouge1_list))
        out_obj["rougeL_avg"] = float(np.mean(rougeL_list))
        if use_meteor and meteor_list is not None and len(meteor_list) > 0:
            out_obj["meteor_avg"] = float(np.mean(meteor_list))

    with open(args.output_file, "w") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    print(f"\n💾 详细结果已保存: {args.output_file}")
    print("=" * 80)


if __name__ == "__main__":
    main()
