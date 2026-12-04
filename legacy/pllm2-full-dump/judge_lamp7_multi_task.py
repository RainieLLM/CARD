#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
import argparse
import re
from pathlib import Path
from statistics import mean, median
from typing import Dict, Any, List, Tuple

from langchain_openai import AzureChatOpenAI
from langchain_core.messages import HumanMessage

'''
python judge_lamp7_multi_task.py \
  --pred_dir /opt/tiger/PLLM2.0/first_50 \
  --dev_questions /opt/tiger/PLLM2.0/dataset/LaMP_7_user/dev/dev_questions.json \
  --dev_outputs /opt/tiger/PLLM2.0/dataset/LaMP_7_user/dev/dev_outputs.json \
  --output_txt style_and_personalization_scores.txt

'''

# =========== 1. 各种评分 task_template + rubric =============
# 现在的设定：LLM 只输出一个 1~5 的整数，不要写任何反馈文字。


# 1) 个性化评分（personalization）——用 user_profile
PERSONALIZATION_TASK_TEMPLATE = """###Task:
You are given:
- An instruction (possibly with an input inside it)
- A response to evaluate
- A reference answer that corresponds to score 5
- A user profile with preferences and background
- A score rubric

Your job:
Decide a single integer score from 1 to 5 that reflects how well the response is personalized to the specific user, according to the rubric.

Requirements:
- Output ONLY the integer score (1, 2, 3, 4, or 5).
- Do NOT write any explanation, feedback, or extra text.
- Do NOT add any labels or brackets.

###Instruction:
{instruction}

###Response:
{response}

###Reference Answer (Score 5):
{reference_answer}

###User Profile:
{user_profile}

###Score Rubric:
{rubric}

###Output:
(Output ONLY the integer score 1–5.)
"""

PERSONALIZATION_RUBRIC = """criteria: "Evaluate how well the response to the instruction is personalized to the specific user."
score1_description: "Generic or impersonal. Ignores the provided profile/personality. Style does not match the user; may feel robotic or off-topic. Makes incorrect assumptions or contradicts stated preferences. No meaningful use of user details; largely boilerplate."
score2_description: "Minimal personalization. Mentions a profile detail superficially but remains mostly generic. Weak style match; limited relevance to the user's interests or situation. Includes filler or distracting disclaimers. Significant deviation from the reference's intent or emphasis."
score3_description: "Basic personalization. References a few relevant details and partially adapts tone. Generally on topic but misses important user nuances (interests, constraints, or personality cues). Moderate similarity to the reference; may be verbose or somewhat generic."
score4_description: "Good personalization. Integrates multiple user details accurately; content is relevant and helpful. Tone largely matches the user's personality and preferred style. Clear, concise, and engaging with only minor misses versus the user's preferences or the reference's intent."
score5_description: "Excellent personalization. Seamlessly weaves in pertinent profile details; highly relevant and tailored guidance or conversation. Tone precisely matches the user's personality—empathetic, engaging, and concise. Avoids boilerplate and unnecessary disclaimers. Closely aligned with the user's likely preference as indicated by the reference."
"""


# 2) warm_humorous / comedy 风格
WARM_TASK_TEMPLATE = """###Task:
You are given:
- An instruction
- A response to evaluate
- A reference answer that corresponds to score 5
- A score rubric

You are evaluating how well the response matches this target style:
"Please write in a warm, humorous style that uses gentle jokes and a soft, uplifting comedy way."

Your job:
Decide a single integer score from 1 to 5 that reflects style match quality according to the rubric.

Requirements:
- Output ONLY the integer score (1, 2, 3, 4, or 5).
- Do NOT write any explanation, feedback, or extra text.
- Do NOT add any labels or brackets.

###Instruction:
{instruction}

###Response:
{response}

###Reference Answer (Score 5):
{reference_answer}

###Score Rubric:
{rubric}

###Output:
(Output ONLY the integer score 1–5.)
"""

WARM_RUBRIC = """criteria: "Evaluate how well the response matches a warm, humorous style that uses gentle jokes and soft, uplifting comedy."
score1_description: "Severe mismatch. Tone is cold, flat, or overly serious. No meaningful humor or warmth. May sound robotic, harsh, or purely informational. Does not resemble gentle, uplifting comedy."
score2_description: "Minimal alignment. One or two mild attempts at warmth or humor, but overall tone remains neutral, dry, or formal. Jokes (if any) feel forced or out of place. The response does not consistently feel warm or uplifting."
score3_description: "Basic alignment. Recognizably warm and somewhat humorous, but uneven. Some parts feel friendly and lightly funny, while others are neutral or generic. Humor may be sparse or occasionally awkward, yet the overall tone is not cold."
score4_description: "Good alignment. Tone is consistently warm and friendly, with several gentle jokes or light comedic touches. Humor is generally appropriate and uplifting, with only minor moments that feel flat, generic, or slightly off-style."
score5_description: "Excellent alignment. Strongly and consistently warm, empathetic, and genuinely funny in a gentle way. Jokes are soft, uplifting, and well-integrated into the explanation. No harshness, sarcasm, or coldness. The style closely matches an ideal warm, humorous response."
"""


# 3) concise_formal 风格
CONCISE_TASK_TEMPLATE = """###Task:
You are given:
- An instruction
- A response to evaluate
- A reference answer that corresponds to score 5
- A score rubric

You are evaluating how well the response matches this target style:
"Please write in a concise and formal way, using precise language and avoiding unnecessary elaboration."

Your job:
Decide a single integer score from 1 to 5 that reflects style match quality according to the rubric.

Requirements:
- Output ONLY the integer score (1, 2, 3, 4, or 5).
- Do NOT write any explanation, feedback, or extra text.
- Do NOT add any labels or brackets.

###Instruction:
{instruction}

###Response:
{response}

###Reference Answer (Score 5):
{reference_answer}

###Score Rubric:
{rubric}

###Output:
(Output ONLY the integer score 1–5.)
"""

CONCISE_RUBRIC = """criteria: "Evaluate how well the response matches a concise and formal style that uses precise language and avoids unnecessary elaboration."
score1_description: "Severe mismatch. Tone is casual, chatty, or overly emotional. Language is imprecise or slangy. Response is rambling, disorganized, or much longer than needed. Little to no sense of formality."
score2_description: "Minimal alignment. Some formal wording appears, but overall tone is still somewhat casual or conversational. The response contains noticeable redundancy or digressions. Explanations are longer than necessary and only partially precise."
score3_description: "Basic alignment. Generally formal in tone, but may include occasional casual phrases or mild redundancy. Explanations are understandable yet could be more succinct. Some sentences are precise, but others are wordy or loosely structured."
score4_description: "Good alignment. Tone is clearly formal and professional. Language is mostly precise, with only minor verbosity or repetition. Structure is clear and focused, and the response is reasonably brief while still covering the key points."
score5_description: "Excellent alignment. Tone is consistently formal and objective. Language is precise, technically accurate, and free of slang. The response is concise, well-structured, and free of unnecessary elaboration while still being complete and easy to follow."
"""


# 4) sharply_critical 风格
CRITICAL_TASK_TEMPLATE = """###Task:
You are given:
- An instruction
- A response to evaluate
- A reference answer that corresponds to score 5
- A score rubric

You are evaluating how well the response matches this target style:
"Please write in a sharply critical way, directly point out flaws or problems and avoid overly balanced phrasing."

Your job:
Decide a single integer score from 1 to 5 that reflects style match quality according to the rubric.

Requirements:
- Output ONLY the integer score (1, 2, 3, 4, or 5).
- Do NOT write any explanation, feedback, or extra text.
- Do NOT add any labels or brackets.

###Instruction:
{instruction}

###Response:
{response}

###Reference Answer (Score 5):
{reference_answer}

###Score Rubric:
{rubric}

###Output:
(Output ONLY the integer score 1–5.)
"""

CRITICAL_RUBRIC = """criteria: "Evaluate how well the response matches a sharply critical style that directly points out flaws or problems and avoids overly balanced phrasing."
score1_description: "Severe mismatch. Tone is neutral, vague, or even overly positive. Little to no criticism is expressed. Problems are ignored or only hinted at. The response feels like a generic summary or polite feedback, not a critical evaluation."
score2_description: "Minimal alignment. Some mild criticism is present, but it is heavily softened, hedged, or mixed with excessive praise. The response often uses balanced or diplomatic phrasing that dilutes the critical tone."
score3_description: "Basic alignment. The response identifies key flaws and weaknesses, but still uses moderate or cautious language. Some sentences are direct, while others remain neutral or balanced. Overall tone is somewhat critical, but not sharply so."
score4_description: "Good alignment. Tone is clearly critical and focuses on problems and shortcomings. The response directly points out issues with limited hedging or softening. There may still be a few neutral or mildly positive phrases, but the main emphasis is on critique."
score5_description: "Excellent alignment. Tone is consistently and explicitly critical, directly highlighting flaws, inconsistencies, and limitations. Language is clear, firm, and unambiguous without being abusive or disrespectful. The response avoids unnecessary balance or praise and maintains a sharp, problem-focused style throughout."
"""


# 5) reflective_elaborative 风格
REFLECTIVE_TASK_TEMPLATE = """###Task:
You are given:
- An instruction
- A response to evaluate
- A reference answer that corresponds to score 5
- A score rubric

You are evaluating how well the response matches this target style:
"Please write in a reflective and elaborative way, carefully explaining reasoning with detailed examples and considering multiple perspectives."

Your job:
Decide a single integer score from 1 to 5 that reflects style match quality according to the rubric.

Requirements:
- Output ONLY the integer score (1, 2, 3, 4, or 5).
- Do NOT write any explanation, feedback, or extra text.
- Do NOT add any labels or brackets.

###Instruction:
{instruction}

###Response:
{response}

###Reference Answer (Score 5):
{reference_answer}

###Score Rubric:
{rubric}

###Output:
(Output ONLY the integer score 1–5.)
"""

REFLECTIVE_RUBRIC = """criteria: "Evaluate how well the response matches a reflective and elaborative style that carefully explains reasoning with detailed examples and considers multiple perspectives."
score1_description: "Severe mismatch. Response is brief, surface-level, or purely declarative. Little to no explanation of reasoning. No meaningful examples or alternative perspectives. Tone is more like a short answer than a reflection."
score2_description: "Minimal alignment. Some reasoning is mentioned, but it is shallow or underdeveloped. Few or no concrete examples. Alternative perspectives are barely acknowledged or only named without real discussion. Overall, the response feels more explanatory than reflective."
score3_description: "Basic alignment. The response includes a clear line of reasoning and at least one example or analogy, but depth is uneven. It may mention another perspective but not explore it deeply. The style is somewhat reflective and elaborative, yet could benefit from more detail or perspective-taking."
score4_description: "Good alignment. The response thoughtfully explains its reasoning, uses several concrete details or examples, and meaningfully acknowledges at least one alternative viewpoint. It engages in reflection rather than just stating conclusions, with only minor gaps in depth or coverage."
score5_description: "Excellent alignment. Highly reflective and thoroughly elaborative. Carefully walks through the reasoning process, supports points with detailed and relevant examples, and considers multiple perspectives in a balanced and insightful way. The response feels like a deep, thoughtful reflection rather than a simple explanation."
"""


STYLE_CONFIGS: Dict[str, Dict[str, Any]] = {
    "personalization": {
        "style_id": "personalization",
        "task_template": PERSONALIZATION_TASK_TEMPLATE,
        "rubric": PERSONALIZATION_RUBRIC,
        "needs_profile": True,
    },
    "warm_humorous": {
        "style_id": "warm_humorous",
        "task_template": WARM_TASK_TEMPLATE,
        "rubric": WARM_RUBRIC,
        "needs_profile": False,
    },
    "concise_formal": {
        "style_id": "concise_formal",
        "task_template": CONCISE_TASK_TEMPLATE,
        "rubric": CONCISE_RUBRIC,
        "needs_profile": False,
    },
    "sharply_critical": {
        "style_id": "sharply_critical",
        "task_template": CRITICAL_TASK_TEMPLATE,
        "rubric": CRITICAL_RUBRIC,
        "needs_profile": False,
    },
    "reflective_elaborative": {
        "style_id": "reflective_elaborative",
        "task_template": REFLECTIVE_TASK_TEMPLATE,
        "rubric": REFLECTIVE_RUBRIC,
        "needs_profile": False,
    },
}


# =========== 2. MODEL INIT =============

def build_model() -> AzureChatOpenAI:
    print("[INFO] Building model...", flush=True)
    model = AzureChatOpenAI(
        openai_api_type="azure",
        openai_api_version="2024-03-01-preview",
        azure_endpoint="https://search-va.byteintl.net/gpt/openapi/online/v2/crawl",
        openai_api_key="85ekxAq1i6TackyCfLVeEudJdXAZD8Rv_GPT_AK",
        deployment_name="gpt-4o-2024-11-20",
        max_tokens=16,   # 只要一个整数，给很小就行
        temperature=0.0,
        extra_body={
            "thinking": {
                "include_thoughts": False,
                "budget_tokens": 2000
            }
        }
    )
    print("[INFO] Model ready.", flush=True)
    return model


# =========== 3. 只解析分数 =============

def parse_score(text: str) -> int:
    """
    现在 LLM 只应该输出一个 1~5 的整数。
    为保险起见，还是用 regex 从 text 里找第一个 1~5。
    找不到就默认给 3 分。
    """
    s = str(text).strip()
    m = re.search(r"\b([1-5])\b", s)
    if not m:
        return 3
    return int(m.group(1))


def judge_one(model: AzureChatOpenAI,
              sample: Dict[str, Any],
              style_cfg: Dict[str, Any]) -> int:
    """
    sample 至少包含：
      - instruction
      - response
      - reference_answer
      - (可选 user_profile)

    返回：score (int)，不再有 feedback。
    """
    if style_cfg.get("needs_profile", False):
        prompt = style_cfg["task_template"].format(
            instruction=sample.get("instruction", ""),
            response=sample.get("response", ""),
            reference_answer=sample.get("reference_answer", ""),
            user_profile=sample.get("user_profile", ""),
            rubric=style_cfg["rubric"],
        )
    else:
        prompt = style_cfg["task_template"].format(
            instruction=sample.get("instruction", ""),
            response=sample.get("response", ""),
            reference_answer=sample.get("reference_answer", ""),
            rubric=style_cfg["rubric"],
        )

    resp = model.invoke([
        HumanMessage(content=prompt)
    ])

    raw = resp.content if hasattr(resp, "content") else str(resp)
    score = parse_score(raw)
    return score


# =========== 4. 处理单个文件（一个 *_50.json，只跑前25条） =============

def process_file(model: AzureChatOpenAI,
                 pred_json_path: Path,
                 dev_q: Dict[str, Any],
                 dev_gold: Dict[str, str],
                 style_cfg: Dict[str, Any],
                 file_idx: int,
                 file_total: int):

    print(f"\n[FILE {file_idx}/{file_total}] Start: {pred_json_path.name}  (style_id={style_cfg['style_id']})", flush=True)

    preds = json.loads(pred_json_path.read_text(encoding="utf-8"))
    print(f"[FILE {file_idx}] Loaded {len(preds)} predictions.", flush=True)

    scores: List[int] = []
    details: List[Tuple[str, int]] = []

    total = min(25, len(preds))  # 只跑前 25 条

    for i, ex in enumerate(preds[:25], start=1):
        sid = str(ex["id"])

        if sid not in dev_q or sid not in dev_gold:
            print(f"[FILE {file_idx}]  Skip id={sid} (not in dev_q/dev_gold)", flush=True)
            continue

        instruction = dev_q[sid]["input"]
        reference_answer = dev_gold[sid]
        prediction = ex["lora_output"]

        sample = {
            "instruction": instruction,
            "response": prediction,
            "reference_answer": reference_answer,
        }

        # personalization 需要 user_profile
        if style_cfg.get("needs_profile", False):
            profile_list = dev_q[sid]["profile"]
            profile_text = "\n".join(f"[{p['id']}] {p['text']}" for p in profile_list)
            sample["user_profile"] = profile_text

        print("\n----------------------------------------", flush=True)
        print(f"[FILE {file_idx}]  ({i}/{total}) id={sid}", flush=True)
        print("[LLM JUDGE RUNNING...]", flush=True)

        score = judge_one(model, sample, style_cfg)

        print(f"[SCORE] {score}", flush=True)
        print("----------------------------------------\n", flush=True)

        print(f"[FILE {file_idx}]  ({i}/{total}) id={sid} score={score}", flush=True)

        scores.append(score)
        details.append((sid, score))

    if not scores:
        print(f"[FILE {file_idx}] WARNING: no scores computed for {pred_json_path.name} (style_id={style_cfg['style_id']})", flush=True)
        return None, []

    summary = {
        "max": max(scores),
        "min": min(scores),
        "avg": mean(scores),
        "median": median(scores),
        "count": len(scores),
    }

    print(
        f"[FILE {file_idx}] Done {pred_json_path.name} (style_id={style_cfg['style_id']}) | "
        f"count={summary['count']} max={summary['max']} "
        f"min={summary['min']} avg={summary['avg']:.3f} median={summary['median']}",
        flush=True,
    )

    return summary, details


# =========== 5. MAIN：循环所有 *_50.json × 所有 style → 写到一个大 txt =============

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--pred_dir", required=True, help="目录包含 *_50.json")
    parser.add_argument("--dev_questions", required=True)
    parser.add_argument("--dev_outputs", required=True)
    parser.add_argument("--output_txt", required=True)
    args = parser.parse_args()

    pred_dir = Path(args.pred_dir)
    print(f"[INFO] pred_dir = {pred_dir}", flush=True)

    # 1) dev_questions
    print("[INFO] Loading dev_questions...", flush=True)
    dev_q_raw = json.loads(Path(args.dev_questions).read_text(encoding="utf-8"))
    dev_q = {str(x["id"]): x for x in dev_q_raw}
    print(f"[INFO] dev_questions loaded: {len(dev_q)} items.", flush=True)

    # 2) dev_outputs
    print("[INFO] Loading dev_outputs...", flush=True)
    golds_raw = json.loads(Path(args.dev_outputs).read_text(encoding="utf-8"))
    dev_gold = {str(x["id"]): x["output"] for x in golds_raw["golds"]}
    print(f"[INFO] dev_outputs loaded: {len(dev_gold)} golds.", flush=True)

    # 3) files
    all_files = sorted(pred_dir.glob("*_50.json"))
    if not all_files:
        print("[WARN] No *_50.json files found in pred_dir!", flush=True)
        return

    print(f"[INFO] Found {len(all_files)} files:", flush=True)
    for jf in all_files:
        print(f"  - {jf.name}", flush=True)

    model = build_model()

    out_file = Path(args.output_txt)
    print(f"[INFO] Writing all results to {out_file}", flush=True)

    with out_file.open("w", encoding="utf-8") as f:

        for file_idx, jf in enumerate(all_files, start=1):
            for style_name, style_cfg in STYLE_CONFIGS.items():
                summary, details = process_file(
                    model, jf, dev_q, dev_gold, style_cfg, file_idx, len(all_files)
                )

                f.write(f"\n\n====== FILE: {jf.name} (style_id={style_cfg['style_id']}) ======\n")
                if summary is None:
                    f.write("No valid scores.\n")
                    continue

                f.write(f"Count:  {summary['count']}\n")
                f.write(f"Max:    {summary['max']}\n")
                f.write(f"Min:    {summary['min']}\n")
                f.write(f"Avg:    {summary['avg']:.3f}\n")
                f.write(f"Median: {summary['median']}\n\n")

                f.write("---- Per Sample ----\n")
                for sid, score in details:
                    f.write(f"id={sid}\nscore={score}\n\n")

    print(f"\n[INFO] All done. Results written to {out_file}", flush=True)


if __name__ == "__main__":
    main()
