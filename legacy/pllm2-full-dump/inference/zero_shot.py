"""
零样本推理脚本：使用未微调的 Llama3 模型对 test 数据进行生成。

用法示例：
# 基础零样本推理
python inference/zero_zhot.py \
  --test_data_path /path/to/test.json \
  --output_path /path/to/zero_shot_answers.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct

# 使用内置profile的检索增强推理
python inference/zero_zhot.py \
  --test_data_path /path/to/test.json \
  --output_path /path/to/zero_shot_answers.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --task topic_writing

# 使用外部profile文件（可选）
python inference/zero_zhot.py \
  --test_data_path /path/to/test.json \
  --output_path /path/to/zero_shot_answers.json \
  --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
  --task topic_writing \
  --profile_data_path /path/to/profile.json
"""

import argparse
import json
import os
import sys
import time
from typing import List, Dict, Tuple, Any

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModel
from concurrent.futures import ThreadPoolExecutor, as_completed
from rank_bm25 import BM25Okapi
import random


def mean_pooling(token_embeddings, mask):
    """Contriever的mean pooling函数"""
    token_embeddings = token_embeddings.masked_fill(~mask[..., None].bool(), 0.)
    sentence_embeddings = token_embeddings.sum(dim=1) / mask.sum(dim=1)[..., None]
    return sentence_embeddings


def batchify(lst, batch_size):
    """将列表分批处理"""
    return [lst[i:i+batch_size] for i in range(0, len(lst), batch_size)]


def retrieve_top_k_with_contriver(contriver, tokenizer, corpus, profile, query, k):
    """使用Contriever进行语义检索"""
    query_tokens = tokenizer([query], padding=True, truncation=True, return_tensors='pt').to("cuda:0")
    output_query = contriver(**query_tokens)
    output_query = mean_pooling(output_query.last_hidden_state, query_tokens['attention_mask'])
    batch_size = 4
    scores = []
    batched_corpus = batchify(corpus, batch_size)
    for batch in batched_corpus:
        tokens_batch = tokenizer(batch, padding=True, truncation=True, return_tensors='pt').to("cuda:0")
        outputs_batch = contriver(**tokens_batch)
        outputs_batch = mean_pooling(outputs_batch.last_hidden_state, tokens_batch['attention_mask'])
        temp_scores = output_query.squeeze() @ outputs_batch.T
        scores.extend(temp_scores.tolist())
    topk_values, topk_indices = torch.topk(torch.tensor(scores), k)
    return [profile[m] for m in topk_indices.tolist()]


def load_model(base_model: str, gpu_id: int = None):
    print(f"Loading base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    # 自动将权重分配到可用GPU上；若无GPU，则在CPU上运行
    if torch.cuda.is_available():
        if gpu_id is None:
            device_map = "auto"
        else:
            device_map = {"": f"cuda:{gpu_id}"}
    else:
        device_map = None
    # 在H100上优先使用bfloat16，兼容性更好；否则退回float16
    if torch.cuda.is_available():
        torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        torch_dtype = None

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        device_map=device_map,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=True,
    )

    model.eval()
    print("Model loaded.")
    return model, tokenizer


def _ensure_list(data: Any) -> List[Dict]:
    if isinstance(data, list):
        return data
    if isinstance(data, dict):
        # 常见包裹字段
        for key in ["data", "records", "items", "examples", "rows"]:
            if key in data and isinstance(data[key], list):
                return data[key]
    raise ValueError("输入文件既不是JSON数组，也不包含 data/records/items 列表字段")


def load_test_data(test_data_path: str) -> List[Dict]:
    print(f"Loading test data: {test_data_path}")
    with open(test_data_path, "r", encoding="utf-8") as f:
        content = f.read()

    # 1) 优先尝试标准JSON解析（数组或对象包裹数组）
    try:
        parsed = json.loads(content)
        data_list = _ensure_list(parsed)
        print(f"Loaded {len(data_list)} records (JSON array or wrapped).")
        return data_list
    except Exception:
        pass

    # 2) 尝试按行解析 JSONL（每行一个JSON对象）
    records: List[Dict] = []
    lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
    parse_errors = 0
    for ln in lines:
        try:
            obj = json.loads(ln)
            records.append(obj)
        except Exception:
            parse_errors += 1
            continue

    if records and parse_errors == 0:
        print(f"Loaded {len(records)} records (JSONL).")
        return records

    # 3) 宽松模式：若混入非JSON行，取成功解析的部分
    if records and parse_errors > 0:
        print(f"Loaded {len(records)} records (JSONL with {parse_errors} bad lines skipped).")
        return records

    # 4) 无法解析，抛出详细错误提示
    raise ValueError(
        "无法解析测试数据：请提供JSON数组或JSONL（每行一个JSON）。"
    )


def extract_input_string(inp):
    """提取输入字符串，简单实现"""
    return inp.strip()

def extract_before_bullets(inp):
    """提取项目符号前的内容，简单实现"""
    lines = inp.split('\n')
    result = []
    for line in lines:
        if line.strip().startswith(('-', '*', '•', '1.', '2.', '3.')):
            break
        result.append(line)
    return '\n'.join(result).strip()

def extract_first_100_words(text):
    """提取前100个单词"""
    words = text.split()    
    first_100_words = words[:100]    
    extracted_text = ' '.join(first_100_words)
    return extracted_text

def extract_first_750_words(text):
    """提取前750个单词"""
    words = text.split()
    first_750_words = words[:750]
    extracted_text = ' '.join(first_750_words)
    return extracted_text

def generate_query_for_email_generation(inp, profile):
    """为邮件生成任务生成查询和语料库"""
    corpus = [f'{x["text"]}' for x in profile]
    query = extract_input_string(inp)
    return corpus, query

def generate_query_for_topic_writing(inp, profile):
    """为主题写作任务生成查询和语料库 - 对齐原始逻辑"""
    corpus = [f'{x["input"]} {x["output"]}' for x in profile]
    query = extract_input_string(inp)
    return corpus, query

def generate_query_for_product_review_writing(inp, profile):
    """为产品评论写作任务生成查询和语料库"""
    corpus = [f'{x["overall"]} {x["summary"]} {x["description"]} {x["reviewText"]}' for x in profile]
    query = inp
    return corpus, query

def generation_abstract_query_corpus_maker(inp, profile):
    """为摘要生成任务生成查询和语料库"""
    corpus = [f'{x["title"]} {x["abstract"]}' for x in profile]
    query = extract_before_bullets(inp)
    return corpus, query

def create_generation_topic_prompt_llama(inp, profile):
    """创建主题写作的prompt - 对齐原始逻辑"""
    prompts = []
    for p in profile:
        prompt = f'"{p["input"]}" is a summary for "{p["output"]}" '
        prompts.append(prompt)
    return f'{", and ".join(prompts)}. Following the given patterns {inp}'

def create_generation_product_prompt_llama(inp, profile):
    """创建产品评论写作的prompt - 对齐原始逻辑"""
    prompts = []
    prompts.append("Below are a list of review texts by the reviewer:")
    for p in profile:
        extracted_text = extract_first_100_words(p["reviewText"])
        prompt = f'"{extracted_text}"'
        prompts.append(prompt)
    return f'{", and ".join(prompts)}. Use the above list of review texts by the reviewer as context to understand the writing style and language of the reviewer and, {inp}'

def create_generation_email_prompt_llama(inp, profile):
    """创建邮件生成的prompt - 对齐原始逻辑"""
    prompts = []
    for p in profile:
        prompt = f'"{p["title"]}" is the title for "{p["text"]}" '
        prompts.append(prompt)
    return f'{", and ".join(prompts)}. Following the given patterns {inp}'

def create_abstract_paper_prompt(inp, profile, max_length=512, tokenizer=None):
    """创建摘要生成的prompt - 对齐原始逻辑"""
    prompts = []
    for p in profile:
        extracted_text = extract_first_750_words(p["abstract"])
        promptStr = f'"{extracted_text}" is the abstract for the title "{p["title"]}"'
        prompts.append(promptStr)
    return f'{", and ".join(prompts)}. Use the above abstracts as context to understand the style and language of the user and, {inp}'

def create_zero_shot_prompt(inp, task="general"):
    """创建纯零样本prompt - 不使用任何检索或示例"""
    
    if task == "topic_writing":
        return f"Please write a summary for the following topic: {inp}"
    elif task == "product_review_writing":
        return f"Please write a product review for: {inp}"
    elif task == "generation_abstract":
        return f"Please write an abstract for the following paper: {inp}"
    elif task == "email_generation":
        return f"Please write an email with the following content: {inp}"
    else:
        # 通用零样本prompt
        return f"Please complete the following task: {inp}"

def create_prompt_generator(num_retrieve=1, ret_type="bm25", is_ranked=False, max_length=512, tokenizer=None, profile_data=None, use_rag=True):
    """创建prompt生成器 - 支持零样本和RAG模式（包括Contriever）"""
    
    # 初始化Contriever（如果需要）
    contriver = None
    contriver_tokenizer = None
    if ret_type == "contriver" and use_rag:
        print("Loading Contriever model...")
        contriver_tokenizer = AutoTokenizer.from_pretrained('facebook/contriever')
        contriver = AutoModel.from_pretrained('facebook/contriever').to("cuda:0")
        contriver.eval()
        print("Contriever model loaded.")
    
    def prompt(inp, profile=None, task="general"):
        # 如果明确指定不使用RAG，或者没有profile数据，使用零样本模式
        if not use_rag or profile is None or len(profile) == 0:
            return create_zero_shot_prompt(inp, task)
        
        # RAG模式：根据任务类型生成查询和语料库
        if task == "topic_writing":
            corpus, query = generate_query_for_topic_writing(inp, profile)
        elif task == "product_review_writing":
            corpus, query = generate_query_for_product_review_writing(inp, profile)
        elif task == "generation_abstract":
            corpus, query = generation_abstract_query_corpus_maker(inp, profile)
        elif task == "email_generation":
            corpus, query = generate_query_for_email_generation(inp, profile)
        else:
            # 默认情况，使用简单检索
            corpus = [str(item) for item in profile]
            query = inp
        
        # 检索相关示例
        if ret_type == "bm25":
            tokenized_corpus = [x.split() for x in corpus]
            bm25 = BM25Okapi(tokenized_corpus)
            tokenized_query = query.split()
            selected_profs = bm25.get_top_n(tokenized_query, profile, n=num_retrieve)
            print("Using BM25 retrieval")
        elif ret_type == "contriver":
            if contriver is None or contriver_tokenizer is None:
                print("Warning: Contriever not loaded, falling back to BM25")
                tokenized_corpus = [x.split() for x in corpus]
                bm25 = BM25Okapi(tokenized_corpus)
                tokenized_query = query.split()
                selected_profs = bm25.get_top_n(tokenized_query, profile, n=num_retrieve)
            else:
                selected_profs = retrieve_top_k_with_contriver(contriver, contriver_tokenizer, corpus, profile, query, num_retrieve)
                print("Using Contriever retrieval")
        elif ret_type == "random":
            selected_profs = random.choices(profile, k=num_retrieve)
            print("Using random retrieval")
        elif ret_type == "rec":
            selected_profs = profile[-num_retrieve:][::-1]
            print("Using recent retrieval")
        else:
            selected_profs = profile[:num_retrieve]
            print("Using first retrieval")
        
        # 根据任务类型生成最终prompt
        factor = 0.6
        while True:
            try:
                if task == "topic_writing":
                    return create_generation_topic_prompt_llama(inp, selected_profs)
                elif task == "product_review_writing":
                    return create_generation_product_prompt_llama(inp, selected_profs)
                elif task == "generation_abstract":
                    return create_abstract_paper_prompt(inp, selected_profs, max_length, tokenizer)
                elif task == "email_generation":
                    return create_generation_email_prompt_llama(inp, selected_profs)
            except Exception as e:
                factor -= 0.1
                if factor < 0:
                    break
        return inp.strip()
    
    return prompt

def prepare_batch_prompts(items: List[Dict], task: str = "general", profile_data: List[Dict] = None, use_rag: bool = True, ret_type: str = "bm25", num_retrieve: int = 1) -> List[str]:
    """准备批处理的prompts，支持零样本和RAG模式（包括Contriever）"""
    prompts = []
    
    for item in items:
        user_input = item.get("input") or item.get("query") or item.get("text") or ""
        
        # 如果明确指定不使用RAG，直接使用零样本模式
        if not use_rag:
            prompt = create_zero_shot_prompt(user_input, task)
        # 如果item中有profile信息，使用它；否则使用全局profile_data
        elif item.get("profile", []):
            # 使用当前item的profile信息
            prompt_generator = create_prompt_generator(
                num_retrieve=min(num_retrieve, len(item.get("profile", []))),  # 最多使用指定数量的profile
                ret_type=ret_type,
                use_rag=True
            )
            prompt = prompt_generator(user_input, item.get("profile", []), task)
        elif profile_data:
            # 使用全局profile数据
            prompt_generator = create_prompt_generator(
                num_retrieve=num_retrieve, 
                ret_type=ret_type,
                use_rag=True
            )
            prompt = prompt_generator(user_input, profile_data, task)
        else:
            # 没有profile信息，使用零样本模式
            prompt = create_zero_shot_prompt(user_input, task)
        
        prompts.append(prompt)
    return prompts


def generate_answers(model, tokenizer, test_data: List[Dict], output_path: str,
                     max_length: int = 256, temperature: float = 0.7, batch_size: int = 4,
                     task: str = "general", profile_data: List[Dict] = None, use_rag: bool = True, 
                     ret_type: str = "bm25", num_retrieve: int = 1) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    results = []

    start_time = time.time()
    for i in range(0, len(test_data), batch_size):
        batch = test_data[i:i + batch_size]
        prompts = prepare_batch_prompts(batch, task, profile_data, use_rag, ret_type, num_retrieve)

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        )

        # 将输入移动到模型设备
        if torch.cuda.is_available():
            inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            if torch.cuda.is_available():
                autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_length,
                        temperature=temperature,
                        do_sample=True,
                        top_p=0.9,
                        top_k=50,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                        repetition_penalty=1.1,
                    )
            else:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                    repetition_penalty=1.1,
                )

        generated = tokenizer.batch_decode(outputs, skip_special_tokens=True)

        # 从完整输出中截取新增内容（简单策略：去掉原始prompt前缀）
        for j, item in enumerate(batch):
            full_text = generated[j]
            prompt_text = prompts[j]
            answer = full_text[len(prompt_text):].strip() if full_text.startswith(prompt_text) else full_text

            results.append({
                "user_id": item.get("name") or item.get("user_id") or f"user_{i + j}",
                "query": item.get("input") or item.get("query") or item.get("text") or "",
                "generated_answer": answer,
                "ground_truth": item.get("output", ""),
            })

        if (i // batch_size) % 5 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

        if (i + batch_size) % (batch_size * 10) == 0:
            elapsed = time.time() - start_time
            print(f"Processed {min(i + batch_size, len(test_data))}/{len(test_data)} | Elapsed: {elapsed:.1f}s")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    total_time = time.time() - start_time
    print(f"Done. Saved {len(results)} results to {output_path} | Time: {total_time:.1f}s")


def split_samples_for_gpus(samples: List[Dict], num_gpus: int) -> List[Tuple[List[Dict], int]]:
    if num_gpus <= 1 or len(samples) == 0:
        return [(samples, 0)]
    chunks: List[Tuple[List[Dict], int]] = []
    per = len(samples) // num_gpus
    rem = len(samples) % num_gpus
    start = 0
    for gid in range(num_gpus):
        size = per + (1 if gid < rem else 0)
        end = start + size
        if start < len(samples):
            chunks.append((samples[start:end], gid))
        start = end
    return chunks


def generate_on_gpu(base_model: str, samples: List[Dict], gpu_id: int,
                    max_length: int, temperature: float, batch_size: int,
                    task: str = "general", profile_data: List[Dict] = None, use_rag: bool = True,
                    ret_type: str = "bm25", num_retrieve: int = 1) -> List[Dict]:
    # 为该GPU加载独立的模型与分词器
    model, tokenizer = load_model(base_model, gpu_id=gpu_id)
    results: List[Dict] = []
    start_time = time.time()

    for i in range(0, len(samples), batch_size):
        batch = samples[i:i + batch_size]
        prompts = prepare_batch_prompts(batch, task, profile_data, use_rag, ret_type, num_retrieve)

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,
        )

        device = f"cuda:{gpu_id}" if torch.cuda.is_available() else model.device
        if torch.cuda.is_available():
            inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            if torch.cuda.is_available():
                autocast_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast(device_type="cuda", dtype=autocast_dtype):
                    outputs = model.generate(
                        **inputs,
                        max_new_tokens=max_length,
                        temperature=temperature,
                        do_sample=True,
                        top_p=0.9,
                        top_k=50,
                        pad_token_id=tokenizer.eos_token_id,
                        eos_token_id=tokenizer.eos_token_id,
                        use_cache=True,
                        repetition_penalty=1.1,
                    )
            else:
                outputs = model.generate(
                    **inputs,
                    max_new_tokens=max_length,
                    temperature=temperature,
                    do_sample=True,
                    top_p=0.9,
                    top_k=50,
                    pad_token_id=tokenizer.eos_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                    use_cache=True,
                    repetition_penalty=1.1,
                )

        generated = tokenizer.batch_decode(outputs, skip_special_tokens=True)
        for j, item in enumerate(batch):
            full_text = generated[j]
            prompt_text = prompts[j]
            answer = full_text[len(prompt_text):].strip() if full_text.startswith(prompt_text) else full_text
            results.append({
                "user_id": item.get("name") or item.get("user_id") or f"user_{i + j}",
                "query": item.get("input") or item.get("query") or item.get("text") or "",
                "generated_answer": answer,
                "ground_truth": item.get("output", ""),
                "gpu_id": gpu_id,
            })

        if (i // batch_size) % 5 == 0 and torch.cuda.is_available():
            torch.cuda.empty_cache()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    elapsed = time.time() - start_time
    print(f"GPU {gpu_id}: done {len(samples)} samples in {elapsed:.1f}s")
    return results


def generate_answers_multi_gpu(base_model: str, test_data: List[Dict], output_path: str,
                               max_length: int, temperature: float, batch_size: int, num_gpus: int,
                               task: str = "general", profile_data: List[Dict] = None, use_rag: bool = True,
                               ret_type: str = "bm25", num_retrieve: int = 1) -> None:
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    if not torch.cuda.is_available():
        print("CUDA不可用，回退单卡CPU推理。")
        model, tokenizer = load_model(base_model)
        return generate_answers(model, tokenizer, test_data, output_path, max_length, temperature, batch_size, task, profile_data, use_rag, ret_type, num_retrieve)

    available = torch.cuda.device_count()
    use_gpus = min(num_gpus or available, available)
    if use_gpus <= 1:
        model, tokenizer = load_model(base_model)
        return generate_answers(model, tokenizer, test_data, output_path, max_length, temperature, batch_size, task, profile_data, use_rag, ret_type, num_retrieve)

    print(f"并行推理: 使用 {use_gpus}/{available} 张GPU")
    chunks = split_samples_for_gpus(test_data, use_gpus)

    all_results: List[Dict] = []
    with ThreadPoolExecutor(max_workers=use_gpus) as executor:
        futures = []
        for samples, gid in chunks:
            futures.append(
                executor.submit(
                    generate_on_gpu, base_model, samples, gid, max_length, temperature, batch_size, task, profile_data, use_rag, ret_type, num_retrieve
                )
            )
        for fut in as_completed(futures):
            res = fut.result()
            all_results.extend(res)

    # 维持与输入顺序一致（按 user_id 或原序回排）
    uid_to_idx = {}
    for idx, item in enumerate(test_data):
        uid = item.get("name") or item.get("user_id") or f"user_{idx}"
        uid_to_idx[uid] = idx
    all_results.sort(key=lambda r: uid_to_idx.get(r.get("user_id"), 1e12))

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)
    print(f"Done. Saved {len(all_results)} results to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Zero-Shot inference with base Llama3 on test set")
    parser.add_argument("--test_data_path", type=str, required=True, help="测试数据路径(JSON)")
    parser.add_argument("--output_path", type=str, default="./zero_shot_answers.json", help="输出文件路径")
    parser.add_argument("--base_model", type=str, default="meta-llama/Meta-Llama-3-8B-Instruct", help="基础模型名称")
    parser.add_argument("--max_length", type=int, default=256, help="生成的最大新tokens数量")
    parser.add_argument("--temperature", type=float, default=0.7, help="采样温度")
    parser.add_argument("--batch_size", type=int, default=4, help="批大小")
    parser.add_argument("--num_gpus", type=int, default=None, help="使用的GPU数量（默认自动）")
    parser.add_argument("--task", type=str, default="general", choices=["general", "topic_writing", "product_review_writing", "generation_abstract", "email_generation"], help="任务类型")
    parser.add_argument("--profile_data_path", type=str, default=None, help="Profile数据路径（可选，如果测试数据中已包含profile则不需要）")
    parser.add_argument("--ret_type", type=str, default="bm25", choices=["bm25", "contriver", "random", "rec", "first"], help="检索类型")
    parser.add_argument("--num_retrieve", type=int, default=1, help="检索的示例数量")
    parser.add_argument("--use_rag", action="store_true", default=False, help="是否使用RAG模式（默认零样本模式）")
    args = parser.parse_args()

    try:
        test_data = load_test_data(args.test_data_path)
        
        # 检查测试数据中是否包含profile信息
        has_profile_in_data = any("profile" in item for item in test_data[:5])  # 检查前5个样本
        
        if args.use_rag:
            if has_profile_in_data:
                print("✅ 检测到测试数据中包含profile信息，将使用内置profile进行检索增强")
            else:
                print("ℹ️  测试数据中未检测到profile信息，但指定使用RAG模式，将尝试使用外部profile")
        else:
            print("🎯 使用纯零样本推理模式（不使用任何检索或示例）")
        
        # 加载profile数据（如果提供）
        profile_data = None
        if args.profile_data_path:
            try:
                profile_data = load_test_data(args.profile_data_path)
                print(f"✅ 从外部文件加载了 {len(profile_data)} 个profile示例")
            except Exception as e:
                print(f"⚠️  无法加载外部profile数据: {e}")
                profile_data = None
        elif not has_profile_in_data and not args.use_rag:
            print("ℹ️  未提供profile数据，将使用纯零样本推理")
        
        if args.num_gpus and (args.num_gpus > 1):
            generate_answers_multi_gpu(
                args.base_model, test_data, args.output_path,
                max_length=args.max_length,
                temperature=args.temperature,
                batch_size=args.batch_size,
                num_gpus=args.num_gpus,
                task=args.task,
                profile_data=profile_data,
                use_rag=args.use_rag,
                ret_type=args.ret_type,
                num_retrieve=args.num_retrieve,
            )
        else:
            model, tokenizer = load_model(args.base_model)
            generate_answers(
                model, tokenizer, test_data, args.output_path,
                max_length=args.max_length,
                temperature=args.temperature,
                batch_size=args.batch_size,
                task=args.task,
                profile_data=profile_data,
                use_rag=args.use_rag,
                ret_type=args.ret_type,
                num_retrieve=args.num_retrieve,
            )
    except Exception as e:
        print(f"运行失败: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise


if __name__ == "__main__":
    sys.exit(main())