#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
验证 LoRA Cluster - 测试历史文章
✅ 测试 LoRA 对历史文章的泛化能力（这些标题在训练时没见过）
✅ 分开加载 Base Model 和 LoRA Model
"""
import argparse
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import torch
import json
import os
import random

def generate(model, tokenizer, prompt, device="cuda", max_new_tokens=50):
    """生成文本"""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    
    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    
    full_text = tokenizer.decode(output[0], skip_special_tokens=True)
    
    # 提取生成部分
    if prompt in full_text:
        generated = full_text.replace(prompt, "", 1).strip()
    else:
        generated = full_text
    
    # 简单清理：只取第一行
    generated = generated.split('\n')[0].strip()
    
    # 截断括号和垃圾标记
    for marker in ['(', '[', ')', ']']:
        if marker in generated:
            pos = generated.find(marker)
            if pos > 10:
                generated = generated[:pos].strip()
                break
    
    return generated

def load_lamp4_train_data(data_path: str, cluster_info_path: str, cluster_id: int):
    """加载训练数据"""
    print(f"📥 加载数据: {data_path}")
    
    with open(data_path, 'r', encoding='utf-8') as f:
        raw_data = json.load(f)
    
    if isinstance(raw_data, dict) and "questions" in raw_data:
        questions = raw_data["questions"]
    elif isinstance(raw_data, list):
        questions = raw_data
    else:
        raise ValueError(f"未知格式")
    
    print(f"📥 加载 cluster 映射: {cluster_info_path}")
    with open(cluster_info_path, 'r', encoding='utf-8') as f:
        cluster_info = json.load(f)
    
    cluster_questions = cluster_info['clusters'][str(cluster_id)]
    cluster_questions_set = set(cluster_questions)
    
    print(f"✅ Cluster {cluster_id} 有 {len(cluster_questions)} 个问题")
    
    # 提取历史文章样本
    cluster_samples = []
    for q in questions:
        qid = str(q['id'])
        if qid not in cluster_questions_set:
            continue
        
        profile = q.get('profile', [])
        if len(profile) < 2:  # 至少需要2条
            continue
        
        # 处理 profile
        processed_profile = []
        for hist in profile[:10]:
            title = hist.get('title', '')
            text = hist.get('text', '')
            if title and text:
                if len(text) > 1000:
                    text = text[:1000]
                processed_profile.append({
                    'title': title,
                    'text': text
                })
        
        if len(processed_profile) < 2:
            continue
        
        # ✅ 为每条历史文章创建一个测试样本
        for target_idx in range(len(processed_profile)):
            target = processed_profile[target_idx]
            
            # 用其他历史构造 context
            context = [
                processed_profile[i]
                for i in range(len(processed_profile))
                if i != target_idx
            ]
            
            cluster_samples.append({
                'question_id': qid,
                'target_title': target['title'],  # 真实标题
                'target_text': target['text'],    # 文章
                'context_profile': context,       # 其他历史
                'target_idx': target_idx,
            })
    
    print(f"✅ 提取 {len(cluster_samples)} 个历史文章样本")
    return cluster_samples

def build_prompt(article: str, context_profile: list) -> str:
    """
    构造 LaMP-4 prompt
    ✅ 用其他历史作为 context，生成目标文章的标题
    """
    if not context_profile:
        return f'Generate a headline for the following article "{article}". OUTPUT:'
    
    history_prompts = []
    for p in context_profile:
        history_prompts.append(f'"{p["title"]}" is the title for "{p["text"]}"')
    
    history_text = ", and ".join(history_prompts)
    return f'{history_text}. Following these examples, generate a headline for the following article: "{article}". OUTPUT:'

def main():
    parser = argparse.ArgumentParser(description="验证 Cluster LoRA - 测试历史文章")
    parser.add_argument("--base-model", type=str, required=True)
    parser.add_argument("--lora-dir", type=str, required=True)
    parser.add_argument("--cluster-id", type=int, required=True)
    parser.add_argument("--train-data", type=str, required=True)
    parser.add_argument("--cluster-info-path", type=str, required=True)
    parser.add_argument("--num-samples", type=int, default=5)
    parser.add_argument("--max-new-tokens", type=int, default=50)
    
    args = parser.parse_args()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    print("="*80)
    print("🔍 验证 Cluster LoRA - 测试历史文章（LoRA训练时没见过）")
    print("="*80)
    
    print("\n📦 加载 tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # ✅ 分开加载两个模型
    print(f"\n📦 加载 Base Model #1（用于对比）...")
    base_model_clean = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)
    print(f"✅ Base Model #1 加载完成")
    
    print(f"\n📦 加载 Base Model #2（用于加载 LoRA）...")
    base_model_for_lora = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)
    
    lora_path = os.path.join(args.lora_dir, f"cluster_{args.cluster_id}")
    print(f"\n📦 加载 Cluster {args.cluster_id} 的 LoRA...")
    
    if not os.path.exists(lora_path):
        print(f"❌ LoRA 路径不存在: {lora_path}")
        return
    
    cluster_model = PeftModel.from_pretrained(
        base_model_for_lora,
        lora_path,
        torch_dtype=torch.bfloat16,
    ).to(device)
    print(f"✅ Cluster LoRA 加载完成")
    
    print(f"\n📥 加载数据（提取历史文章样本）...")
    cluster_samples = load_lamp4_train_data(
        args.train_data,
        args.cluster_info_path,
        args.cluster_id
    )
    
    if len(cluster_samples) == 0:
        print("❌ 没有样本")
        return
    
    # 随机抽样
    if len(cluster_samples) > args.num_samples:
        samples_to_test = random.sample(cluster_samples, args.num_samples)
    else:
        samples_to_test = cluster_samples
    
    print(f"\n🔍 测试 {len(samples_to_test)} 个历史文章样本")
    print("⚠️ 这些标题在 LoRA 训练时没见过（只在 prompt 里出现）\n")
    
    for i, sample in enumerate(samples_to_test):
        print(f"\n{'='*80}")
        print(f"样本 {i+1}/{len(samples_to_test)} - 问题ID: {sample['question_id']}, 历史#{sample['target_idx']}")
        print(f"{'='*80}")
        
        prompt = build_prompt(sample['target_text'], sample['context_profile'])
        
        print(f"\n📝 测试目标（历史文章）:")
        print(f"  文章: {sample['target_text'][:100]}...")
        print(f"  真实标题: {sample['target_title']}")
        
        print(f"\n🤖 Base Model 生成:")
        base_output = generate(base_model_clean, tokenizer, prompt, device, args.max_new_tokens)
        print(f"  → {base_output}")
        
        print(f"\n🎯 Cluster LoRA 生成:")
        cluster_output = generate(cluster_model, tokenizer, prompt, device, args.max_new_tokens)
        print(f"  → {cluster_output}")
        
        # 判断
        if base_output == cluster_output:
            print(f"  ⚠️ 与 Base 相同 - LoRA 没有差异")
        else:
            print(f"  ✅ 与 Base 不同 - LoRA 有风格差异")
        
        # 简单相似度判断
        if cluster_output.lower() == sample['target_title'].lower():
            print(f"  🎉 完美匹配！")
        elif sample['target_title'][:20].lower() in cluster_output.lower():
            print(f"  👍 部分匹配")
    
    print("\n" + "="*80)
    print("💡 判断标准:")
    print("  这些历史标题在训练时只在 prompt 里出现，没有作为目标")
    print("  如果 LoRA 仍能生成合理的标题，说明学到了风格泛化")
    print("  如果完全匹配，可能是记忆了 prompt 中的模式")
    print("="*80)

if __name__ == "__main__":
    main()