#!/usr/bin/env python3
"""
LoRA训练脚本
为每个聚类训练专门的LoRA适配器
与longlamp_prompt_generator.py保持一致的prompt构建逻辑
支持多卡训练和主要参数配置
"""

import argparse
import json
import os
import sys
import time
import torch
import torch.distributed as dist
from typing import List, Dict, Any, Tuple
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, 
    TrainingArguments, Trainer, DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model, TaskType, PeftModel
from datasets import Dataset
from tqdm import tqdm
import numpy as np
import re


class LongLaMPPromptGenerator:
    """LongLaMP风格的Prompt生成器，与longlamp_prompt_generator.py保持一致"""
    
    def __init__(self, task_type: str = "general", max_length: int = 512, tokenizer=None):
        self.task_type = task_type
        self.max_length = max_length
        self.tokenizer = tokenizer
    
    def extract_first_n_words(self, text: str, n: int = 750) -> str:
        """提取前N个单词"""
        if not text:
            return ""
        words = text.split()
        first_n_words = words[:n]
        return ' '.join(first_n_words)
    
    def create_generation_topic_prompt(self, inp: str, profile_data: List[Dict[str, Any]], max_length: int = None, tokenizer=None) -> str:
        """创建主题写作的prompt，与longlamp_prompt_generator.py保持一致"""
        if not profile_data:
            return inp
        
        prompts = []
        max_len = max_length or self.max_length
        tok = tokenizer or self.tokenizer
        
        for p in profile_data:
            if 'input' in p and 'output' in p:
                if tok:
                    # 使用tokenizer进行长度控制
                    tokens = tok(p["output"], max_length=max_len, truncation=True)
                    content = tok.batch_decode([tokens['input_ids']], skip_special_tokens=True)[0]
                else:
                    # 如果没有tokenizer，直接截断
                    content = self.extract_first_n_words(p["output"], max_len // 4)
                
                prompt = f'"{p["input"]}" is a summary for "{content}" '
                prompts.append(prompt)
        
        if prompts:
            profile_text = ", and ".join(prompts)
            return f'{profile_text}. Following the given patterns, {inp}'
        else:
            return inp
    
    def create_generation_product_review_prompt(self, inp: str, profile_data: List[Dict[str, Any]], max_length: int = None, tokenizer=None) -> str:
        """创建产品评论的prompt，与longlamp_prompt_generator.py保持一致"""
        if not profile_data:
            return inp
        
        prompts = []
        max_len = max_length or self.max_length
        tok = tokenizer or self.tokenizer
        
        for p in profile_data:
            if 'overall' in p and 'description' in p and 'summary' in p and 'reviewText' in p:
                if tok:
                    # 使用tokenizer进行长度控制
                    tokens = tok(p["reviewText"], max_length=max_len, truncation=True)
                    review_text = tok.batch_decode([tokens['input_ids']], skip_special_tokens=True)[0]
                else:
                    # 如果没有tokenizer，直接截断
                    review_text = self.extract_first_n_words(p["reviewText"], max_len // 4)
                
                prompt = f'"{p["overall"]}" is a rating for the product with description "{p["description"]}". "{p["summary"]}" is summary for "{review_text}" '
                prompts.append(prompt)
        
        if prompts:
            profile_text = ", and ".join(prompts)
            return f'{profile_text}. Following the given patterns {inp}'
        else:
            return inp
    
    def create_abstract_paper_prompt(self, inp: str, profile_data: List[Dict[str, Any]], max_length: int = None, tokenizer=None) -> str:
        """创建学术摘要的prompt，与longlamp_prompt_generator.py保持一致"""
        if not profile_data:
            return inp
        
        prompts = []
        max_len = max_length or self.max_length
        tok = tokenizer or self.tokenizer
        
        for p in profile_data:
            if 'abstract' in p and 'title' in p:
                # 提取前750个单词
                extracted_text = self.extract_first_n_words(p["abstract"], 750)
                
                if tok:
                    # 使用tokenizer进行长度控制
                    tokens = tok(extracted_text, max_length=max_len, truncation=True)
                    abstract_text = tok.batch_decode([tokens['input_ids']], skip_special_tokens=True)[0]
                else:
                    # 如果没有tokenizer，直接截断
                    abstract_text = self.extract_first_n_words(extracted_text, max_len // 2)
                
                prompt = f'"{abstract_text}" is the abstract for the title "{p["title"]}"'
                prompts.append(prompt)
        
        if prompts:
            profile_text = ", and ".join(prompts)
            return f'{profile_text}. Use the above abstracts as context to understand the style and language of the user and, {inp}'
        else:
            return inp
    
    def create_email_generation_prompt(self, inp: str, profile_data: List[Dict[str, Any]], max_length: int = None, tokenizer=None) -> str:
        """创建邮件生成的prompt，与longlamp_prompt_generator.py保持一致"""
        if not profile_data:
            return inp
        
        prompts = []
        max_len = max_length or self.max_length
        tok = tokenizer or self.tokenizer
        
        for p in profile_data:
            if 'title' in p and 'text' in p:
                if tok:
                    # 使用tokenizer进行长度控制
                    tokens = tok(p["text"], max_length=max_len, truncation=True)
                    text = tok.batch_decode([tokens['input_ids']], skip_special_tokens=True)[0]
                else:
                    # 如果没有tokenizer，直接截断
                    text = self.extract_first_n_words(p["text"], max_len // 2)
                
                prompt = f'"{p["title"]}" is the title for "{text}" '
                prompts.append(prompt)
        
        if prompts:
            profile_text = ", and ".join(prompts)
            return f'{profile_text}. {inp}'
        else:
            return inp
    
    def generate_prompt(self, input_text: str, profile_data: List[Dict[str, Any]], 
                       task_type: str = None, max_length: int = None) -> str:
        """根据任务类型生成相应的prompt，与longlamp_prompt_generator.py保持一致"""
        task = task_type or self.task_type
        max_len = max_length or self.max_length
        
        if task == "generation_abstract":
            return self.create_abstract_paper_prompt(input_text, profile_data, max_len, self.tokenizer)
        elif task == "topic_writing":
            return self.create_generation_topic_prompt(input_text, profile_data, max_len, self.tokenizer)
        elif task == "product_review_writing":
            return self.create_generation_product_review_prompt(input_text, profile_data, max_len, self.tokenizer)
        elif task == "email_generation":
            return self.create_email_generation_prompt(input_text, profile_data, max_len, self.tokenizer)
        else:
            # 默认使用摘要生成格式
            return self.create_abstract_paper_prompt(input_text, profile_data, max_len, self.tokenizer)


class LoRATrainer:
    """LoRA训练器"""
    
    def __init__(self, 
                 base_model_name: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
                 lora_r: int = 64,
                 lora_alpha: int = 128,
                 lora_dropout: float = 0.1,
                 device: str = "cuda",
                 num_gpus: int = 1):
        
        self.base_model_name = base_model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.device = device
        self.num_gpus = num_gpus
        
        print(f"🚀 初始化LoRA训练器")
        print(f"  基础模型: {base_model_name}")
        print(f"  LoRA rank: {lora_r}")
        print(f"  LoRA alpha: {lora_alpha}")
        print(f"  LoRA dropout: {lora_dropout}")
        print(f"  GPU数量: {num_gpus}")
        
        # 加载tokenizer
        print(f"Loading tokenizer: {base_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        
        # 初始化LongLaMP prompt生成器
        self.prompt_generator = LongLaMPPromptGenerator(
            task_type="general",
            max_length=512,
            tokenizer=self.tokenizer
        )
        
        print(f"✅ LoRA训练器初始化完成")
    
    def load_cluster_info(self, cluster_info_path: str) -> Dict[str, Any]:
        """加载聚类信息"""
        print(f"📂 加载聚类信息: {cluster_info_path}")
        
        with open(cluster_info_path, 'r', encoding='utf-8') as f:
            cluster_info = json.load(f)
        
        print(f"✅ 加载聚类信息完成")
        print(f"  📊 聚类数量: {cluster_info['k']}")
        print(f"  👥 用户数量: {len(cluster_info['user_assignments'])}")
        
        return cluster_info
    
    def prepare_training_data(self, data: List[Dict[str, Any]], 
                            cluster_info: Dict[str, Any], 
                            cluster_id: int,
                            use_profile: bool = True,
                            task_type: str = "generation_abstract") -> List[Dict[str, str]]:
        """准备训练数据，使用LongLaMP prompt生成器"""
        print(f"📊 准备cluster_{cluster_id}的训练数据")
        
        # 获取属于当前聚类的用户
        cluster_users = [
            user_id for user_id, assigned_cluster in cluster_info['user_assignments'].items()
            if assigned_cluster == cluster_id
        ]
        
        print(f"  👥 聚类 {cluster_id} 包含 {len(cluster_users)} 个用户")
        
        # 筛选属于当前聚类的数据
        cluster_data = []
        for item in data:
            user_id = item.get('name', 'unknown')
            if user_id in cluster_users:
                cluster_data.append(item)
        
        print(f"  📝 找到 {len(cluster_data)} 条训练数据")
        
        # 准备训练样本
        training_samples = []
        
        for item in tqdm(cluster_data, desc=f"Preparing cluster_{cluster_id} data"):
            try:
                # 使用LongLaMP prompt生成器构建prompt
                input_text = item.get('input', '').strip()
                if not input_text:
                    continue
                
                # 提取用户profile数据
                profile_data = []
                if use_profile and 'profile' in item and isinstance(item['profile'], list):
                    profile_data = item['profile']
                
                # 使用LongLaMP prompt生成器
                prompt = self.prompt_generator.generate_prompt(
                    input_text=input_text,
                    profile_data=profile_data,
                    task_type=task_type,
                    max_length=512
                )
                
                if prompt and prompt.strip():
                    training_samples.append({
                        'text': prompt,
                        'user_id': item.get('name', 'unknown'),
                        'cluster_id': cluster_id,
                        'input': input_text,
                        'output': item.get('output', '')
                    })
            except Exception as e:
                print(f"⚠️ 处理数据项失败: {e}")
                continue
        
        print(f"✅ 准备了 {len(training_samples)} 个训练样本")
        return training_samples
    
    
    def train_lora_for_cluster(self, cluster_id: int, training_data: List[Dict[str, str]], 
                              output_dir: str = "./cluster_loras", 
                              use_profile: bool = True,
                              task_type: str = "generation_abstract",
                              num_epochs: int = 10,
                              batch_size: int = 4,
                              learning_rate: float = 2e-4,
                              warmup_steps: int = 100,
                              gradient_accumulation_steps: int = 4,
                              save_steps: int = 200,
                              logging_steps: int = 10,
                              max_length: int = 512):
        """为单个聚类训练LoRA，支持多卡训练和主要参数配置"""
        print(f"\n🎯 开始训练cluster_{cluster_id}的LoRA模型")
        print(f"  📊 训练样本数: {len(training_data)}")
        print(f"  🔧 训练参数:")
        print(f"    - 训练轮数: {num_epochs}")
        print(f"    - 批次大小: {batch_size}")
        print(f"    - 学习率: {learning_rate}")
        print(f"    - 预热步数: {warmup_steps}")
        print(f"    - 梯度累积: {gradient_accumulation_steps}")
        print(f"    - GPU数量: {self.num_gpus}")
        
        if not training_data:
            print(f"⚠️ Cluster {cluster_id} 没有训练数据，跳过")
            return
        
        # 创建聚类目录
        cluster_dir = os.path.join(output_dir, f"cluster_{cluster_id}")
        os.makedirs(cluster_dir, exist_ok=True)
        
        # 准备数据集
        dataset = Dataset.from_list(training_data)
        
        def tokenize_function(examples):
            return self.tokenizer(
                examples['text'],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt"
            )
        
        tokenized_dataset = dataset.map(tokenize_function, batched=True, remove_columns=dataset.column_names)
        
        # 加载基础模型
        print(f"🔧 加载基础模型: {self.base_model_name}")
        base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            torch_dtype=torch.float16,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True
        )
        
        # 配置LoRA
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            lora_dropout=self.lora_dropout,
            target_modules=["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )
        
        # 应用LoRA
        model = get_peft_model(base_model, lora_config)
        
        # 多卡训练配置
        if self.num_gpus > 1:
            print(f"🚀 配置多卡训练: {self.num_gpus} GPUs")
            # 使用DDP进行多卡训练
            training_args = TrainingArguments(
                output_dir=cluster_dir,
                num_train_epochs=num_epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size * 2,
                gradient_accumulation_steps=gradient_accumulation_steps,
                learning_rate=learning_rate,
                warmup_steps=warmup_steps,
                logging_steps=logging_steps,
                save_steps=save_steps,
                save_total_limit=3,
                remove_unused_columns=False,
                dataloader_pin_memory=True,
                dataloader_num_workers=4,
                bf16=True,
                tf32=True,
                gradient_checkpointing=True,
                optim="adamw_torch_fused",
                lr_scheduler_type="cosine",
                weight_decay=0.01,
                max_grad_norm=1.0,
                ddp_find_unused_parameters=False,
                dataloader_drop_last=True,
                group_by_length=True,
                # 多卡训练参数
                ddp_backend="nccl",
                local_rank=-1,
                deepspeed=None,  # 可以配置DeepSpeed
            )
        else:
            # 单卡训练配置
            training_args = TrainingArguments(
                output_dir=cluster_dir,
                num_train_epochs=num_epochs,
                per_device_train_batch_size=batch_size,
                per_device_eval_batch_size=batch_size * 2,
                gradient_accumulation_steps=gradient_accumulation_steps,
                learning_rate=learning_rate,
                warmup_steps=warmup_steps,
                logging_steps=logging_steps,
                save_steps=save_steps,
                save_total_limit=3,
                remove_unused_columns=False,
                dataloader_pin_memory=True,
                dataloader_num_workers=0,
                bf16=True,
                tf32=True,
                gradient_checkpointing=False,
                optim="adamw_torch_fused",
                lr_scheduler_type="cosine",
                weight_decay=0.01,
                max_grad_norm=1.0,
                dataloader_drop_last=True,
                group_by_length=True,
            )
        
        # 数据整理器
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False,
        )
        
        # 创建训练器
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=tokenized_dataset,
            data_collator=data_collator,
        )
        
        # 开始训练
        print(f"🚀 开始训练cluster_{cluster_id}的LoRA模型...")
        start_time = time.time()
        
        trainer.train()
        
        # 保存模型
        trainer.save_model()
        self.tokenizer.save_pretrained(cluster_dir)
        
        # 保存聚类信息
        cluster_info = {
            'cluster_id': cluster_id,
            'num_samples': len(training_data),
            'task_type': task_type,
            'use_profile': use_profile,
            'base_model': self.base_model_name,
            'lora_config': {
                'r': self.lora_r,
                'alpha': self.lora_alpha,
                'dropout': self.lora_dropout
            },
            'training_config': {
                'num_epochs': num_epochs,
                'batch_size': batch_size,
                'learning_rate': learning_rate,
                'warmup_steps': warmup_steps,
                'gradient_accumulation_steps': gradient_accumulation_steps,
                'max_length': max_length,
                'num_gpus': self.num_gpus
            }
        }
        
        cluster_info_path = os.path.join(cluster_dir, "cluster_info.json")
        with open(cluster_info_path, 'w', encoding='utf-8') as f:
            json.dump(cluster_info, f, ensure_ascii=False, indent=2)
        
        elapsed_time = time.time() - start_time
        print(f"✅ Cluster {cluster_id} LoRA训练完成，耗时: {elapsed_time:.1f}s")
        print(f"💾 模型保存到: {cluster_dir}")
    
    def train_all_clusters(self, data_path: str, cluster_info_path: str, 
                           output_dir: str = "./cluster_loras",
                           use_profile: bool = True,
                           task_type: str = "generation_abstract",
                           num_epochs: int = 10,
                           batch_size: int = 4,
                           learning_rate: float = 2e-4,
                           warmup_steps: int = 100,
                           gradient_accumulation_steps: int = 4,
                           save_steps: int = 200,
                           logging_steps: int = 10,
                           max_length: int = 512):
        """训练所有聚类的LoRA模型，支持多卡训练和主要参数配置"""
        print(f"🎯 开始训练所有聚类的LoRA模型")
        print(f"  🔧 训练配置:")
        print(f"    - 任务类型: {task_type}")
        print(f"    - 使用Profile: {use_profile}")
        print(f"    - 训练轮数: {num_epochs}")
        print(f"    - 批次大小: {batch_size}")
        print(f"    - 学习率: {learning_rate}")
        print(f"    - GPU数量: {self.num_gpus}")
        
        # 加载数据
        print(f"📂 加载训练数据: {data_path}")
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 加载聚类信息
        cluster_info = self.load_cluster_info(cluster_info_path)
        
        # 获取聚类数量
        num_clusters = cluster_info['k']
        print(f"📊 将为 {num_clusters} 个聚类训练LoRA模型")
        
        # 为每个聚类训练LoRA
        for cluster_id in range(num_clusters):
            print(f"\n{'='*60}")
            print(f"处理聚类 {cluster_id}/{num_clusters-1}")
            
            # 准备训练数据
            training_data = self.prepare_training_data(
                data, cluster_info, cluster_id, use_profile, task_type
            )
            
            # 训练LoRA
            self.train_lora_for_cluster(
                cluster_id, training_data, output_dir, use_profile, task_type,
                num_epochs, batch_size, learning_rate, warmup_steps,
                gradient_accumulation_steps, save_steps, logging_steps, max_length
            )
        
        # 保存全局聚类信息
        global_cluster_info = {
            'n_clusters': num_clusters,
            'cluster_centers': cluster_info['cluster_centers'],
            'user_assignments': cluster_info['user_assignments'],
            'base_model': self.base_model_name,
            'task_type': task_type,
            'use_profile': use_profile,
            'lora_config': {
                'r': self.lora_r,
                'alpha': self.lora_alpha,
                'dropout': self.lora_dropout
            },
            'training_config': {
                'num_epochs': num_epochs,
                'batch_size': batch_size,
                'learning_rate': learning_rate,
                'warmup_steps': warmup_steps,
                'gradient_accumulation_steps': gradient_accumulation_steps,
                'max_length': max_length,
                'num_gpus': self.num_gpus
            }
        }
        
        global_info_path = os.path.join(output_dir, "cluster_info.json")
        with open(global_info_path, 'w', encoding='utf-8') as f:
            json.dump(global_cluster_info, f, ensure_ascii=False, indent=2)
        
        print(f"\n🎉 所有聚类LoRA训练完成!")
        print(f"📁 模型保存到: {output_dir}")
        print(f"📊 训练了 {num_clusters} 个聚类模型")


def main():
    parser = argparse.ArgumentParser(description='LoRA训练 - 与longlamp_prompt_generator.py保持一致')
    parser.add_argument('--data_path', type=str, required=True,
                       help='训练数据文件路径')
    parser.add_argument('--cluster_info_path', type=str, required=True,
                       help='聚类信息文件路径')
    parser.add_argument('--output_dir', type=str, default='./cluster_loras',
                       help='LoRA模型输出目录')
    parser.add_argument('--base_model', type=str, default='meta-llama/Meta-Llama-3.1-8B-Instruct',
                       help='基础模型名称')
    
    # LoRA配置参数
    parser.add_argument('--lora_r', type=int, default=64,
                       help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=128,
                       help='LoRA alpha')
    parser.add_argument('--lora_dropout', type=float, default=0.1,
                       help='LoRA dropout')
    
    # 训练配置参数
    parser.add_argument('--num_epochs', type=int, default=10,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=2e-4,
                       help='学习率')
    parser.add_argument('--warmup_steps', type=int, default=100,
                       help='预热步数')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4,
                       help='梯度累积步数')
    parser.add_argument('--save_steps', type=int, default=200,
                       help='保存步数')
    parser.add_argument('--logging_steps', type=int, default=10,
                       help='日志步数')
    parser.add_argument('--max_length', type=int, default=512,
                       help='最大序列长度')
    
    # 多卡训练参数
    parser.add_argument('--num_gpus', type=int, default=1,
                       help='GPU数量')
    parser.add_argument('--device', type=str, default='cuda',
                       help='训练设备')
    
    # 任务配置参数
    parser.add_argument('--use_profile', action='store_true',
                       help='是否使用用户profile')
    parser.add_argument('--task_type', type=str, default='generation_abstract',
                       choices=['generation_abstract', 'topic_writing', 'product_review_writing', 'email_generation'],
                       help='任务类型')
    
    args = parser.parse_args()
    
    try:
        # 初始化训练器
        trainer = LoRATrainer(
            base_model_name=args.base_model,
            lora_r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            device=args.device,
            num_gpus=args.num_gpus
        )
        
        # 开始训练
        trainer.train_all_clusters(
            data_path=args.data_path,
            cluster_info_path=args.cluster_info_path,
            output_dir=args.output_dir,
            use_profile=args.use_profile,
            task_type=args.task_type,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            warmup_steps=args.warmup_steps,
            gradient_accumulation_steps=args.gradient_accumulation_steps,
            save_steps=args.save_steps,
            logging_steps=args.logging_steps,
            max_length=args.max_length
        )
        
        print(f"\n✅ LoRA训练完成!")
        print(f"📁 模型保存到: {args.output_dir}")
        
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise


if __name__ == "__main__":
    main()
