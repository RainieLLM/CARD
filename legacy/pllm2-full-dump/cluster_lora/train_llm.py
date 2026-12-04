#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LoRA训练脚本 - 支持多任务
支持：Abstract Generation, Topic Writing, LaMP-4 Headline Generation, LaMP-7 Tweet Paraphrase
Base Model: Qwen/Qwen2.5-7B-Instruct

✅ 关键修复：Labels Masking - 只对标题/输出部分计算loss
✅ 使用自定义 collator 确保 masking 生效
✅ 使用 chat template (system + user)，并关闭思考模式 enable_thinking=False


accelerate launch \
  --num_processes=8 \
  --mixed_precision=bf16 \
  --multi_gpu \
  --main_process_port 0 \
cluster_lora/train_llm.py \
  --data_path /opt/tiger/PLLM2.0/dataset/LaMP_7_user/train/train_questions.json \
  --cluster_info_path /opt/tiger/PLLM2.0/clustering_lamp7/cluster_info_k1_kmeans.json \
  --output_dir cluster_loras_lamp7_k1 \
  --task_type lamp7_paraphrase \
  --use_profile

配置：
- 历史数量：10条
- 每篇文章最大：1000字符
- Prompt展示：所有10条
"""
import json
import torch
import numpy as np
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
from datasets import Dataset
from tqdm import tqdm
import os
from typing import List, Dict, Any, Optional
import argparse
from transformers import Trainer, TrainingArguments
import gc
from accelerate import PartialState
import sys

os.environ["TOKENIZERS_PARALLELISM"] = "false"

_GLOBAL_STATE = None

def get_state():
    global _GLOBAL_STATE
    if _GLOBAL_STATE is None:
        _GLOBAL_STATE = PartialState()
    return _GLOBAL_STATE

# ========================================
# Prompt生成器
# ========================================
class LongLaMPPromptGenerator:
    def __init__(self, task_type: str = "general", max_length: int = 512, tokenizer=None):
        self.task_type = task_type
        self.max_length = max_length
        self.tokenizer = tokenizer
    
    def extract_first_n_words(self, text: str, n: int = 750) -> str:
        if not text:
            return ""
        return ' '.join(text.split()[:n])
    
    def create_generation_topic_prompt(self, inp: str, profile_data: List[Dict[str, Any]],
                                      max_length: int = None, tokenizer=None) -> str:
        if not profile_data:
            return inp
        
        prompts = []
        
        for p in profile_data:
            if 'input' in p and 'output' in p:
                content = p["output"]
                prompt = f'"{p["input"]}" is a summary for "{content}" '
                prompts.append(prompt)
        
        if prompts:
            return f'{", and ".join(prompts)}. Following the given patterns, {inp}'
        return inp
    
    def create_abstract_paper_prompt(self, inp: str, profile_data: List[Dict[str, Any]],
                                    max_length: int = None, tokenizer=None) -> str:
        if not profile_data:
            return inp
        
        prompts = []
        
        for p in profile_data:
            if 'abstract' in p and 'title' in p:
                abstract_text = p["abstract"]
                prompt = f'"{abstract_text}" is the abstract for the title "{p["title"]}"'
                prompts.append(prompt)
        
        if prompts:
            return f'{", and ".join(prompts)}. Use the above abstracts as context to understand the style and language of the user and, {inp}'
        return inp
    
    def create_generation_news_prompt(self, inp: str, profile_data: List[Dict[str, Any]],
                                     max_length: int = None, tokenizer=None) -> str:
        """
        LaMP-4 Headline Generation的prompt
        配置：展示所有10条历史，直接使用1000字符的文本
        """
        if not profile_data:
            return f'Generate a headline for the following article "{inp}". OUTPUT:'
        
        prompts = []
        
        # 使用所有10条历史
        for p in profile_data:
            if 'title' in p and 'text' in p:
                text = p["text"]
                prompt = f'"{p["title"]}" is the title for "{text}"'
                prompts.append(prompt)
        
        if prompts:
            history_text = ", and ".join(prompts)
            return f'{history_text}. Following these examples, generate a headline for the following article: "{inp}". OUTPUT:'
        
        return f'Generate a headline for the following article "{inp}". OUTPUT:'

    def create_lamp7_paraphrase_prompt(self, inp: str, profile_data: List[Dict[str, Any]],
                                       max_length: int = None, tokenizer=None) -> str:
        """
        LaMP-7 Tweet Paraphrase 的 prompt:
        使用 profile 中历史 tweets 作为风格示例，然后要求把 input paraphrase 成 tweet。
        """
        if not profile_data:
            return (
                "Paraphrase the following text into tweet without any explanation before or after it.\n"
                f"text: {inp}\n"
                "tweet:"
            )
        
        lines = []
        for p in profile_data:
            text = p.get("text", "")
            if text:
                lines.append(f"tweet: {text}")
        history_block = "\n".join(lines)
        
        return (
            f"{history_block}\n\n"
            "Paraphrase the following text into tweet without any explanation before or after it.\n"
            f"text: {inp}\n"
            "tweet:"
        )
    
    def generate_prompt(self, input_text: str, profile_data: List[Dict[str, Any]],
                       task_type: Optional[str] = None, max_length: int = None) -> str:
        task = task_type or self.task_type
        max_len = max_length or self.max_length
        
        if task == "topic_writing":
            return self.create_generation_topic_prompt(input_text, profile_data, max_len, self.tokenizer)
        elif task == "generation_abstract":
            return self.create_abstract_paper_prompt(input_text, profile_data, max_len, self.tokenizer)
        elif task == "lamp4_headline":
            return self.create_generation_news_prompt(input_text, profile_data, max_len, self.tokenizer)
        elif task == "lamp7_paraphrase":
            return self.create_lamp7_paraphrase_prompt(input_text, profile_data, max_len, self.tokenizer)
        else:
            return input_text

def create_longlamp_prompt_generator(task_type: str = "general", max_length: int = 512, tokenizer=None):
    return LongLaMPPromptGenerator(task_type, max_length, tokenizer)

# ========================================
# LoRA训练器
# ========================================
class LoRATrainer:
    def __init__(self, model_name: str = "Qwen/Qwen3-8B",
                 lora_r: int = 8, lora_alpha: int = 16, device: str = "cuda"):
        self.model_name = model_name
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.device = device
        
        state = get_state()
        is_main = state.is_main_process
        
        # CUDA优化
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(True)
        torch.backends.cuda.enable_math_sdp(True)
        
        self.dtype = torch.bfloat16
        
        if is_main:
            self.use_flash_attention = self._check_flash_attention()
        else:
            try:
                import flash_attn
                self.use_flash_attention = True
            except ImportError:
                self.use_flash_attention = False
    
    def _check_flash_attention(self):
        try:
            import flash_attn
            print("✅ Flash Attention 2 可用")
            return True
        except ImportError:
            print("⚠️ Flash Attention 2 不可用")
            return False
    
    def load_data(self, data_path: str) -> List[Dict[str, Any]]:
        """加载数据（支持多任务）"""
        print(f"📥 Loading data from {data_path}")
        
        with open(data_path, 'r', encoding='utf-8') as f:
            raw_data = json.load(f)
        
        # 检测 LaMP-4 questions 官方格式
        if isinstance(raw_data, dict) and "questions" in raw_data:
            print("✅ 检测到 LaMP-4 官方格式 (questions 包裹)")
            data = raw_data["questions"]
        elif isinstance(raw_data, list):
            data = raw_data
        else:
            raise ValueError(f"未知的数据格式: {type(raw_data)}, keys={list(raw_data.keys()) if isinstance(raw_data, dict) else 'N/A'}")
        
        # 已经处理过的格式
        if isinstance(data, list) and len(data) > 0 and 'user_id' in data[0]:
            print("✅ 数据已经是标准格式")
            return data
        
        if len(data) == 0:
            raise ValueError("数据为空！")
        
        first = data[0]
        
        # LaMP-4 / LaMP-7 检测
        if 'id' in first and 'input' in first and 'profile' in first:
            profile = first.get('profile', [])
            # LaMP-4：profile 里有 text+title
            if len(profile) > 0 and 'text' in profile[0] and 'title' in profile[0]:
                print("✅ 检测到 LaMP-4 数据格式")
                outputs_path = data_path.replace('_questions.json', '_outputs.json')
                if not os.path.exists(outputs_path):
                    raise FileNotFoundError(f"LaMP-4需要outputs文件: {outputs_path}")
                
                print(f"📥 加载 outputs: {outputs_path}")
                with open(outputs_path, 'r', encoding='utf-8') as f:
                    outputs_data = json.load(f)
                
                return self._convert_lamp4_data(data, outputs_data)
            # LaMP-7：profile 只有 text，没有 title
            if len(profile) > 0 and 'text' in profile[0] and 'title' not in profile[0]:
                print("✅ 检测到 LaMP-7 Tweet Paraphrase 数据格式")
                outputs_path = data_path.replace('_questions.json', '_outputs.json')
                if not os.path.exists(outputs_path):
                    raise FileNotFoundError(f"LaMP-7需要outputs文件: {outputs_path}")
                
                print(f"📥 加载 LaMP-7 outputs: {outputs_path}")
                with open(outputs_path, 'r', encoding='utf-8') as f:
                    raw_outputs = json.load(f)
                
                # 复用检测函数（支持 dict{golds:[]} 或 list）
                outputs_data = self._detect_lamp4_outputs(raw_outputs)
                return self._convert_lamp7_data(data, outputs_data)
        
        # Topic Writing
        if 'author' in first:
            print("✅ 检测到 Topic Writing 格式")
            return self._convert_topic_writing_data(data)
        
        # Abstract Generation
        if 'name' in first:
            print("✅ 检测到 Abstract Generation 格式")
            return self._convert_abstract_data(data)
        
        raise ValueError(f"未知数据格式，第一条记录的keys: {list(first.keys())}")
    
    def _detect_lamp4_outputs(self, raw_outputs: Any) -> List[Dict[str, Any]]:
        """检测并提取 LaMP outputs 格式（支持 LaMP-4 / LaMP-7）"""
        if isinstance(raw_outputs, dict):
            if "golds" in raw_outputs:
                print("✅ 检测到官方 outputs 格式 (golds)")
                outputs_list = raw_outputs["golds"]
            else:
                raise ValueError(f"outputs 是 dict 但没有 'golds' 字段！keys={list(raw_outputs.keys())}")
        elif isinstance(raw_outputs, list):
            print("✅ 检测到直接列表格式 outputs")
            outputs_list = raw_outputs
        else:
            raise ValueError(f"未知的 outputs 格式: {type(raw_outputs)}")
        
        if not outputs_list:
            raise ValueError("outputs_list 为空！")
        
        if not isinstance(outputs_list[0], dict):
            raise ValueError(f"outputs 元素应该是 dict，实际是 {type(outputs_list[0])}")
        
        if 'id' not in outputs_list[0] or 'output' not in outputs_list[0]:
            raise ValueError(f"outputs 元素缺少 'id' 或 'output' 字段: {list(outputs_list[0].keys())}")
        
        print(f"✅ outputs 验证通过: {len(outputs_list)} 条")
        return outputs_list
    
    def _convert_lamp4_data(self, questions_data: List[Dict], raw_outputs_data: Any) -> List[Dict[str, Any]]:
        """转换LaMP-4数据"""
        outputs_data = self._detect_lamp4_outputs(raw_outputs_data)
        
        id_to_output = {}
        for item in outputs_data:
            item_id = str(item['id'])
            id_to_output[item_id] = item['output']
        
        print(f"✅ Outputs映射: {len(id_to_output)} 条")
        
        processed_data = []
        skipped = 0
        
        for item in questions_data:
            user_id = str(item.get('id', 'unknown'))
            output = id_to_output.get(user_id, '')
            if not output:
                skipped += 1
                continue
            
            profile_data = []
            if 'profile' in item and isinstance(item['profile'], list):
                for article in item['profile'][:10]:
                    title = article.get('title', '')
                    text = article.get('text', '')
                    if title and text:
                        if len(text) > 1000:
                            text = text[:1000]
                        profile_data.append({
                            'title': title,
                            'text': text,
                        })
            
            profile_text = ' '.join([f"{p['title']} {p['text']}" for p in profile_data])
            
            queries = []
            if 'input' in item:
                queries.append({
                    'input': item['input'],
                    'output': output
                })
            
            processed_data.append({
                'user_id': user_id,
                'profile_text': profile_text,
                'profile_data': profile_data,
                'query': queries
            })
        
        if skipped > 0:
            print(f"⚠️ 跳过 {skipped} 个没有output的样本")
        
        print(f"✅ LaMP-4 转换完成: {len(processed_data)} 个用户, 每个用户最多10条历史(每篇<=1000字符)")
        return processed_data

    def _convert_lamp7_data(self, questions_data: List[Dict], outputs_data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """转换 LaMP-7 Tweet Paraphrase 数据"""
        id_to_output = {str(item['id']): item['output'] for item in outputs_data}
        print(f"✅ LaMP-7 Outputs映射: {len(id_to_output)} 条")
        
        processed_data = []
        skipped = 0
        
        for item in questions_data:
            user_id = str(item.get('id', 'unknown'))
            output = id_to_output.get(user_id, '')
            if not output:
                skipped += 1
                continue
            
            profile_data = []
            profile = item.get('profile', [])
            if isinstance(profile, list):
                for post in profile[:10]:
                    text = post.get('text', '')
                    if text:
                        if len(text) > 1000:
                            text = text[:1000]
                        profile_data.append({'text': text})
            
            profile_text = ' '.join(p['text'] for p in profile_data)
            
            queries = []
            if 'input' in item:
                queries.append({
                    'input': item['input'],
                    'output': output
                })
            
            processed_data.append({
                'user_id': user_id,
                'profile_text': profile_text,
                'profile_data': profile_data,
                'query': queries
            })
        
        if skipped > 0:
            print(f"⚠️ LaMP-7 跳过 {skipped} 个没有output的样本")
        
        print(f"✅ LaMP-7 转换完成: {len(processed_data)} 个用户")
        return processed_data
    
    def _convert_topic_writing_data(self, data: List[Dict]) -> List[Dict[str, Any]]:
        """转换Topic Writing数据"""
        processed_data = []
        
        for i, item in enumerate(data):
            original_author = item.get('author', f'unknown_{i}')
            
            if original_author in ['[deleted]', '[removed]']:
                user_id = f"{original_author}_{i}"
            elif original_author == 'AutoModerator':
                user_id = f"AutoModerator_{i}"
            else:
                user_id = original_author
            
            profile_data = []
            if 'profile' in item and isinstance(item['profile'], list):
                for post in item['profile'][:10]:
                    summary = post.get('summary', post.get('input', ''))
                    content = post.get('content', post.get('output', ''))
                    if summary and content:
                        if len(content) > 1000:
                            content = content[:1000]
                        profile_data.append({
                            'input': summary,
                            'output': content,
                        })
            
            profile_text = ' '.join([f"{p['input']} {p['output']}" for p in profile_data])
            
            queries = []
            if 'input' in item:
                queries.append({
                    'input': item['input'],
                    'output': item.get('output', '')
                })
            
            processed_data.append({
                'user_id': user_id,
                'profile_text': profile_text,
                'profile_data': profile_data,
                'query': queries
            })
        
        print(f"✅ Topic Writing 转换完成: {len(processed_data)} 个用户")
        return processed_data
    
    def _convert_abstract_data(self, data: List[Dict]) -> List[Dict[str, Any]]:
        """转换Abstract数据"""
        processed_data = []
        
        for i, item in enumerate(data):
            user_id = item.get('name', f'unknown_{i}')
            
            profile_data = []
            if 'profile' in item and isinstance(item['profile'], list):
                for paper in item['profile'][:10]:
                    title = paper.get('title', '')
                    abstract = paper.get('abstract', '')
                    if title and abstract:
                        if len(abstract) > 1000:
                            abstract = abstract[:1000]
                        profile_data.append({
                            'title': title,
                            'abstract': abstract,
                        })
            
            profile_text = ' '.join([f"{p['title']} {p['abstract']}" for p in profile_data])
            
            queries = []
            if 'input' in item:
                queries.append({
                    'input': item['input'],
                    'output': item.get('output', '')
                })
            
            processed_data.append({
                'user_id': user_id,
                'profile_text': profile_text,
                'profile_data': profile_data,
                'query': queries
            })
        
        print(f"✅ Abstract Generation 转换完成: {len(processed_data)} 个用户")
        return processed_data
    
    def load_cluster_info(self, cluster_info_path: str) -> Dict[str, Any]:
        """加载聚类信息"""
        print(f"📥 Loading cluster info from {cluster_info_path}")
        
        if os.path.isdir(cluster_info_path):
            cluster_files = [f for f in os.listdir(cluster_info_path)
                           if f.startswith('cluster_info_k') and f.endswith('.json')]
            if not cluster_files:
                raise FileNotFoundError(f"未找到聚类信息文件")
            
            cluster_files.sort()
            selected_file = cluster_files[-1]
            cluster_info_path = os.path.join(cluster_info_path, selected_file)
            print(f"✅ 选择: {selected_file}")
        
        with open(cluster_info_path, 'r', encoding='utf-8') as f:
            cluster_info = json.load(f)
        
        if 'n_clusters' in cluster_info:
            cluster_info['n_clusters'] = int(cluster_info['n_clusters'])
        
        print(f"✅ 加载: {cluster_info['n_clusters']} 个聚类")
        return cluster_info
    
    def prepare_training_data(self, data: List[Dict[str, Any]], cluster_users: List[str],
                            use_profile: bool = True, prompt_template: str = None,
                            task_type: str = "generation_abstract") -> List[Dict[str, str]]:
        """准备训练数据"""
        training_data = []
        
        if use_profile:
            prompt_generator = create_longlamp_prompt_generator(
                task_type=task_type,
                max_length=512,
                tokenizer=None
            )
        else:
            prompt_generator = None
        
        for user_data in data:
            user_id = user_data.get('user_id', 'unknown')
            if user_id not in cluster_users:
                continue
            
            profile_data = user_data.get('profile_data', [])
            
            if 'query' in user_data:
                for item in user_data['query']:
                    if isinstance(item, dict) and 'input' in item and 'output' in item:
                        input_text = str(item['input']).strip()
                        output_text = str(item['output']).strip()
                        
                        if not input_text or not output_text:
                            continue
                        
                        if use_profile and prompt_generator and profile_data:
                            user_prompt = prompt_generator.generate_prompt(
                                input_text=input_text,
                                profile_data=profile_data,
                                task_type=task_type
                            )
                        else:
                            user_prompt = input_text
                        
                        training_data.append({
                            "prompt": user_prompt,      # 先存 user 层 prompt，后面再包 chat
                            "response": output_text,
                        })
        
        state = get_state()
        if state.is_main_process:
            print(f"✅ 准备了 {len(training_data)} 个训练样本")
            print(f"📋 任务类型: {task_type}")
        
        return training_data
    
    def train_lora_for_cluster(self, cluster_id: int, training_data: List[Dict[str, str]],
                              output_dir: str = "./cluster_loras", use_profile: bool = True):
        """训练单个cluster的LoRA（使用 chat template，关闭思考模式）"""
        state = get_state()
        is_main = state.is_main_process
        local_rank = state.local_process_index
        
        if is_main:
            print(f"\n{'='*80}")
            print(f"🚀 Training Cluster {cluster_id}")
            print(f"{'='*80}\n")
            sys.stdout.flush()
        
        cluster_dir = os.path.join(output_dir, f"cluster_{cluster_id}")
        if is_main:
            os.makedirs(cluster_dir, exist_ok=True)
        
        state.wait_for_everyone()
        
        # LoRA配置
        lora_config = LoraConfig(
            r=self.lora_r,
            lora_alpha=self.lora_alpha,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        # 每个 cluster 重新加载 model
        if is_main:
            print(f"📦 Loading model: {self.model_name}")
        
        model_kwargs = {
            "torch_dtype": self.dtype,
            "trust_remote_code": True,
        }
        
        if self.use_flash_attention:
            model_kwargs["attn_implementation"] = "flash_attention_2"
        
        try:
            model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        except Exception as e:
            if is_main:
                print(f"⚠️ Flash Attention 加载失败: {e}")
                print("Retrying without Flash Attention...")
            model_kwargs.pop("attn_implementation", None)
            model = AutoModelForCausalLM.from_pretrained(self.model_name, **model_kwargs)
        
        # 添加LoRA
        model = get_peft_model(model, lora_config)
        
        if is_main:
            model.print_trainable_parameters()
        
        # 加载 tokenizer
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        tokenizer.padding_side = "right"
        tokenizer.truncation_side = "right"

        def build_chat_prompt(user_prompt: str) -> str:
            messages = [
                {"role": "user", "content": user_prompt},
            ]
            chat_text = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,   # 结尾加上 assistant 起始标记
                enable_thinking=False,        # 关闭思考模式
            )
            return chat_text
        
        # ✅ 关键修复：构造带 labels 的数据集（chat 模式）
        if is_main:
            print(f"\n🔄 构造训练数据（chat 模式 + labels masking）...")
        
        dataset_dict = {'input_ids': [], 'attention_mask': [], 'labels': []}
        
        for item in training_data:
            user_prompt = item['prompt']
            response = item['response']
            
            # 先把 user prompt 包成 chat prompt
            chat_prompt = build_chat_prompt(user_prompt)
            
            # tokenize chat prompt 和 response
            prompt_ids = tokenizer(chat_prompt, add_special_tokens=False)['input_ids']
            response_ids = tokenizer(f" {response}", add_special_tokens=False)['input_ids']
            
            # 合并
            input_ids = prompt_ids + response_ids
            attention_mask = [1] * len(input_ids)
            
            # labels：整个 chat prompt 部分用 -100，response 部分用真实 token
            labels = [-100] * len(prompt_ids) + response_ids
            
            # 截断到 2048
            if len(input_ids) > 2048:
                input_ids = input_ids[:2048]
                attention_mask = attention_mask[:2048]
                labels = labels[:2048]
            
            dataset_dict['input_ids'].append(input_ids)
            dataset_dict['attention_mask'].append(attention_mask)
            dataset_dict['labels'].append(labels)
        
        if is_main:
            print(f"✅ 构造完成，样本数: {len(dataset_dict['input_ids'])}")
        
        dataset = Dataset.from_dict(dataset_dict)
        
        # ✅ 验证 labels masking
        if is_main:
            print(f"\n🔍 验证 labels masking:")
            first_sample = dataset[0]
            labels = first_sample['labels']
            
            num_masked = sum(1 for l in labels if l == -100)
            num_unmasked = sum(1 for l in labels if l != -100)
            
            print(f"  Total tokens: {len(labels)}")
            print(f"  Masked (prompt/chat): {num_masked} ({num_masked/len(labels)*100:.1f}%)")
            print(f"  Unmasked (response): {num_unmasked} ({num_unmasked/len(labels)*100:.1f}%)")
            
            if num_masked == 0:
                print(f"  ⚠️ 警告：没有 masking，会对整个序列计算loss！")
            elif num_masked < len(labels) * 0.3:
                print(f"  ⚠️ 提示：prompt 部分有点短，检查一下是否符合预期")
            else:
                print(f"  ✅ Masking 正常")
        
        # 主进程缓存
        cache_dir = os.path.join(cluster_dir, "dataset_cache")
        
        if is_main:
            print(f"\n💾 [主进程] 缓存数据集...")
            sys.stdout.flush()
            
            try:
                os.makedirs(cache_dir, exist_ok=True)
                dataset.save_to_disk(cache_dir)
                print(f"✅ [主进程] 缓存完成")
                sys.stdout.flush()
            except Exception as e:
                print(f"❌ [主进程] 缓存失败: {e}")
                sys.stdout.flush()
                return
        
        if not is_main:
            print(f"⏳ [Rank {local_rank}] 等待主进程...")
            sys.stdout.flush()
        
        state.wait_for_everyone()
        
        # 所有进程加载
        from datasets import load_from_disk
        dataset = load_from_disk(cache_dir)
        
        if is_main:
            print(f"\n✅ 所有进程加载完成\n")
            sys.stdout.flush()
        
        # 训练参数（训练阶段不涉及 temperature/top_p/top_k）
        training_args = TrainingArguments(
            output_dir=cluster_dir,
            num_train_epochs=10,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            learning_rate=2e-4,
            warmup_steps=100,
            logging_steps=10,
            save_steps=200,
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
            ddp_find_unused_parameters=False,
            dataloader_drop_last=True,
            group_by_length=False,
            logging_first_step=True,
            report_to="none",
            disable_tqdm=not is_main,
        )
        
        # ✅ 自定义 collator（确保 labels masking 生效）
        def custom_data_collator(batch):
            """自定义 collator，明确控制 padding 和 labels masking"""
            max_len = max(len(x["input_ids"]) for x in batch)
            
            def pad(seq, value):
                return seq + [value] * (max_len - len(seq))
            
            return {
                "input_ids": torch.tensor([pad(x["input_ids"], tokenizer.pad_token_id) for x in batch], dtype=torch.long),
                "attention_mask": torch.tensor([pad(x["attention_mask"], 0) for x in batch], dtype=torch.long),
                "labels": torch.tensor([pad(x["labels"], -100) for x in batch], dtype=torch.long),
            }
        
        # 创建 Trainer
        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=dataset,
            tokenizer=tokenizer,
            data_collator=custom_data_collator,
        )
        
        if is_main:
            print(f"\n🚀 Starting training...")
            sys.stdout.flush()
        
        # 开始训练
        try:
            trainer.train()
        except Exception as e:
            if is_main:
                print(f"\n❌ Training error: {e}")
                import traceback
                traceback.print_exc()
            return
        
        # 保存模型
        if is_main:
            print(f"\n💾 Saving model...")
            trainer.save_model()
            tokenizer.save_pretrained(cluster_dir)
            print(f"✅ Model saved to {cluster_dir}")
        
        state.wait_for_everyone()
        
        # 释放内存
        del model, trainer
        torch.cuda.empty_cache()
        gc.collect()
    
    def train_all_clusters(self, data_path: str, cluster_info_path: str,
                          output_dir: str = "./cluster_loras",
                          use_profile: bool = True, prompt_template: str = None,
                          task_type: str = "generation_abstract"):
        """训练所有clusters"""
        state = get_state()
        is_main = state.is_main_process
        
        if is_main:
            print("\n" + "="*80)
            print("🚀 LoRA训练 - 多GPU分布式训练")
            print(f"📋 Base Model: {self.model_name}")
            print(f"📋 配置: 10条历史, 每篇<=1000字符")
            print(f"✅ Labels Masking: 只对标题部分计算loss")
            print(f"✅ 自定义 Collator: 确保 masking 生效")
            print("="*80)
        
        # 加载数据
        data = self.load_data(data_path)
        cluster_info = self.load_cluster_info(cluster_info_path)
        
        clusters = cluster_info['clusters']
        
        if is_main:
            print(f"\n📊 训练 {cluster_info['n_clusters']} 个clusters")
            os.makedirs(output_dir, exist_ok=True)
        
        state.wait_for_everyone()
        
        # 逐个训练每个 cluster
        for cluster_id, cluster_users in clusters.items():
            if is_main:
                print(f"\n{'='*80}")
                print(f"📌 Cluster {cluster_id} - {len(cluster_users)} 个用户")
                print(f"{'='*80}\n")
            
            training_data = self.prepare_training_data(
                data, cluster_users, use_profile, prompt_template, task_type
            )
            
            if len(training_data) > 0:
                self.train_lora_for_cluster(int(cluster_id), training_data, output_dir, use_profile)
            else:
                if is_main:
                    print(f"⚠️ Cluster {cluster_id} 无训练数据，跳过")
        
        if is_main:
            print(f"\n{'='*80}")
            print("✅ 所有 clusters 训练完成！")
            print(f"{'='*80}\n")

def main():
    parser = argparse.ArgumentParser(description="LoRA 多任务训练脚本 - Qwen 2.5 7B")
    
    parser.add_argument('--data_path', type=str, required=True)
    parser.add_argument('--cluster_info_path', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='./cluster_loras')
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen3-8B')
    parser.add_argument('--lora_r', type=int, default=8)
    parser.add_argument('--lora_alpha', type=int, default=16)
    parser.add_argument('--k', type=int, default=None)
    parser.add_argument('--use_profile', action='store_true', default=True)
    parser.add_argument('--no_profile', action='store_true')
    parser.add_argument(
        '--task_type',
        type=str,
        default='generation_abstract',
        choices=['generation_abstract', 'topic_writing', 'lamp4_headline', 'lamp7_paraphrase']
    )
    
    args = parser.parse_args()
    
    use_profile = args.use_profile and not args.no_profile
    
    print("\n" + "="*80)
    print("📋 训练配置")
    print("="*80)
    print(f"模型: {args.model_name}")
    print(f"数据: {args.data_path}")
    print(f"聚类: {args.cluster_info_path}")
    print(f"输出: {args.output_dir}")
    print(f"LoRA rank: {args.lora_r}")
    print(f"LoRA alpha: {args.lora_alpha}")
    print(f"任务类型: {args.task_type}")
    print(f"使用 Profile: {use_profile}")
    print(f"✅ Labels Masking: 只对输出部分计算loss")
    print("="*80 + "\n")
    
    # 创建训练器
    trainer = LoRATrainer(
        model_name=args.model_name,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha
    )
    
    # 开始训练
    trainer.train_all_clusters(
        args.data_path,
        args.cluster_info_path,
        args.output_dir,
        use_profile,
        None,
        args.task_type
    )

if __name__ == "__main__":
    main()
