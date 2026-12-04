#!/usr/bin/env python3
"""
Card-LogitSteer 多GPU推理脚本
支持大规模并行推理，实现高效个性化生成
"""

import argparse
import json
import os
import sys
import time
import torch
import torch.multiprocessing as mp
from typing import List, Dict, Any, Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
import numpy as np
from tqdm import tqdm
import threading
import queue
import gc

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from card import CardLogitSteerModel, CardLogitSteerConfig


class MultiGPUCardInference:
    """多GPU Card-LogitSteer推理器"""
    
    def __init__(self, 
                 base_model_name: str = "meta-llama/Llama-2-7b-hf",
                 embedding_model: str = "all-mpnet-base-v2",
                 model_path: str = "./card_models",
                 num_gpus: int = None,
                 projection_dim: int = 64,
                 num_users: int = 1000):
        
        self.base_model_name = base_model_name
        self.embedding_model_name = embedding_model
        self.model_path = model_path
        
        # 检测可用GPU数量
        if num_gpus is None:
            self.num_gpus = torch.cuda.device_count()
        else:
            self.num_gpus = min(num_gpus, torch.cuda.device_count())
        
        if self.num_gpus == 0:
            raise RuntimeError("没有检测到可用的GPU")
        
        print(f"🚀 使用 {self.num_gpus} 张GPU进行Card-LogitSteer推理")
        for i in range(self.num_gpus):
            props = torch.cuda.get_device_properties(i)
            print(f"  GPU {i}: {props.name} ({props.total_memory/1024**3:.1f}GB)")
        
        # 加载embedding模型
        print(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # 加载模型配置
        self.config = self.load_model_config()
        
        # 实时写入相关
        self.write_lock = threading.Lock()
        self.results_queue = queue.Queue()
        self.writer_thread = None
        self.stop_writing = threading.Event()
    
    def load_model_config(self) -> CardLogitSteerConfig:
        """加载模型配置"""
        config_path = os.path.join(self.model_path, "card_config.json")
        if os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                config_data = json.load(f)
            
            config = CardLogitSteerConfig(
                hidden_size=config_data['hidden_size'],
                projection_dim=config_data['projection_dim'],
                vocab_size=config_data['vocab_size'],
                num_users=config_data['num_users'],
                freeze_base_model=True
            )
            print(f"✅ 加载模型配置: {config_path}")
        else:
            # 使用默认配置
            config = CardLogitSteerConfig(
                hidden_size=4096,
                projection_dim=64,
                vocab_size=32000,
                num_users=1000,
                freeze_base_model=True
            )
            print(f"⚠️ 未找到配置文件，使用默认配置")
        
        return config
    
    def start_real_time_writer(self, output_path: str):
        """启动实时写入线程"""
        def writer_worker():
            written_results = []
            
            # 如果文件已存在，读取已有结果
            if os.path.exists(output_path):
                try:
                    with open(output_path, 'r', encoding='utf-8') as f:
                        written_results = json.load(f)
                    print(f"📂 恢复已有结果: {len(written_results)} 条记录")
                except:
                    written_results = []
            
            while not self.stop_writing.is_set() or not self.results_queue.empty():
                try:
                    # 等待新结果，超时1秒
                    new_results = self.results_queue.get(timeout=1.0)
                    written_results.extend(new_results)
                    
                    # 实时写入文件
                    with self.write_lock:
                        temp_path = output_path + '.tmp'
                        with open(temp_path, 'w', encoding='utf-8') as f:
                            json.dump(written_results, f, indent=2, ensure_ascii=False)
                        
                        # 原子性替换文件
                        os.replace(temp_path, output_path)
                    
                    print(f"💾 实时保存: 已写入 {len(written_results)} 条结果")
                    
                except queue.Empty:
                    continue
                except Exception as e:
                    print(f"❌ 写入错误: {e}")
        
        self.writer_thread = threading.Thread(target=writer_worker, daemon=True)
        self.writer_thread.start()
        print("✅ 实时写入线程已启动")
    
    def stop_real_time_writer(self):
        """停止实时写入线程"""
        if self.writer_thread:
            self.stop_writing.set()
            self.writer_thread.join(timeout=10)
            print("✅ 实时写入线程已停止")
    
    def load_card_model_on_gpu(self, gpu_id: int) -> Tuple[Any, Any, Any]:
        """在指定GPU上加载Card模型"""
        try:
            print(f"🔧 GPU {gpu_id}: 加载Card-LogitSteer模型...")
            
            # 设置当前GPU
            torch.cuda.set_device(gpu_id)
            
            # 加载tokenizer
            tokenizer = AutoTokenizer.from_pretrained(self.base_model_name)
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            tokenizer.padding_side = "left"
            
            # 加载基础模型到指定GPU
            base_model = AutoModelForCausalLM.from_pretrained(
                self.base_model_name,
                torch_dtype=torch.float16,
                device_map={f"": f"cuda:{gpu_id}"},
                low_cpu_mem_usage=True,
                max_memory={gpu_id: "70GB"}
            )
            
            # 创建Card-LogitSteer模型
            card_model = CardLogitSteerModel(base_model, self.config)
            card_model = card_model.to(f"cuda:{gpu_id}")
            
            # 加载训练好的权重
            model_files = [f for f in os.listdir(self.model_path) if f.startswith('card_model_epoch_') and f.endswith('.pt')]
            if model_files:
                # 加载最新的模型
                latest_model = sorted(model_files)[-1]
                model_path = os.path.join(self.model_path, latest_model)
                
                checkpoint = torch.load(model_path, map_location=f"cuda:{gpu_id}")
                card_model.load_state_dict(checkpoint['model_state_dict'])
                print(f"✅ GPU {gpu_id}: 加载训练好的权重 {latest_model}")
            else:
                print(f"⚠️ GPU {gpu_id}: 未找到训练好的权重，使用随机初始化")
            
            card_model.eval()
            
            print(f"✅ GPU {gpu_id}: Card-LogitSteer模型加载完成")
            return card_model, tokenizer, base_model
            
        except Exception as e:
            print(f"❌ GPU {gpu_id}: 加载模型失败: {e}")
            return None, None, None
    
    def extract_user_profile(self, user_data: Dict[str, Any]) -> str:
        """从用户数据中提取profile文本"""
        profile_text = ""
        if 'profile' in user_data and isinstance(user_data['profile'], list):
            profile_texts = []
            for profile_item in user_data['profile']:
                if isinstance(profile_item, dict):
                    if 'abstract' in profile_item:
                        profile_texts.append(profile_item['abstract'])
                    if 'title' in profile_item:
                        profile_texts.append(profile_item['title'])
            profile_text = ' '.join(profile_texts)
        return profile_text
    
    def generate_batch_on_gpu(self, samples: List[Dict], gpu_id: int,
                             max_length: int = 256, temperature: float = 0.3) -> List[Dict]:
        """在指定GPU上批量生成答案"""
        try:
            # 加载模型
            card_model, tokenizer, base_model = self.load_card_model_on_gpu(gpu_id)
            if card_model is None or tokenizer is None:
                return self._create_empty_results(samples, gpu_id)
            
            results = []
            batch_size = 2  # 每个GPU的batch size，Card模型内存占用较大
            
            # 分批处理样本
            for i in range(0, len(samples), batch_size):
                batch = samples[i:i+batch_size]
                batch_queries = [s['query'] for s in batch]
                batch_user_ids = [s.get('user_id', 0) for s in batch]
                
                try:
                    # 编码输入
                    inputs = tokenizer(
                        batch_queries,
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=128
                    )
                    
                    # 移动到指定GPU
                    device = f"cuda:{gpu_id}"
                    inputs = {k: v.to(device) for k, v in inputs.items()}
                    user_ids_tensor = torch.tensor(batch_user_ids, device=device)
                    
                    # 使用Card模型生成答案
                    with torch.no_grad():
                        # 获取logit修正
                        corrected_logits, correction = card_model(
                            input_ids=inputs['input_ids'],
                            attention_mask=inputs['attention_mask'],
                            user_ids=user_ids_tensor,
                            return_correction=True
                        )
                        
                        # 生成答案
                        generated = base_model.generate(
                            **inputs,
                            max_new_tokens=max_length,
                            temperature=temperature,
                            do_sample=True,
                            top_p=0.9,
                            top_k=50,
                            pad_token_id=tokenizer.eos_token_id,
                            eos_token_id=tokenizer.eos_token_id,
                            use_cache=True,
                            repetition_penalty=1.1
                        )
                    
                    # 解码答案
                    generated_texts = tokenizer.batch_decode(generated, skip_special_tokens=True)
                    
                    # 构建结果
                    for j, sample in enumerate(batch):
                        answer = generated_texts[j][len(batch_queries[j]):].strip()
                        results.append({
                            'user_id': sample['user_id'],
                            'query': sample['query'],
                            'profile_text': sample.get('profile_text', ''),
                            'generated_answer': answer,
                            'ground_truth': sample.get('ground_truth', ''),
                            'gpu_id': gpu_id,
                            'correction_magnitude': float(torch.norm(correction[j]).item()) if correction is not None else 0.0
                        })
                    
                    # 每隔几个batch清理内存
                    if (i // batch_size) % 5 == 0:
                        torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"❌ GPU {gpu_id} batch {i}-{i+batch_size} 生成失败: {e}")
                    # 添加空结果
                    for sample in batch:
                        results.append({
                            'user_id': sample['user_id'],
                            'query': sample['query'],
                            'profile_text': sample.get('profile_text', ''),
                            'generated_answer': "",
                            'ground_truth': sample.get('ground_truth', ''),
                            'gpu_id': gpu_id,
                            'correction_magnitude': 0.0
                        })
            
            # 清理模型
            del card_model, tokenizer, base_model
            torch.cuda.empty_cache()
            
            print(f"✅ GPU {gpu_id}: 完成 {len(results)} 个样本的生成")
            return results
            
        except Exception as e:
            print(f"❌ GPU {gpu_id}: 处理失败: {e}")
            return self._create_empty_results(samples, gpu_id)
    
    def _create_empty_results(self, samples: List[Dict], gpu_id: int) -> List[Dict]:
        """创建空结果"""
        return [{
            'user_id': s['user_id'],
            'query': s['query'],
            'profile_text': s.get('profile_text', ''),
            'generated_answer': "",
            'ground_truth': s.get('ground_truth', ''),
            'gpu_id': gpu_id,
            'correction_magnitude': 0.0
        } for s in samples]
    
    def split_samples_for_gpus(self, samples: List[Dict]) -> List[Tuple]:
        """将样本分配给多个GPU"""
        if not samples:
            return []
        
        # 计算每个GPU处理的样本数
        samples_per_gpu = len(samples) // self.num_gpus
        remainder = len(samples) % self.num_gpus
        
        gpu_tasks = []
        start_idx = 0
        
        for gpu_id in range(self.num_gpus):
            # 为前几个GPU分配额外的样本（如果有余数）
            current_batch_size = samples_per_gpu + (1 if gpu_id < remainder else 0)
            end_idx = start_idx + current_batch_size
            
            if start_idx < len(samples):
                gpu_samples = samples[start_idx:end_idx]
                gpu_tasks.append((gpu_samples, gpu_id))
                start_idx = end_idx
        
        return gpu_tasks
    
    def process_samples_parallel(self, samples: List[Dict],
                                max_length: int = 256, temperature: float = 0.3) -> List[Dict]:
        """并行处理样本"""
        print(f"\n🚀 并行处理: {len(samples)} 个样本")
        
        # 将样本分配给多个GPU
        gpu_tasks = self.split_samples_for_gpus(samples)
        
        if not gpu_tasks:
            return []
        
        print(f"📋 任务分配:")
        for i, (gpu_samples, gpu_id) in enumerate(gpu_tasks):
            print(f"  GPU {gpu_id}: {len(gpu_samples)} 个样本")
        
        all_results = []
        
        # 使用线程池并行处理
        with ThreadPoolExecutor(max_workers=self.num_gpus) as executor:
            future_to_gpu = {}
            
            # 提交任务到线程池
            for gpu_samples, gpu_id in gpu_tasks:
                future = executor.submit(
                    self.generate_batch_on_gpu,
                    gpu_samples, gpu_id, max_length, temperature
                )
                future_to_gpu[future] = gpu_id
            
            # 收集结果
            for future in as_completed(future_to_gpu):
                gpu_id = future_to_gpu[future]
                try:
                    results = future.result()
                    all_results.extend(results)
                    
                    # 实时将结果放入队列
                    if results:
                        self.results_queue.put(results)
                    
                    print(f"✅ GPU {gpu_id} 完成处理")
                    
                except Exception as e:
                    print(f"❌ GPU {gpu_id} 处理异常: {e}")
        
        print(f"✅ 并行处理完成: {len(all_results)} 个结果")
        return all_results
    
    def process_test_data(self, test_data_path: str, output_path: str,
                         max_length: int = 256, temperature: float = 0.3):
        """处理测试数据的主函数"""
        print(f"📂 处理测试数据: {test_data_path}")
        
        # 启动实时写入线程
        self.start_real_time_writer(output_path)
        
        try:
            # 加载测试数据
            with open(test_data_path, 'r', encoding='utf-8') as f:
                test_data = json.load(f)
            
            # 准备样本数据
            samples = []
            for i, item in enumerate(test_data):
                user_id = item.get('name', f'user_{i}')
                query = item.get('input', '')
                if not query:
                    continue
                    
                profile_text = self.extract_user_profile(item)
                
                # 将用户ID映射到用户索引
                user_index = hash(user_id) % self.config.num_users
                
                samples.append({
                    'user_id': user_index,
                    'query': query,
                    'profile_text': profile_text,
                    'ground_truth': item.get('output', '')
                })
            
            print(f"📊 准备处理 {len(samples)} 个样本")
            
            # 并行处理样本
            start_time = time.time()
            all_results = self.process_samples_parallel(
                samples, max_length, temperature
            )
            
            # 等待写入完成
            print("\n⏳ 等待所有结果写入完成...")
            time.sleep(2)
            
            total_time = time.time() - start_time
            print(f"\n🎉 全部处理完成！")
            print(f"⏱️ 总耗时: {total_time:.1f}s")
            print(f"⚡ 平均速度: {len(all_results)/total_time:.1f} 样本/秒")
            print(f"💾 结果保存到: {output_path}")
            
        except Exception as e:
            print(f"❌ 处理过程中出错: {e}")
            raise
        finally:
            # 停止实时写入线程
            self.stop_real_time_writer()


def main():
    # 设置多进程启动方法
    mp.set_start_method('spawn', force=True)
    
    parser = argparse.ArgumentParser(description='Card-LogitSteer多GPU推理')
    parser.add_argument('--test_data_path', type=str, required=True,
                       help='测试数据文件路径')
    parser.add_argument('--output_path', type=str, default='./card_inference_results.json',
                       help='输出文件路径')
    parser.add_argument('--base_model', type=str, default='meta-llama/Llama-2-7b-hf',
                       help='基础模型名称')
    parser.add_argument('--embedding_model', type=str, default='all-mpnet-base-v2',
                       help='嵌入模型名称')
    parser.add_argument('--model_path', type=str, default='./card_models',
                       help='训练好的Card模型路径')
    parser.add_argument('--max_length', type=int, default=256,
                       help='生成答案的最大长度')
    parser.add_argument('--temperature', type=float, default=0.3,
                       help='生成温度')
    parser.add_argument('--num_gpus', type=int, default=None,
                       help='使用的GPU数量（默认使用所有可用GPU）')
    parser.add_argument('--projection_dim', type=int, default=64,
                       help='Card模型投影维度')
    parser.add_argument('--num_users', type=int, default=1000,
                       help='用户数量')
    
    args = parser.parse_args()
    
    # 创建输出目录
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    
    try:
        # 初始化多GPU推理器
        inference = MultiGPUCardInference(
            base_model_name=args.base_model,
            embedding_model=args.embedding_model,
            model_path=args.model_path,
            num_gpus=args.num_gpus,
            projection_dim=args.projection_dim,
            num_users=args.num_users
        )
        
        # 处理测试数据
        inference.process_test_data(
            args.test_data_path,
            args.output_path,
            max_length=args.max_length,
            temperature=args.temperature
        )
        
        print(f"\n✅ Card-LogitSteer多GPU推理完成!")
        print(f"📁 结果文件: {args.output_path}")
        
    except Exception as e:
        print(f"❌ 程序执行失败: {e}")
        # 清理所有GPU内存
        for gpu_id in range(torch.cuda.device_count()):
            torch.cuda.set_device(gpu_id)
            torch.cuda.empty_cache()
        raise


if __name__ == "__main__":
    main()
