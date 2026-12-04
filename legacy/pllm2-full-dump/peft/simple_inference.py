#!/usr/bin/env python3
"""
简化的LoRA推理脚本
生成指定格式的JSON结果
"""

import argparse
import json
import os
import sys
import time
import torch
from typing import List, Dict, Any
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans

class SimpleLoRAInference:
    def __init__(self, base_model: str, device: str = "cuda"):
        self.base_model = base_model
        self.device = device
        
        print(f"🚀 初始化LoRA推理器")
        print(f"  基础模型: {base_model}")
        print(f"  设备: {device}")
        
        # 加载基础模型和tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(base_model)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        self.model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.float16,
            device_map="auto"
        )
        
        # 加载embedding模型
        self.embedding_model = SentenceTransformer("all-mpnet-base-v2")
        
        print(f"✅ LoRA推理器初始化完成")
    
    def load_cluster_info(self, cluster_info_path: str):
        """加载聚类信息"""
        with open(cluster_info_path, 'r', encoding='utf-8') as f:
            cluster_info = json.load(f)
        
        self.cluster_centers = np.array(cluster_info['cluster_centers'])
        self.user_clusters = cluster_info['user_clusters']
        
        print(f"✅ 加载聚类信息，共 {len(self.cluster_centers)} 个聚类")
    
    def load_lora_models(self, lora_base_path: str):
        """加载LoRA模型"""
        self.lora_models = {}
        
        for cluster_id in range(len(self.cluster_centers)):
            lora_path = os.path.join(lora_base_path, f"cluster_{cluster_id}")
            if os.path.exists(lora_path):
                try:
                    lora_model = PeftModel.from_pretrained(self.model, lora_path)
                    self.lora_models[cluster_id] = lora_model
                    print(f"✅ 加载聚类{cluster_id}的LoRA模型")
                except Exception as e:
                    print(f"⚠️ 加载聚类{cluster_id}的LoRA模型失败: {e}")
            else:
                print(f"⚠️ 聚类{cluster_id}的LoRA模型不存在: {lora_path}")
    
    def get_user_cluster(self, user_id: str) -> int:
        """获取用户所属聚类"""
        return self.user_clusters.get(user_id, 0)
    
    def generate_answer(self, query: str, user_id: str, ground_truth: str = "") -> str:
        """生成答案"""
        # 获取用户聚类
        cluster_id = self.get_user_cluster(user_id)
        
        # 选择对应的LoRA模型
        if cluster_id in self.lora_models:
            model = self.lora_models[cluster_id]
        else:
            model = self.model
        
        # 构建prompt
        prompt = f"User: {user_id}\nQuery: {query}\nAnswer:"
        
        # 生成答案
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=512,
                temperature=0.7,
                do_sample=True,
                pad_token_id=self.tokenizer.eos_token_id
            )
        
        # 解码答案
        generated_text = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        answer = generated_text[len(prompt):].strip()
        
        return answer
    
    def run_inference(self, data_path: str, output_path: str, task_type: str, max_length: int):
        """运行推理"""
        print(f"📂 加载数据: {data_path}")
        
        # 加载数据
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"📊 加载了 {len(data)} 条数据")
        
        # 运行推理
        results = []
        
        for i, item in enumerate(data):
            user_id = item.get('name', f'user_{i}')
            query = item.get('query', '')
            ground_truth = item.get('ground_truth', '')
            
            if not query:
                continue
            
            print(f"🔄 处理用户 {user_id} ({i+1}/{len(data)})")
            
            try:
                generated_answer = self.generate_answer(query, user_id, ground_truth)
                
                result = {
                    "user_id": user_id,
                    "query": query,
                    "generated_answer": generated_answer,
                    "ground_truth": ground_truth
                }
                
                results.append(result)
                
            except Exception as e:
                print(f"⚠️ 用户 {user_id} 推理失败: {e}")
                continue
        
        # 保存结果
        print(f"💾 保存结果到: {output_path}")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 推理完成，共 {len(results)} 条结果")

def main():
    parser = argparse.ArgumentParser(description='LoRA推理脚本')
    parser.add_argument('--data_path', type=str, required=True, help='数据文件路径')
    parser.add_argument('--base_model', type=str, default='meta-llama/Meta-Llama-3.1-8B-Instruct', help='基础模型')
    parser.add_argument('--cluster_info_path', type=str, required=True, help='聚类信息文件路径')
    parser.add_argument('--lora_base_path', type=str, required=True, help='LoRA模型基础路径')
    parser.add_argument('--output_path', type=str, required=True, help='输出文件路径')
    parser.add_argument('--task_type', type=str, default='generation_abstract', help='任务类型')
    parser.add_argument('--max_length', type=int, default=512, help='最大生成长度')
    parser.add_argument('--temperature', type=float, default=0.7, help='生成温度')
    parser.add_argument('--num_gpus', type=int, default=1, help='GPU数量')
    
    args = parser.parse_args()
    
    # 初始化推理器
    inference = SimpleLoRAInference(args.base_model)
    
    # 加载聚类信息
    inference.load_cluster_info(args.cluster_info_path)
    
    # 加载LoRA模型
    inference.load_lora_models(args.lora_base_path)
    
    # 运行推理
    inference.run_inference(args.data_path, args.output_path, args.task_type, args.max_length)

if __name__ == "__main__":
    main()
