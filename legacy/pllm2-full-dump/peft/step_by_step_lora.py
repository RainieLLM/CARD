#!/usr/bin/env python3
"""
分步执行LoRA微调脚本
支持不同k值的LoRA训练和推理结果保存
"""

import argparse
import json
import os
import sys
import time
import subprocess
from typing import List, Dict, Any
from pathlib import Path


class StepByStepLoRA:
    """分步LoRA训练和推理"""
    
    def __init__(self, 
                 data_path: str,
                 base_model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
                 task_type: str = "generation_abstract",
                 use_profile: bool = True,
                 num_gpus: int = 1,
                 lora_r: int = 64,
                 lora_alpha: int = 128,
                 lora_dropout: float = 0.1,
                 num_epochs: int = 10,
                 batch_size: int = 4,
                 learning_rate: float = 2e-4,
                 warmup_steps: int = 100,
                 gradient_accumulation_steps: int = 4,
                 save_steps: int = 200,
                 logging_steps: int = 10,
                 max_length: int = 512):
        
        self.data_path = data_path
        self.base_model = base_model
        self.task_type = task_type
        self.use_profile = use_profile
        self.num_gpus = num_gpus
        
        # LoRA训练参数
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lora_dropout = lora_dropout
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.warmup_steps = warmup_steps
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.save_steps = save_steps
        self.logging_steps = logging_steps
        self.max_length = max_length
        
        # 输出目录
        self.output_base = Path("dataset/lora_results")
        self.output_base.mkdir(parents=True, exist_ok=True)
        
        print(f"🚀 初始化分步LoRA训练器")
        print(f"  数据路径: {data_path}")
        print(f"  基础模型: {base_model}")
        print(f"  任务类型: {task_type}")
        print(f"  输出目录: {self.output_base}")
    
    def run_command(self, command: List[str], description: str = "") -> bool:
        """运行命令"""
        print(f"\n{'='*60}")
        print(f"🔄 执行: {description}")
        print(f"💻 命令: {' '.join(command)}")
        
        start_time = time.time()
        
        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True
            )
            
            elapsed_time = time.time() - start_time
            print(f"✅ 执行成功，耗时: {elapsed_time:.1f}s")
            
            if result.stdout:
                print(f"📤 输出:")
                print(result.stdout[-500:])  # 只显示最后500字符
            
            return True
            
        except subprocess.CalledProcessError as e:
            elapsed_time = time.time() - start_time
            print(f"❌ 执行失败，耗时: {elapsed_time:.1f}s")
            print(f"错误代码: {e.returncode}")
            
            if e.stdout:
                print(f"📤 标准输出:")
                print(e.stdout[-500:])
            
            if e.stderr:
                print(f"📤 错误输出:")
                print(e.stderr[-500:])
            
            return False
    
    def step1_embedding(self) -> bool:
        """步骤1: 计算用户embedding"""
        print(f"\n🎯 步骤1: 计算用户embedding")
        
        command = [
            "python", "peft/embedding.py",
            "--data_path", self.data_path,
            "--output_dir", "./embeddings",
            "--embedding_model", "all-mpnet-base-v2",
            "--device", "cuda"
        ]
        
        return self.run_command(command, "计算用户profile的embedding向量")
    
    def step2_clustering(self, k: int) -> bool:
        """步骤2: 聚类分析"""
        print(f"\n🎯 步骤2: 聚类分析 (k={k})")
        
        command = [
            "python", "peft/clustering.py",
            "--embedding_dir", "./embeddings",
            "--output_dir", "./clustering_results",
            "--k_range", f"{k}-{k}"
        ]
        
        return self.run_command(command, f"执行K-means聚类，k={k}")
    
    def step3_lora_training(self, k: int) -> bool:
        """步骤3: LoRA训练"""
        print(f"\n🎯 步骤3: LoRA训练 (k={k})")
        
        cluster_info_path = f"./clustering_results/cluster_info_k{k}_kmeans.json"
        output_dir = f"./cluster_loras_k{k}"
        
        command = [
            "python", "peft/train_llm.py",
            "--data_path", self.data_path,
            "--cluster_info_path", cluster_info_path,
            "--output_dir", output_dir,
            "--base_model", self.base_model,
            "--lora_r", str(self.lora_r),
            "--lora_alpha", str(self.lora_alpha),
            "--lora_dropout", str(self.lora_dropout),
            "--num_epochs", str(self.num_epochs),
            "--batch_size", str(self.batch_size),
            "--learning_rate", str(self.learning_rate),
            "--warmup_steps", str(self.warmup_steps),
            "--gradient_accumulation_steps", str(self.gradient_accumulation_steps),
            "--save_steps", str(self.save_steps),
            "--logging_steps", str(self.logging_steps),
            "--max_length", str(self.max_length),
            "--num_gpus", str(self.num_gpus),
            "--task_type", self.task_type,
            "--use_profile" if self.use_profile else "--no-use_profile"
        ]
        
        return self.run_command(command, f"为k={k}训练LoRA适配器")
    
    def step4_inference(self, k: int) -> bool:
        """步骤4: 推理并保存结果"""
        print(f"\n🎯 步骤4: 推理并保存结果 (k={k})")
        
        # 创建推理脚本
        inference_script = self.create_inference_script(k)
        
        command = [
            "python", inference_script,
            "--data_path", self.data_path,
            "--base_model", self.base_model,
            "--cluster_info_path", f"./clustering_results/cluster_info_k{k}_kmeans.json",
            "--lora_base_path", f"./cluster_loras_k{k}",
            "--output_path", f"{self.output_base}/lora_results_k{k}.json",
            "--task_type", self.task_type,
            "--max_length", str(self.max_length),
            "--temperature", "0.7",
            "--num_gpus", str(self.num_gpus)
        ]
        
        return self.run_command(command, f"使用k={k}的LoRA模型进行推理")
    
    def create_inference_script(self, k: int) -> str:
        """创建推理脚本"""
        script_path = f"peft/inference_k{k}.py"
        
        script_content = f'''#!/usr/bin/env python3
"""
LoRA推理脚本 - k={k}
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

class LoRAInference:
    def __init__(self, base_model: str, device: str = "cuda"):
        self.base_model = base_model
        self.device = device
        
        print(f"🚀 初始化LoRA推理器")
        print(f"  基础模型: {{base_model}}")
        print(f"  设备: {{device}}")
        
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
        
        print(f"✅ 加载聚类信息，共 {{len(self.cluster_centers)}} 个聚类")
    
    def load_lora_models(self, lora_base_path: str):
        """加载LoRA模型"""
        self.lora_models = {{}}
        
        for cluster_id in range(len(self.cluster_centers)):
            lora_path = os.path.join(lora_base_path, f"cluster_{{cluster_id}}")
            if os.path.exists(lora_path):
                try:
                    lora_model = PeftModel.from_pretrained(self.model, lora_path)
                    self.lora_models[cluster_id] = lora_model
                    print(f"✅ 加载聚类{{cluster_id}}的LoRA模型")
                except Exception as e:
                    print(f"⚠️ 加载聚类{{cluster_id}}的LoRA模型失败: {{e}}")
            else:
                print(f"⚠️ 聚类{{cluster_id}}的LoRA模型不存在: {{lora_path}}")
    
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
        prompt = f"User: {{user_id}}\\nQuery: {{query}}\\nAnswer:"
        
        # 生成答案
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_length=self.max_length,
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
        print(f"📂 加载数据: {{data_path}}")
        
        # 加载数据
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"📊 加载了 {{len(data)}} 条数据")
        
        # 运行推理
        results = []
        
        for i, item in enumerate(data):
            user_id = item.get('name', f'user_{{i}}')
            query = item.get('query', '')
            ground_truth = item.get('ground_truth', '')
            
            if not query:
                continue
            
            print(f"🔄 处理用户 {{user_id}} ({{i+1}}/{{len(data)}})")
            
            try:
                generated_answer = self.generate_answer(query, user_id, ground_truth)
                
                result = {{
                    "user_id": user_id,
                    "query": query,
                    "generated_answer": generated_answer,
                    "ground_truth": ground_truth
                }}
                
                results.append(result)
                
            except Exception as e:
                print(f"⚠️ 用户 {{user_id}} 推理失败: {{e}}")
                continue
        
        # 保存结果
        print(f"💾 保存结果到: {{output_path}}")
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        
        print(f"✅ 推理完成，共 {{len(results)}} 条结果")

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
    inference = LoRAInference(args.base_model)
    
    # 加载聚类信息
    inference.load_cluster_info(args.cluster_info_path)
    
    # 加载LoRA模型
    inference.load_lora_models(args.lora_base_path)
    
    # 运行推理
    inference.run_inference(args.data_path, args.output_path, args.task_type, args.max_length)

if __name__ == "__main__":
    main()
'''
        
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        
        # 设置执行权限
        os.chmod(script_path, 0o755)
        
        return script_path
    
    def run_single_k(self, k: int) -> bool:
        """运行单个k值的完整流程"""
        print(f"\n🎯 开始运行 k={k} 的完整流程")
        
        success_count = 0
        total_steps = 4
        
        # 步骤1: 计算embedding
        if self.step1_embedding():
            success_count += 1
        else:
            print(f"❌ k={k} 的embedding计算失败")
            return False
        
        # 步骤2: 聚类分析
        if self.step2_clustering(k):
            success_count += 1
        else:
            print(f"❌ k={k} 的聚类分析失败")
            return False
        
        # 步骤3: LoRA训练
        if self.step3_lora_training(k):
            success_count += 1
        else:
            print(f"❌ k={k} 的LoRA训练失败")
            return False
        
        # 步骤4: 推理
        if self.step4_inference(k):
            success_count += 1
        else:
            print(f"❌ k={k} 的推理失败")
            return False
        
        print(f"\n✅ k={k} 完整流程完成，成功步骤: {success_count}/{total_steps}")
        return success_count == total_steps
    
    def run_all_k_values(self, k_values: List[int]) -> Dict[int, bool]:
        """运行所有k值"""
        print(f"\n🎯 开始运行所有k值: {k_values}")
        
        results = {}
        
        for k in k_values:
            print(f"\n{'='*80}")
            print(f"🚀 开始处理 k={k}")
            print(f"{'='*80}")
            
            start_time = time.time()
            success = self.run_single_k(k)
            elapsed_time = time.time() - start_time
            
            results[k] = success
            
            if success:
                print(f"✅ k={k} 完成，耗时: {elapsed_time:.1f}s")
            else:
                print(f"❌ k={k} 失败，耗时: {elapsed_time:.1f}s")
        
        # 保存总结报告
        self.save_summary_report(results)
        
        return results
    
    def save_summary_report(self, results: Dict[int, bool]):
        """保存总结报告"""
        report_path = self.output_base / "summary_report.json"
        
        report = {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "data_path": self.data_path,
            "base_model": self.base_model,
            "task_type": self.task_type,
            "results": results,
            "success_count": sum(results.values()),
            "total_count": len(results)
        }
        
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        print(f"\n📊 总结报告已保存到: {report_path}")
        print(f"  成功: {report['success_count']}/{report['total_count']}")
        
        for k, success in results.items():
            status = "✅" if success else "❌"
            print(f"  k={k}: {status}")


def main():
    parser = argparse.ArgumentParser(description='分步LoRA训练和推理')
    parser.add_argument('--data_path', type=str, required=True, help='数据文件路径')
    parser.add_argument('--k_values', type=str, default='1,5,10,50,100', help='k值列表，逗号分隔')
    parser.add_argument('--base_model', type=str, default='meta-llama/Meta-Llama-3.1-8B-Instruct', help='基础模型')
    parser.add_argument('--task_type', type=str, default='generation_abstract', help='任务类型')
    parser.add_argument('--use_profile', action='store_true', help='是否使用用户profile')
    parser.add_argument('--num_gpus', type=int, default=1, help='GPU数量')
    parser.add_argument('--lora_r', type=int, default=64, help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=128, help='LoRA alpha')
    parser.add_argument('--lora_dropout', type=float, default=0.1, help='LoRA dropout')
    parser.add_argument('--num_epochs', type=int, default=10, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=4, help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=2e-4, help='学习率')
    parser.add_argument('--warmup_steps', type=int, default=100, help='预热步数')
    parser.add_argument('--gradient_accumulation_steps', type=int, default=4, help='梯度累积步数')
    parser.add_argument('--save_steps', type=int, default=200, help='保存步数')
    parser.add_argument('--logging_steps', type=int, default=10, help='日志步数')
    parser.add_argument('--max_length', type=int, default=512, help='最大序列长度')
    
    args = parser.parse_args()
    
    # 解析k值
    k_values = [int(k.strip()) for k in args.k_values.split(',')]
    
    # 初始化分步LoRA训练器
    trainer = StepByStepLoRA(
        data_path=args.data_path,
        base_model=args.base_model,
        task_type=args.task_type,
        use_profile=args.use_profile,
        num_gpus=args.num_gpus,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        save_steps=args.save_steps,
        logging_steps=args.logging_steps,
        max_length=args.max_length
    )
    
    # 运行所有k值
    results = trainer.run_all_k_values(k_values)
    
    print(f"\n🎉 所有k值处理完成!")
    for k, success in results.items():
        status = "✅" if success else "❌"
        print(f"  k={k}: {status}")


if __name__ == "__main__":
    main()
