#!/usr/bin/env python3
"""
python peft/complete_workflow.py \
    --data_path /path/to/training_data.json \
    --k_range 1-3 \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --task_type topic_writing \
    --use_profile \
    --num_gpus 2 \
    --num_epochs 12 \
    --batch_size 6 \
    --learning_rate 1.5e-4 \
    --warmup_steps 150 \
    --gradient_accumulation_steps 3



    nohup python peft/complete_workflow.py \
    --data_path /opt/tiger/PLLM1.0/dataset/topic_writing_user_train.json \
    --k_range 1-5 \
    --selected_k 1 \
    --base_model meta-llama/Meta-Llama-3.1-8B-Instruct \
    --task_type generation_abstract \
    --use_profile \
    --num_gpus 4 \
    --num_epochs 15 \
    --batch_size 8 \
    --learning_rate 1e-4 > training_lora1.log 2>&1 &
"""

#!/usr/bin/env python3
"""
完整的PEFT工作流程脚本
从embedding计算到LoRA训练的完整流程
"""

import argparse
import json
import os
import sys
import subprocess
import time
from typing import List, Dict, Any
from pathlib import Path


class PEFTWorkflow:
    """PEFT工作流程管理器"""
    
    def __init__(self, base_dir: str = "."):
        self.base_dir = Path(base_dir)
        self.workflow_steps = []
        
        print(f"🚀 初始化PEFT工作流程")
        print(f"  工作目录: {self.base_dir}")
    
    def add_step(self, step_name: str, command: List[str], description: str = ""):
        """添加工作流程步骤"""
        self.workflow_steps.append({
            'name': step_name,
            'command': command,
            'description': description
        })
        print(f"  ✅ 添加步骤: {step_name}")
        if description:
            print(f"      {description}")
    
    def run_step(self, step: Dict[str, Any]) -> bool:
        """运行单个步骤"""
        print(f"\n{'='*60}")
        print(f"🔄 执行步骤: {step['name']}")
        if step['description']:
            print(f"📝 描述: {step['description']}")
        
        print(f"💻 命令: {' '.join(step['command'])}")
        
        start_time = time.time()
        
        try:
            # 执行命令
            result = subprocess.run(
                step['command'],
                cwd=self.base_dir,
                capture_output=True,
                text=True,
                check=True
            )
            
            elapsed_time = time.time() - start_time
            print(f"✅ 步骤完成，耗时: {elapsed_time:.1f}s")
            
            if result.stdout:
                print(f"📤 输出:")
                print(result.stdout[-500:])  # 只显示最后500字符
            
            return True
            
        except subprocess.CalledProcessError as e:
            elapsed_time = time.time() - start_time
            print(f"❌ 步骤失败，耗时: {elapsed_time:.1f}s")
            print(f"错误代码: {e.returncode}")
            
            if e.stdout:
                print(f"📤 标准输出:")
                print(e.stdout[-500:])
            
            if e.stderr:
                print(f"📤 错误输出:")
                print(e.stderr[-500:])
            
            return False
    
    def run_workflow(self, start_from: int = 0, stop_at: int = None):
        """运行完整工作流程"""
        print(f"\n🎯 开始执行PEFT工作流程")
        print(f"  总步骤数: {len(self.workflow_steps)}")
        print(f"  起始步骤: {start_from}")
        if stop_at:
            print(f"  结束步骤: {stop_at}")
        
        successful_steps = 0
        failed_steps = 0
        
        for i, step in enumerate(self.workflow_steps[start_from:stop_at]):
            step_num = start_from + i + 1
            
            print(f"\n📋 步骤 {step_num}/{len(self.workflow_steps)}: {step['name']}")
            
            if self.run_step(step):
                successful_steps += 1
                print(f"✅ 步骤 {step_num} 成功完成")
            else:
                failed_steps += 1
                print(f"❌ 步骤 {step_num} 执行失败")
                
                # 询问是否继续（在nohup环境下自动继续）
                try:
                    response = input("是否继续执行后续步骤？(y/n): ").lower().strip()
                    if response != 'y':
                        print("🛑 用户选择停止工作流程")
                        break
                except (OSError, EOFError):
                    print("🔄 在后台模式下自动继续执行后续步骤")
                    # 在nohup环境下自动继续
        
        print(f"\n📊 PEFT工作流程执行完成")
        print(f"  成功步骤: {successful_steps}")
        print(f"  失败步骤: {failed_steps}")
        print(f"  成功率: {successful_steps/(successful_steps+failed_steps)*100:.1f}%")


def create_peft_workflow(k_range: str = "1-5", 
                        data_path: str = "/path/to/training_data.json",
                        base_model: str = "meta-llama/Meta-Llama-3.1-8B-Instruct",
                        task_type: str = "generation_abstract",
                        use_profile: bool = True,
                        # 聚类选择参数
                        selected_k: int = None,
                        # LoRA训练参数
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
                        max_length: int = 512,
                        num_gpus: int = 1,
                        # 偏好数据构建参数
                        preference_max_length: int = 256,
                        temperature: float = 0.3,
                        num_pairs_per_user: int = 5):
    """创建PEFT工作流程"""
    workflow = PEFTWorkflow()
    
    # 步骤1: 计算用户embedding
    workflow.add_step(
        "用户Embedding计算",
        [
            "python", "peft/embedding.py",
            "--data_path", data_path,
            "--output_dir", "./embeddings",
            "--embedding_model", "all-mpnet-base-v2",
            "--device", "cuda"
        ],
        "计算用户profile的embedding向量"
    )
    
    # 步骤2: 聚类分析
    workflow.add_step(
        "聚类分析",
        [
            "python", "peft/clustering.py",
            "--embedding_dir", "./embeddings",
            "--output_dir", "./clustering_results",
            "--k_range", k_range
        ],
        f"执行K-means聚类，k范围: {k_range}"
    )
    
    # 确定使用的聚类数量
    if selected_k is None:
        # 如果没有指定selected_k，使用k_range的中间值
        start_k, end_k = map(int, k_range.split('-'))
        selected_k = (start_k + end_k) // 2
        cluster_info_path = f"./clustering_results/cluster_info_k{selected_k}_kmeans.json"
    else:
        cluster_info_path = f"./clustering_results/cluster_info_k{selected_k}_kmeans.json"
    
    # 步骤3: LoRA训练
    workflow.add_step(
        "LoRA训练",
        [
            "python", "peft/train_llm.py",
            "--data_path", data_path,
            "--cluster_info_path", cluster_info_path,
            "--output_dir", "./cluster_loras",
            "--base_model", base_model,
            "--lora_r", str(lora_r),
            "--lora_alpha", str(lora_alpha),
            "--lora_dropout", str(lora_dropout),
            "--num_epochs", str(num_epochs),
            "--batch_size", str(batch_size),
            "--learning_rate", str(learning_rate),
            "--warmup_steps", str(warmup_steps),
            "--gradient_accumulation_steps", str(gradient_accumulation_steps),
            "--save_steps", str(save_steps),
            "--logging_steps", str(logging_steps),
            "--max_length", str(max_length),
            "--num_gpus", str(num_gpus),
            "--task_type", task_type,
            "--use_profile" if use_profile else "--no-use_profile"
        ],
        f"为每个聚类训练LoRA适配器，任务类型: {task_type}，GPU数量: {num_gpus}，训练轮数: {num_epochs}，聚类数量: {selected_k}"
    )
    
    # 步骤4: 偏好数据构建
    workflow.add_step(
        "偏好数据构建",
        [
            "python", "peft/preference_data_builder.py",
            "--test_data_path", data_path,
            "--output_path", "./preference_pairs.json",
            "--base_model", base_model,
            "--embedding_model", "all-mpnet-base-v2",
            "--cluster_info_path", "./cluster_loras/cluster_info.json",
            "--lora_base_path", "./cluster_loras",
            "--task_type", task_type,
            "--max_length", str(preference_max_length),
            "--temperature", str(temperature),
            "--num_pairs_per_user", str(num_pairs_per_user),
            "--num_gpus", str(num_gpus)
        ],
        f"使用聚类LoRA模型生成偏好数据对，任务类型: {task_type}，GPU数量: {num_gpus}"
    )
    
    return workflow


def main():
    parser = argparse.ArgumentParser(description='PEFT完整工作流程 - 支持多卡配置和LoRA训练参数自定义')
    
    # 基础参数
    parser.add_argument('--data_path', type=str, required=True,
                       help='训练数据文件路径')
    parser.add_argument('--k_range', type=str, default='1-5',
                       help='聚类数量范围，格式: start-end (如: 1-5)')
    parser.add_argument('--base_model', type=str, default='meta-llama/Meta-Llama-3.1-8B-Instruct',
                       help='基础模型名称')
    parser.add_argument('--task_type', type=str, default='generation_abstract',
                       choices=['generation_abstract', 'topic_writing', 'product_review_writing', 'email_generation'],
                       help='任务类型')
    parser.add_argument('--use_profile', action='store_true',
                       help='是否使用用户profile')
    
    # 多卡配置参数
    parser.add_argument('--num_gpus', type=int, default=1,
                       help='使用的GPU数量')
    
    # 聚类选择参数
    parser.add_argument('--selected_k', type=int, default=None,
                       help='指定使用的聚类数量（如果不指定，将使用k_range的中间值）')
    
    # LoRA训练参数
    parser.add_argument('--lora_r', type=int, default=64,
                       help='LoRA rank')
    parser.add_argument('--lora_alpha', type=int, default=128,
                       help='LoRA alpha')
    parser.add_argument('--lora_dropout', type=float, default=0.1,
                       help='LoRA dropout')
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
    
    # 偏好数据构建参数
    parser.add_argument('--preference_max_length', type=int, default=256,
                       help='偏好数据生成的最大长度')
    parser.add_argument('--temperature', type=float, default=0.3,
                       help='生成温度')
    parser.add_argument('--num_pairs_per_user', type=int, default=5,
                       help='每个用户生成的偏好对数量')
    
    # 工作流程控制参数
    parser.add_argument('--start_from', type=int, default=0,
                       help='起始步骤编号（从0开始）')
    parser.add_argument('--stop_at', type=int, default=None,
                       help='结束步骤编号（不包含）')
    parser.add_argument('--list_steps', action='store_true',
                       help='列出所有步骤')
    parser.add_argument('--dry_run', action='store_true',
                       help='只显示命令，不执行')
    
    args = parser.parse_args()
    
    # 创建工作流程
    workflow = create_peft_workflow(
        k_range=args.k_range,
        data_path=args.data_path,
        base_model=args.base_model,
        task_type=args.task_type,
        use_profile=args.use_profile,
        # 聚类选择参数
        selected_k=args.selected_k,
        # LoRA训练参数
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
        max_length=args.max_length,
        num_gpus=args.num_gpus,
        # 偏好数据构建参数
        preference_max_length=args.preference_max_length,
        temperature=args.temperature,
        num_pairs_per_user=args.num_pairs_per_user
    )
    
    if args.list_steps:
        print("\n📋 PEFT工作流程步骤:")
        for i, step in enumerate(workflow.workflow_steps):
            print(f"  {i}: {step['name']}")
            if step['description']:
                print(f"     {step['description']}")
        return
    
    if args.dry_run:
        print("\n🔍 PEFT工作流程命令预览:")
        for i, step in enumerate(workflow.workflow_steps[args.start_from:args.stop_at]):
            print(f"\n步骤 {args.start_from + i + 1}: {step['name']}")
            print(f"命令: {' '.join(step['command'])}")
        return
    
    # 执行工作流程
    workflow.run_workflow(start_from=args.start_from, stop_at=args.stop_at)


if __name__ == "__main__":
    main()
