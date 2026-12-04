#!/usr/bin/env python3
"""
Card-LogitSteer 模型训练脚本
支持多GPU并行训练，学习用户个性化偏好
"""

import argparse
import json
import os
import sys
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any, Tuple
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np
from tqdm import tqdm
import random
from dataclasses import dataclass

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from card import CardLogitSteerModel, CardLogitSteerConfig, pairwise_loss, train_one_epoch


class CardDataset(Dataset):
    """Card-LogitSteer训练数据集"""
    
    def __init__(self, data: List[Dict], tokenizer, max_length: int = 512):
        self.data = data
        self.tokenizer = tokenizer
        self.max_length = max_length
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        item = self.data[idx]
        
        # 提取正样本和负样本
        pos_text = item['positive']
        neg_text = item['negative']
        user_id = item['user_id']
        
        # 编码文本
        pos_encoded = self.tokenizer(
            pos_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        neg_encoded = self.tokenizer(
            neg_text,
            max_length=self.max_length,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )
        
        return {
            'pos_input_ids': pos_encoded['input_ids'].squeeze(),
            'pos_attention_mask': pos_encoded['attention_mask'].squeeze(),
            'pos_labels': pos_encoded['input_ids'].squeeze(),
            'pos_user_ids': torch.tensor(user_id, dtype=torch.long),
            'neg_input_ids': neg_encoded['input_ids'].squeeze(),
            'neg_attention_mask': neg_encoded['attention_mask'].squeeze(),
            'neg_labels': neg_encoded['input_ids'].squeeze(),
            'neg_user_ids': torch.tensor(user_id, dtype=torch.long),
        }


class CardTrainer:
    """Card-LogitSteer训练器"""
    
    def __init__(self, 
                 base_model_name: str = "meta-llama/Llama-2-7b-hf",
                 embedding_model: str = "all-mpnet-base-v2",
                 projection_dim: int = 64,
                 num_users: int = 1000,
                 device: str = "cuda"):
        
        self.base_model_name = base_model_name
        self.embedding_model_name = embedding_model
        self.projection_dim = projection_dim
        self.num_users = num_users
        self.device = device
        
        print(f"🚀 初始化Card-LogitSteer训练器")
        print(f"  基础模型: {base_model_name}")
        print(f"  嵌入模型: {embedding_model}")
        print(f"  投影维度: {projection_dim}")
        print(f"  用户数量: {num_users}")
        
        # 加载embedding模型
        print(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        # 加载基础模型
        print(f"Loading base model: {base_model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(base_model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"
        
        self.base_model = AutoModelForCausalLM.from_pretrained(
            base_model_name,
            torch_dtype=torch.float16,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True
        )
        
        # 创建Card配置
        self.config = CardLogitSteerConfig(
            hidden_size=self.base_model.config.hidden_size,
            projection_dim=projection_dim,
            vocab_size=self.base_model.config.vocab_size,
            num_users=num_users,
            freeze_base_model=True
        )
        
        # 创建Card模型
        self.card_model = CardLogitSteerModel(self.base_model, self.config)
        self.card_model = self.card_model.to(device)
        
        print(f"✅ Card-LogitSteer模型初始化完成")
        print(f"  可训练参数: {sum(p.numel() for p in self.card_model.parameters() if p.requires_grad):,}")
    
    def prepare_training_data(self, data_path: str) -> List[Dict]:
        """准备训练数据，创建正负样本对"""
        print(f"📂 加载训练数据: {data_path}")
        
        with open(data_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 为每个用户创建正负样本对
        training_pairs = []
        user_data = {}
        
        # 按用户分组数据
        for item in data:
            user_id = item.get('name', 'default_user')
            if user_id not in user_data:
                user_data[user_id] = []
            user_data[user_id].append(item)
        
        print(f"📊 发现 {len(user_data)} 个用户")
        
        # 为每个用户创建正负样本对
        for user_id, user_items in user_data.items():
            if len(user_items) < 2:
                continue
            
            # 随机选择正样本和负样本
            for _ in range(min(10, len(user_items))):  # 每个用户最多10个样本对
                pos_item = random.choice(user_items)
                neg_item = random.choice(user_items)
                
                if pos_item == neg_item:
                    continue
                
                # 提取文本
                pos_text = pos_item.get('input', '') + ' ' + pos_item.get('output', '')
                neg_text = neg_item.get('input', '') + ' ' + neg_item.get('output', '')
                
                if pos_text.strip() and neg_text.strip():
                    training_pairs.append({
                        'positive': pos_text,
                        'negative': neg_text,
                        'user_id': hash(user_id) % self.num_users  # 将用户ID映射到用户索引
                    })
        
        print(f"✅ 创建了 {len(training_pairs)} 个训练样本对")
        return training_pairs
    
    def train(self, data_path: str, output_dir: str, 
              num_epochs: int = 10, batch_size: int = 4, 
              learning_rate: float = 1e-4, beta: float = 1.0):
        """训练Card-LogitSteer模型"""
        print(f"🎯 开始训练Card-LogitSteer模型")
        
        # 准备训练数据
        training_data = self.prepare_training_data(data_path)
        
        # 创建数据集和数据加载器
        dataset = CardDataset(training_data, self.tokenizer)
        dataloader = DataLoader(
            dataset, 
            batch_size=batch_size, 
            shuffle=True,
            num_workers=0,  # 避免多进程问题
            pin_memory=True if torch.cuda.is_available() else False
        )
        
        # 设置优化器（只训练Card模型的参数）
        card_params = [p for p in self.card_model.parameters() if p.requires_grad]
        optimizer = optim.AdamW(card_params, lr=learning_rate, weight_decay=0.01)
        
        print(f"📊 训练配置:")
        print(f"  训练轮数: {num_epochs}")
        print(f"  批次大小: {batch_size}")
        print(f"  学习率: {learning_rate}")
        print(f"  Beta参数: {beta}")
        print(f"  训练样本: {len(training_data)}")
        
        # 训练循环
        self.card_model.train()
        best_loss = float('inf')
        
        for epoch in range(num_epochs):
            print(f"\n🔄 Epoch {epoch+1}/{num_epochs}")
            epoch_start = time.time()
            
            total_loss = 0.0
            num_batches = 0
            
            for batch in tqdm(dataloader, desc=f"Training Epoch {epoch+1}"):
                try:
                    # 移动数据到设备
                    batch = {k: v.to(self.device) for k, v in batch.items()}
                    
                    optimizer.zero_grad()
                    
                    # 前向传播 - 正样本
                    pos_logits, _ = self.card_model(
                        input_ids=batch['pos_input_ids'],
                        attention_mask=batch['pos_attention_mask'],
                        user_ids=batch['pos_user_ids']
                    )
                    
                    # 前向传播 - 负样本
                    neg_logits, _ = self.card_model(
                        input_ids=batch['neg_input_ids'],
                        attention_mask=batch['neg_attention_mask'],
                        user_ids=batch['neg_user_ids']
                    )
                    
                    # 计算配对损失
                    loss = pairwise_loss(
                        pos_logits, neg_logits, batch['pos_labels'], beta=beta
                    )
                    
                    # 反向传播
                    loss.backward()
                    
                    # 梯度裁剪
                    torch.nn.utils.clip_grad_norm_(card_params, max_norm=1.0)
                    
                    optimizer.step()
                    
                    total_loss += loss.item()
                    num_batches += 1
                    
                    # 定期清理内存
                    if num_batches % 10 == 0:
                        torch.cuda.empty_cache()
                    
                except Exception as e:
                    print(f"❌ 批次处理失败: {e}")
                    continue
            
            # 计算平均损失
            avg_loss = total_loss / max(num_batches, 1)
            epoch_time = time.time() - epoch_start
            
            print(f"📈 Epoch {epoch+1} 完成:")
            print(f"  平均损失: {avg_loss:.4f}")
            print(f"  耗时: {epoch_time:.1f}s")
            
            # 保存最佳模型
            if avg_loss < best_loss:
                best_loss = avg_loss
                self.save_model(output_dir, epoch+1, avg_loss)
                print(f"💾 保存最佳模型 (损失: {avg_loss:.4f})")
            
            # 清理内存
            torch.cuda.empty_cache()
        
        print(f"\n🎉 训练完成!")
        print(f"最佳损失: {best_loss:.4f}")
        print(f"模型保存到: {output_dir}")
    
    def save_model(self, output_dir: str, epoch: int, loss: float):
        """保存模型"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存Card模型参数
        model_path = os.path.join(output_dir, f"card_model_epoch_{epoch}.pt")
        torch.save({
            'epoch': epoch,
            'loss': loss,
            'model_state_dict': self.card_model.state_dict(),
            'config': self.config,
            'base_model_name': self.base_model_name,
            'embedding_model_name': self.embedding_model_name
        }, model_path)
        
        # 保存配置
        config_path = os.path.join(output_dir, "card_config.json")
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump({
                'hidden_size': self.config.hidden_size,
                'projection_dim': self.config.projection_dim,
                'vocab_size': self.config.vocab_size,
                'num_users': self.config.num_users,
                'base_model_name': self.base_model_name,
                'embedding_model_name': self.embedding_model_name
            }, f, indent=2, ensure_ascii=False)
        
        print(f"💾 模型已保存: {model_path}")


def main():
    parser = argparse.ArgumentParser(description='Card-LogitSteer模型训练')
    parser.add_argument('--data_path', type=str, required=True,
                       help='训练数据文件路径')
    parser.add_argument('--output_dir', type=str, default='./card_models',
                       help='模型输出目录')
    parser.add_argument('--base_model', type=str, default='meta-llama/Llama-2-7b-hf',
                       help='基础模型名称')
    parser.add_argument('--embedding_model', type=str, default='all-mpnet-base-v2',
                       help='嵌入模型名称')
    parser.add_argument('--projection_dim', type=int, default=64,
                       help='投影维度')
    parser.add_argument('--num_users', type=int, default=1000,
                       help='用户数量')
    parser.add_argument('--num_epochs', type=int, default=10,
                       help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=4,
                       help='批次大小')
    parser.add_argument('--learning_rate', type=float, default=1e-4,
                       help='学习率')
    parser.add_argument('--beta', type=float, default=1.0,
                       help='配对损失beta参数')
    parser.add_argument('--device', type=str, default='cuda',
                       help='训练设备')
    
    args = parser.parse_args()
    
    try:
        # 初始化训练器
        trainer = CardTrainer(
            base_model_name=args.base_model,
            embedding_model=args.embedding_model,
            projection_dim=args.projection_dim,
            num_users=args.num_users,
            device=args.device
        )
        
        # 开始训练
        trainer.train(
            data_path=args.data_path,
            output_dir=args.output_dir,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            beta=args.beta
        )
        
        print(f"\n✅ Card-LogitSteer训练完成!")
        print(f"📁 模型保存到: {args.output_dir}")
        
    except Exception as e:
        print(f"❌ 训练失败: {e}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise


if __name__ == "__main__":
    main()
