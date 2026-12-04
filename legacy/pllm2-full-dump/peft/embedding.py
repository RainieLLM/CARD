#!/usr/bin/env python3
"""
修复版用户embedding计算脚本
专门处理JSONL格式数据
"""

import argparse
import json
import os
import sys
import time
import numpy as np
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import torch


class UserEmbeddingCalculator:
    """用户embedding计算器"""
    
    def __init__(self, 
                 embedding_model: str = "all-mpnet-base-v2",
                 device: str = "cuda"):
        
        self.embedding_model_name = embedding_model
        self.device = device
        
        print(f"🚀 初始化用户embedding计算器")
        print(f"  嵌入模型: {embedding_model}")
        print(f"  设备: {device}")
        
        # 加载embedding模型
        print(f"Loading embedding model: {embedding_model}")
        self.embedding_model = SentenceTransformer(embedding_model)
        
        if torch.cuda.is_available() and device == "cuda":
            self.embedding_model = self.embedding_model.to(device)
            print(f"✅ 模型已加载到GPU")
        else:
            print(f"ℹ️ 使用CPU计算")
        
        print(f"✅ 用户embedding计算器初始化完成")
    
    def load_data_jsonl(self, data_path: str) -> List[Dict[str, Any]]:
        """加载JSONL格式数据"""
        data = []
        
        print(f"🔍 开始加载JSONL格式数据: {data_path}")
        
        try:
            with open(data_path, 'r', encoding='utf-8') as f:
                lines = f.readlines()
                print(f"📄 文件共有 {len(lines)} 行")
                
                for line_num, line in enumerate(lines, 1):
                    line = line.strip()
                    if line:  # 跳过空行
                        try:
                            item = json.loads(line)
                            data.append(item)
                            
                            if line_num <= 3:  # 显示前3行的解析结果
                                print(f"✅ 第{line_num}行解析成功: {list(item.keys()) if isinstance(item, dict) else type(item)}")
                                
                        except json.JSONDecodeError as line_e:
                            print(f"⚠️ 跳过第{line_num}行，JSON解析错误: {line_e}")
                            print(f"   问题行内容: {line[:100]}...")
                            continue
                
                print(f"✅ 成功加载JSONL格式数据，共 {len(data)} 条记录")
                
        except Exception as e:
            print(f"❌ 数据加载失败: {e}")
            return []
        
        return data
    
    def extract_user_profile(self, user_data: Dict[str, Any]) -> str:
        """从用户数据中提取profile文本"""
        profile_texts = []
        
        # 提取基础信息
        if 'name' in user_data:
            profile_texts.append(f"Name: {user_data['name']}")
        
        if 'profile' in user_data:
            profile_texts.append(f"Profile: {user_data['profile']}")
        
        # 提取其他相关信息
        for key, value in user_data.items():
            if key not in ['name', 'profile', 'query', 'ground_truth'] and isinstance(value, str):
                if value.strip():
                    profile_texts.append(f"{key}: {value}")
        
        return " | ".join(profile_texts)
    
    def calculate_embeddings(self, data: List[Dict[str, Any]]) -> Dict[str, Any]:
        """计算用户embedding"""
        print(f"🔄 开始计算embedding，共 {len(data)} 条数据")
        
        user_profiles = []
        user_ids = []
        
        # 提取用户profile
        for i, item in enumerate(data):
            user_id = item.get('name', f'user_{i}')
            profile_text = self.extract_user_profile(item)
            
            if profile_text.strip():
                user_profiles.append(profile_text)
                user_ids.append(user_id)
            else:
                print(f"⚠️ 用户 {user_id} 没有有效的profile信息")
        
        print(f"✅ 提取了 {len(user_profiles)} 个有效用户profile")
        
        # 批量计算embedding
        if user_profiles:
            print(f"🔄 计算embedding向量...")
            start_time = time.time()
            
            # 分批处理以避免内存问题
            batch_size = 32
            all_embeddings = []
            
            for i in range(0, len(user_profiles), batch_size):
                batch_profiles = user_profiles[i:i+batch_size]
                batch_embeddings = self.embedding_model.encode(
                    batch_profiles,
                    show_progress_bar=True,
                    convert_to_numpy=True
                )
                all_embeddings.append(batch_embeddings)
            
            # 合并所有embedding
            embeddings = np.vstack(all_embeddings)
            
            elapsed_time = time.time() - start_time
            print(f"✅ Embedding计算完成，耗时: {elapsed_time:.1f}s")
            print(f"📊 Embedding形状: {embeddings.shape}")
            
            return {
                'embeddings': embeddings,
                'user_ids': user_ids,
                'user_profiles': user_profiles,
                'metadata': {
                    'embedding_model': self.embedding_model_name,
                    'embedding_dim': embeddings.shape[1],
                    'num_users': len(user_ids),
                    'computation_time': elapsed_time
                }
            }
        else:
            print(f"❌ 没有有效的用户profile数据")
            return {}
    
    def save_embeddings(self, user_embeddings: Dict[str, Any], output_dir: str):
        """保存embedding结果"""
        os.makedirs(output_dir, exist_ok=True)
        
        # 保存embedding向量
        embeddings_path = os.path.join(output_dir, 'user_embeddings.npy')
        np.save(embeddings_path, user_embeddings['embeddings'])
        print(f"💾 保存embedding向量到: {embeddings_path}")
        
        # 保存元数据
        metadata = user_embeddings['metadata'].copy()
        metadata.update({
            'user_ids': user_embeddings['user_ids'],
            'user_profiles': user_embeddings['user_profiles']
        })
        
        metadata_path = os.path.join(output_dir, 'embedding_metadata.json')
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)
        print(f"💾 保存元数据到: {metadata_path}")


def main():
    parser = argparse.ArgumentParser(description='用户embedding计算脚本')
    parser.add_argument('--data_path', type=str, required=True,
                       help='数据文件路径')
    parser.add_argument('--output_dir', type=str, default='./embeddings',
                       help='输出目录')
    parser.add_argument('--embedding_model', type=str, default='all-mpnet-base-v2',
                       help='embedding模型名称')
    parser.add_argument('--device', type=str, default='cuda',
                       help='计算设备')
    
    args = parser.parse_args()
    
    # 初始化计算器
    calculator = UserEmbeddingCalculator(
        embedding_model=args.embedding_model,
        device=args.device
    )
    
    # 加载数据
    print(f"📂 加载数据: {args.data_path}")
    data = calculator.load_data_jsonl(args.data_path)
    
    if not data:
        print(f"❌ 数据加载失败，退出")
        return
    
    print(f"📊 加载了 {len(data)} 条数据")
    
    # 计算embedding
    user_embeddings = calculator.calculate_embeddings(data)
    
    if user_embeddings:
        # 保存结果
        calculator.save_embeddings(user_embeddings, args.output_dir)
        
        print(f"\n✅ 用户embedding计算完成!")
        print(f"📁 结果保存到: {args.output_dir}")
    else:
        print(f"❌ Embedding计算失败")


if __name__ == "__main__":
    main()
