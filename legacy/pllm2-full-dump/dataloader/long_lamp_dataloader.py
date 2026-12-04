#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LongLaMP 数据集下载脚本
用于从 Hugging Face 下载 LongLaMP 数据集


pip install datasets
python3 dataloader/long_lamp_dataloader.py
"""

import os
import json
from pathlib import Path
from typing import List, Optional
from tqdm import tqdm
from datasets import load_dataset


class LongLaMPDownloader:
    """LongLaMP 数据集下载器"""
    
    DATASET_NAME = "LongLaMP/LongLaMP"
    
    # 任务配置
    TASKS = {
        "abstract_generation": "Personalized Abstract Generation",
        "product_review": "Personalized Review Writing",
        "topic_writing": "Personalized Topic Writing"
    }
    
    # 设置类型
    SETTINGS = ["user", "temporal"]
    
    # 数据集分割
    SPLITS = ["train", "val", "test"]
    
    def __init__(self, output_dir: str = "./data/longlamp"):
        """
        初始化下载器
        
        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def download_task(self, task_name: str, setting: str = "user") -> bool:
        """
        下载指定任务的数据
        
        Args:
            task_name: 任务名称（如 "abstract_generation"）
            setting: 设置类型（"user" 或 "temporal"）
            
        Returns:
            是否下载成功
        """
        if task_name not in self.TASKS:
            print(f"错误: 不支持的任务名称 {task_name}")
            print(f"支持的任务: {', '.join(self.TASKS.keys())}")
            return False
        
        if setting not in self.SETTINGS:
            print(f"错误: 不支持的设置类型 {setting}")
            print(f"支持的设置: {', '.join(self.SETTINGS)}")
            return False
        
        subset_name = f"{task_name}_{setting}"
        task_display_name = self.TASKS[task_name]
        
        print(f"\n开始下载 {task_display_name} ({setting}-based setting)...")
        print(f"Subset: {subset_name}")
        
        success_count = 0
        total_count = 0
        
        for split in self.SPLITS:
            print(f"\n下载 {split} 分割...")
            
            try:
                # 加载数据集
                dataset = load_dataset(
                    self.DATASET_NAME,
                    subset_name,
                    split=split,
                    trust_remote_code=True
                )
                
                # 构建输出路径
                output_subdir = self.output_dir / task_name / setting / split
                output_subdir.mkdir(parents=True, exist_ok=True)
                
                # 保存为 JSON 文件
                output_file = output_subdir / f"{split}.json"
                
                # 转换为字典列表并保存
                data_list = []
                for item in tqdm(dataset, desc=f"处理 {split}"):
                    data_list.append(item)
                
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(data_list, f, ensure_ascii=False, indent=2)
                
                total_count += 1
                success_count += 1
                print(f"✓ 已下载: {output_file} ({len(data_list)} 条记录)")
                
            except Exception as e:
                total_count += 1
                print(f"✗ 下载失败 {split}: {e}")
        
        print(f"\n任务 {task_name} ({setting}-based) 下载完成: {success_count}/{total_count} 个分割成功")
        return success_count == total_count
    
    def download_tasks(self, task_names: List[str], settings: Optional[List[str]] = None) -> bool:
        """
        下载多个任务
        
        Args:
            task_names: 任务名称列表
            settings: 设置类型列表（None 表示下载所有设置）
            
        Returns:
            是否全部下载成功
        """
        if settings is None:
            settings = self.SETTINGS
        
        all_success = True
        for task_name in task_names:
            for setting in settings:
                if not self.download_task(task_name, setting):
                    all_success = False
        
        return all_success
    
    def verify_downloads(self, task_name: str, setting: str = "user") -> bool:
        """
        验证下载的文件
        
        Args:
            task_name: 任务名称
            setting: 设置类型
            
        Returns:
            是否验证通过
        """
        task_dir = self.output_dir / task_name / setting
        
        print(f"\n验证 {self.TASKS.get(task_name, task_name)} ({setting}-based) 下载的文件...")
        
        all_valid = True
        
        for split in self.SPLITS:
            split_file = task_dir / split / f"{split}.json"
            
            if not split_file.exists():
                print(f"✗ 缺失文件: {split_file}")
                all_valid = False
                continue
            
            try:
                with open(split_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    print(f"✓ {split}.json: {len(data)} 条记录")
                    
                    # 显示第一条记录的键
                    if len(data) > 0:
                        print(f"  字段: {', '.join(data[0].keys())}")
            except Exception as e:
                print(f"✗ 无法读取 {split_file}: {e}")
                all_valid = False
        
        return all_valid


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description="下载 LongLaMP 数据集")
    parser.add_argument(
        "--tasks",
        type=str,
        nargs="+",
        default=["abstract_generation", "product_review", "topic_writing"],
        choices=["abstract_generation", "product_review", "topic_writing"],
        help="要下载的任务名称 (默认: abstract_generation product_review topic_writing)"
    )
    parser.add_argument(
        "--settings",
        type=str,
        nargs="+",
        choices=["user", "temporal"],
        default=["user"],
        help="数据集设置类型: user (用户分离) 或 temporal (时间分离) (默认: user)"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./data/longlamp",
        help="输出目录 (默认: ./data/longlamp)"
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="下载后验证文件"
    )
    
    args = parser.parse_args()
    
    # 创建下载器
    downloader = LongLaMPDownloader(output_dir=args.output_dir)
    
    # 下载任务
    print(f"准备下载 LongLaMP 任务: {args.tasks}")
    print(f"设置类型: {args.settings}")
    print(f"输出目录: {args.output_dir}")
    
    success = downloader.download_tasks(args.tasks, args.settings)
    
    # 验证下载
    if args.verify:
        for task_name in args.tasks:
            for setting in args.settings:
                downloader.verify_downloads(task_name, setting)
    
    if success:
        print("\n✓ 所有文件下载成功!")
    else:
        print("\n✗ 部分文件下载失败，请检查错误信息")
    
    return 0 if success else 1


if __name__ == "__main__":
    exit(main())

