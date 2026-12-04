"""
LaMP数据集下载器
支持下载所有LaMP任务的数据集，包括用户分离和时间分离两种设置
基于 https://lamp-benchmark.github.io/download 提供的数据链接

使用方法:
python /opt/tiger/PLLM2.0/dataloader/lamp_dataset_downloader.py --task all --setting user --output_dir ./lamp_dataset
python /opt/tiger/PLLM2.0/dataloader/lamp_dataset_downloader.py --task 1 --setting time --output_dir ./lamp_dataset
"""

import os
import json
import requests
import argparse
from typing import Dict, List, Optional
from urllib.parse import urlparse
import time


class LaMPDatasetDownloader:
    """LaMP数据集下载器"""
    
    def __init__(self, output_dir: str = "./lamp_dataset"):
        self.output_dir = output_dir
        self.base_url = "https://ciir.cs.umass.edu/downloads/LaMP"
        self.time_base_url = "https://ciir.cs.umass.edu/downloads/LaMP/time"
        
        # LaMP任务配置
        self.tasks = {
            "1": {
                "name": "Personalized Citation Identification",
                "path": "LaMP_1"
            },
            "2": {
                "name": "Personalized Movie Tagging", 
                "path": "LaMP_2/new"
            },
            "3": {
                "name": "Personalized Product Rating",
                "path": "LaMP_3"
            },
            "4": {
                "name": "Personalized News Headline Generation",
                "path": "LaMP_4"
            },
            "5": {
                "name": "Personalized Scholarly Title Generation",
                "path": "LaMP_5"
            },
            "6": {
                "name": "Personalized Email Subject Generation",
                "path": "LaMP_6"
            },
            "7": {
                "name": "Personalized Tweet Paraphrasing",
                "path": "LaMP_7"
            }
        }
        
        # 数据集分割
        self.splits = ["train", "dev", "test"]
        
        # 确保输出目录存在
        os.makedirs(self.output_dir, exist_ok=True)
    
    def _download_file(self, url: str, filepath: str) -> bool:
        """下载单个文件"""
        try:
            print(f"正在下载: {url}")
            response = requests.get(url, stream=True, timeout=30)
            response.raise_for_status()
            
            # 确保目录存在
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            
            with open(filepath, 'wb') as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            
            print(f"✅ 下载完成: {filepath}")
            return True
            
        except requests.exceptions.RequestException as e:
            print(f"❌ 下载失败 {url}: {e}")
            return False
        except Exception as e:
            print(f"❌ 保存文件失败 {filepath}: {e}")
            return False
    
    def _get_file_urls(self, task: str, setting: str) -> Dict[str, Dict[str, str]]:
        """获取指定任务和设置的所有文件URL"""
        urls = {}
        task_config = self.tasks[task]
        base_url = self.time_base_url if setting == "time" else self.base_url
        
        for split in self.splits:
            urls[split] = {
                "questions": f"{base_url}/{task_config['path']}/{split}/{split}_questions.json",
                "outputs": f"{base_url}/{task_config['path']}/{split}/{split}_outputs.json"
            }
        
        return urls
    
    def _get_output_paths(self, task: str, setting: str) -> Dict[str, Dict[str, str]]:
        """获取输出文件路径"""
        paths = {}
        task_name = f"LaMP_{task}"
        
        for split in self.splits:
            split_dir = os.path.join(self.output_dir, f"{task_name}_{setting}", split)
            paths[split] = {
                "questions": os.path.join(split_dir, f"{split}_questions.json"),
                "outputs": os.path.join(split_dir, f"{split}_outputs.json")
            }
        
        return paths
    
    def download_task(self, task: str, setting: str = "user") -> bool:
        """下载指定任务的数据"""
        if task not in self.tasks:
            print(f"❌ 未知任务: {task}")
            return False
        
        task_config = self.tasks[task]
        print(f"📥 开始下载任务 {task}: {task_config['name']} (设置: {setting})")
        
        # 获取URL和路径
        urls = self._get_file_urls(task, setting)
        paths = self._get_output_paths(task, setting)
        
        success_count = 0
        total_files = 0
        
        for split in self.splits:
            for file_type in ["questions", "outputs"]:
                total_files += 1
                url = urls[split][file_type]
                filepath = paths[split][file_type]
                
                if self._download_file(url, filepath):
                    success_count += 1
                
                # 添加延迟避免请求过于频繁
                time.sleep(0.5)
        
        success_rate = success_count / total_files * 100
        print(f"📊 任务 {task} 下载完成: {success_count}/{total_files} 文件成功 ({success_rate:.1f}%)")
        
        return success_count == total_files
    
    def download_all_tasks(self, setting: str = "user") -> None:
        """下载所有任务的数据"""
        print(f"🚀 开始下载所有LaMP任务 (设置: {setting})")
        
        success_tasks = []
        failed_tasks = []
        
        for task in self.tasks.keys():
            if self.download_task(task, setting):
                success_tasks.append(task)
            else:
                failed_tasks.append(task)
        
        print(f"\n📈 下载总结:")
        print(f"✅ 成功: {len(success_tasks)} 个任务 - {success_tasks}")
        if failed_tasks:
            print(f"❌ 失败: {len(failed_tasks)} 个任务 - {failed_tasks}")
        
        print(f"🎉 所有任务下载完成！数据保存在: {self.output_dir}")
    
    def download_qa_dataset(self) -> bool:
        """下载LaMP-QA数据集"""
        print("📥 开始下载LaMP-QA数据集...")
        
        # LaMP-QA数据集在HuggingFace上
        try:
            from datasets import load_dataset
            
            print("正在从HuggingFace下载LaMP-QA数据集...")
            dataset = load_dataset("alireza7/LaMP-QA")
            
            # 保存到本地
            qa_dir = os.path.join(self.output_dir, "LaMP_QA")
            os.makedirs(qa_dir, exist_ok=True)
            
            for split in dataset.keys():
                filepath = os.path.join(qa_dir, f"{split}.json")
                dataset[split].to_json(filepath, force_ascii=False)
                print(f"✅ LaMP-QA {split} 已保存到: {filepath}")
            
            return True
            
        except ImportError:
            print("❌ 需要安装datasets库: pip install datasets")
            return False
        except Exception as e:
            print(f"❌ 下载LaMP-QA失败: {e}")
            return False
    
    def validate_download(self, task: str, setting: str) -> bool:
        """验证下载的数据"""
        print(f"🔍 验证任务 {task} 的数据...")
        
        paths = self._get_output_paths(task, setting)
        valid_files = 0
        total_files = 0
        
        for split in self.splits:
            for file_type in ["questions", "outputs"]:
                filepath = paths[split][file_type]
                total_files += 1
                
                if os.path.exists(filepath):
                    try:
                        with open(filepath, 'r', encoding='utf-8') as f:
                            data = json.load(f)
                        
                        if isinstance(data, list) and len(data) > 0:
                            valid_files += 1
                            print(f"✅ {filepath}: {len(data)} 条数据")
                        else:
                            print(f"⚠️  {filepath}: 数据为空或格式错误")
                    except Exception as e:
                        print(f"❌ {filepath}: 文件损坏 - {e}")
                else:
                    print(f"❌ {filepath}: 文件不存在")
        
        success_rate = valid_files / total_files * 100
        print(f"📊 验证结果: {valid_files}/{total_files} 文件有效 ({success_rate:.1f}%)")
        
        return success_rate == 100
    
    def create_info_file(self) -> None:
        """创建数据集信息文件"""
        info = {
            "dataset": "LaMP (Large Language Models Meet Personalization)",
            "source": "https://lamp-benchmark.github.io/download",
            "description": "个性化大语言模型基准测试数据集",
            "tasks": self.tasks,
            "download_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "total_tasks": len(self.tasks)
        }
        
        info_path = os.path.join(self.output_dir, "dataset_info.json")
        with open(info_path, 'w', encoding='utf-8') as f:
            json.dump(info, f, ensure_ascii=False, indent=2)
        
        print(f"📄 数据集信息已保存到: {info_path}")


def main():
    parser = argparse.ArgumentParser(description="LaMP数据集下载器")
    parser.add_argument("--task", type=str, default="all", 
                       choices=["all", "1", "2", "3", "4", "5", "6", "7", "qa"],
                       help="要下载的任务 (all=所有任务, qa=LaMP-QA数据集)")
    parser.add_argument("--setting", type=str, default="user", 
                       choices=["user", "time"],
                       help="数据集设置 (user=用户分离, time=时间分离)")
    parser.add_argument("--output_dir", type=str, default="./lamp_dataset",
                       help="输出目录")
    parser.add_argument("--validate", action="store_true",
                       help="下载后验证数据完整性")
    
    args = parser.parse_args()
    
    # 创建下载器
    downloader = LaMPDatasetDownloader(args.output_dir)
    
    # 下载数据
    if args.task == "all":
        downloader.download_all_tasks(args.setting)
    elif args.task == "qa":
        downloader.download_qa_dataset()
    else:
        success = downloader.download_task(args.task, args.setting)
        if success and args.validate:
            downloader.validate_download(args.task, args.setting)
    
    # 创建信息文件
    downloader.create_info_file()
    
    print(f"\n🎉 下载完成！数据保存在: {args.output_dir}")


if __name__ == "__main__":
    main()
